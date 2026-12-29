"""Code patches from mods (installer/exefs_patch.py) on synthetic NSOs; no game files."""
import hashlib
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from installer import exefs_patch as ep
from installer.events import load_catalog

import lz4.block

BID = bytes(range(1, 21)) + bytes(12)   # 20 significant bytes, then zeros
BID_HEX = BID.hex().upper()
PAGE = 0x1000


def fake_nso(build_id=BID, text=None, compress=(0,)):
    """A 3-page NSO: .text, .rodata, .data of one page each; the segments in `compress` are LZ4 compressed. It has a
    MOD0 at 0x80 and, at the start of .data, a dynamic section with an empty symbol table, so a mod's module of it
    passes exefs_patch.check_loadable."""
    text = bytearray(text or bytes(range(256)) * 16)
    text[4:8] = (0x80).to_bytes(4, 'little')
    text[0x80:0x9C] = b'MOD0' + struct.pack('<6i', 2 * PAGE - 0x80, 0, 0, 0, 0, 0)
    # DT_HASH, DT_STRTAB, DT_SYMTAB, DT_NULL; then nbucket 0 and nchain 1, the null symbol and the empty string
    dynamic = struct.pack('<8Q', 4, 2 * PAGE + 64, 5, 2 * PAGE + 96, 6, 2 * PAGE + 72, 0, 0)
    dynamic += struct.pack('<2I', 0, 1) + bytes(24) + bytes(8)
    segs = [bytes(text), b'R' * PAGE, dynamic + b'D' * (PAGE - len(dynamic))]
    header, body, at, flags = bytearray(0x100), b'', 0x100, 0
    header[:4] = b'NSO0'
    for i, seg in enumerate(segs):
        data = lz4.block.compress(seg, store_size=False) if i in compress else seg
        flags |= (1 << i) if i in compress else 0
        struct.pack_into('<III', header, 0x10 + i * 0x10, at, i * PAGE, len(seg))
        struct.pack_into('<I', header, 0x60 + i * 4, len(data))
        header[0xA0 + i * 0x20:0xC0 + i * 0x20] = hashlib.sha256(seg).digest()
        body += data
        at += len(data)
    struct.pack_into('<I', header, 0xC, flags | 0x38)
    header[0x40:0x60] = build_id
    return bytes(header) + body


def ips(*records, wide=False):
    out = b'IPS32' if wide else b'PATCH'
    for offset, data in records:
        out += offset.to_bytes(4 if wide else 3, 'big')
        if isinstance(data, tuple):   # (count, byte): a run
            out += b'\0\0' + data[0].to_bytes(2, 'big') + data[1]
        else:
            out += len(data).to_bytes(2, 'big') + data
    return out + (b'EEOF' if wide else b'EOF')


class Reporter:
    catalog = load_catalog()

    def __init__(self):
        self.warnings, self.lines = [], []

    def warning(self, id, **params):
        self.warnings.append((id, params))

    def log(self, text):
        self.lines.append(text)


class ExefsPatchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dest = Path(self.tmp.name) / 'dest'
        self.exefs = self.dest / 'exefs'
        self.exefs.mkdir(parents=True)
        self.main = fake_nso()
        (self.exefs / 'main').write_bytes(self.main)
        (self.exefs / 'main.npdm').write_bytes(b'npdm')
        self.table = Path(self.tmp.name) / 'patches.txt'
        self.table.write_text('site s main 20 00000000 11111111\nspin main 40 50\n')

    def put(self, mod, rel, data):
        p = self.dest / 'mods' / mod / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode())

    def run_apply(self):
        out, rep = Path(self.tmp.name) / 'out', Reporter()
        shutil_rm(out)
        out.mkdir()
        return ep.apply(self.dest, self.exefs, out, self.table, rep), out, rep

    def patched_text(self, out):
        return ep.Nso((out / 'main').read_bytes()).segs[0][1]

    def mod_code_on(self):
        os.environ['DKB_MOD_CODE'] = '1'
        self.addCleanup(os.environ.pop, 'DKB_MOD_CODE', None)

    def test_subsdk_is_skipped_unless_mod_code_is_on(self):
        self.put('m', 'exefs/subsdk0', fake_nso())
        self.assertIsNone(ep.patch_key(self.dest))
        applied, out, rep = self.run_apply()
        self.assertEqual((applied, list(out.iterdir())), ([], []))
        self.assertEqual(len(rep.warnings), 1)
        self.assertIn('mod_code = 1', rep.warnings[0][1]['detail'])
        (self.dest / 'dkb.ini').write_text('[files]\nmod_code = 1\n')
        self.assertIsNotNone(ep.patch_key(self.dest))
        self.assertEqual(list(ep.mod_modules(self.dest)), ['subsdk0'])

    def test_unreadable_or_oversized_subsdk_is_skipped_with_a_warning(self):
        self.mod_code_on()
        huge = bytearray(fake_nso())
        struct.pack_into('<I', huge, 0x18, ep.MAX_MODULE_BYTES + 1)   # .text's unpacked size
        no_mod0 = bytearray(fake_nso(compress=()))
        no_mod0[0x100 + 0x80:0x100 + 0x84] = b'XXXX'
        bad_dynamic = bytearray(fake_nso(compress=()))
        struct.pack_into('<i', bad_dynamic, 0x100 + 0x84, 0x7FFFFF)   # outside the image
        for i, data in enumerate((huge, no_mod0, bad_dynamic)):
            self.put(f'bad{i}', f'exefs/subsdk{i}', bytes(data))
        applied, out, rep = self.run_apply()
        self.assertEqual(sorted(w[1]['mod'] for w in rep.warnings), ['bad0', 'bad1', 'bad2'])
        self.assertEqual(list(out.iterdir()), [])
        gen = Path(self.tmp.name) / 'gen'
        gen.mkdir()
        self.assertEqual(ep.write_modules(self.dest, gen), [])

    def test_subsdk_the_game_would_stop_on_is_skipped(self):
        self.mod_code_on()
        def broken(at, value):   # 8 bytes of an uncompressed module's .data changed
            data = bytearray(fake_nso(compress=()))
            struct.pack_into('<Q', data, 0x100 + 2 * PAGE + at, value)
            return bytes(data)
        unaligned = bytearray(fake_nso(compress=()))
        struct.pack_into('<I', unaligned, 0x10 + 0x20 + 4, 2 * PAGE + 8)
        cases = [broken(0, 0x99), broken(16, 0x99), broken(32, 0x99), bytes(unaligned)]   # no hash, strtab, symtab
        for i, data in enumerate(cases):
            self.put(f'bad{i}', f'exefs/subsdk{i}', data)
        applied, out, rep = self.run_apply()
        self.assertEqual(sorted(w[1]['mod'] for w in rep.warnings), [f'bad{i}' for i in range(len(cases))])
        self.assertEqual(list(out.iterdir()), [])

    def skipped(self, data):
        """The warning's detail when setup leaves this subsdk0 out, None when it takes it."""
        self.mod_code_on()
        self.put('m', 'exefs/subsdk0', bytes(data))
        _, _, rep = self.run_apply()
        return rep.warnings[0][1]['detail'] if rep.warnings else None

    def test_subsdk_with_a_wrong_compressed_size_is_skipped(self):
        data = bytearray(fake_nso(compress=()))
        struct.pack_into('<I', data, 0x60, PAGE - 4)
        self.assertIn('compressed size', self.skipped(data))

    def test_subsdk_with_dt_init_outside_text_is_skipped(self):
        for init in (0x102, PAGE):
            data = bytearray(fake_nso(compress=()))
            struct.pack_into('<2Q', data, 0x100 + 2 * PAGE + 48, 12, init)   # in place of DT_NULL, zeros follow
            struct.pack_into('<2Q', data, 0x100 + 2 * PAGE + 64, 0, 0)
            struct.pack_into('<Q', data, 0x100 + 2 * PAGE + 8, 2 * PAGE + 96)
            self.assertIn('DT_INIT', self.skipped(data))

    def test_subsdk_with_a_bad_eh_frame_hdr_is_skipped_and_an_empty_one_is_not(self):
        data = bytearray(fake_nso(compress=()))
        data[0x100 + PAGE:0x100 + PAGE + 4] = b'\x01\xff\xff\xff'   # version 1, encodings nothing reads
        struct.pack_into('<2i', data, 0x100 + 0x80 + 16, PAGE - 0x80, PAGE - 0x80)
        self.assertIsNone(self.skipped(data))
        struct.pack_into('<i', data, 0x100 + 0x80 + 20, PAGE - 0x80 + 16)
        self.assertIn('encoding', self.skipped(data))

    def test_mod_adds_a_subsdk(self):
        self.mod_code_on()
        added = fake_nso(build_id=b'\x22' * 20 + bytes(12))
        self.put('low', 'exefs/subsdk0', fake_nso(build_id=b'\x11' * 20 + bytes(12)))
        self.put('high', 'atmosphere/contents/0100000000000000/exefs/subsdk0', added)
        os.environ['DKB_MODS_ORDER'] = 'high,low'
        self.addCleanup(os.environ.pop, 'DKB_MODS_ORDER', None)
        self.assertIsNotNone(ep.patch_key(self.dest))
        applied, out, rep = self.run_apply()
        self.assertEqual(applied, [])
        self.assertTrue((out / 'subsdk0').is_file() and (out / 'main').is_file())
        self.assertEqual(len(rep.warnings), 1)   # low's subsdk0 loses
        gen = Path(self.tmp.name) / 'gen'
        gen.mkdir()
        self.assertEqual(ep.write_modules(self.dest, gen), ['subsdk0'])
        self.assertFalse((self.dest / 'mod-exefs').exists())   # the install gets them with the exe
        ep.publish_modules(self.dest, gen)
        self.assertEqual((self.dest / 'mod-exefs' / 'subsdk0').read_bytes(), added)
        self.assertTrue((gen / 'mod_modules.json').is_file())
        self.assertFalse((self.exefs / 'subsdk0').exists())

    def test_patch_applies_to_an_added_subsdk_but_the_loaded_copy_stays_original(self):
        self.mod_code_on()
        bid = b'\x22' * 20 + bytes(12)
        added = fake_nso(build_id=bid)
        self.put('m', 'exefs/subsdk0', added)
        self.put('m', f'exefs/{bid.hex()}.ips', ips((0x100 + 0x200, b'ABCD')))
        applied, out, rep = self.run_apply()
        self.assertEqual(applied, [('subsdk0', 0x200, b'ABCD')])
        self.assertNotEqual((out / 'subsdk0').read_bytes(), added)
        gen = Path(self.tmp.name) / 'gen'
        gen.mkdir()
        ep.write_modules(self.dest, gen)
        ep.publish_modules(self.dest, gen)
        self.assertEqual((self.dest / 'mod-exefs' / 'subsdk0').read_bytes(), added)

    def test_bad_or_disabled_subsdk_is_left_out(self):
        self.mod_code_on()
        self.put('bad', 'exefs/subsdk1', b'not an nso')
        self.put('off', 'exefs/subsdk0', fake_nso())
        os.environ['DKB_MODS_DISABLED'] = 'off'
        self.addCleanup(os.environ.pop, 'DKB_MODS_DISABLED', None)
        self.assertEqual(ep.mod_modules(self.dest), {})
        gen = Path(self.tmp.name) / 'gen'
        gen.mkdir()
        self.assertEqual(ep.write_modules(self.dest, gen), [])
        self.assertFalse((self.dest / 'mod-exefs').exists())

    def test_round_trip_without_patches(self):
        a, b = ep.Nso(self.main), ep.Nso(ep.Nso(self.main).to_bytes())
        self.assertEqual([(m, bytes(d)) for m, d in a.segs], [(m, bytes(d)) for m, d in b.segs])
        self.assertEqual(a.build_id, b.build_id)
        self.assertEqual(ep.Nso(self.main).to_bytes()[0xA0:0x100], self.main[0xA0:0x100])   # the hashes agree
        sys.path.insert(0, str(ROOT / 'recomp'))
        import nso   # the lifter's loader reads the rewritten file the same
        path = Path(self.tmp.name) / 'rewritten'
        path.write_bytes(ep.Nso(self.main).to_bytes())
        orig = Path(self.tmp.name) / 'orig'
        orig.write_bytes(self.main)
        x, y = nso.Nso(str(orig)), nso.Nso(str(path))
        self.assertEqual((x.image, x.build_id, x.size, x.dynamic), (y.image, y.build_id, y.size, y.dynamic))

    def test_ips_and_ips32_and_run(self):
        self.put('A', f'exefs/{BID_HEX.rstrip("0")}.ips', ips((0x100 + 0x10, b'\xAA\xBB'), (0x100 + 0x30, (4, b'\x07'))))
        self.put('B', f'atmosphere/exefs_patches/fix/{BID_HEX}.ips', ips((0x100 + 0x100, b'\x01\x02\x03'), wide=True))
        done, out, rep = self.run_apply()
        text = self.patched_text(out)
        self.assertTrue(done)
        self.assertEqual(text[0x10:0x12], b'\xAA\xBB')
        self.assertEqual(text[0x30:0x34], b'\x07' * 4)
        self.assertEqual(text[0x100:0x103], b'\x01\x02\x03')
        self.assertEqual(text[0x20:0x30], bytes(range(0x20, 0x30)))   # the rest is untouched
        self.assertEqual((out / 'main.npdm').read_bytes(), b'npdm')
        self.assertEqual((self.exefs / 'main').read_bytes(), self.main)   # the install is not touched
        self.assertEqual(rep.warnings, [])
        self.assertEqual(len(rep.lines), 2)
        self.assertTrue(any('A/exefs/' in l and '2 writes, 6 bytes' in l for l in rep.lines), rep.lines)

    def test_pchtxt_shift_disabled_and_stop(self):
        self.put('M', 'exefs/x.pchtxt',
                 f'@nsobid-{BID_HEX.rstrip("0")}\n@flag offset_shift 0x100\n'
                 '@enabled\n10 DEADBEEF  // a comment\n18 "Hi\\n"\n'
                 '@disabled\n40 FFFFFFFF\n'
                 '@enabled\n44 0A0B\n@stop\n@enabled\n48 FF\n')
        done, out, rep = self.run_apply()
        text = self.patched_text(out)
        self.assertTrue(done)
        self.assertEqual(text[0x10:0x14], b'\xDE\xAD\xBE\xEF')
        self.assertEqual(text[0x18:0x1B], b'Hi\n')
        self.assertEqual(text[0x40:0x44], bytes(range(0x40, 0x44)))   # disabled
        self.assertEqual(text[0x44:0x46], b'\x0A\x0B')
        self.assertEqual(text[0x48], 0x48)                           # after @stop
        self.assertEqual(rep.warnings, [])

    def test_priority_higher_mod_wins(self):
        self.put('aaa', f'exefs/{BID_HEX}.ips', ips((0x100 + 8, b'\x11\x11')))
        self.put('zzz', f'exefs/{BID_HEX}.ips', ips((0x100 + 8, b'\x22\x22')))
        self.assertEqual([n for n, _ in ep.mods_in_priority_order(self.dest)], ['zzz', 'aaa'])   # lowest first
        _, out, _ = self.run_apply()
        self.assertEqual(self.patched_text(out)[8:10], b'\x11\x11')   # alphabetical: aaa is higher
        (self.dest / 'dkb.ini').write_text('[files]\nmods_order = zzz, aaa\n')
        _, out, _ = self.run_apply()
        self.assertEqual(self.patched_text(out)[8:10], b'\x22\x22')
        (self.dest / 'dkb.ini').write_text('mods_order = zzz, aaa\nmods_disabled = ZZZ\n')
        _, out, _ = self.run_apply()
        self.assertEqual(self.patched_text(out)[8:10], b'\x11\x11')

    def test_skipped_patches(self):
        self.put('a', 'exefs/' + 'EE' * 32 + '.ips', ips((0x100, b'\x01')))                 # unknown build id
        self.put('b', f'exefs/{BID_HEX}.ips', ips((0x100 + 3 * PAGE - 1, b'\x01\x02')))     # past the image
        self.put('c', f'exefs/{BID_HEX}.pchtxt', f'@nsobid-{BID_HEX}\n@enabled\n{0x100 + 3 * PAGE:x} 01\n')   # .bss
        self.put('d', f'exefs/{BID_HEX}.ips', ips((0x100 + 0x20, b'\x99')))                 # our site, changed
        self.put('e', f'exefs/{BID_HEX}.ips', b'PATCH\0\0\0')                              # broken
        done, out, rep = self.run_apply()
        self.assertFalse(done)
        # lowest priority first: e is the last alphabetically, so the lowest
        self.assertEqual([p['mod'] for _, p in rep.warnings], ['e', 'd', 'c', 'b', 'a'])
        details = [p['detail'] for _, p in reversed(rep.warnings)]
        self.assertIn('no module', details[0])
        self.assertIn('outside the module image', details[1])
        self.assertIn("outside the module image", details[2])
        self.assertIn('patches-*.txt', details[3])
        self.assertEqual(list(out.iterdir()), [])

    def test_rodata_and_data_writes_apply_and_are_recorded(self):
        self.put('a', f'exefs/{BID_HEX}.ips', ips((0x100 + 0x10, b'\x01'), (0x100 + PAGE + 4, b'\x02\x03'),
                                                 (0x100 + 2 * PAGE + 0x20, (3, b'\x04'))))
        applied, out, rep = self.run_apply()
        self.assertEqual(applied, [('main', 0x10, b'\x01'), ('main', PAGE + 4, b'\x02\x03'),
                                   ('main', 2 * PAGE + 0x20, b'\x04\x04\x04')])
        n = ep.Nso((out / 'main').read_bytes())
        self.assertEqual(n.segs[1][1][4:6], b'\x02\x03')
        self.assertEqual(n.segs[2][1][0x20:0x23], b'\x04' * 3)
        gen = Path(self.tmp.name) / 'gen'
        gen.mkdir()
        ep.write_table(gen, applied)
        self.assertEqual(len(__import__('json').loads((gen / 'exefs_patches.json').read_text())), 3)
        ep.write_table(gen, [])
        self.assertFalse((gen / 'exefs_patches.json').exists())

    def test_refused_gap_and_cross_segment(self):
        self.put('a', f'exefs/{BID_HEX}.ips', ips((0x100 + PAGE - 1, b'\x01\x02')))   # across .text and .rodata
        done, _, rep = self.run_apply()
        self.assertEqual(done, [])
        self.assertIn('one segment', rep.warnings[0][1]['detail'])

    def test_sdk_only_compiled_modules_and_whole_nso(self):
        (self.exefs / 'rtld').write_bytes(fake_nso(bytes([9]) * 32))
        self.put('a', f'exefs/{"09" * 32}.ips', ips((0x100 + 8, b'\x01')))
        self.put('b', 'exefs/main', b'NSO0')
        done, _, rep = self.run_apply()
        self.assertEqual(done, [])
        self.assertEqual(sorted(p['mod'] for _, p in rep.warnings), ['a', 'b'])
        self.assertTrue(any('whole replacement NSO' in p['detail'] for _, p in rep.warnings))
        self.assertTrue(any('does not compile' in p['detail'] for _, p in rep.warnings))

    def test_pchtxt_odd_hex_and_raw_string_bytes(self):
        self.put('m', 'exefs/x.pchtxt', (f'@nsobid-{BID_HEX}{"A" * 10}\n@enabled\n{0x100 + 0x10:x} ABCDE\n'
                                         f'{0x100 + 0x60:x} "\xe9\\x"\n').encode('latin-1'))
        done, out, rep = self.run_apply()
        text = self.patched_text(out)
        self.assertEqual(text[0x10:0x12], b'\xBC\xDE')     # the first digit of an odd count is dropped
        self.assertEqual(text[0x60:0x62], b'\xe9x')
        self.assertEqual(rep.warnings, [])

    def test_ini_like_the_game_and_environment(self):
        for rel in ('a', 'b'):
            self.put(rel, f'exefs/{BID_HEX}.ips', ips((0x100 + 8, rel.encode() * 2)))
        (self.dest / 'dkb.ini').write_text('[files]\nmods_order = a, b\nDKB_MODS_ORDER = "b, a"\nmods_order =\n; x\n')
        self.assertEqual([n for n, _ in ep.mods_in_priority_order(self.dest)], ['a', 'b'])   # b is highest
        (self.dest / 'dkb.ini').write_text('mods_disabled = "a"\nmods_disabled = "b"\n')   # the last line wins
        self.assertEqual([n for n, _ in ep.mods_in_priority_order(self.dest)], ['a'])
        old = os.environ.get('DKB_MODS_DISABLED')
        os.environ['DKB_MODS_DISABLED'] = 'a'
        try:
            self.assertEqual([n for n, _ in ep.mods_in_priority_order(self.dest)], ['b'])
        finally:
            os.environ.pop('DKB_MODS_DISABLED') if old is None else os.environ.update(DKB_MODS_DISABLED=old)

    def test_big_patch_file_skipped(self):
        self.put('a', f'exefs/{BID_HEX}.ips', ips((0x100, b'\x01')) + bytes(ep.MAX_PATCH_BYTES))
        done, _, rep = self.run_apply()
        self.assertEqual(done, [])
        self.assertIn('16 MiB', rep.warnings[0][1]['detail'])

    def test_build_game_glue_carries_the_writes(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        import build_game
        self.assertIn('rt_mod_patch_count = 0', self.glue([]))
        text = self.glue([('main', 0x10, b'\x01\x02'), ('sdk', 0x2000, b'\xff')])
        self.assertIn('rt_mod_patch_count = 2', text)
        self.assertIn('{"main", 0x10, 2, rt_mod_patch_0}', text)
        self.assertIn('rt_mod_patch_1[] = {255}', text)
        gen = Path(self.tmp.name) / 'gen2'
        gen.mkdir()
        self.assertEqual(build_game.read_mod_patches(gen), [])
        ep.write_table(gen, [('main', 0x10, b'\x01\x02')])
        self.assertEqual(build_game.read_mod_patches(gen), [('main', 0x10, b'\x01\x02')])

    def glue(self, patches):
        import build_game
        paths = {k: Path('/x') / k for k in ('exefs', 'romfs', 'profile')}
        return build_game.module_glue([('main', 0x7000000000, 0x1000)], ['main'], {'main': 'ab'}, paths, 'dkb100',
                                      None, patches)

    def test_write_that_keeps_our_site_is_fine(self):
        self.put('a', f'exefs/{BID_HEX}.ips', ips((0x100 + 0x20, bytes(range(0x20, 0x24)))))
        done, _, rep = self.run_apply()
        self.assertTrue(done)
        self.assertEqual(rep.warnings, [])

    def test_key_tracks_the_active_set(self):
        self.assertIsNone(ep.patch_key(self.dest))
        self.put('a', f'exefs/{BID_HEX}.ips', ips((0x100, b'\x01')))
        k1 = ep.patch_key(self.dest)
        self.assertEqual(k1, ep.patch_key(self.dest))
        self.put('a', f'exefs/{BID_HEX}.ips', ips((0x100, b'\x02')))
        k2 = ep.patch_key(self.dest)
        self.put('b', f'exefs/{BID_HEX}.ips', ips((0x100, b'\x02')))
        k3 = ep.patch_key(self.dest)
        (self.dest / 'dkb.ini').write_text('mods_order = b, a\n')
        k4 = ep.patch_key(self.dest)
        (self.dest / 'dkb.ini').write_text('mods_disabled = a, b\n')
        self.assertEqual(len({k1, k2, k3, k4}), 4)
        self.assertIsNone(ep.patch_key(self.dest))
        self.put('a', 'romfs/x.bin', b'1')   # a mod without code patches adds nothing
        (self.dest / 'dkb.ini').write_text('')
        self.assertEqual(ep.patch_key(self.dest), k3)


def shutil_rm(path):
    import shutil
    shutil.rmtree(path, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
