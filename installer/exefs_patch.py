"""Code patches from mods (docs/mods.md, "Code patches (exefs)"), applied to the ExeFS before the lifter runs.

A mod's `exefs` folders hold IPS, IPS32 and IPSwitch (.pchtxt) patches in the formats Switch emulators load. The
semantics follow Eden's `PatchManager::PatchNSO`, `CollectPatches`, `PatchIPS` and `IPSwitchCompiler` (eden core/file_sys,
as in refs/eglantine): an offset counts from the start of the NSO header-plus-image, so the code starts at 0x100; a patch
belongs to the module whose build id equals the one in its name (or `@nsobid-` line), both padded with zeros to 64 digits;
patches apply in mod order. This file is our own code written from that behaviour.

Differences, on purpose: a write outside the module's segments (past the image, in a gap between segments, in .bss, or
across two segments) is not clipped but refuses the whole patch file, and so does a write that changes an instruction
word recomp/patches-*.txt patches (the generator checks that word and would stop).

Two things carry a patch into the game. The lifter reads a copy of the ExeFS whose modules have the writes in
(uncompressed segments, in a folder the caller owns; the user's ExeFS is never touched). The game's guest memory is
loaded from the original ExeFS, so apply() also returns every write as (module, image offset, bytes) for
gen/exefs_patches.json, which tools/build_game.py bakes into modules.c and runtime/loader.c load_module writes into the
guest image after the ExeFS hash check.
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
from pathlib import Path

from .events import render

HEADER = 0x100
MODULES = ('main', 'sdk')   # the modules setup compiles (--modules of gen.py and build_game.py)
MAX_PATCH_BYTES = 16 << 20   # a bigger patch file is skipped
SUBSDKS = tuple(f'subsdk{i}' for i in range(10))   # modules a mod may add
MAX_MODULE_BYTES = 64 << 20   # a mod's module with bigger unpacked segments is skipped
MAX_MODULE_IMAGE = 16 << 20   # the same for where its segments and .bss end: ten of them fit below runtime/host.h's
# RT_KERNEL_BASE, 256 MiB above main's base, beside main and sdk
FORMAT = 'exefs-patch-2'   # part of patch_key: bump it when what a patch set builds changes


class PatchError(ValueError):
    pass


# ---- the formats
def parse_ips(data):
    """[(offset, bytes)] of an IPS ("PATCH", 3-byte offsets, "EOF") or IPS32 ("IPS32", 4-byte offsets, "EEOF") file."""
    if data[:5] == b'PATCH':
        width, eof = 3, b'EOF'
    elif data[:5] == b'IPS32':
        width, eof = 4, b'EEOF'
    else:
        raise PatchError('not an IPS file')
    pos, out = 5, []
    while True:
        head = data[pos:pos + width]
        if len(head) < width:
            raise PatchError('no EOF marker')
        pos += width
        if head == eof:
            return out
        offset = int.from_bytes(head, 'big')
        if pos + 2 > len(data):
            raise PatchError('truncated record')
        size = int.from_bytes(data[pos:pos + 2], 'big')
        pos += 2
        if size == 0:   # run of one byte
            if pos + 3 > len(data):
                raise PatchError('truncated record')
            out.append((offset, data[pos + 2:pos + 3] * int.from_bytes(data[pos:pos + 2], 'big')))
            pos += 3
        else:
            if pos + size > len(data):
                raise PatchError('truncated record')
            out.append((offset, data[pos:pos + size]))
            pos += size


ESCAPES = {'a': 7, 'b': 8, 'e': 27, 'f': 12, 'n': 10, 'r': 13, 't': 9, 'v': 11}


def pchtxt_line(raw):
    """The line without leading space, trailing space and a comment (`//` or `#` outside quotes)."""
    line, quote, i = raw.lstrip(), '', 0
    while i < len(line):
        c = line[i]
        if c == '\\' and i + 1 < len(line):
            i += 2
            continue
        if c in '"\'':
            quote = '' if c == quote else quote or c
        elif not quote and c in '/#':
            break
        i += 1
    return line[:i].rstrip()


def parse_pchtxt(text):
    """(build id, [(offset, bytes)]) of a .pchtxt decoded as latin-1 (a string value then keeps its raw bytes): the
    build id is the `@nsobid-` one (first 64 digits, padded to 64; '' when absent), the writes those of the `@enabled`
    blocks, in order (a later write at the same offset replaces the earlier)."""
    bid, shift, blocks = '', 0, []
    for raw in re.split(r'[\r\n]+', text):
        line = pchtxt_line(raw)
        if not line:
            continue
        if line[0] == '@' and len(line) > 2:
            kind = line[1].lower()
            if kind == 'n':
                bid = line[8:].strip().upper()[:64].ljust(64, '0')
            elif kind == 's':
                break
            elif kind in 'ed':
                blocks.append((kind == 'e', {}))
            elif line.startswith('@flag offset_shift'):
                try:
                    shift = int(line[18:].split()[0], 0)
                except (ValueError, IndexError):
                    raise PatchError(f'bad offset_shift: {line}') from None
            continue   # @flag print_values, @little-endian, @big-endian and unknown flags change nothing here
        m = re.match(r'(?:0[xX])?([0-9a-fA-F]+)', line)
        if not blocks or not m:
            continue   # a line outside a block, or not a record: the emulators skip it too
        offset = int(m.group(1), 16) + shift
        quote = re.search(r'["\']', line)
        if quote:
            body, i = bytearray(), quote.end()
            while i < len(line) and line[i] != quote.group():
                if line[i] == '\\' and i + 1 < len(line):
                    body.append(ESCAPES.get(line[i + 1], ord(line[i + 1]) & 255))
                    i += 2
                else:
                    body.append(ord(line[i]) & 255)
                    i += 1
            blocks[-1][1][offset] = bytes(body)
        elif ' ' in line or '\t' in line:
            digits = re.split(r'\s', line)[-1]
            try:
                # bytes in the order written; an odd digit count drops the first digit, as Eden's parser does
                blocks[-1][1][offset] = bytes.fromhex(digits[len(digits) % 2:])
            except ValueError:
                raise PatchError(f'bad hex value: {line}') from None
    return bid, [w for enabled, records in blocks if enabled for w in records.items()]


# ---- which patches are active
def child(path, name):
    """The directory of that name in any case, or None."""
    try:
        return next((p for p in path.iterdir() if p.is_dir() and p.name.lower() == name), None)
    except OSError:
        return None


def ini_values(dest):
    """{key: value} of dkb.ini (totk.ini before it was renamed) as runtime/cfg.c cfg_load reads it: lines `key = value`
    with an optional dkb_ prefix, `#`, `;` and `[` lines skipped, surrounding double quotes dropped, an empty value
    ignored, and the last line of a repeated key winning."""
    for name in ('dkb.ini', 'totk.ini'):
        if (Path(dest) / name).is_file():
            text = (Path(dest) / name).read_text(encoding='utf-8-sig', errors='replace')
            break
    else:
        return {}
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if line[:1] in ('', '#', ';', '[') or '=' not in line:
            continue
        key, value = (x.strip() for x in line.split('=', 1))
        key = key.lower().removeprefix('dkb_')
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        if value:
            out[key] = value
    return out


def mods_in_priority_order(dest):
    """[(folder name, path)] of the enabled mods, lowest priority first: the order docs/mods.md describes (runtime/mods.c
    mods_scan): mods_order first, then the rest alphabetically; mods_disabled stay out. Both keys come from the
    environment (DKB_MODS_ORDER, DKB_MODS_DISABLED, which win as in the game) or dkb.ini. ponytail: a folder named like a
    RomFS top-level folder (the loose files) is taken for a mod here; it has no exefs folder, so nothing comes of it."""
    mods = Path(dest) / 'mods'
    try:
        names = sorted((p.name for p in mods.iterdir() if p.is_dir() and not p.name.startswith('.')), key=str.lower)
    except OSError:
        return []
    ini = ini_values(dest)

    def csv(key):
        value = os.environ.get('DKB_' + key.upper()) or ini.get(key, '')
        return [x.strip().lower() for x in value.split(',') if x.strip()]
    disabled, ordered = csv('mods_disabled'), []
    for want in csv('mods_order'):
        ordered += [n for n in names if n.lower() == want and n not in ordered]
    ordered += [n for n in names if n not in ordered]
    return [(n, mods / n) for n in reversed(ordered) if n.lower() not in disabled]


def patch_folders(mod):
    """The folders of a mod that hold patches: exefs, atmosphere/contents/<title>/exefs, contents/<title>/exefs and
    each atmosphere/exefs_patches/<name>."""
    out = []
    if (d := child(mod, 'exefs')):
        out.append(d)
    atmosphere = child(mod, 'atmosphere')
    for base in (child(atmosphere, 'contents') if atmosphere else None, child(mod, 'contents')):
        out += [e for t in sorted(base.iterdir()) if t.is_dir() and (e := child(t, 'exefs'))] if base else []
    if atmosphere and (d := child(atmosphere, 'exefs_patches')):
        out += sorted(p for p in d.iterdir() if p.is_dir())
    return out


def mod_code(dest):
    """Whether the mods' modules are wanted: mod_code in dkb.ini or DKB_MOD_CODE, read as the game does (runtime/cfg.c
    cfg_bool: off unless set to something other than 0)."""
    return (os.environ.get('DKB_MOD_CODE') or ini_values(dest).get('mod_code', '0')) != '0'


def mod_modules(dest, warn=None):
    """{name: (mod, relative path, file)} of the subsdkN modules the enabled mods add, in load order; none with mod_code
    off. Where two mods ship the same name, the one of the higher priority wins (a module is one file: there is nothing
    to merge)."""
    found = {}
    if not mod_code(dest):
        return found
    for name, mod in mods_in_priority_order(dest):
        for d in patch_folders(mod):
            for f in sorted(d.iterdir()):
                key = f.name.lower()
                if key not in SUBSDKS or not f.is_file():
                    continue
                rel = f.relative_to(mod).as_posix()
                if f.stat().st_size > MAX_PATCH_BYTES or _magic(f) != b'NSO0':
                    warn and warn(name, rel, 'not an NSO of at most 16 MiB')
                    continue
                if key in found and found[key][0] != name:
                    warn and warn(found[key][0], found[key][1], f'{name} has a {key} too and has the higher priority')
                found[key] = (name, rel, f)
    return {k: found[k] for k in SUBSDKS if k in found}


def patch_files(dest, warn=None):
    """[(mod, relative path, file)] of every .ips and .pchtxt of the enabled mods, in the order they apply. warn(mod, file,
    detail) hears about a file that is skipped (over MAX_PATCH_BYTES) and about a whole NSO in an exefs folder."""
    out = []
    modules_on = mod_code(dest)
    for name, mod in mods_in_priority_order(dest):
        files = []
        for d in patch_folders(mod):
            for f in d.iterdir():
                if not f.is_file():
                    continue
                if f.suffix.lower() in ('.ips', '.pchtxt'):
                    if f.stat().st_size > MAX_PATCH_BYTES:
                        warn and warn(name, f.relative_to(mod).as_posix(), 'the file is over 16 MiB')
                    else:
                        files.append(f)
                elif warn and re.fullmatch(r'main|sdk|rtld|subsdk\d', f.name.lower()):
                    subsdk = f.name.lower() in SUBSDKS
                    if not (subsdk and modules_on):
                        warn(name, f.relative_to(mod).as_posix(),
                             'a whole replacement NSO is not supported; use an .ips or .pchtxt patch' +
                             (' (mod_code = 1 in dkb.ini runs an added subsdk module)' if subsdk else ''))
        out += [(name, f.relative_to(mod).as_posix(), f) for f in sorted(files, key=lambda f: f.as_posix().lower())]
    return out


def patch_key(dest):
    """Fingerprint of the active patch set (mods, files, contents, order), or None when there is none. A changed key
    means the C is generated and built again."""
    files = patch_files(dest) + list(mod_modules(dest).values())
    if not files:
        return None
    return hashlib.sha256(json.dumps([FORMAT, [(m, r, hashlib.sha256(f.read_bytes()).hexdigest())
                                               for m, r, f in files]]).encode()).hexdigest()


# ---- NSO
class Nso:
    """An NSO's header and decompressed segments, enough to patch the image and write it back."""

    def __init__(self, raw):
        if len(raw) < HEADER or raw[:4] != b'NSO0':
            raise PatchError('not an NSO')
        import lz4.block
        self.header = bytearray(raw[:HEADER])
        flags = struct.unpack_from('<I', raw, 0xC)[0]
        self.build_id = raw[0x40:0x60].hex().upper()
        self.segs = []   # (memory offset, bytearray): .text, .rodata, .data
        for i in range(3):
            file_off, mem_off, size = struct.unpack_from('<III', raw, 0x10 + i * 0x10)
            csize = struct.unpack_from('<I', raw, 0x60 + i * 4)[0]
            data = raw[file_off:file_off + (csize if flags >> i & 1 else size)]
            if flags >> i & 1:
                data = lz4.block.decompress(data, uncompressed_size=size)
            if len(data) != size:
                raise PatchError('segment lies outside the file')
            self.segs.append((mem_off, bytearray(data)))

    def locate(self, start, size):
        """(segment index, offset in it) of the image range, or None when it is not inside one segment's data."""
        for i, (mem_off, data) in enumerate(self.segs):
            if mem_off <= start and start + size <= mem_off + len(data):
                return i, start - mem_off
        return None

    def to_bytes(self):
        """The NSO with uncompressed segments: flags clear, segments one after the other from 0x100, sizes and the
        segment hashes (0xA0) of the data as it is now."""
        header, body, at = bytearray(self.header), b'', HEADER
        struct.pack_into('<I', header, 0xC, struct.unpack_from('<I', header, 0xC)[0] & ~7)
        for i, (mem_off, data) in enumerate(self.segs):
            struct.pack_into('<III', header, 0x10 + i * 0x10, at, mem_off, len(data))
            struct.pack_into('<I', header, 0x60 + i * 4, len(data))
            header[0xA0 + i * 0x20:0xC0 + i * 0x20] = hashlib.sha256(data).digest()
            body += data
            at += len(data)
        return bytes(header) + body


def table_sites(path):
    """{module: [offset]} of the words recomp/patches-*.txt patches or checks (site, guard, spin lines)."""
    out = {}
    for raw in Path(path).read_text(encoding='utf-8').splitlines():
        f = raw.split('#', 1)[0].split()
        try:
            if f[0] in ('site', 'guard'):
                out.setdefault(f[2], []).append(int(f[3], 16))
            elif f[0] == 'spin':
                out.setdefault(f[1], []).extend(int(x, 16) for x in f[2:])
        except (IndexError, ValueError):
            continue
    return out


def check_writes(nso, writes, sites):
    """None when the writes may apply, else the reason they are refused. sites are module offsets in .text."""
    text_off, text = nso.segs[0][0], nso.segs[0][1]
    for offset, data in writes:
        start = offset - HEADER
        if start < 0 or not data or start + len(data) > max(m + len(d) for m, d in nso.segs):
            return f'write at {offset:#x} ({len(data)} bytes) is outside the module image (code starts at 0x100)'
        if nso.locate(start, len(data)) is None:
            return f'write at {offset:#x} ({len(data)} bytes) is not inside one segment of the module'
        for site in sites:
            at = site - text_off
            if start < site + 4 and site < start + len(data) and 0 <= at <= len(text) - 4:
                new = bytearray(text[at:at + 4])
                for k in range(4):   # the word as the write leaves it
                    if start <= site + k < start + len(data):
                        new[k] = data[site + k - start]
                if new != text[at:at + 4]:
                    return (f'write at {offset:#x} changes the word at {site:#x}, which recomp/patches-*.txt patches '
                            f'or checks')
    return None


def read_module(exefs, name, path):
    """The bytes of a mod's module; raises when setup cannot build it: the game has that module, the header asks for
    too much memory, the lifter's loader (recomp/nso.py) cannot read it, or the game would stop loading it
    (check_loadable)."""
    if (Path(exefs) / name).exists():
        raise PatchError(f'the game has its own {name}; replacing it is not supported')
    raw = path.read_bytes()
    segs = [struct.unpack_from('<III', raw, 0x10 + i * 0x10) for i in range(3)]
    end = max(mem_off + size for _, mem_off, size in segs) + struct.unpack_from('<I', raw, 0x3C)[0]
    if sum(size for _, _, size in segs) > MAX_MODULE_BYTES or end > MAX_MODULE_IMAGE:
        raise PatchError('the module unpacks to more than 64 MiB, or takes more than 16 MiB of memory')
    spec = importlib.util.spec_from_file_location('recomp_nso', Path(__file__).resolve().parents[1] / 'recomp' / 'nso.py')
    nso = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nso)
    check_loadable(Nso(raw), nso.Nso(path))
    return raw


def check_loadable(own, lifted):
    """Raise for what runtime/loader.c load_module and relocation stop the game at start on, or recomp/gen.py stops on.
    own: this file's Nso, which has already refused a segment outside the file; lifted: recomp/nso.py's, which has read
    MOD0 and the relocations."""
    # recomp/nso.py reads the compressed-size field of every segment, the game the size of an uncompressed one
    if [(mem_off, len(data)) for mem_off, data in own.segs] != [lifted.text, lifted.rodata, lifted.data]:
        raise PatchError('an uncompressed segment has a compressed size that differs from its size')
    init, (text_off, text_size) = lifted.dyn.get(12), lifted.text   # DT_INIT
    if init is not None and (init % 4 or not text_off <= init < text_off + text_size):
        raise PatchError(f'its DT_INIT {init:#x} is not an instruction of .text')
    lifted.eh_frame_functions()   # gen.py reads it: raises on a table it cannot
    (_, text), (ro_off, ro), (data_off, _) = own.segs
    if data_off & 0xFFF or ro_off < own.segs[0][0] + len(text) or ro_off + len(ro) > data_off:
        raise PatchError('its segments are out of order, or .data does not start on a page')
    # DT_STRTAB, DT_SYMTAB, and DT_HASH or DT_GNU_HASH
    if not ({5, 6} <= lifted.dyn.keys() and {4, 0x6FFFFEF5} & lifted.dyn.keys()):
        raise PatchError('it lacks DT_SYMTAB, DT_STRTAB or a symbol hash')
    if any(name == 'nnMain' and shndx for name, _, shndx, _, _ in lifted.syms):
        raise PatchError('it defines nnMain')
    for offset, kind, symbol, _ in lifted.relocs:
        if not data_off <= offset <= lifted.size - 8:
            raise PatchError(f'a relocation writes {offset:#x}, outside .data')
        if kind != 1027 and (kind not in (257, 1025, 1026) or not 0 < symbol < len(lifted.syms)):   # 1027: RELATIVE
            raise PatchError(f'a relocation of type {kind} names symbol {symbol}')


def apply(dest, exefs, out, table, reporter, modules=MODULES):
    """Add the mods' subsdk modules and apply the active patches of `modules` and of those subsdks to a copy of exefs in `out` (an empty folder) and say what happened
    through reporter. Returns the writes that applied, [(module, image offset, bytes)] in order, empty when nothing did;
    `out` is then a full ExeFS whose patched modules have uncompressed segments. It is also filled when the mods only
    add modules."""
    def skip(mod, rel, detail):
        reporter.warning('warn.dkb_exefs_patch_skipped', mod=mod, file=rel, detail=detail)

    files = patch_files(dest, skip)
    mods = {f.name: Nso(f.read_bytes()) for f in sorted(Path(exefs).iterdir()) if f.is_file() and _magic(f) == b'NSO0'}
    added = mod_modules(dest, skip)
    for name, (mod, rel, f) in list(added.items()):
        try:
            mods[name] = Nso(read_module(exefs, name, f))
        except Exception as e:   # a mod's file: whatever is wrong with it, only that module is left out
            skip(mod, rel, str(e) or f'not a module the lifter can read ({type(e).__name__})')
            del added[name]
    modules = tuple(modules) + tuple(added)
    sites = table_sites(table) if table and Path(table).is_file() else {}
    changed, applied = set(), []
    for mod, rel, f in files:
        try:
            if f.suffix.lower() == '.ips':
                bid, writes = f.name.split('.')[0].upper().ljust(64, '0'), parse_ips(f.read_bytes())
            else:
                bid, writes = parse_pchtxt(f.read_text(encoding='latin-1'))
        except PatchError as e:
            skip(mod, rel, str(e))
            continue
        name = next((n for n, nso in mods.items() if nso.build_id == bid), None) if bid else None
        if name is None:
            skip(mod, rel, 'its build id matches no module of this game version')
            continue
        if name not in modules:
            skip(mod, rel, f'it patches {name}, which setup does not compile (only {", ".join(modules)})')
            continue
        why = check_writes(mods[name], writes, sites.get(name, []))
        if why:
            skip(mod, rel, why)
            continue
        for offset, data in writes:
            start = offset - HEADER
            i, at = mods[name].locate(start, len(data))
            mods[name].segs[i][1][at:at + len(data)] = data
            applied.append((name, start, bytes(data)))
        changed.add(name)
        reporter.log(render(reporter.catalog, 'info.dkb_exefs_patch_applied',
                            {'mod': mod, 'file': rel, 'module': name, 'writes': len(writes),
                             'bytes': sum(len(d) for _, d in writes)}))
    if not changed and not added:
        return []
    for name, (mod, rel, f) in added.items():
        (Path(out) / name).write_bytes(mods[name].to_bytes() if name in changed else f.read_bytes())
    for f in Path(exefs).iterdir():
        if f.is_file():
            if f.name in changed:
                (Path(out) / f.name).write_bytes(mods[f.name].to_bytes())
            else:
                shutil.copyfile(f, Path(out) / f.name)
    return applied


def write_table(gen, applied):
    """gen/exefs_patches.json for tools/build_game.py read_mod_patches; removed when nothing applied."""
    path = Path(gen) / 'exefs_patches.json'
    if applied:
        path.write_text(json.dumps([{'module': m, 'offset': o, 'hex': d.hex()} for m, o, d in applied]),
                        encoding='utf-8')
    else:
        path.unlink(missing_ok=True)


def write_modules(dest, gen):
    """Stage the mods' subsdk modules in gen/mod-exefs and record their SHA-256 in gen/mod_modules.json for
    tools/build_game.py; publish_modules copies them into the install with the exe built from them. The copies are the
    unpatched files: patches are baked into the game. Both go away when no mod adds a module. Returns the names."""
    folder, path = Path(gen) / 'mod-exefs', Path(gen) / 'mod_modules.json'
    shutil.rmtree(folder, ignore_errors=True)
    path.unlink(missing_ok=True)
    hashes = {}
    for name, (_, _, f) in mod_modules(dest).items():
        try:
            data = read_module(Path(dest) / 'exefs', name, f)
        except Exception:
            continue   # apply() said why
        folder.mkdir(exist_ok=True)
        (folder / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    if hashes:
        path.write_text(json.dumps(hashes), encoding='utf-8')
    return list(hashes)


def staged_modules(gen):
    """{name: sha256} of what write_modules staged: the modules the generated C has beside main and sdk."""
    path = Path(gen) / 'mod_modules.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def publish_modules(dest, gen):
    """Replace <dest>/mod-exefs, where the game loads the mods' modules from (the installed ExeFS stays as it is), with
    the staged ones. The caller has checked that dest has no links (bananza.py plain_destination)."""
    folder = Path(dest) / 'mod-exefs'
    shutil.rmtree(folder, ignore_errors=True)
    for name in staged_modules(gen):
        folder.mkdir(exist_ok=True)
        shutil.copyfile(Path(gen) / 'mod-exefs' / name, folder / name)


def _magic(path):
    with open(path, 'rb') as f:
        return f.read(4)
