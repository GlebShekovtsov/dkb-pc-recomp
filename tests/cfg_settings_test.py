"""Check the settings table (runtime/cfg.c) and, with --exe, every accepted value through the real dkb.exe.

Static: every metas[] key is in known[] and sections[], every default satisfies its own accepts list or range, no
duplicates, every key the menu uses has a row, every opt_choice row of the menu has one name per value of its row, and
documented DKB_ names exist in known[] (warnings only).
Runtime (--exe): a scratch copy of the exe and its DLLs loads a dkb.ini through `dkb.exe --probe-cfg` with
DKB_PROBE_CFG_INI set; the probe prints "key = value" for every row. Run i sets each key to its i-th accepted value
(all keys in one ini), so the whole table takes about twenty launches.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = (ROOT/'runtime/cfg.c').read_text(encoding='utf-8')
EXE = None
WARN = []


def block(start, end):
    return CFG[CFG.index(start):CFG.index(end, CFG.index(start))]


def parse():
    known = re.findall(r'"([A-Z0-9_]+)"', block('known[] = {', '};'))
    sections = re.findall(r'\{"([A-Z0-9_]+)", "[a-z ]+"\}', block('sections[] = {', '};'))
    body = block('metas[] = {', '};')
    metas = []
    for m in re.finditer(r'\{"([A-Z0-9_]+)", "([^"]*)", (NULL|"[^"]*"), (LIVE|RESTART)\}', body):
        metas.append((m.group(1), m.group(2), None if m.group(3) == 'NULL' else m.group(3)[1:-1], m.group(4)))
    return known, sections, metas


KNOWN, SECTIONS, METAS = parse()

# opt_choice rows that offer fewer choices than their setting has values, on purpose. Setting -> one entry per build
# that is short: the build ('' for every build, else the preprocessor line opening the branch that sets the row's
# const int n), the exact count of names, n and choices, and why. A row whose numbers differ from its entries fails,
# and so does an entry no row matches: a value added to one of these settings, or the row fixed, makes someone look at
# it again.
MENU_SHORT_ROWS = {
    'PRESET': (('', 7, 7, 8, 'lowspec is not offered in the menu (docs/dkb-testing.md); it is last in the values so '
                             'the 7 names keep matching the first 7'),),
    'FRAME_GEN_BY': (('', 3, 3, 4, 'the Windows row: fsr4 is not offered there, where setup makes no pack '
                                   '(docs/dkb-framegen.md); it is last in the values so the 3 names keep matching the '
                                   'first 3. Off Windows the row is an opt_choice_list (test_frame_gen_by_rows)'),),
    'STEREO': (('#ifdef __APPLE__', 6, 5, 6, 'leiasr has no runtime for macOS (runtime/vk_leia.c); it is last in the '
                                             'values so the first 5 names keep matching the first 5'),),
}


def accepts(values, v):
    if values is None:
        return True
    if '..' in values:
        lo, hi = (float(x) for x in values.split('..'))
        try:
            return lo <= float(v) <= hi
        except ValueError:
            return False
    return v in values.split('|')


def samples(key, default, values):
    """The values to try for one row: every list entry, a range's min, middle and max, one sample for free text."""
    if values is None:
        return [{'WINDOW_SIZE': '1280x720', 'OUTPUT_RES': '1280x720', 'TRACE': 'perf', 'GPU_INDEX': '0',
                 'INPUT_RECORD': 'rec.bin'}.get(key, 'sample')]
    if '..' in values:
        lo, hi = values.split('..')
        mid = (float(lo)+float(hi))/2
        isint = '.' not in values
        mid = str(int(mid)) if isint else f'{mid:.10g}'
        return [lo, mid, hi]
    return values.split('|')


class Static(unittest.TestCase):
    def test_table_parsed(self):
        self.assertGreater(len(METAS), 80)
        self.assertGreater(len(KNOWN), 200)

    def test_no_duplicates(self):
        for name, lst in (('known', KNOWN), ('sections', SECTIONS), ('metas', [m[0] for m in METAS])):
            self.assertEqual([k for k in set(lst) if lst.count(k) > 1], [], f'duplicate in {name}[]')

    def test_metas_in_known_and_sections(self):
        # known[] is the ini-key allow-list; sections[] decides where the menu writes a key the file lacks.
        self.assertEqual([k for k, *_ in METAS if k not in KNOWN], [], 'metas[] key missing from known[]')
        self.assertEqual([k for k, *_ in METAS if k not in SECTIONS], [], 'metas[] key missing from sections[]')

    def test_defaults_satisfy_accepts(self):
        bad = [(k, d, v) for k, d, v, _ in METAS if d and not accepts(v, d)]
        self.assertEqual(bad, [])

    def test_menu_keys_have_rows(self):
        used = set()
        for f in (ROOT/'runtime/ui').glob('*.cpp'):
            used |= set(re.findall(r'"DKB_([A-Z0-9_]+)"', f.read_text(encoding='utf-8')))
        used -= {'SAVE', 'MENU_TEST', 'MENU_TEST_DIR', 'MENU_TEST_SET', 'ROW'}   # test hooks, not rows
        rows = {m[0] for m in METAS}
        # BIND_* rows are the remapping page's, edited through binds_page.cpp, not metas[]
        self.assertEqual(sorted(k for k in used if k not in rows and not k.startswith('BIND_')), [])

    def test_value_reads_have_rows(self):
        # cfg_value (and cfg_int, cfg_bool) stop the game when the key has no row: a key without one fails at start
        used = set()
        for pat in ('*.c', '*.cpp', 'ui/*.cpp'):
            for f in (ROOT/'runtime').glob(pat):
                used |= set(re.findall(r'cfg_(?:int|bool|value)\("DKB_([A-Z0-9_]+)"', f.read_text(encoding='utf-8')))
        rows = {m[0] for m in METAS}
        self.assertEqual(sorted(used - rows), [])

    def test_menu_choices_match_values(self):
        """Every opt_choice row names each value of its setting: #621's mip bias row had 2 names for the 3 values of
        LOD_BIAS, so amd could be set only in dkb.ini and the row showed it as the raw value."""
        # opt_choice (runtime/ui/option_rows.cpp) builds the choices from the key's metas[] row: an empty value first
        # when the default is empty (the automatic choice), then the values list in order. It shows names[i] for
        # choice i and offers only the first n. So the names count must equal n and n the number of choices, unless
        # MENU_SHORT_ROWS allows the row's exact numbers. names[] is the nearest static UiTextId array of that name
        # before the call in the same function; n is a number or a const int set in that function, each definition
        # checked on its own (each #if branch is a build) and named by the preprocessor line opening its branch.
        metas = {k: (d, v) for k, d, v, _ in METAS}
        rows, matched, bad = 0, set(), []
        for f in sorted((ROOT/'runtime/ui').glob('*.cpp')):
            src = f.read_text(encoding='utf-8')
            for m in re.finditer(r'\bopt_choice\(\s*"DKB_([A-Z0-9_]+)",\s*\w+,\s*(\w+),\s*(\w+)\s*,', src):
                key, names, n = m.groups()
                where = f'{f.name}:{src.count(chr(10), 0, m.start()) + 1} {key}'
                body = src[src.rfind('\n}', 0, m.start()) + 1:m.start()]   # the calling function up to the call
                arrays = re.findall(r'static const UiTextId ' + names + r'\[\] = \{([^}]*)\}', body)
                if n.isdigit():
                    ns = [('', int(n))]
                else:
                    ns = []
                    for d in re.finditer(r'const int ' + n + r' = (\d+);', body):
                        branch = re.findall(r'^[ \t]*(#[ \t]*(?:if|ifdef|ifndef|elif|else|endif)\b.*)$',
                                            body[:d.start()], re.M)
                        ns.append(('' if not branch or 'endif' in branch[-1] else branch[-1].strip(),
                                   int(d.group(1))))
                if not arrays or not ns or key not in metas:
                    bad.append(f'{where}: names[] {names}, n {n} or the metas[] row not found')
                    continue
                rows += 1
                count = len(re.findall(r'\bUI_[A-Z0-9_]+', arrays[-1]))
                d, v = metas[key]
                choices = (not d) + len(v.split('|')) if v and '..' not in v else 0
                for build, k in ns:
                    got = (build, count, k, choices)
                    if count == k == choices:
                        continue
                    if k <= choices and got in [e[:4] for e in MENU_SHORT_ROWS.get(key, ())]:
                        matched.add((key, build))
                        continue
                    bad.append(f'{where}{" (" + build + ")" if build else ""}: {count} names, n = {k}, {choices} '
                               f'choices ({"(unset)|" if not d else ""}{v})')
        self.assertGreater(rows, 20)
        self.assertEqual(bad, [])
        entries = {(key, e[0]) for key, es in MENU_SHORT_ROWS.items() for e in es}
        self.assertEqual(sorted(entries - matched), [], 'MENU_SHORT_ROWS entries no menu row matches')

    def test_frame_gen_by_rows(self):
        """The Made by row. On Windows it names the first three values in order, so fsr4 (last) is not offered: setup
        makes no pack there. Off Windows it is a list of builtin, fsr3 and fsr4, each a value of the setting, without
        dlss (NVIDIA's route is D3D12), and each value has its name beside it in the same order. dkb.ini.example
        offers fsr4 and its pack folder. Each check is its own subtest, so a failure names every one that fails."""
        values = next(v for k, _, v, _ in METAS if k == 'FRAME_GEN_BY').split('|')
        menu = (ROOT/'runtime/ui/menu.cpp').read_text(encoding='utf-8')
        body = menu[menu.index('static void rows_frame_gen(void)'):]
        body = body[:body.index('\n}\n')]
        win, other = re.search(r'#ifdef _WIN32\n(.*?)#else\n(.*)#endif', body, re.S).groups()
        win_names = [n.lower() for n in re.findall(r'UI_MENU_FRAME_GEN_([A-Z0-9]+)', re.search(
            r'static const UiTextId by\[\] = \{([^}]*)\}', win).group(1))]
        list_values = re.findall(r'"(\w+)"', re.search(r'by_values\[\] = \{([^}]*)\}', other).group(1))
        list_names = [n.lower() for n in re.findall(r'UI_MENU_FRAME_GEN_([A-Z0-9]+)', re.search(
            r'by_names\[\] = \{([^}]*)\}', other).group(1))]
        count = re.search(r'opt_choice_list\("DKB_FRAME_GEN_BY",\s*\w+,\s*by_values,\s*by_names,\s*(\d+|n_by),', other)
        n_by = re.search(r'#ifdef __linux__\s*const int n_by = (\d+);\s*#else\s*const int n_by = (\d+);', other)
        ini = (ROOT/'dkb.ini.example').read_text(encoding='utf-8')
        with self.subTest('fsr4 is the last value, so the Windows names match the first values'):
            self.assertEqual(values[-1], 'fsr4')
        with self.subTest('Windows: the names follow the values in order, without fsr4'):
            self.assertEqual(win_names, values[:len(win_names)])
            self.assertNotIn('fsr4', win_names)
            self.assertIn('dlss', win_names)
        with self.subTest('Windows: no list row'):
            self.assertNotIn('opt_choice_list', win)
        with self.subTest('off Windows: builtin, fsr3 and fsr4, each a value of the setting, no dlss'):
            self.assertEqual(list_values, ['builtin', 'fsr3', 'fsr4'])
            self.assertLessEqual(set(list_values), set(values))
        with self.subTest('off Windows: each value has its own name, in the same order'):
            self.assertEqual(list_names, list_values)
        with self.subTest('Linux: the row offers all of its list; macOS, where setup makes no pack, all but fsr4'):
            self.assertIsNotNone(count)
            self.assertEqual(count.group(1), 'n_by')
            self.assertIsNotNone(n_by)
            self.assertEqual(int(n_by.group(1)), len(list_values))
            self.assertEqual(int(n_by.group(2)), list_values.index('fsr4'))
        with self.subTest('off Windows: no opt_choice row'):
            self.assertNotRegex(other, r'\bopt_choice\(')
        with self.subTest('ui_text.h has UI_MENU_FRAME_GEN_FSR4'):
            self.assertIn('UI_MENU_FRAME_GEN_FSR4', (ROOT/'runtime/ui_text.h').read_text(encoding='utf-8'))
        with self.subTest('dkb.ini.example offers fsr4 and its pack folder'):
            start = ini.index('# What makes the frames of frame_gen')
            self.assertIn('fsr4, AMD', ini[start:ini.index('# frame_gen_by = ', start)])
            self.assertIn('# fsr4fi_pack =', ini)

    def test_documented_keys_exist(self):
        seen = {}
        for f in sorted((ROOT/'docs').glob('*.md')):
            for k in re.findall(r'\bDKB_([A-Z][A-Z0-9_]+)', f.read_text(encoding='utf-8')):
                if k not in KNOWN:
                    seen.setdefault(k, set()).add(f.name)
        for k, fs in sorted(seen.items()):
            WARN.append(f'doc names {k} ({", ".join(sorted(fs))}) which is not in known[]')


class Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not EXE:
            raise unittest.SkipTest('needs --exe')
        cls.tmp = tempfile.mkdtemp(prefix='cfg-settings-')
        src = Path(EXE).resolve().parent
        shutil.copy2(EXE, Path(cls.tmp)/'dkb.exe')
        for dll in src.glob('*.dll'):
            shutil.copy2(dll, cls.tmp)
        cls.env = {k: v for k, v in os.environ.items() if not k.startswith('DKB_')}
        cls.base = cls.dump({})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(getattr(cls, 'tmp', ''), ignore_errors=True)

    @classmethod
    def dump(cls, ini):
        path = Path(cls.tmp)/'dkb.ini'
        path.write_text(''.join(f'{k.lower()} = {v}\n' for k, v in ini.items()), encoding='utf-8')
        env = dict(cls.env, DKB_PROBE_CFG_INI=str(path))
        r = subprocess.run([str(Path(cls.tmp)/'dkb.exe'), '--probe-cfg'], env=env, cwd=cls.tmp, capture_output=True,
                           text=True, timeout=120)
        out = r.stdout+r.stderr
        assert r.returncode == 0, f'exit {r.returncode}: {out}'
        for line in out.splitlines():
            if re.search(r"unknown key|rejected|invalid|not accepted", line, re.I):
                raise AssertionError(f'warning: {line}')
        return dict(re.findall(r'^([A-Z0-9_]+) = (.*)$', r.stdout, re.M))

    def test_baseline_has_every_row(self):
        self.assertEqual(sorted(self.base), sorted(m[0] for m in METAS))

    def test_every_accepted_value_echoes(self):
        plan = {k: samples(k, d, v) for k, d, v, _ in METAS}
        failures = []
        for i in range(max(map(len, plan.values()))):
            ini = {k: s[i % len(s)] for k, s in plan.items()}
            got = self.dump(ini)
            for k, v in ini.items():
                ok = float(got[k]) == float(v) if '..' in (next(m[2] for m in METAS if m[0] == k) or '') else got[k] == v
                if not ok:
                    failures.append(f'{k} = {v!r} read back as {got[k]!r}')
        self.assertEqual(failures, [])
        print(f'runtime: {len(plan)} keys, {sum(len(s) for s in plan.values())} values', file=sys.stderr)

    def test_dkb_prefix_in_file(self):
        # The issues ask for DKB_ names in dkb.ini; the file takes them as the environment does.
        k, d, v, _ = METAS[0]
        val = next(s for s in samples(k, d, v) if s != self.base[k])
        self.assertEqual(self.dump({'DKB_'+k: val})[k], val)

    def test_invalid_range_values_fall_back_to_default(self):
        # Lists are not validated by cfg.c (a bad entry reaches the consumer as is); a range row's number must parse.
        ranged = [k for k, _, v, _ in METAS if v and '..' in v]
        got = self.dump({k: 'banana' for k in ranged})
        self.assertEqual([k for k in ranged if got[k] != self.base[k]], [])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', help='dkb.exe for the runtime checks (it is copied to a scratch folder)')
    ap.add_argument('--cc')   # accepted for the other tests' command line; no C helper is needed
    args, rest = ap.parse_known_args()
    EXE = args.exe
    res = unittest.main(argv=[sys.argv[0]]+rest, exit=False).result
    for w in WARN:
        print('warning:', w, file=sys.stderr)
    sys.exit(not res.wasSuccessful())
