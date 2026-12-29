"""The DualSense trigger effects that follow DK's animations (runtime/dkb_pad_actions.c, #802).

The second program takes input_hd_trigger out of runtime/input.c and runs it on a stubbed RenHDrum bridge: nothing goes
out before the library is loaded, and with RenHDrum's HD Triggers off a preset becomes a release.

Usage: python tests/dkb_pad_actions_test.py --cc <clang>
"""
import argparse
from pathlib import Path
import subprocess

from nvn2_compute_c0_test import function

ROOT = Path(__file__).resolve().parents[1]

GATE = r'''
#ifndef __linux__
#define __linux__ 1   // the bridge's side of the function, on any host
#endif
#include <stdint.h>
#include <stdio.h>
static int loaded, triggers_on, calls, last_side, last_id;
static float last_level;
static int hd_is_loaded(void) { return loaded; }
static int rh_hd_triggers_on(void) { return triggers_on; }
static void rh_trigger_preset(int side, uint8_t id, float level) {
    calls++, last_side = side, last_id = id, last_level = level;
}
%s
#define CHECK(c) do { if (!(c)) { printf("gate line %%d: %%s\n", __LINE__, #c); return 1; } } while (0)
int main(void) {
    triggers_on = 1, input_hd_trigger(1, 11, 0.5f);
    CHECK(!calls);
    loaded = 1, input_hd_trigger(1, 11, 0.5f);
    CHECK(calls == 1 && last_side == 1 && last_id == 11 && last_level == 0.5f);
    triggers_on = 0, input_hd_trigger(1, 11, 0.5f);   // switched off while an effect is on: it is released
    CHECK(calls == 2 && last_side == 1 && last_id == 0 && last_level == 0);
    input_hd_trigger(0, 0, 0.5f);
    CHECK(calls == 3 && last_side == 0 && last_id == 0);
    puts("input_hd_trigger ok");
    return 0;
}
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cc', required=True)
    args = ap.parse_args()
    out = ROOT / 'build/tests/dkb-pad-actions'
    out.mkdir(parents=True, exist_ok=True)
    gate = out / 'gate.c'
    gate.write_text(GATE % function((ROOT / 'runtime/input.c').read_text(encoding='utf-8'),
                                    'void input_hd_trigger(int side, int preset, float level)'), encoding='utf-8')
    subprocess.run([args.cc, '-std=gnu11', '-O1', '-Wall', str(gate), '-o', str(out / 'gate.exe')], check=True)
    subprocess.run([str(out / 'gate.exe')], check=True)
    for opt in ('-O0', '-O2'):
        exe = out / f'dkb-pad-actions-{opt[1:]}.exe'
        subprocess.run([args.cc, '-std=gnu11', opt, '-Wall', '-Wextra', '-Werror', '-I', str(ROOT / 'runtime'),
                        str(ROOT / 'tests/dkb_pad_actions_test.c'),
                        '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
