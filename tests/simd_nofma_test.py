"""The fused multiply-add of a build without AVX2 and FMA3 (runtime/simd_nofma.h).

First bit for bit against the CPU's own instruction (tests/simd_nofma_test.c), then the whole FP/SIMD lowering against
Unicorn with the flags of such a build (tests/diff/simd.py).

Usage: python tests/simd_nofma_test.py --cc <clang> [--out <dir>]
"""
import argparse
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FLAGS = '-march=x86-64-v2 -fdenormal-fp-math=dynamic'   # tools/build_game.py's for generated code


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--cc', default='clang')
    ap.add_argument('--out', type=Path, default=ROOT / 'build' / 'test' / 'simd-nofma')
    args = ap.parse_args()
    if platform.machine().lower() not in ('amd64', 'x86_64'):
        print('SKIP: the header is for x86-64')
        return 77
    args.out.mkdir(parents=True, exist_ok=True)
    exe = args.out / 'simd_nofma.exe'
    subprocess.run([args.cc, '-O2', '-Wall', '-Werror', *FLAGS.split(), '-I', str(ROOT / 'runtime'),
                    str(ROOT / 'tests' / 'simd_nofma_test.c'), '-o', str(exe), '-lm'], check=True)
    code = subprocess.run([str(exe)]).returncode
    if code not in (0, 77):   # 77: this CPU has no FMA3 to compare with; the comparison below still counts
        return code
    return subprocess.run([sys.executable, str(ROOT / 'tests' / 'diff' / 'simd.py'), '--no-validity',
                           f'--cflags={FLAGS} -include simd_nofma.h']).returncode


if __name__ == '__main__':
    sys.exit(main())
