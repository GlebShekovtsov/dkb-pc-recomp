"""Stereoscopic 3D: the light grid each eye gets (runtime/stereo.c stereo_light_grid) lists every light the game listed
for the point an eye sees, once, and nothing past its buffers. tests/stereo_light_grid.c. No game or GPU."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import host_cc  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', default=os.environ.get('CC') or shutil.which('clang'))
    parser.add_argument('--out', type=Path, default=ROOT / 'build' / 'tests' / 'stereo-light-grid')
    args = parser.parse_args()
    if not args.cc:
        parser.error('pass --cc with the project Clang executable')
    args.out.mkdir(parents=True, exist_ok=True)
    exe = args.out / ('stereo_light_grid.exe' if os.name == 'nt' else 'stereo_light_grid')
    subprocess.run([args.cc, '-std=gnu11', '-O2', '-Wall', '-Wextra', '-Werror', '-I', str(ROOT / 'runtime'),
                    str(ROOT / 'tests' / 'stereo_light_grid.c'), '-o', str(exe)] + ([] if os.name == 'nt' else ['-lm']),
                   check=True)
    subprocess.run([str(exe)], check=True)


if __name__ == '__main__':
    main()
