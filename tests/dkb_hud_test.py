"""Builds and runs tests/dkb_hud_test.c: runtime/dkb_hud.c's tick against fake panes in memory, no game needed."""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--cc", default="clang")
args = ap.parse_args()
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / ("dkb_hud_test" + (".exe" if os.name == "nt" else ""))
    subprocess.run([args.cc, "-std=gnu11", "-Wall", "-Wextra", "-Wno-unused-parameter", "-I", str(ROOT / "runtime"),
                    str(ROOT / "tests/dkb_hud_test.c"), "-o", str(exe)], check=True)
    sys.exit(subprocess.run([str(exe)]).returncode)
