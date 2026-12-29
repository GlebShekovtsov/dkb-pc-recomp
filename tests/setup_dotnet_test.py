"""tools/release/setup.sh finds a .NET 10 SDK on macOS that an earlier dotnet on PATH hides (#832).

Runs the script's own --check with stand-in programs in a temporary folder: /opt/homebrew and /usr/local are pointed at
that folder, and uname and sw_vers answer as an Apple silicon Mac. No Mac, .NET, game or GPU needed, only a POSIX sh.

    python tests/setup_dotnet_test.py
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MISSING = 'missing: .NET 10 SDK'
HOMEBREW, MICROSOFT, KEG = 'opt/homebrew/bin', 'usr/local/share/dotnet', 'opt/homebrew/opt/dotnet@10/libexec'


def find_sh():
    """sh, or on Windows the one Git brings (its folder is often not on PATH)."""
    sh = shutil.which('sh')
    git = shutil.which('git')
    if sh is None and os.name == 'nt' and git:
        for parent in Path(git).resolve().parents:
            if (parent / 'usr' / 'bin' / 'sh.exe').is_file():
                return str(parent / 'usr' / 'bin' / 'sh.exe')
    return sh


@unittest.skipUnless(find_sh(), 'no POSIX sh')
class SetupDotnetTest(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        text = (ROOT / 'tools' / 'release' / 'setup.sh').read_text(encoding='utf-8')
        for prefix in ('/opt/homebrew', '/usr/local'):
            self.assertIn(prefix, text)
            text = text.replace(prefix, '$here' + prefix)
        # Shows which dotnet and which ninja the rest of the setup would run.
        text = text.replace('echo "all prerequisites found"',
                            'echo "all prerequisites found"; dotnet which; ninja')
        self.write('setup.command', text)
        self.program('stubs/uname', 'case "$1" in -m) echo arm64 ;; *) echo Darwin ;; esac')
        self.program('stubs/sw_vers', 'echo 27.2')
        for name in ('clang', 'spirv-as', 'uv', 'git'):
            self.program(f'stubs/{name}', ':')
        # The only system programs the check runs. /usr/bin itself stays off PATH: it may hold a real dotnet.
        for name in ('dirname', 'grep'):
            self.program(f'stubs/{name}', f'exec /usr/bin/{name} "$@"')
        self.program(f'{HOMEBREW}/ninja', 'echo "ninja: homebrew"')
        self.program('usr/local/bin/ninja', 'echo "ninja: usr-local"')
        for header in ('SDL3/SDL.h', 'opus/opus.h', 'vpx/vpx_decoder.h', 'zstd.h', 'vulkan/vulkan.h',
                       'spirv_cross/spirv_cross_c.h'):
            self.write(f'opt/homebrew/include/{header}', '')

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8', newline='\n')
        return path

    def program(self, name, body):
        self.write(name, f'#!/bin/sh\n{body}\n').chmod(0o755)

    def dotnet(self, folder, *sdks):
        """A dotnet in FOLDER that lists SDKS, as the real one does for its own folder only."""
        lines = '; '.join(f'echo "{sdk} [/{folder}/sdk]"' for sdk in sdks) or ':'
        self.program(f'{folder}/dotnet',
                     f'case "$1" in --list-sdks) {lines} ;; which) echo "dotnet: {folder}" ;; esac')

    def check(self):
        # PATH holds the stand-ins only, and is set inside sh: on Windows it has another form there than in Python.
        proc = subprocess.run([find_sh(), '-c', 'PATH="$PWD/stubs"; export PATH; exec /bin/sh ./setup.command --check'],
                              cwd=self.root, capture_output=True, text=True, timeout=60)
        return proc.returncode, proc.stdout + proc.stderr

    def assert_uses(self, folder):
        code, out = self.check()
        self.assertEqual(code, 0, out)
        self.assertIn(f'dotnet: {folder}\n', out)
        self.assertIn('ninja: homebrew\n', out)   # the other tools still come from Homebrew first

    def test_microsofts_sdk_behind_homebrews_later_one(self):
        self.dotnet(HOMEBREW, '11.0.101')
        self.dotnet(MICROSOFT, '10.0.100', '10.0.405')
        self.assert_uses(MICROSOFT)

    def test_homebrews_keg_only_dotnet_10(self):
        self.dotnet(KEG, '10.0.405')
        self.assert_uses(KEG)
        self.dotnet(HOMEBREW, '11.0.101')
        self.assert_uses(KEG)

    def test_a_folder_without_10_is_passed_over(self):
        self.dotnet(HOMEBREW, '11.0.101')
        self.dotnet(MICROSOFT, '9.0.300')
        self.dotnet(KEG, '10.0.405')
        self.assert_uses(KEG)

    def test_the_first_dotnet_stays_when_it_has_10(self):
        self.dotnet(HOMEBREW, '10.0.405', '11.0.101')
        self.dotnet(MICROSOFT, '10.0.405')
        self.assert_uses(HOMEBREW)

    def test_still_missing_without_any_10(self):
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn(MISSING + '\n', out)
        self.dotnet(HOMEBREW, '11.0.101')
        self.dotnet(MICROSOFT, '9.0.300', '110.0.1')
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn(MISSING + ' (dotnet is here, but no 10.x SDK)', out)
        self.assertIn(' dotnet@10 ', out)   # Homebrew's plain "dotnet" would not help


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0], *sys.argv[1:]])
