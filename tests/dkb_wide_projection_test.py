"""Run the lifted UI correction on synthetic matrices, without game data or GPU.

Check the complete register state, stack restoration, untouched matrix rows (2 and 3) and
surrounding memory, and pixel proportions at nine output shapes (16:9, wider and 16:10). On 3.2.0, also check that a
layout's capture of the picture behind a pane reads the place where the pane is drawn (#760). This exercises the actual
replacement words from the patch table through the portable lifter.
"""
import argparse
import re
from pathlib import Path
import subprocess
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'recomp'))
from lifter import Lifter
CAPTURE_STORE = 0x2d070be6   # stp s6, s2, [sp, #0x38]: a capture pane's size as a part of the 1920x1080 canvas
# -march as tools/build_game.py sets it on x86-64; AArch64 needs none (vector extensions and fma are baseline).
X86_MARCH = ['-march=x86-64-v3'] if platform.machine().lower() in ('amd64', 'x86_64') else []


def check_mouse_calls(table, patch_set='mousecamera', slots=range(0x200, 0x250, 0x10)):
    """Every BL of the set (mousecamera: patch page +0x200..0x240, mapstate: +0x290 and +0x2a0, step 0x10) reaches one of
    its dispatch slots, and the page the table's comment assumes (main+0x...) is the one those BL immediates imply."""
    text = (ROOT / table).read_text()
    pages = set()
    for line in text.splitlines():
        f = line.split('#', 1)[0].split()
        if len(f) < 6 or f[:3] != ['site', patch_set, 'main']:
            continue
        w = int(f[-1], 16)
        assert w >> 26 == 0x25, f'{f[3]}: last replacement word is not a BL'
        target = int(f[3], 16) + ((((w & 0x3FFFFFF) ^ 0x2000000) - 0x2000000) << 2)
        assert target & 0xFFF in slots, f'{f[3]}: BL target {target:#x} is not a dispatch slot'
        pages.add(target & ~0xFFF)
    assert len(pages) == 1, f'{patch_set} BLs name several pages: {sorted(map(hex, pages))}'
    assumed = re.findall(r'patch page is at main\+(0x[0-9a-f]+)', text)
    assert assumed and {int(a, 16) for a in assumed} == pages, f'comment assumes {assumed}, BLs imply {list(map(hex, pages))}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cc', default='clang')
    ap.add_argument('--out', type=Path, default=ROOT / 'build/dkb-wide-projection-test')
    ap.add_argument('--table', type=Path, default=Path('recomp/patches-dkb100.txt'), help='patch table (relative to the repo root)')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lifter = Lifter(0x7000000000, simd='c')

    def lift(words, pc):
        code = []
        for word in words:
            if page := re.fullmatch(r'@page:x(\d+)', word):
                code.append(f'c->x[{page[1]}] = (uintptr_t)page;')
            else:
                lifted = lifter.lift(int(word, 16), 0x7000000000 + pc)
                assert lifted.kind == 'op'
                code.append(lifted.code)
        return '\n'.join(code)

    bodies, captures = [], []
    for line in (ROOT / args.table).read_text().splitlines():
        f = line.split('#', 1)[0].split()
        if len(f) < 6 or f[:3] != ['site', 'dkbwide', 'main']:
            continue
        pc, original = int(f[3], 16), int(f[4], 16)
        if original == CAPTURE_STORE:
            assert f[-1] == f[4], 'the capture patch must end with its original store'
            captures.append(lift(f[5:], pc))
        if original >> 26 != 0x25:  # BL sites supply a newly computed UI matrix.
            continue
        if f[-1] != f[4]:
            raise AssertionError('UI patch must preserve its original final call')
        bodies.append('void patch%d(Cpu *c, void *page) {\n%s\n}' % (len(bodies), lift(f[5:-1], pc)))
    assert len(bodies) == 4
    assert len(captures) == (args.table.name == 'patches-dkb458752.txt')   # found on 3.2.0 only
    check_mouse_calls(args.table)
    check_mouse_calls(args.table, 'mapstate', (0x290, 0x2a0))
    if 'dkb458752' in args.table.name:
        check_mouse_calls(args.table, 'padactions', (0x2e0, 0x2f0, 0x300))
    source = '#include "cpu.h"\n#include "simd.h"\n#include <math.h>\n#include <stdio.h>\n' + '\n'.join(bodies)
    source += '\nvoid (*patches[])(Cpu*,void*) = {' + ','.join(f'patch{i}' for i in range(len(bodies))) + '};\n'
    source += '#define CAPTURES %d\nvoid capture(Cpu *c, void *page) {\n%s\n}\n' % (len(captures), '\n'.join(captures))
    source += r'''
// The capture patch, on panes of a size and position in the canvas: the wardrobe's two strips, a strip of the canvas's
// width, a small HUD pane, and the full canvas and a wider one, which keep the whole screen.
static unsigned check_capture(const unsigned size[2], const unsigned char *page, float hud_x, float hud_y) {
    const float panes[][4] = {{900,60,-505,360},{900,100,-505,-165},{1920,60,0,300},{41,54,806,153},{1920,1080,0,0},{2230,1080,0,0}};
    unsigned errors = 0;
    for (unsigned i=0;i<sizeof panes/sizeof *panes;i++) {
        const float *p=panes[i], part[2]={p[0]/1920,p[1]/1080};
        _Alignas(16) unsigned char stack[256];
        memset(stack,0xa5,sizeof stack);
        Cpu c={0};
        for (unsigned k=0;k<32;k++) {c.x[k]=0x123456789abcdef0ull+k;c.v[k]=(__uint128_t)c.x[k]<<64|~c.x[k];}
        c.v[6]=0, c.v[2]=0;
        memcpy(&c.v[6],&part[0],4), memcpy(&c.v[2],&part[1],4);
        c.sp=(uintptr_t)stack, c.nzcv=0xa0000000;
        Cpu saved=c;
        capture(&c,(void *)page);
        float got[2];
        memcpy(got,stack+0x38,8);
        int whole=p[0]>=1920 && p[1]>=1080;
        for (int a=0;a<2;a++) for (int e=-1;e<=1;e+=2) {
            // the copy's texture coordinate at the pane's edge, and where the narrowed projection draws that edge
            double uv=0.5+(0.5*e+p[2+a]/p[a])*got[a], at=0.5+(p[2+a]+0.5*e*p[a])/(a?1080:1920)/(whole?1:a?hud_y:hud_x);
            errors += !(fabs(uv-at)*size[a]<0.01);   // pixels
        }
        for (unsigned k=0;k<sizeof stack;k++) errors += (k<0x38 || k>=0x40) && stack[k]!=0xa5;
        errors += c.sp!=saved.sp || c.nzcv!=saved.nzcv;
        for (unsigned k=0;k<32;k++)   // only the registers the call after the store does not take
            errors += (k!=10 && c.x[k]!=saved.x[k]) || (!(k>=2 && k<=7) && c.v[k]!=saved.v[k]);
    }
    return errors;
}
int main(void) {
    unsigned errors = 0;
    const unsigned sizes[][2] = {{2880,1620},{3440,1440},{2560,1080},{3840,1600},{5120,1440},{7680,2160},{1920,1200},{2560,1600},{1680,1050}};
    // Full UI canvas, observed bubble/icon/text captures, and captures that
    // match just one full-canvas dimension or only its aspect ratio.
    const float canvases[][2] = {{1920,1080},{650,200},{578.4f,120},{100,100},
                                {366,44},{1920,200},{650,1080},{960,540}};
    unsigned cases = 0;
    for (unsigned p=0;p<sizeof patches/sizeof *patches;p++)
    for (unsigned r=0;r<sizeof sizes/sizeof *sizes;r++)
    for (unsigned canvas=0;canvas<sizeof canvases/sizeof *canvases;canvas++)
    for (unsigned trial=0;trial<32;trial++) {
        _Alignas(16) unsigned char page[4096] = {0}, stack[256];
        struct { float before[4], matrix[16], after[4]; } memory, wanted;
        for (unsigned i=0;i<24;i++) ((float*)&memory)[i]=(float)((int)(trial*7+i)-80)/17;
        memory.matrix[0]=2.0f/canvases[canvas][0];
        memory.matrix[5]=2.0f/canvases[canvas][1];
        wanted=memory;
        // runtime/dkb_wide.c dkb_wide_init: the camera factor at +0x10c (not read by these sites), the UI x divisor
        // at +0x114 and the y divisor at +0x11c.
        float factor=((float)sizes[r][0]/sizes[r][1])/(16.0f/9.0f);
        float hud_x=factor>1?factor:1.0f, hud_y=factor<1?1.0f/factor:1.0f, poison=0.37f;
        memcpy(page+0x10c,&poison,4);
        memcpy(page+0x114,&hud_x,4);
        memcpy(page+0x11c,&hud_y,4);
        if (CAPTURES && !p && !canvas && !trial) errors += check_capture(sizes[r],page,hud_x,hud_y);
        if (p!=0 || canvas==0)
            for (unsigned i=0;i<4;i++) wanted.matrix[i]/=hud_x, wanted.matrix[4+i]/=hud_y;
        memset(stack,0xa5,sizeof stack);
        Cpu c={0};
        for (unsigned i=0;i<32;i++) {c.x[i]=0x123456789abcdef0ull+i;c.v[i]=(__uint128_t)c.x[i]<<64|~c.x[i];}
        c.sp=(uintptr_t)(stack+sizeof stack);
        c.x[1]=(uintptr_t)memory.matrix;
        c.nzcv=0xa0000000;
        Cpu saved=c;
        patches[p](&c,page);
        errors += memcmp(c.x,saved.x,sizeof c.x)!=0;
        errors += memcmp(c.v,saved.v,sizeof c.v)!=0;
        errors += c.sp!=saved.sp || c.nzcv!=saved.nzcv;
        errors += memcmp(&memory,&wanted,sizeof memory)!=0;
        for (unsigned i=0;i<sizeof stack-(p==0 ? 80 : 48);i++) errors += stack[i]!=0xa5;
        errors += fabs((double)sizes[r][0]/(1280*hud_x)-(double)sizes[r][1]/(720*hud_y))>0.000002;
        cases++;
    }
    printf("UI projection: %u matrix/register cases, %u failures\n",cases,errors);
    return errors!=0;
}
'''
    src = args.out / 'projection.c'
    src.write_text(source)
    for opt in ('-O0', '-O2'):
        exe = args.out / ('projection' + opt[1:] + ('.exe' if sys.platform == 'win32' else ''))
        subprocess.run([args.cc, opt, *X86_MARCH, '-fno-strict-aliasing',
                        '-I', str(ROOT / 'runtime'), str(src), '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == '__main__':
    main()
