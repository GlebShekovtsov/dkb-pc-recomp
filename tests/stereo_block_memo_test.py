"""Stereoscopic 3D: an eye's kept copy of a camera block (runtime/vk_exec_draw.c eye_block) serves until an inline uniform
update writes into the block, or for a decal's into its camera, and a slice goes by the updates of its pass's start. The
real functions with CPU stubs. No game or GPU."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

from nvn2_compute_c0_test import function

ROOT = Path(__file__).resolve().parents[1]

BEFORE = r'''
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "stereo.h"
enum { NVN_STAGE_VS, FS };
typedef uint64_t VkBuffer, VkDeviceSize;
typedef struct { VkBuffer buffer; VkDeviceSize offset, range; } VkDescriptorBufferInfo;
typedef struct { uint64_t addr, size; } p_bind_buf;
typedef struct { uint64_t dst; uint32_t size; const uint8_t *data; } p_update_ub;
typedef struct { int unused; } VkMemSpan;
'''

STUBS = r'''
typedef struct {
    const UpdList *updv;
    UpdList UPD;
    struct { int volatile_; } RS;
    struct {
        struct { uint64_t addr, cam; uint32_t size, upd; int eye; uint64_t fence; int have; VkDescriptorBufferInfo bi; } b[8];
        uint32_t next;
    } ST;
} DrawCtx;
typedef struct { DrawCtx *draw; uint64_t fence; p_bind_buf ubo[2][16]; } VkExec;
#define DC_OF(ex) ((ex)->draw)
static int vk_eye = -1;
static const void *vk_usnap_bytes(uint64_t a, uint64_t n) { (void)a; (void)n; return NULL; }
static int vk_mem_resolve(uint64_t a, uint64_t n, VkMemSpan *sp) { (void)a; (void)n; (void)sp; return 1; }
static int nvn_gpu_only(uint64_t a) { (void)a; return 0; }
int stereo_block_is_camera(int kind, const float *b, const float *cam) { (void)kind; (void)b; (void)cam; return 1; }
void stereo_note_camera(int kind, const float *b) { (void)kind; (void)b; }
// The patched block shows what it was made from: its own first number and its camera's.
void stereo_block_patch(int kind, float *b, const float *cam, int eye) { (void)kind; (void)eye; b[1] = cam ? cam[0] : -1; }
static float arena[64][0x980 / 4];
static unsigned made;
static uint8_t *scratch(VkExec *ex, VkDeviceSize n, VkBuffer *sb, VkDeviceSize *so) {
    (void)ex; assert(made < 64 && n <= sizeof arena[0]);
    *sb = made, *so = 0;
    return (uint8_t *)arena[made++];
}
static struct { uint64_t addr, cam; VkDescriptorBufferInfo bi; } kept[16];
static unsigned nkept;
static int vk_stereo_block_find(uint64_t a, uint32_t n, uint64_t cam, VkDescriptorBufferInfo *out) {
    (void)n;
    for (unsigned i = 0; i < nkept; i++) if (kept[i].addr == a && kept[i].cam == cam) return *out = kept[i].bi, 1;
    return 0;
}
static void vk_stereo_block_put(uint64_t a, uint32_t n, uint64_t cam, const VkDescriptorBufferInfo *bi) {
    (void)n; kept[nkept].addr = a, kept[nkept].cam = cam, kept[nkept++].bi = *bi;
}
'''

AFTER = r'''
static DrawCtx dc, slice;
static UpdList view;
static VkExec ex = {.draw = &dc, .fence = 7};
static float cam[0x980 / 4] = {1}, decal[0xc0 / 4] = {100}, other[64], cam2[0x980 / 4] = {2}, cam3[0x980 / 4] = {3};
static const float *draw(VkExec *x, int bank, unsigned makes) {
    VkDescriptorBufferInfo bi;
    unsigned was = made;
    x->draw->RS.volatile_ = 0;
    int have = eye_block(x, FS, bank, &x->ubo[FS][bank - 3], &bi);
    assert(have == 1 && made - was == makes);
    return arena[bi.buffer];
}
static void update(void *to, const void *from, uint32_t n) {
    upd_note(&ex, &(p_update_ub){(uint64_t)(uintptr_t)to, n, from});
}
int main(void) {
    ex.ubo[FS][0] = (p_bind_buf){(uint64_t)(uintptr_t)cam, sizeof cam};
    ex.ubo[FS][14 - 3] = (p_bind_buf){(uint64_t)(uintptr_t)decal, sizeof decal};
    assert(draw(&ex, 3, 1)[0] == 1 && draw(&ex, 3, 0)[0] == 1);
    const float *d = draw(&ex, 14, 1);
    assert(d[0] == 100 && d[1] == 1 && draw(&ex, 14, 0) == d);
    update(other, other, sizeof other);          // elsewhere: both copies serve on
    assert(draw(&ex, 3, 0)[0] == 1 && draw(&ex, 14, 0) == d && !dc.RS.volatile_);
    view = dc.UPD;                               // a slice of the pass that starts here
    slice.updv = &view;
    update(cam, cam2, sizeof cam);               // the camera anew, at the same address
    assert(draw(&ex, 3, 1)[0] == 2 && dc.RS.volatile_);
    d = draw(&ex, 14, 1);                        // the decal's own block did not change, its camera did
    assert(d[0] == 100 && d[1] == 2);
    update(cam, cam3, sizeof cam);
    assert(draw(&ex, 3, 1)[0] == 3 && draw(&ex, 14, 1)[1] == 3);
    VkExec in = ex;                              // the slice records after the replay thread noted those updates
    in.draw = &slice;
    assert(draw(&in, 3, 0)[0] == 1 && draw(&in, 14, 0)[1] == 1 && !slice.RS.volatile_);
    for (int i = 0; i < UPD_N; i++) update(other, other, sizeof other);   // the ring wraps: the camera's are forgotten,
    assert(upd_seen(&ex) == UPD_N + 3 && upd_over(&ex, (uint64_t)(uintptr_t)cam, sizeof cam, 2));   // so a copy from before
    assert(!upd_over(&ex, (uint64_t)(uintptr_t)cam, sizeof cam, 3));   // one of them is not trusted; from after them it is
    ex.fence++;                                  // another submission: no update of it yet
    assert(!upd_seen(&ex) && !upd_over(&ex, (uint64_t)(uintptr_t)other, sizeof other, 0));
    puts("stereo block memo: ok");
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', default=os.environ.get('CC') or shutil.which('clang'))
    parser.add_argument('--out', type=Path, default=ROOT / 'build' / 'tests' / 'stereo-block-memo')
    args = parser.parse_args()
    if not args.cc:
        parser.error('pass --cc with the project Clang executable')
    code = (ROOT / 'runtime' / 'vk_exec_draw.c').read_text(encoding='utf-8')
    upd = code[code.index('#define UPD_N '):code.index('} UpdList;') + len('} UpdList;\n')]
    parts = [function(code, start) for start in (
        'static void upd_note(', 'static int upd_read(const VkExec *ex, uint64_t a, void *out, size_t n) {',
        'static uint32_t upd_seen(const VkExec *ex) {',
        'static int upd_over(const VkExec *ex, uint64_t a, uint64_t n, uint32_t from) {',
        'static int block_bytes(', 'static int eye_block(')]
    args.out.mkdir(parents=True, exist_ok=True)
    src = args.out / 'stereo_block_memo.c'
    src.write_text(BEFORE + upd + STUBS + '\n'.join(parts) + AFTER, encoding='utf-8')
    exe = args.out / ('stereo_block_memo.exe' if os.name == 'nt' else 'stereo_block_memo')
    subprocess.run([args.cc, '-std=gnu11', '-O1', '-Wall', '-Werror', '-I', str(ROOT / 'runtime'), str(src), '-o', str(exe)],
                   check=True)
    return subprocess.run([str(exe)]).returncode


if __name__ == '__main__':
    raise SystemExit(main())
