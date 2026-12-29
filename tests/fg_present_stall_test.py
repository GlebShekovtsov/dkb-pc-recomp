"""Unit tests for GH #575: sync write-back core release and frame-generation present failures.

Usage: python tests/fg_present_stall_test.py [--cc /path/to/clang]
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

from nvn2_compute_c0_test import function

ROOT = Path(__file__).resolve().parents[1]


def default_cc():
    cc = os.environ.get('CC') or shutil.which('clang')
    if cc:
        return cc
    msys = Path(r'C:\msys64\ucrt64\bin\clang.exe')
    return str(msys) if msys.is_file() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cc', default=default_cc())
    ap.add_argument('--out', type=Path, default=ROOT / 'build/tests/fg-present-stall')
    args = ap.parse_args()
    if not args.cc:
        ap.error('pass --cc with a C compiler')

    backend_src = (ROOT / 'runtime/vk_backend.c').read_text(encoding='utf-8')
    framegen_src = (ROOT / 'runtime/vk_framegen.c').read_text(encoding='utf-8')
    present_src = (ROOT / 'runtime/vk_present.c').read_text(encoding='utf-8')

    cpu_synced_fn = function(backend_src, 'static void vk_be_cpu_synced(uint64_t fence)')
    display_main_fn = function(framegen_src, 'static void display_main(void *arg)')
    fg_show_fn = function(framegen_src, 'void vk_fg_show(int (*pending)(void), uint64_t frame, uint64_t antilag)')
    wait_fence_fn = function(framegen_src, 'static VkResult wait_fence(VkCtx *c, int flip)')
    owed_flip_fn = function(framegen_src, 'void vk_fg_owed_flip(void)')
    wrappers = '\n'.join(function(present_src, f'int {name}(') for name in
                         ('vk_present_image', 'vk_present_image_held', 'vk_present_blit'))

    harness = f'''
#include <assert.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "fg_pace.h"

// ---- Part 1: vk_be_cpu_synced harness
static int g_small_dirty;
static int g_blocking_depth;
static int g_blocking_entered;
static int g_blocking_active_during_wb;
static int g_present_drain_calls;
static int g_sync_start_calls;
static int g_wb_small_calls;
static uint64_t g_wb_small_fence;

static void test_blocking_exit(int *dummy) {{
    (void)dummy;
    g_blocking_depth--;
}}

#define NVN_BLOCKING() \\
    int _test_blk __attribute__((cleanup(test_blocking_exit))) = (g_blocking_entered++, g_blocking_depth++, 0); \\
    (void)_test_blk

static int vk_texture_small_dirty(void) {{ return g_small_dirty; }}
static void vk_sync_start(void) {{ g_sync_start_calls++; }}
static void __attribute__((unused)) vk_present_drain(void) {{ g_present_drain_calls++; }}
static void vk_texture_write_back_small(uint64_t fence) {{
    g_wb_small_calls++;
    g_wb_small_fence = fence;
    g_blocking_active_during_wb = (g_blocking_depth > 0);
}}

{cpu_synced_fn}

static void test_cpu_synced(void) {{
    // Fast path: no small dirty textures -> must not enter NVN_BLOCKING or drain present.
    g_small_dirty = 0;
    g_blocking_depth = g_blocking_entered = g_blocking_active_during_wb = 0;
    g_present_drain_calls = g_sync_start_calls = g_wb_small_calls = 0;
    g_wb_small_fence = 0;
    vk_be_cpu_synced(42);
    assert(g_blocking_entered == 0);
    assert(g_blocking_depth == 0);
    assert(g_present_drain_calls == 0);
    assert(g_sync_start_calls == 0);
    assert(g_wb_small_calls == 0);

    // Dirty path: must enter NVN_BLOCKING before write_back_small, exit on return, and never call vk_present_drain.
    g_small_dirty = 1;
    vk_be_cpu_synced(99);
    assert(g_blocking_entered == 1);
    assert(g_blocking_depth == 0);
    assert(g_blocking_active_during_wb == 1);
    assert(g_present_drain_calls == 0);
    assert(g_sync_start_calls == 1);
    assert(g_wb_small_calls == 1);
    assert(g_wb_small_fence == 99);
}}

// ---- Part 2: display_main timeout-break harness
#define SETS 3
#define VK_IMAGE_LAYOUT_GENERAL 1

typedef int PlatMutex;
typedef int PlatCond;
typedef uintptr_t VkImage;
#define VK_NULL_HANDLE 0
typedef int VkFormat;

typedef struct {{ VkImage img; }} FgFrame;
typedef struct {{
    FgFrame frame[FG_MAX_MULT];
    uint8_t game[FG_MAX_MULT];
    int64_t due[FG_MAX_MULT];
    int n, timed, busy;
    uint32_t w, h;
    VkFormat fmt;
    uint64_t frame_no, antilag;
}} Set;

static struct {{
    Set sets[SETS];
    FgFrame made, hist[2];
    int shown, w, h, cut, owed, late, parts, slow, fence;
    VkFormat img_fmt;
    int64_t interval;
}} S;
static struct {{
    PlatMutex mu;
    PlatCond cv;
    int jobs[SETS];
    int64_t job_at[SETS];
    int at_head, count, dead;
    uint64_t gen;
}} D;

static uint64_t g_made_shown;
static uint64_t g_clock_ns;
static int g_pl_locks;
static int g_pl_lock_calls;
static int g_pl_unlock_calls;
static int g_present_calls;
static int g_present_frames[FG_MAX_MULT];
static int g_present_ret[FG_MAX_MULT];
static uint64_t g_present_at[FG_MAX_MULT];
static int g_broadcast_calls;
static uint64_t g_thumb_frames[FG_MAX_MULT], g_antilag_frames[FG_MAX_MULT];
static int g_deferred[FG_MAX_MULT];
static jmp_buf g_done_jmp;

static void plat_mutex_lock(PlatMutex *m) {{ (void)m; }}
static void plat_mutex_unlock(PlatMutex *m) {{ (void)m; }}
static void plat_cond_broadcast(PlatCond *c) {{ (void)c; g_broadcast_calls++; }}
static void plat_cond_wait(PlatCond *c, PlatMutex *m) {{
    (void)c; (void)m;
    longjmp(g_done_jmp, 1);
}}

static uint64_t kern_now_ns(void) {{
    g_clock_ns += 1000000ull;
    return g_clock_ns;
}}
static void vk_wait_until(uint64_t at) {{ (void)at; }}
static void gfx_window_start(void) {{}}
static void vk_present_lock(void) {{ g_pl_locks++; g_pl_lock_calls++; }}
static void vk_present_unlock(void) {{
    assert(g_pl_locks > 0);
    g_pl_locks--;
    g_pl_unlock_calls++;
}}
static void rt_log(const char *fmt, ...) {{ (void)fmt; }}

typedef int VkImageLayout;
static int present_image(VkImage src, VkImage right, int stereo, VkImageLayout layout, VkFormat fmt, int w, int h,
                         const int crop[4], int defer, int held, int plain, const char *shot, uint64_t thumbnail,
                         uint64_t antilag, uint64_t reflex) {{
    (void)reflex; (void)layout; (void)fmt; (void)w; (void)h; (void)crop;
    assert(!plain && !shot);
    assert(!right && !stereo);   // one view
    assert(g_pl_locks == held);
    int idx = g_present_calls++;
    assert(idx < FG_MAX_MULT);
    g_present_at[idx] = g_clock_ns;
    g_present_frames[idx] = (int)src;
    g_thumb_frames[idx] = thumbnail;
    g_antilag_frames[idx] = antilag;
    g_deferred[idx] = defer;
    return g_present_ret[idx];
}}

{wrappers}

{display_main_fn}

static void setup_4x_set(void) {{
    memset(&S, 0, sizeof S);
    memset(&D, 0, sizeof D);
    g_made_shown = 0;
    g_clock_ns = 1000000000ull;
    g_pl_locks = g_pl_lock_calls = g_pl_unlock_calls = 0;
    g_present_calls = g_broadcast_calls = 0;
    Set *st = &S.sets[0];
    st->n = 4;
    st->timed = 0;
    st->busy = 1;
    st->w = 1920;
    st->h = 1080;
    st->frame_no = 10;
    st->antilag = 20;
    for (int k = 0; k < 4; k++) {{
        st->frame[k].img = (VkImage)(k + 1);
        st->game[k] = (uint8_t)(k == 3);
    }}
    D.jobs[0] = 0;
    D.job_at[0] = 1000000000ll;
    D.at_head = 0;
    D.count = 1;
    D.dead = 0;
    D.gen = 1;
}}

static void test_display_main_timeout(void) {{
    // Timeout (-1) on k=0 under 4x: must unlock g_pl, break without retrying k=tag (k=3), and clear st->busy.
    setup_4x_set();
    g_present_ret[0] = -1;
    g_present_ret[1] = 1;
    g_present_ret[2] = 1;
    g_present_ret[3] = 1;
    if (setjmp(g_done_jmp) == 0) display_main(NULL);

    assert(g_present_calls == 1);
    assert(g_present_frames[0] == 1);   // only k=0 attempted; k=3 (tag) was NOT retried
    assert(g_pl_lock_calls == 1);
    assert(g_pl_unlock_calls == 1);
    assert(g_pl_locks == 0);
    assert(S.sets[0].busy == 0);
    assert(g_broadcast_calls == 1);
    assert(g_made_shown == 0);

    // Happy path under 4x: all 4 frames presented, g_pl balanced, st->busy cleared, 3 made frames counted.
    setup_4x_set();
    for (int k = 0; k < 4; k++) g_present_ret[k] = 1;
    if (setjmp(g_done_jmp) == 0) display_main(NULL);

    assert(g_present_calls == 4);
    assert(g_pl_lock_calls == 4);
    assert(g_pl_unlock_calls == 4);
    assert(g_pl_locks == 0);
    assert(S.sets[0].busy == 0);
    assert(g_broadcast_calls == 1);
    assert(g_made_shown == 3);
    for (int k = 0; k < 4; ++k) {{
        assert(g_thumb_frames[k] == (k == 3 ? 10 : 0));
        assert(g_antilag_frames[k] == (k == 3 ? 20 : 0));
        assert(!g_deferred[k]);
    }}

    // An Auto set without the game's own frame uses the last generated frame for the thumbnail only.
    setup_4x_set();
    memset(S.sets[0].game, 0, sizeof S.sets[0].game);
    S.sets[0].timed = 1;
    if (setjmp(g_done_jmp) == 0) display_main(NULL);
    assert(g_present_calls == 4 && g_made_shown == 4);
    for (int k = 0; k < 4; ++k) {{
        assert(g_thumb_frames[k] == (k == 3 ? 10 : 0));
        assert(!g_antilag_frames[k]);
    }}
}}

// ---- Part 3: the inline 2x present pair
static PlatMutex fgl;
static int g_flip_calls;
static int g_wait_calls;
static int g_real_pending;

static uint64_t g_flip_at;
static void vk_present_flip(void) {{ g_flip_calls++; g_flip_at = g_clock_ns; }}
static void plat_wait_ns(uint64_t ns) {{ g_clock_ns += ns; g_wait_calls++; }}
static int job_pending(void) {{ return g_real_pending; }}

// The slow generator (the FSR 4 passes): the made frame's work is done g_gen_left ns of waiting from now.
typedef struct {{ int device; }} VkCtx;
typedef int VkResult;
typedef int VkFence;
#define VK_SUCCESS 0
#define VK_TIMEOUT 2
#define VK_TRUE 1
static VkCtx g_ctx;
static VkCtx *vk_ctx(void) {{ return &g_ctx; }}
static uint64_t g_gen_left;
static int g_finish_ret, g_finish_calls, g_fail_calls;
static FgOwed g_owed;
static VkResult vkWaitForFences(int device, int n, const VkFence *f, int all, uint64_t timeout) {{
    (void)device; (void)f;
    assert(n == 1 && all);
    if (g_gen_left <= timeout) {{
        g_clock_ns += g_gen_left, g_gen_left = 0;
        return VK_SUCCESS;
    }}
    g_clock_ns += timeout, g_gen_left -= timeout;
    return VK_TIMEOUT;
}}
static int finish_parts(VkCtx *c, int flip) {{
    assert(c == &g_ctx && flip && g_pl_locks == 1);   // under the present lock: it may make the owed flip
    g_finish_calls++, S.parts = 0;
    return g_finish_ret;
}}
static int fail(VkCtx *c, const char *what) {{
    (void)c; (void)what;
    g_fail_calls++;
    return 0;
}}

{wait_fence_fn}

{fg_show_fn}

{owed_flip_fn}

static void test_fg_show(int made, int real, int pending) {{
    memset(&S, 0, sizeof S);
    S.made.img = 11;
    S.hist[0].img = 12;
    S.interval = 16666667;
    g_present_ret[0] = made;
    g_present_ret[1] = real;
    g_made_shown = g_flip_calls = g_present_calls = g_wait_calls = 0;
    g_real_pending = pending;
    g_clock_ns = 1000000000ull;
    g_owed = (FgOwed){{0}}, g_gen_left = 0, g_finish_calls = g_fail_calls = 0;
    vk_fg_show(job_pending, 25, 34);
    assert(!g_owed.owed && !g_finish_calls && !g_fail_calls && g_pl_locks == 0);   // the fast generators owe nothing

    assert(g_present_frames[0] == 11);
    assert(!g_thumb_frames[0] && !g_antilag_frames[0] && !g_deferred[0]);
    if (made <= 0) {{
        // The slot may still be busy. Retrying it immediately repeats the wait on the same fence.
        assert(g_present_calls == 1);
        assert(g_made_shown == 0);
        assert(g_flip_calls == 0);
        assert(g_wait_calls == 0);
        return;
    }}
    assert(g_present_calls == 2);
    assert(g_present_frames[1] == 12);
    assert(g_made_shown == 1);
    assert(g_thumb_frames[1] == 25 && g_antilag_frames[1] == 34 && g_deferred[1]);
    assert(g_flip_calls == (real > 0));
    assert((g_wait_calls > 0) == (real > 0 && !pending));
    assert(S.cut == (real > 0 && pending));
}}

// The 2x pair after a slow made frame (S.slow, the FSR 4 passes). kern_now_ns moves the clock 1 ms a call, so times are
// compared with that slack. gen: how long the made frame's work still takes. owed_in: a flip owed from the job
// before, due in that many ms (0: none).
#define MSEC 1000000ull
static void slow_show(uint64_t gen, int parts, int pending, int owed_in_ms) {{
    memset(&S, 0, sizeof S);
    S.made.img = 11, S.hist[0].img = 12, S.interval = 16666667, S.slow = 1, S.parts = parts;
    g_present_ret[0] = g_present_ret[1] = 1;
    g_made_shown = g_flip_calls = g_present_calls = g_wait_calls = g_finish_calls = g_fail_calls = 0;
    g_real_pending = pending, g_clock_ns = 1000000000ull, g_gen_left = gen, g_finish_ret = 1, g_flip_at = 0;
    g_owed = (FgOwed){{0}};
    if (owed_in_ms) fg_owed_set(&g_owed, (int64_t)(g_clock_ns + (uint64_t)owed_in_ms * MSEC));
    vk_fg_show(job_pending, 25, 34);
    assert(g_pl_locks == 0);
}}

static void test_fg_show_slow(void) {{
    const uint64_t t0 = 1000000000ull, half = 16666667 / 2;
    // The made frame is presented when its work is done, not before, and the game's frame half an interval after that.
    slow_show(11 * MSEC, 3, 0, 0);
    assert(g_finish_calls == 1 && g_present_calls == 2 && g_made_shown == 1 && !g_fail_calls);
    assert(g_present_at[0] >= t0 + 11 * MSEC && g_present_at[0] < t0 + 16 * MSEC);
    assert(g_flip_calls == 1 && g_flip_at >= g_present_at[0] + half && g_flip_at < g_present_at[0] + half + 6 * MSEC);
    assert(!g_owed.owed && !S.owed && !S.cut);
    // A newer job waits: the flip is owed for half an interval after the made frame, not made now.
    slow_show(11 * MSEC, 0, 1, 0);
    assert(!g_finish_calls && g_present_calls == 2 && g_flip_calls == 0 && g_owed.owed && S.owed == 1 && !S.cut);
    assert((uint64_t)g_owed.due >= g_present_at[0] + half && (uint64_t)g_owed.due < g_present_at[0] + half + 4 * MSEC);
    // An owed flip due while this job's made frame is still being worked on: made at its time, before the made frame.
    slow_show(11 * MSEC, 3, 1, 3);
    assert(g_flip_calls == 1 && g_flip_at >= t0 + 3 * MSEC && g_flip_at < t0 + 7 * MSEC && g_flip_at < g_present_at[0]);
    assert(g_present_at[0] >= t0 + 11 * MSEC && g_owed.owed);   // and this job's own flip is owed in turn
    // An owed flip due after the made frame is done: the made frame waits for it, so the order holds.
    slow_show(2 * MSEC, 0, 1, 9);
    assert(g_flip_calls == 1 && g_flip_at >= t0 + 9 * MSEC && g_present_at[0] >= g_flip_at);
    // The same with nothing waiting: the owed flip, the made frame, then this job's flip at its time.
    slow_show(2 * MSEC, 0, 0, 9);
    assert(g_flip_calls == 2 && g_present_at[0] >= t0 + 9 * MSEC && g_flip_at >= g_present_at[0] + half && !g_owed.owed);
    // A part that could not be submitted: given up, nothing presented, but the owed flip still goes out.
    slow_show(11 * MSEC, 3, 0, 3);
    assert(g_fail_calls == 0);
    memset(&S, 0, sizeof S);
    S.made.img = 11, S.hist[0].img = 12, S.interval = 16666667, S.slow = 1, S.parts = 3;
    g_present_calls = g_flip_calls = g_fail_calls = g_finish_calls = 0, g_finish_ret = 0, g_gen_left = 11 * MSEC;
    g_owed = (FgOwed){{0}};
    fg_owed_set(&g_owed, (int64_t)g_clock_ns);
    vk_fg_show(job_pending, 25, 34);
    assert(g_fail_calls == 1 && g_present_calls == 0 && g_flip_calls == 1 && !g_owed.owed && g_pl_locks == 0);
    // vk_fg_owed_flip: the owed flip now, once; nothing when none is owed.
    g_flip_calls = 0;
    vk_fg_owed_flip();
    assert(g_flip_calls == 0);
    fg_owed_set(&g_owed, INT64_MAX);
    vk_fg_owed_flip();
    vk_fg_owed_flip();
    assert(g_flip_calls == 1 && !g_owed.owed);
}}

int main(void) {{
    test_cpu_synced();
    test_display_main_timeout();
    test_fg_show(-1, 1, 0);
    test_fg_show(0, 1, 0);
    test_fg_show(1, -1, 0);
    test_fg_show(1, 0, 0);
    test_fg_show(1, 1, 0);
    test_fg_show(1, 1, 1);
    test_fg_show_slow();
    printf("fg_present_stall_test: ok\\n");
    return 0;
}}
'''

    args.out.mkdir(parents=True, exist_ok=True)
    src_path = args.out / 'fg_present_stall_test.c'
    src_path.write_text(harness, encoding='utf-8')
    for opt in ('-O0', '-O2'):
        exe = args.out / f'fg-present-stall-{opt[1:]}.exe'
        subprocess.run(
            [args.cc, '-std=gnu11', opt, '-Wall', '-Wextra', '-Werror', '-I', str(ROOT / 'runtime'),
             str(src_path), '-o', str(exe)],
            check=True,
        )
        subprocess.run([str(exe)], check=True, timeout=20)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
