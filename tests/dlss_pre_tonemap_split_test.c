/* CPU test for frame-scoped pre_pt lifetime across split NVN submits and abandoned frames. */
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_exec.h"

/* ---- Stubs / mocks for vk_sidecar.c and extracted vk_exec.c functions ---- */
GfxStats gfx_counters;
unsigned rt_trace;
const char rt_game_target[] = "dkb458752";
static VkExec X;

static VkCtx g_test_ctx = {.device = (VkDevice)0x100, .phys = (VkPhysicalDevice)0x200, .vma = (VmaAllocator)0x300};
VkCtx *vk_ctx(void) { return &g_test_ctx; }

static uint64_t next_fake_img = 0x10000;
static int defer_img_calls;
static int dlss_pre_tonemap_calls;
static int perf_begin_calls;
static uint32_t g_cfg_ver = 1;
static int g_mock_pre_tonemap = 1;

void rt_log(const char *fmt, ...) {
    (void)fmt;
}
uint64_t perf_ph_begin_cpu(void) {
    perf_begin_calls++;
    return 0;
}
void perf_ph_end(int part, uint64_t t0) { (void)part; (void)t0; }
_Noreturn void rt_fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    abort();
}

void plat_mutex_lock(PlatMutex *m) { (void)m; }
void plat_mutex_unlock(PlatMutex *m) { (void)m; }

uint32_t cfg_version(void) { return g_cfg_ver; }
const char *cfg_value(const char *key) {
    if (!strcmp(key, "DKB_UPSCALER")) return "dlss";
    if (!strcmp(key, "DKB_DLSS_PRE_TONEMAP_DOF")) return "pre";
    return "";
}
int cfg_bool(const char *key) {
    if (!strcmp(key, "DKB_DLSS_PRE_TONEMAP")) return g_mock_pre_tonemap;
    return 0;
}
int vk_dlss_wanted(void) { return 1; }
int vk_dlss_warm(VkCommandBuffer cb, uint64_t fence) {
    (void)cb;
    (void)fence;
    return 0;
}
int vk_dlss_record_pre_tonemap(VkCommandBuffer cb, uint64_t fence, const VkTexImage *in, const VkTexImage *out) {
    (void)cb;
    (void)fence;
    (void)in;
    (void)out;
    dlss_pre_tonemap_calls++;
    return 1;
}

void vk_defer_image(VkImage img, VmaAllocation alloc) {
    (void)img;
    (void)alloc;
    defer_img_calls++;
}
void vk_defer_view(VkImageView view) { (void)view; }

VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties(VkPhysicalDevice p, VkFormat f, VkFormatProperties *fp) {
    (void)p;
    (void)f;
    memset(fp, 0, sizeof *fp);
    fp->optimalTilingFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                                VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
                                VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
}
VkResult vmaCreateImage(VmaAllocator a, const VkImageCreateInfo *ci, const VmaAllocationCreateInfo *ai, VkImage *img,
                        VmaAllocation *alloc, VmaAllocationInfo *info) {
    (void)a;
    (void)ci;
    (void)ai;
    (void)info;
    *img = (VkImage)(uintptr_t)(next_fake_img++);
    *alloc = (VmaAllocation)(uintptr_t)0xdead;
    return VK_SUCCESS;
}
void vmaDestroyImage(VmaAllocator a, VkImage img, VmaAllocation alloc) {
    (void)a;
    (void)img;
    (void)alloc;
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateImageView(VkDevice d, const VkImageViewCreateInfo *ci,
                                                 const VkAllocationCallbacks *a, VkImageView *v) {
    (void)d;
    (void)ci;
    (void)a;
    *v = (VkImageView)(uintptr_t)(next_fake_img++);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyImageView(VkDevice d, VkImageView v, const VkAllocationCallbacks *a) {
    (void)d;
    (void)v;
    (void)a;
}
VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo *di) {
    (void)cb;
    (void)di;
}

/* ---- Guest texture mocks ---- */
enum { MAX_TEST_TEX = 16 };
static struct {
    int used;
    int id;
    int released;
    VkTexImage pub;
} g_tex[MAX_TEST_TEX];

static void tex_register_mock(int id, VkImage image, uint64_t addr, VkFormat fmt, uint32_t w, uint32_t h) {
    for (int i = 0; i < MAX_TEST_TEX; i++) {
        if (!g_tex[i].used || g_tex[i].id == id) {
            g_tex[i].used = 1;
            g_tex[i].id = id;
            g_tex[i].released = 0;
            memset(&g_tex[i].pub, 0, sizeof g_tex[i].pub);
            g_tex[i].pub.image = image;
            g_tex[i].pub.addr = addr;
            g_tex[i].pub.format = fmt;
            g_tex[i].pub.type = VK_IMAGE_TYPE_2D;
            g_tex[i].pub.view_type = VK_IMAGE_VIEW_TYPE_2D;
            g_tex[i].pub.aspect = (fmt == VK_FORMAT_D32_SFLOAT) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
            g_tex[i].pub.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            g_tex[i].pub.width = w;
            g_tex[i].pub.height = h;
            g_tex[i].pub.levels = 1;
            g_tex[i].pub.layers = 1;
            g_tex[i].pub.samples = 1;
            return;
        }
    }
    abort();
}

static VkTexImage *tex_find_by_addr(uint64_t addr, uint32_t fmt_nvn, uint32_t w, uint32_t h) {
    VkFormat vkfmt = fmt_nvn == NVN_FORMAT_DEPTH32F ? VK_FORMAT_D32_SFLOAT
                   : fmt_nvn == NVN_FORMAT_RGBA8    ? VK_FORMAT_R8G8B8A8_UNORM
                                                    : VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    for (int i = 0; i < MAX_TEST_TEX; i++) {
        if (g_tex[i].used && g_tex[i].pub.addr == addr && g_tex[i].pub.format == vkfmt &&
            g_tex[i].pub.width == w && g_tex[i].pub.height == h)
            return &g_tex[i].pub;
    }
    return NULL;
}

static int tex_lock_calls;
static int g_scan_flags_calls;
static uint32_t g_mock_scan_flags_override;
static const prog_t *g_reject_cs_prog;

void vk_texture_lock(void) { tex_lock_calls++; }
void vk_texture_unlock(void) {}

uint32_t nvn_handle_scan_flags(uint64_t handle) {
    (void)handle;
    g_scan_flags_calls++;
    return g_mock_scan_flags_override ? g_mock_scan_flags_override : NVN_SCAN_ALL;
}

int vk_exec_draw_cs_upscaler_candidate(const prog_t *prog) { return !(prog && prog == g_reject_cs_prog); }
const VkTexImage *vk_texture_peek_by_id_locked(const dpool_ref *pool, int id, view_t *view, int *has_view, int *target) {
    (void)pool;
    if (view) memset(view, 0, sizeof *view);
    if (has_view) *has_view = 0;
    if (target) *target = -1;
    for (int i = 0; i < MAX_TEST_TEX; i++) {
        if (g_tex[i].used && g_tex[i].id == id) return &g_tex[i].pub;
    }
    return NULL;
}
const VkTexImage *vk_texture_by_id_locked(const dpool_ref *pool, int id, view_t *view, int *has_view) {
    return vk_texture_peek_by_id_locked(pool, id, view, has_view, NULL);
}
int vk_texture_live_at(uint64_t addr, VkImage image, uint32_t guest_gen) {
    for (int i = 0; i < MAX_TEST_TEX; i++) {
        if (g_tex[i].used && !g_tex[i].released && g_tex[i].pub.addr == addr && g_tex[i].pub.image == image &&
            g_tex[i].pub.guest_gen == guest_gen)
            return 1;
    }
    return 0;
}

static void resolve_rt(VkExec *ex) {
    if (ex->rt_resolved) return;
    ex->rt_resolved = 1;
    memset(ex->color, 0, sizeof ex->color);
    memset(&ex->depth, 0, sizeof ex->depth);
    for (int i = 0; i < ex->rt.n && i < 8; i++) {
        const tex_t *t = ex->rt.color[i];
        if (!t) continue;
        VkTexImage *img = tex_find_by_addr((uint64_t)(uintptr_t)t->mem, t->d.format, t->d.width, t->d.height);
        if (img) {
            ex->color[i].tex = t;
            ex->color[i].image = img->image;
            ex->color[i].format = img->format;
            ex->color[i].width = img->width;
            ex->color[i].height = img->height;
            ex->color[i].aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            ex->color[i].img = img;
            ex->color[i].nvn_format = (int32_t)t->d.format;
        }
    }
    if (ex->rt.depth) {
        const tex_t *d = ex->rt.depth;
        VkTexImage *img = tex_find_by_addr((uint64_t)(uintptr_t)d->mem, d->d.format, d->d.width, d->d.height);
        if (img) {
            ex->depth.tex = d;
            ex->depth.image = img->image;
            ex->depth.format = img->format;
            ex->depth.width = img->width;
            ex->depth.height = img->height;
            ex->depth.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
            ex->depth.img = img;
        }
    }
}

void vk_exec_pass_end(VkExec *ex) { ex->in_pass = 0; }
void vk_exec_barrier(VkExec *ex) { ex->recorded++; }
void vk_exec_draw_new_cb(VkExec *ex) { ex->dirty = VK_EXEC_DIRTY_ALL; }
void vk_exec_draw_reset_dof2(void) {}
void vk_exec_draw_replay_dof2(VkExec *ex) { (void)ex; }
void vk_exec_draw_fallback_dof2(VkExec *ex) { (void)ex; }
int dkb_native_aa_issued_by(uint64_t caller) {
    (void)caller;
    return 0;
}

int stereo_mode(void) { return 0; }   // stereoscopic 3D off (stereo.h)

/* ---- Production vk_sidecar.c + extracted vk_exec.c functions ---- */
/* PRODUCTION_SIDECAR */
/* PRODUCTION_EXEC */

/* ---- Command stream builder helpers ---- */
typedef struct {
    uint8_t buf[8192];
    size_t pos;
} CmdBuf;

static void cmd_init(CmdBuf *c) { c->pos = 0; }

static void cmd_push(CmdBuf *c, uint32_t op, const void *payload, size_t psz) {
    size_t aligned = (psz + 7u) & ~7u;
    op_hdr h = {.op = op, .size = (uint32_t)(sizeof(op_hdr) + aligned)};
    assert(c->pos + h.size <= sizeof c->buf);
    memcpy(c->buf + c->pos, &h, sizeof h);
    if (aligned) memset(c->buf + c->pos + sizeof h, 0, aligned);
    if (psz) memcpy(c->buf + c->pos + sizeof h, payload, psz);
    c->pos += h.size;
}

static uint64_t cmd_finish(CmdBuf *c) {
    cmd_push(c, OP_END, NULL, 0);
    return (uint64_t)(uintptr_t)c->buf;
}

static tex_t make_tex(uint64_t addr, uint32_t fmt, uint32_t w, uint32_t h) {
    tex_t t = {0};
    t.mem = (uint8_t *)(uintptr_t)addr;
    t.d.format = fmt;
    t.d.width = w;
    t.d.height = h;
    return t;
}

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond);                      \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

int main(void) {
    const uint64_t scene_addr = 0x80006b0200ULL;
    const uint64_t depth_addr = 0x8000000000ULL;
    const uint64_t bloom_addr = 0x80017d0800ULL;
    const uint64_t tonemap_addr = 0x800192b200ULL;
    const uint64_t smaa_out_addr = 0x8003b18000ULL;
    const uint64_t final_out_addr = 0x800b8ffe00ULL;

    tex_register_mock(1, (VkImage)(uintptr_t)0x1001, scene_addr, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1280, 720);
    tex_register_mock(2, (VkImage)(uintptr_t)0x1002, depth_addr, VK_FORMAT_D32_SFLOAT, 1280, 720);
    tex_register_mock(3, (VkImage)(uintptr_t)0x1003, bloom_addr, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 640, 360);
    tex_register_mock(4, (VkImage)(uintptr_t)0x1004, tonemap_addr, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1280, 720);
    tex_register_mock(5, (VkImage)(uintptr_t)0x1005, smaa_out_addr, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1280, 720);
    tex_register_mock(6, (VkImage)(uintptr_t)0x1006, final_out_addr, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1920, 1080);

    tex_t t_scene = make_tex(scene_addr, NVN_FORMAT_R11G11B10F, 1280, 720);
    tex_t t_depth = make_tex(depth_addr, NVN_FORMAT_DEPTH32F, 1280, 720);
    tex_t t_bloom = make_tex(bloom_addr, NVN_FORMAT_R11G11B10F, 640, 360);
    tex_t t_tonemap = make_tex(tonemap_addr, NVN_FORMAT_R11G11B10F, 1280, 720);
    tex_t t_smaa = make_tex(smaa_out_addr, NVN_FORMAT_R11G11B10F, 1280, 720);

    X.cb = (VkCommandBuffer)0x5555;
    X.tex_pool = (dpool_ref){.addr = 0x100000, .count = 16};
    gfx_counters.frames = 100;

    /* ---- Case 1: Split submit within frame 100 ---- */
    /* Submit 1 has 3D scene + bloom + tonemap + SMAA + upscale dispatch, stopped before upscale (or split after SMAA). */
    CmdBuf cb1;
    cmd_init(&cb1);
    p_set_pool pool_p = {.pool = X.tex_pool};
    cmd_push(&cb1, OP_SET_TEX_POOL, &pool_p, sizeof pool_p);
    p_bind_state ds_on = {.kind = 5};
    ds_on.bytes[0] = 1; /* ds.dt = 1 */
    cmd_push(&cb1, OP_BIND_STATE, &ds_on, sizeof ds_on);
    p_set_rt rt_scene = {.n = 1, .color = {&t_scene}, .depth = &t_depth};
    cmd_push(&cb1, OP_SET_RT, &rt_scene, sizeof rt_scene);
    p_draw dr = {.count = 3};
    cmd_push(&cb1, OP_DRAW, &dr, sizeof dr);
    p_bind_state ds_off = {.kind = 5};
    cmd_push(&cb1, OP_BIND_STATE, &ds_off, sizeof ds_off);
    p_set_rt rt_bloom = {.n = 1, .color = {&t_bloom}};
    cmd_push(&cb1, OP_SET_RT, &rt_bloom, sizeof rt_bloom);
    p_set_rt rt_smaa = {.n = 1, .color = {&t_smaa}};
    cmd_push(&cb1, OP_SET_RT, &rt_smaa, sizeof rt_smaa);
    p_bind_handles b_tex = {.stage = GFX_STAGE_CS, .first = 0, .n = 1, .h = {5}};
    cmd_push(&cb1, OP_BIND_TEX, &b_tex, sizeof b_tex);
    p_bind_handles b_img = {.stage = GFX_STAGE_CS, .first = 1, .n = 1, .h = {6}};
    cmd_push(&cb1, OP_BIND_IMG, &b_img, sizeof b_img);
    p_dispatch dp = {.x = 16, .y = 16, .z = 1};
    cmd_push(&cb1, OP_DISPATCH, &dp, sizeof dp);
    uint64_t h1 = cmd_finish(&cb1);

    pre_dlss_scan(&X, &h1, 1);
    CHECK(vk_exec_pre_tonemap_armed() == 1);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_PRE);

    /* Walk submit 1 up through rt_bloom (fires pre_dlss_on_set_rt) and rt_smaa (writes SMAA sidecar). */
    set_rt(&X, &rt_scene);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_PRE);
    set_rt(&X, &rt_bloom);
    CHECK(dlss_pre_tonemap_calls == 1);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_POST);
    const VkPreTonemapInfo *pre = vk_exec_pre_tonemap(&X);
    CHECK(pre->active == 1);
    CHECK(pre->frame == 100);
    /* Simulate bloom & SMAA sidecar writes in submit 1. */
    VkSidecarKey smaa_key = {
        .guest_image = g_tex[4].pub.image,
        .addr = smaa_out_addr,
        .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
        .in_w = 1280,
        .in_h = 720,
        .out_w = 1920,
        .out_h = 1080,
        .levels = 1,
        .layers = 1,
        .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
    };
    VkTexImage smaa_sc;
    CHECK(vk_sidecar_acquire(&smaa_key, &smaa_sc) == 1);
    vk_sidecar_mark_post(smaa_sc.image, pre->post_epoch, g_tex[4].pub.guest_gen);

    /* Submit 2 in the SAME frame 100 starts with tonemap (r11g11b10f + leftover depth, ds.dt=0) + upscale + UI! */
    CmdBuf cb2;
    cmd_init(&cb2);
    cmd_push(&cb2, OP_BIND_STATE, &ds_off, sizeof ds_off);
    p_set_rt rt_tm = {.n = 1, .color = {&t_tonemap}, .depth = &t_depth};
    cmd_push(&cb2, OP_SET_RT, &rt_tm, sizeof rt_tm);
    cmd_push(&cb2, OP_DRAW, &dr, sizeof dr);
    cmd_push(&cb2, OP_BIND_TEX, &b_tex, sizeof b_tex);
    cmd_push(&cb2, OP_BIND_IMG, &b_img, sizeof b_img);
    cmd_push(&cb2, OP_DISPATCH, &dp, sizeof dp);
    uint64_t h2 = cmd_finish(&cb2);

    X.pipe.ds.dt = 0;
    pre_dlss_scan(&X, &h2, 1);
    /* Must NOT clobber active pre_pt or upscale_stage, and must NOT false-arm on tonemap! */
    CHECK(vk_exec_pre_tonemap_armed() == 0);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_POST);
    pre = vk_exec_pre_tonemap(&X);
    CHECK(pre->active == 1);

    /* Later submit consumes sidecar written by earlier submit. */
    VkTexImage found_sc;
    CHECK(vk_sidecar_find_post(&g_tex[4].pub, pre->post_epoch, pre->in_w, pre->in_h, pre->out_w, pre->out_h,
                               &found_sc) == 1);
    CHECK(found_sc.image == smaa_sc.image);

    /* Simulate transition to UI stage after upscale, then Submit 3 in the same frame preserves UI stage. */
    X.upscale_stage = VK_UPSCALE_STAGE_UI;
    vk_exec_pre_tonemap_note_ui();
    CmdBuf cb3;
    cmd_init(&cb3);
    p_set_rt rt_ui = {.n = 1, .color = {&t_tonemap}};
    cmd_push(&cb3, OP_SET_RT, &rt_ui, sizeof rt_ui);
    uint64_t h3 = cmd_finish(&cb3);
    pre_dlss_scan(&X, &h3, 1);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_UI);
    CHECK(vk_exec_pre_tonemap(&X)->active == 1);

    /* ---- Case 2: Frame counter advances (present) -> resets pre_pt and stage ---- */
    gfx_counters.frames = 101;
    pre_dlss_scan(&X, &h3, 1);
    CHECK(vk_exec_pre_tonemap(&X)->active == 0);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_PRE);

    /* ---- Case 3: New armed scene pass within the same frame resets old pre_pt ---- */
    pre_dlss_scan(&X, &h1, 1);
    CHECK(vk_exec_pre_tonemap_armed() == 1);
    set_rt(&X, &rt_scene);
    set_rt(&X, &rt_bloom);
    CHECK(dlss_pre_tonemap_calls == 2);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_POST);
    uint64_t old_epoch = vk_exec_pre_tonemap(&X)->post_epoch;
    /* Without advancing gfx_counters.frames (abandoned frame), submit a new armed scene pass. */
    pre_dlss_scan(&X, &h1, 1);
    CHECK(vk_exec_pre_tonemap_armed() == 1);
    CHECK(vk_exec_pre_tonemap(&X)->active == 0);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_PRE);
    set_rt(&X, &rt_scene);
    set_rt(&X, &rt_bloom);
    CHECK(dlss_pre_tonemap_calls == 3);
    CHECK(vk_exec_pre_tonemap(&X)->active == 1);
    CHECK(vk_exec_pre_tonemap(&X)->post_epoch != old_epoch);

    /* ---- Case 4: Abandoned frame with finalized/recreated guest texture ---- */
    pre = vk_exec_pre_tonemap(&X);
    CHECK(vk_sidecar_acquire(&smaa_key, &smaa_sc) == 1);
    vk_sidecar_mark_post(smaa_sc.image, pre->post_epoch, g_tex[4].pub.guest_gen);
    CHECK(vk_sidecar_find_post(&g_tex[4].pub, pre->post_epoch, pre->in_w, pre->in_h, pre->out_w, pre->out_h,
                               &found_sc) == 1);
    /* Finalize + recreate SMAA texture (guest_gen bumps): stale sidecar mapping must NOT match. */
    g_tex[4].pub.guest_gen++;
    CHECK(vk_sidecar_find_post(&g_tex[4].pub, pre->post_epoch, pre->in_w, pre->in_h, pre->out_w, pre->out_h,
                               &found_sc) == 0);
    /* Finalize scene texture (guest_gen bumps / released): next unarmed submit invalidates pre_pt. */
    g_tex[0].released = 1;
    g_tex[0].pub.guest_gen++;
    pre_dlss_scan(&X, &h3, 1);
    CHECK(vk_exec_pre_tonemap(&X)->active == 0);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_PRE);

    /* ---- Case 5: Swapchain / device teardown invalidates pre_pt immediately ---- */
    tex_register_mock(1, (VkImage)(uintptr_t)0x1001, scene_addr, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1280, 720);
    pre_dlss_scan(&X, &h1, 1);
    set_rt(&X, &rt_scene);
    set_rt(&X, &rt_bloom);
    CHECK(vk_exec_pre_tonemap(&X)->active == 1);
    vk_sidecar_invalidate();
    CHECK(vk_exec_pre_tonemap(&X)->active == 0);
    pre_dlss_scan(&X, &h3, 1);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_PRE);

    /* ---- Case 6: Active scene VkImage destroyed invalidates pre_pt ---- */
    pre_dlss_scan(&X, &h1, 1);
    set_rt(&X, &rt_scene);
    set_rt(&X, &rt_bloom);
    CHECK(vk_exec_pre_tonemap(&X)->active == 1);
    vk_sidecar_image_gone(g_tex[0].pub.image);
    CHECK(vk_exec_pre_tonemap(&X)->active == 0);

    /* ---- Case 7: ds.dt seeding across submit boundaries without re-emitting OP_BIND_STATE kind 5 ---- */
    CmdBuf cb_nods_scene;
    cmd_init(&cb_nods_scene);
    cmd_push(&cb_nods_scene, OP_SET_RT, &rt_scene, sizeof rt_scene);
    cmd_push(&cb_nods_scene, OP_DRAW, &dr, sizeof dr);
    cmd_push(&cb_nods_scene, OP_SET_RT, &rt_bloom, sizeof rt_bloom);
    cmd_push(&cb_nods_scene, OP_SET_RT, &rt_smaa, sizeof rt_smaa);
    cmd_push(&cb_nods_scene, OP_BIND_TEX, &b_tex, sizeof b_tex);
    cmd_push(&cb_nods_scene, OP_BIND_IMG, &b_img, sizeof b_img);
    cmd_push(&cb_nods_scene, OP_DISPATCH, &dp, sizeof dp);
    uint64_t h_nods_scene = cmd_finish(&cb_nods_scene);

    X.pipe.ds.dt = 1;
    pre_dlss_scan(&X, &h_nods_scene, 1);
    CHECK(vk_exec_pre_tonemap_armed() == 1);
    set_rt(&X, &rt_scene);
    set_rt(&X, &rt_bloom);
    CHECK(vk_exec_pre_tonemap(&X)->active == 1);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_POST);

    /* Next submit omits OP_BIND_STATE kind 5 after ds.dt=0; leftover depth on tonemap must not false-arm. */
    CmdBuf cb_nods_tm;
    cmd_init(&cb_nods_tm);
    cmd_push(&cb_nods_tm, OP_SET_RT, &rt_tm, sizeof rt_tm);
    cmd_push(&cb_nods_tm, OP_DRAW, &dr, sizeof dr);
    cmd_push(&cb_nods_tm, OP_BIND_TEX, &b_tex, sizeof b_tex);
    cmd_push(&cb_nods_tm, OP_BIND_IMG, &b_img, sizeof b_img);
    cmd_push(&cb_nods_tm, OP_DISPATCH, &dp, sizeof dp);
    uint64_t h_nods_tm = cmd_finish(&cb_nods_tm);

    X.pipe.ds.dt = 0;
    pre_dlss_scan(&X, &h_nods_tm, 1);
    CHECK(vk_exec_pre_tonemap_armed() == 0);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_POST);
    CHECK(vk_exec_pre_tonemap(&X)->active == 1);

    /* ---- Case 8: Same-frame UI stage short-circuits before walking or locking ---- */
    gfx_counters.frames++;
    pre_dlss_scan(&X, &h1, 1);
    set_rt(&X, &rt_scene);
    set_rt(&X, &rt_bloom);
    CHECK(vk_exec_pre_tonemap(&X)->active == 1);
    X.upscale_stage = VK_UPSCALE_STAGE_UI;
    uint64_t prev_ui_cont = pre_pt_stats.ui_continuations;
    tex_lock_calls = 0;
    pre_dlss_scan(&X, &h_nods_scene, 1);
    CHECK(tex_lock_calls == 0);
    CHECK(vk_exec_pre_tonemap_armed() == 0);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_UI);
    CHECK(pre_pt_stats.ui_continuations == prev_ui_cont + 1);

    /* ---- Case 9: Program precondition filter and single batched tex_lock ---- */
    gfx_counters.frames++;
    prog_t prog_bad = {.serial = 101}, prog_good = {.serial = 102};
    g_reject_cs_prog = &prog_bad;
    p_bind_program bp_bad = {.prog = &prog_bad, .stages = NVN_SHADER_STAGE_COMPUTE_BIT};
    p_bind_program bp_good = {.prog = &prog_good, .stages = NVN_SHADER_STAGE_COMPUTE_BIT};
    p_bind_handles b_tex_nonup = {.stage = GFX_STAGE_CS, .first = 0, .n = 1, .h = {2}};
    p_bind_handles b_img_nonup = {.stage = GFX_STAGE_CS, .first = 1, .n = 1, .h = {2}};

    CmdBuf cb_bad_only;
    cmd_init(&cb_bad_only);
    cmd_push(&cb_bad_only, OP_BIND_STATE, &ds_on, sizeof ds_on);
    cmd_push(&cb_bad_only, OP_SET_RT, &rt_scene, sizeof rt_scene);
    cmd_push(&cb_bad_only, OP_DRAW, &dr, sizeof dr);
    cmd_push(&cb_bad_only, OP_SET_RT, &rt_smaa, sizeof rt_smaa);
    cmd_push(&cb_bad_only, OP_BIND_PROGRAM, &bp_bad, sizeof bp_bad);
    cmd_push(&cb_bad_only, OP_BIND_TEX, &b_tex, sizeof b_tex);
    cmd_push(&cb_bad_only, OP_BIND_IMG, &b_img, sizeof b_img);
    cmd_push(&cb_bad_only, OP_DISPATCH, &dp, sizeof dp);
    uint64_t h_bad_only = cmd_finish(&cb_bad_only);

    tex_lock_calls = 0;
    pre_dlss_scan(&X, &h_bad_only, 1);
    CHECK(tex_lock_calls == 0);
    CHECK(vk_exec_pre_tonemap_armed() == 0);

    CmdBuf cb_batched;
    cmd_init(&cb_batched);
    cmd_push(&cb_batched, OP_BIND_STATE, &ds_on, sizeof ds_on);
    cmd_push(&cb_batched, OP_SET_RT, &rt_scene, sizeof rt_scene);
    cmd_push(&cb_batched, OP_DRAW, &dr, sizeof dr);
    cmd_push(&cb_batched, OP_SET_RT, &rt_smaa, sizeof rt_smaa);
    cmd_push(&cb_batched, OP_BIND_PROGRAM, &bp_bad, sizeof bp_bad);
    cmd_push(&cb_batched, OP_BIND_TEX, &b_tex, sizeof b_tex);
    cmd_push(&cb_batched, OP_BIND_IMG, &b_img, sizeof b_img);
    cmd_push(&cb_batched, OP_DISPATCH, &dp, sizeof dp);
    cmd_push(&cb_batched, OP_BIND_PROGRAM, &bp_good, sizeof bp_good);
    cmd_push(&cb_batched, OP_BIND_TEX, &b_tex_nonup, sizeof b_tex_nonup);
    cmd_push(&cb_batched, OP_BIND_IMG, &b_img_nonup, sizeof b_img_nonup);
    cmd_push(&cb_batched, OP_DISPATCH, &dp, sizeof dp);
    cmd_push(&cb_batched, OP_BIND_TEX, &b_tex, sizeof b_tex);
    cmd_push(&cb_batched, OP_BIND_IMG, &b_img, sizeof b_img);
    cmd_push(&cb_batched, OP_DISPATCH, &dp, sizeof dp);
    uint64_t h_batched = cmd_finish(&cb_batched);

    tex_lock_calls = 0;
    pre_dlss_scan(&X, &h_batched, 1);
    CHECK(tex_lock_calls == 1);
    CHECK(vk_exec_pre_tonemap_armed() == 1);
    X.prog = NULL;
    g_reject_cs_prog = NULL;

    /* ---- Case 10: Handles lacking NVN_SCAN_DISPATCH skip walk and locks ---- */
    g_mock_scan_flags_override = NVN_SCAN_RT | NVN_SCAN_DRAW;
    tex_lock_calls = 0;
    pre_dlss_scan(&X, &h_batched, 1);
    CHECK(tex_lock_calls == 0);
    CHECK(vk_exec_pre_tonemap_armed() == 0);
    g_mock_scan_flags_override = 0;

    /* ---- Case 11: ScanCand cands[64] overflow flushes mid-walk and still resolves #66 ---- */
    CmdBuf cb_overflow;
    cmd_init(&cb_overflow);
    cmd_push(&cb_overflow, OP_BIND_STATE, &ds_on, sizeof ds_on);
    cmd_push(&cb_overflow, OP_SET_RT, &rt_scene, sizeof rt_scene);
    cmd_push(&cb_overflow, OP_DRAW, &dr, sizeof dr);
    cmd_push(&cb_overflow, OP_SET_RT, &rt_smaa, sizeof rt_smaa);
    cmd_push(&cb_overflow, OP_BIND_TEX, &b_tex_nonup, sizeof b_tex_nonup);
    cmd_push(&cb_overflow, OP_BIND_IMG, &b_img_nonup, sizeof b_img_nonup);
    for (int i = 0; i < 65; i++) cmd_push(&cb_overflow, OP_DISPATCH, &dp, sizeof dp);
    cmd_push(&cb_overflow, OP_BIND_TEX, &b_tex, sizeof b_tex);
    cmd_push(&cb_overflow, OP_BIND_IMG, &b_img, sizeof b_img);
    cmd_push(&cb_overflow, OP_DISPATCH, &dp, sizeof dp);
    uint64_t h_overflow = cmd_finish(&cb_overflow);

    tex_lock_calls = 0;
    pre_dlss_scan(&X, &h_overflow, 1);
    CHECK(tex_lock_calls == 2);
    CHECK(vk_exec_pre_tonemap_armed() == 1);

    /* ---- Case 12: Default path (dlss_pre_tonemap=0) exits before perf timing and scan flags ---- */
    set_rt(&X, &rt_scene);
    set_rt(&X, &rt_bloom);
    CHECK(vk_exec_pre_tonemap(&X)->active == 1);
    g_mock_pre_tonemap = 0;
    g_cfg_ver++;
    /* First call after disable resets active pre_pt cleanly. */
    pre_dlss_scan(&X, &h_batched, 1);
    CHECK(vk_exec_pre_tonemap(&X)->active == 0);
    CHECK(vk_exec_pre_tonemap_armed() == 0);
    CHECK(X.upscale_stage == VK_UPSCALE_STAGE_PRE);
    /* Subsequent submits return immediately without touching perf_ph_begin_cpu, nvn_handle_scan_flags, or tex_lock. */
    perf_begin_calls = 0;
    g_scan_flags_calls = 0;
    tex_lock_calls = 0;
    pre_dlss_scan(&X, &h_batched, 1);
    CHECK(perf_begin_calls == 0);
    CHECK(g_scan_flags_calls == 0);
    CHECK(tex_lock_calls == 0);
    g_mock_pre_tonemap = 1;
    g_cfg_ver++;

    vk_sidecar_release();
    printf("dlss_pre_tonemap_split_test: all checks passed (dlss_calls=%d, defer_img=%d)\n",
           dlss_pre_tonemap_calls, defer_img_calls);
    return 0;
}
