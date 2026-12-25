// Frame generation (DKB_FRAME_GEN = auto, 2x to 8x; off by default, experimental): frames made between each two of the
// game's, from their motion. A C rewrite of Hookshot's gpu/vk/vk_framegen.cpp (https://github.com/NotRexed/Hookshot @
// fab8cb37641714bd839ae83c2a7bc582bedc4d70, GPL-3.0; Auto, the multipliers above 2x, the sets and the display thread from
// https://git.notrexed.dev/Hookshot/Hookshot @ 7191250b7b0f8a4becd79ee086229a2620872fc7) with its shaders
// runtime/shaders/fg_*.comp:
//   1. the crop of the window texture is copied into a history image (RGBA8; A2B10G10R10 for the game's own HDR
//      picture: the game draws over its texture next frame) and reduced to quarter-size luma;
//   2. block matching of the luma against the frame before: a vector per 16x16 pixels within +-32 pixels, then a 3x3 median;
//   3. a frame at each time t between the two blends the last frame moved back and the new one forward along the vectors.
//
// 2x: one made frame at t = 0.5, shown first, then the game's own frame half an interval later. The present thread
// (vk_backend.c present_main) calls vk_fg_record with the game's texture before its blit (it returns 1), then vk_fg_show
// in place of the blit: the made frame goes through vk_present_image, the history copy of the game's frame through
// vk_present_blit, and its flip waits until half an interval after the made one. With frame_gen_by = fsr3
// (DKB_FRAME_GEN_BY) the made frame comes from AMD FSR 3.1's frame interpolation instead of steps 2 and 3
// (vk_fsr3fi.c), over the depth and motion of the frame's temporal upscaler (vk_fg_record's fi); a frame it cannot
// make gets the built-in one. AMD's passes are also given the game's frames without their HUD, so the HUD is not moved
// with the scene: the upscaler's output is copied before the game draws its HUD into it (vk_fsr3fi_note_picture), and
// shaders/fg_hudless.comp makes from that copy the frame as the window texture would hold it without the HUD. With
// frame_gen_by = dlss, NVIDIA DLSS Frame Generation makes the 2x frame from the same inputs, on a D3D12 device of its
// own (vk_dlssg.cpp); the frame's command buffer then goes out through vk_dlssg_submit, which copies the made frame
// in after the D3D12 work.
//
// Auto and 3x to 8x (vk_fg_record returns 2), two threads as in Hookshot. A fixed multiplier m gives each game frame as
// many frames as the display can show, m at most (fg_pace_fixed_frames): the made ones at t = k / n, then the game's own.
// Auto gives each of the display's refreshes between two game frames a frame made at its place between them
// (fg_pace_auto_slots), shown one game frame time later at its refresh's time; a refresh next to a game frame shows that
// frame itself. The present thread makes the game frame's set (the made frames and a copy of the game's own, so the history
// can move on) into one of three sets, submits it, and queues it. It waits only when all three sets are still being shown,
// which holds the game back as Hookshot's sets do. The display thread (display_main) takes the sets in order and shows each
// frame through vk_present_image on an even line: the game's frame time over the set's frames apart, never more than one
// game frame behind what the game handed over, a line that fell behind starting again from now (fg_pace_show_due); a made
// frame is left out when the next set is already waiting.
//
// Every frame goes through the whole present chain (colour, FSR, SMAA, HDR, overlay), so the overlay is never
// interpolated. The game's texture is read only by the command buffer vk_fg_record submits, and the swapchain is touched
// only through vk_present_image and vk_present_flip (and, from the display thread, under the present lock).
//
// The game's own HDR picture (hdr_native = 1, ov_gfx.c hdr_native_on) is Rec. 2020 PQ code values in an A2B10G10R10
// window texture. Its frames are made in the same way, in A2B10G10R10 history, made-frame and set images, so the
// picture keeps its 10 bits and vk_present_image shows each frame as the game's own HDR picture. The blend works on the
// code values, as it does on sRGB's: PQ is, like sRGB, a perceptual coding. The comparisons in the luma and
// synthesis passes (block matching's cost, what counts as moved or agreeing) take each value to the SDR picture's
// scale first, the sRGB code of its light over paper white (hdr_game_nits), so their thresholds mean what they do in
// SDR. The lifted SDR picture (hdr = 1 without hdr_native) needs nothing of this: the window texture is the SDR
// picture, and the HDR pass runs on every frame shown.
//
// Any failure turns the pass off for the session with one log line, and the present goes on as without it.
#include "stereo.h"
#include "vk.h"
#include "vk_dlssg.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "fg_flow_spv.h"
#include "fg_hudless_spv.h"
#include "fg_luma_spv.h"
#include "fg_median_spv.h"
#include "fg_pace.h"
#include "fg_hudless.h"
#include "fsr4fi_plan.h"
#include "fg_synth_spv.h"
#include "flight.h"
#include "host.h"
#include "platform/platform.h"
#include "sysinfo.h"   // sysinfo_log_folder: where DKB_FG_DUMP writes
#include "ui/menu.h"   // gfx_window_present_mode

#define HIST_FMT VK_FORMAT_R8G8B8A8_UNORM
#define HIST_FMT_PQ VK_FORMAT_A2B10G10R10_UNORM_PACK32   // the game's own HDR picture
#define SETS 3   // one shown, one waiting its place on the line, one being made: the display thread never holds the game back

typedef struct {
    VkImage img;
    VmaAllocation alloc;
    VkImageView view;
} Image;

// A compute pipeline over `samplers` combined image samplers (bindings 0..) and one storage image (the next binding),
// pushed with push descriptors, and `push` bytes of push constants.
typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    uint32_t samplers;
} Pipe;

// One game frame's frames, in the order shown (Auto and 3x to 8x): frame[k] is a made frame or a copy of the game's own
// (game[k]).
typedef struct {
    Image frame[FG_MAX_MULT];   // frame[0..S.frames) exist: the most a game frame may be given in this mode
    int n, timed;               // the frames shown; timed (Auto): each at due[k], else on the display thread's line
    int game[FG_MAX_MULT];
    int64_t due[FG_MAX_MULT];
    uint32_t w, h;
    VkFormat fmt;               // the images' format (HIST_FMT or HIST_FMT_PQ), which vk_present_image shows them as
    uint64_t frame_no;          // the game frame for the thumbnails and the dump, 0 none
    uint64_t antilag;           // the game frame's AMD Anti-Lag 2 index (vk_antilag.c), 0 none
    int busy;                   // made and not yet all shown (D.mu)
} Set;

// The most parts a frame of the FSR 4 passes is submitted in: about 1.4 ms of GPU time each, which is then the longest
// the game's own submissions wait behind them.
enum { FG_PARTS = 8 };

static struct {
    int tried, dead, said;   // said: bits of the reasons already logged (SAY_*)
    PFN_vkCmdPushDescriptorSetKHR push;
    Pipe luma, flow, median, synth, hudless;
    VkSampler nearest, linear;
    VkCommandPool pool;
    VkCommandBuffer cb;
    VkFence fence;   // of the command buffer submitted last: cb, or the last submitted one of part_cb
    // A frame of the FSR 4 passes goes out in parts (fsr4fi_plan.h, "a frame's operations in parts"): cb holds the
    // first, part_cb the others, recorded with it and submitted one by one by finish_parts. parts: how many of
    // part_cb are recorded and not yet submitted. slow: the made frame of the last job takes long on the GPU, so
    // vk_fg_show waits for it before it presents it.
    VkCommandBuffer part_cb[FG_PARTS - 1];
    int parts, slow;
    Image hist[2], luma_img[2], flow_img[2], made;   // made: the 2x frame
    // The frame without the game's HUD, for AMD FSR 3.1's interpolation (shaders/fg_hudless.comp), beside the history
    // image of the same index; hudless_ok: made for the frame that history image holds. Made at their first use.
    Image hudless_img[2];
    int hudless_ok[2];
    Set sets[SETS];
    int frames;           // 0: the 2x path (made); else the images of each set: Auto's cap, or the multiplier
    int next_set;         // the set the next record fills
    int64_t slot_next;    // Auto: the display's next refresh to be given a frame (fg_pace_auto_slots)
    int said_n;           // the frames a game frame got at the last "asked, made" log line; 0 = none yet
    uint64_t said_at;
    uint32_t w, h;        // the crop size the images were made for; 0 = none
    VkFormat img_fmt;     // the history and made-frame images' format (HIST_FMT or HIST_FMT_PQ)
    int pq_ok;            // HIST_FMT_PQ's features: 0 not looked at yet, 1 enough, -1 not
    VkFormat fmt_ok;      // the last window texture format found to have BLIT_SRC
    VkFormat fmt_bad;     // the last one found without it
    int cur;              // the history image the next frame is copied into; the other holds the frame before
    int shown;            // the history image holding the newest frame (what vk_fg_show presents as the real one)
    int have_prev, fresh;
    uint64_t last_at;     // when the previous job reached vk_fg_record; 0 = none
    int64_t interval;     // the game's frame interval, fg_pace_interval
    // the 5 s log
    uint64_t t0, real, made_n, by_fsr, by_fsr4, by_dlss, no_inputs, hudless_used, no_hist, hitch, over, crop, cut, owed, late,
        set_waits;
} S;
// S and the images are touched by vk_fg_record (the present thread) and vk_fg_release (the exit, under vk_present.c's g_pl
// first: that order everywhere), so each holds this lock for its whole run; vk_fg_show copies what it needs and presents
// without it. The display thread reads a set only between its queueing and its busy flag going down, and takes neither
// this lock nor S.
static PlatMutex fgl = PLAT_MUTEX_INIT;
// The one flip vk_fg_show may owe (fg_pace.h FgOwed). The present thread sets, reads and takes it without a lock;
// vk_fg_release, on the exiting thread, clears it under the present lock and fgl. The two can overlap: the present
// thread lowers `busy` before vk_fg_show (vk_backend.c present_main), so vk_present_drain can return and the release
// run while vk_fg_show is still pacing. Either result is harmless, because owing a flip only ever leads to
// vk_present_flip, and vk_present.c flip_locked presents nothing unless g_flip_on is set and the window is not
// exiting, both read under the present lock: the release clears g_flip_on, so a flip owed across it finds nothing to
// present, and one the release cleared belonged to a swapchain that goes away unpresented.
static FgOwed g_owed;
// Parts of the FSR 4 passes were dropped unsubmitted (free_images): a DKB_FG_DUMP copy recorded behind them never ran.
static int g_parts_dropped;
enum { SAY_HDR = 1, SAY_MODE = 2, SAY_GAME = 4, SAY_FMT = 8, SAY_BLIT = 16, SAY_NOFI = 64, SAY_NOT2X = 128,
       SAY_PQ = 256 };

// The display thread's queue: the sets made and not yet taken, in order (D.mu, signalled on D.cv). dead is set by
// vk_fg_release under the present lock, and the display thread reads it under that lock before each present, so it
// never presents an image the release freed; nothing waits on the display thread once it is set.
static struct {
    PlatMutex mu;
    PlatCond cv;
    int jobs[SETS], at_head, count;
    int64_t job_at[SETS];
    int started, dead;
    uint64_t gen;   // bumped by vk_fg_release (D.mu): a set made before it is not presented after it
} D = {.mu = PLAT_MUTEX_INIT, .cv = PLAT_COND_INIT};

static void say(int bit, const char *msg, int arg) {
    if (S.said & bit) return;
    S.said |= bit;
    rt_log(msg, arg);
}

// Waits until the display thread has shown every set it was given (or the release ended it). Before the sets' images
// are freed or remade, and before the present thread presents a frame of its own again.
static void display_idle(void) {
    plat_mutex_lock(&D.mu);
    for (;;) {
        int busy = D.count;
        for (int i = 0; i < SETS; i++) busy |= S.sets[i].busy;
        if (!busy || D.dead || !D.started) break;
        plat_cond_wait_ms(&D.cv, &D.mu, 100);
    }
    plat_mutex_unlock(&D.mu);
}

static VkResult make_pipe(VkCtx *c, Pipe *p, const uint32_t *code, size_t size, uint32_t samplers, uint32_t push) {
    VkDescriptorSetLayoutBinding b[4];
    for (uint32_t i = 0; i <= samplers; i++)
        b[i] = (VkDescriptorSetLayoutBinding){.binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                              .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    b[samplers].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = samplers + 1, .pBindings = b};
    VkResult r = vkCreateDescriptorSetLayout(c->device, &dci, NULL, &p->dsl);
    if (r != VK_SUCCESS) return r;
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &p->dsl, .pushConstantRangeCount = push ? 1 : 0, .pPushConstantRanges = &pr};
    if ((r = vkCreatePipelineLayout(c->device, &li, NULL, &p->layout)) != VK_SUCCESS) return r;
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
    VkShaderModule m = VK_NULL_HANDLE;
    if ((r = vkCreateShaderModule(c->device, &mi, NULL, &m)) != VK_SUCCESS) return r;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = p->layout};
    r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &p->pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    p->samplers = samplers;
    return r;
}

static void free_pipe(VkCtx *c, Pipe *p) {
    if (p->pipe) vkDestroyPipeline(c->device, p->pipe, NULL);
    if (p->layout) vkDestroyPipelineLayout(c->device, p->layout, NULL);
    if (p->dsl) vkDestroyDescriptorSetLayout(c->device, p->dsl, NULL);
    memset(p, 0, sizeof *p);
}

static void free_image(VkCtx *c, Image *i) {
    if (i->view) vkDestroyImageView(c->device, i->view, NULL);
    if (i->img) vmaDestroyImage(c->vma, i->img, i->alloc);
    memset(i, 0, sizeof *i);
}

static int make_image(VkCtx *c, Image *i, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage) {
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
                            .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ci, &ai, &i->img, &i->alloc, NULL) != VK_SUCCESS) {
        i->img = VK_NULL_HANDLE;
        return 0;
    }
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i->img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &i->view) != VK_SUCCESS) {
        i->view = VK_NULL_HANDLE;
        free_image(c, i);
        return 0;
    }
    return 1;
}

static void free_images(VkCtx *c) {
    // Parts not submitted name these images. The caller has the device idle; they are dropped, and the passes, whose
    // history is then half written, start again.
    if (S.parts) vk_fsr4fi_restart(), g_parts_dropped = 1;
    S.parts = 0, S.slow = 0;
    for (int i = 0; i < 2; i++) free_image(c, &S.hist[i]), free_image(c, &S.luma_img[i]), free_image(c, &S.flow_img[i]);
    free_image(c, &S.made);
    free_image(c, &S.hudless_img[0]), free_image(c, &S.hudless_img[1]);
    S.hudless_ok[0] = S.hudless_ok[1] = 0;
    for (int s = 0; s < SETS; s++)
        for (int i = 0; i < FG_MAX_MULT; i++) free_image(c, &S.sets[s].frame[i]);
    S.w = S.h = 0;
    S.frames = 0;
    S.have_prev = 0;
}

// Everything the pass made, for the session's end or a failed set-up. The device is idle or nothing was submitted.
static void free_all(VkCtx *c) {
    free_images(c);
    free_pipe(c, &S.luma), free_pipe(c, &S.flow), free_pipe(c, &S.median), free_pipe(c, &S.synth),
        free_pipe(c, &S.hudless);
    if (S.nearest) vkDestroySampler(c->device, S.nearest, NULL);
    if (S.linear) vkDestroySampler(c->device, S.linear, NULL);
    if (S.fence) vkDestroyFence(c->device, S.fence, NULL);
    if (S.pool) vkDestroyCommandPool(c->device, S.pool, NULL);   // frees the command buffer
    S.nearest = S.linear = VK_NULL_HANDLE, S.fence = VK_NULL_HANDLE, S.pool = VK_NULL_HANDLE, S.cb = VK_NULL_HANDLE;
}

static int fail(VkCtx *c, const char *what) {
    rt_log("fg: %s: off", what);
    S.dead = 1;
    display_idle();    // the sets already queued go out first
    vk_queue_lock();   // an earlier present may still read the images
    vkDeviceWaitIdle(c->device);
    vk_queue_unlock();
    free_all(c);
    return 0;
}

static int init(VkCtx *c) {
    S.tried = 1;
    S.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!S.push) return fail(c, "no push descriptors");
    // storage and sampled use of what the passes make, with linear filtering where the linear sampler reads
    const struct { VkFormat f; VkFormatFeatureFlags need; } fmts[] = {
        {VK_FORMAT_R16_SFLOAT, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT},
        {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT},
        {HIST_FMT, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                       VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                       VK_FORMAT_FEATURE_BLIT_DST_BIT},
    };
    for (size_t i = 0; i < sizeof fmts / sizeof *fmts; i++) {
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(c->phys, fmts[i].f, &fp);
        if ((fp.optimalTilingFeatures & fmts[i].need) != fmts[i].need) {
            char msg[96];
            snprintf(msg, sizeof msg, "format %d lacks storage, sampled or blit support", (int)fmts[i].f);
            return fail(c, msg);
        }
    }
    const struct { Pipe *p; const char *name; const uint32_t *code; size_t size; uint32_t samplers, push; } pipes[] = {
        {&S.luma, "luma", fg_luma_spv, sizeof fg_luma_spv, 1, 8},
        {&S.flow, "flow", fg_flow_spv, sizeof fg_flow_spv, 2, 0},
        {&S.median, "median", fg_median_spv, sizeof fg_median_spv, 1, 0},
        {&S.synth, "synth", fg_synth_spv, sizeof fg_synth_spv, 3, 12},
        {&S.hudless, "hudless", fg_hudless_spv, sizeof fg_hudless_spv, 2, 64},
    };
    for (size_t i = 0; i < sizeof pipes / sizeof *pipes; i++) {
        VkResult r = make_pipe(c, pipes[i].p, pipes[i].code, pipes[i].size, pipes[i].samplers, pipes[i].push);
        if (r != VK_SUCCESS) {
            char msg[64];
            snprintf(msg, sizeof msg, "pipeline %s not made (%d): off for this session", pipes[i].name, (int)r);
            rt_log("fg: %s", msg);
            S.dead = 1;
            free_all(c);
            return 0;
        }
    }
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0.25f};
    VkSamplerCreateInfo li = si;
    li.magFilter = li.minFilter = VK_FILTER_LINEAR;
    VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                  .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = c->gfx_family};
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
    VkResult r = vkCreateSampler(c->device, &si, NULL, &S.nearest);
    if (r == VK_SUCCESS) r = vkCreateSampler(c->device, &li, NULL, &S.linear);
    if (r == VK_SUCCESS) r = vkCreateCommandPool(c->device, &pi, NULL, &S.pool);
    if (r == VK_SUCCESS) {
        VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = S.pool,
                                          .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
        r = vkAllocateCommandBuffers(c->device, &ai, &S.cb);
        ai.commandBufferCount = FG_PARTS - 1;
        if (r == VK_SUCCESS) r = vkAllocateCommandBuffers(c->device, &ai, S.part_cb);
    }
    if (r == VK_SUCCESS) r = vkCreateFence(c->device, &fi, NULL, &S.fence);
    if (r != VK_SUCCESS) {
        char msg[64];
        snprintf(msg, sizeof msg, "set-up failed (%d)", (int)r);
        return fail(c, msg);
    }
    return 1;
}

// DKB_FRAME_GEN: 0 off, 1 Auto, 2 to FG_MAX_MULT the fixed multiplier. Another value is off.
// Off with stereoscopic 3D: a made frame would need both eyes' pictures.
static int fg_mode(void) {
    if (stereo_on() || stereo_wanted() != STEREO_OFF) return 0;
    const char *v = cfg_value("DKB_FRAME_GEN");
    if (!strcmp(v, "auto")) return 1;
    if (v[0] >= '2' && v[0] <= '0' + FG_MAX_MULT && v[1] == 'x' && !v[2]) return v[0] - '0';
    return 0;
}

int vk_fg_mode(void) { return fg_mode(); }

// Images for a w x h crop in format f (HIST_FMT, or HIST_FMT_PQ for the game's own HDR picture). frames 0 is the 2x
// path (one made image); otherwise `frames` images in each of the SETS sets. A new size, count or format waits for the
// display thread and the device (the earlier jobs' images may still be read, the sets still shown) and starts the
// history again.
static int ensure_images(VkCtx *c, uint32_t w, uint32_t h, int frames, int mode, VkFormat f) {
    if (S.w == w && S.h == h && S.frames == frames && S.img_fmt == f) return 1;
    if (S.w) {   // the first allocation has nothing to wait for
        display_idle();
        vk_queue_lock();   // vkDeviceWaitIdle needs every queue left alone
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
    }
    free_images(c);
    uint32_t qw = (w + 3) / 4, qh = (h + 3) / 4, cw = (qw + 3) / 4, ch = (qh + 3) / 4;
    const VkImageUsageFlags work = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    int ok = 1;
    // the 2x frame: written by the synthesis pass or AMD's, or copied in from DLSS Frame Generation's output
    if (!frames)
        ok = make_image(c, &S.made, f, w, h, work | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    // a set's frames are written by the synthesis pass or copied from the history, and blitted to the window
    for (int s = 0; s < SETS && ok; s++)
        for (int i = 0; i < frames && ok; i++)
            ok = make_image(c, &S.sets[s].frame[i], f, w, h,
                            work | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    for (int i = 0; i < 2 && ok; i++)
        ok = make_image(c, &S.hist[i], f, w, h, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
             make_image(c, &S.luma_img[i], VK_FORMAT_R16_SFLOAT, qw, qh, work) &&
             make_image(c, &S.flow_img[i], VK_FORMAT_R16G16B16A16_SFLOAT, cw, ch, work);
    if (!ok) {
        char msg[64];
        snprintf(msg, sizeof msg, "images %ux%u not made", w, h);
        return fail(c, msg);
    }
    S.w = w, S.h = h, S.frames = frames, S.img_fmt = f, S.fresh = 1;
    const char *hist = f == HIST_FMT_PQ ? "RGB10A2 (the game's own HDR picture, PQ)" : "RGBA8";
    if (mode == 1)
        rt_log("fg: frame generation Auto on (experimental): a frame for each of the display's refreshes (%.0f Hz; up to %d "
               "a game frame), made at %ux%u, history %s, %d sets", gfx_window_refresh_hz(), frames, w, h, hist, SETS);
    else if (frames)
        rt_log("fg: frame generation %dx on (experimental): made at %ux%u, history %s, %d sets", mode, w, h, hist,
               SETS);
    else
        rt_log("fg: frame generation 2x on (experimental): made at %ux%u, history %s", w, h, hist);
    return 1;
}

static void full_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 m = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT,
                          .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          .dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m};
    vkCmdPipelineBarrier2(cb, &d);
}

// The first command buffer after (re)allocation moves every image to GENERAL, where they stay.
static void to_general(VkCommandBuffer cb) {
    enum { MOST = 7 + SETS * FG_MAX_MULT };
    const Image *all[MOST] = {&S.hist[0], &S.hist[1], &S.luma_img[0], &S.luma_img[1], &S.flow_img[0], &S.flow_img[1]};
    uint32_t n = 6;
    if (!S.frames) all[n++] = &S.made;
    for (int s = 0; s < SETS; s++)
        for (int i = 0; i < S.frames; i++) all[n++] = &S.sets[s].frame[i];   // only those that exist: a barrier on no image is invalid
    VkImageMemoryBarrier2 b[MOST];
    for (uint32_t i = 0; i < n; i++)
        b[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                       .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                       .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                       .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                       .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                       .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                       .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = all[i]->img,
                                       .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = n, .pImageMemoryBarriers = b};
    vkCmdPipelineBarrier2(cb, &d);
}

// One dispatch over w x h in 8x8 groups: `in` are the sampled inputs (bindings 0..), out the storage image after them.
static void pass(VkCommandBuffer cb, const Pipe *p, const VkDescriptorImageInfo *in, VkImageView out, uint32_t w,
                 uint32_t h, const void *push, uint32_t push_bytes) {
    VkDescriptorImageInfo oi = {VK_NULL_HANDLE, out, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet ws[4];
    for (uint32_t i = 0; i <= p->samplers; i++)
        ws[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i, .descriptorCount = 1,
                                       .descriptorType = i < p->samplers ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                                         : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       .pImageInfo = i < p->samplers ? &in[i] : &oi};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    S.push(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, p->samplers + 1, ws);
    if (push_bytes) vkCmdPushConstants(cb, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    full_barrier(cb);
}

// HIST_FMT_PQ's uses here, looked at once: storage (the synthesis pass writes it), sampled with linear filtering, and
// blits both ways. Vulkan requires none of them of A2B10G10R10 beyond sampling.
static int pq_format_ok(VkCtx *c) {
    if (!S.pq_ok) {
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(c->phys, HIST_FMT_PQ, &fp);
        const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                          VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
        S.pq_ok = (fp.optimalTilingFeatures & need) == need ? 1 : -1;
    }
    return S.pq_ok > 0;
}

// The two images of the frame without its HUD, at the crop size, made at their first use; the command buffer being
// recorded moves them to GENERAL.
static int hudless_images(VkCtx *c, VkCommandBuffer cb) {
    if (S.hudless_img[1].img) return 1;
    for (int i = 0; i < 2; i++)
        if (!make_image(c, &S.hudless_img[i], S.img_fmt, S.w, S.h,   // copied out for DLSS Frame Generation
                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
            free_image(c, &S.hudless_img[0]), free_image(c, &S.hudless_img[1]);
            return 0;
        }
    VkImageMemoryBarrier2 b[2];
    for (int i = 0; i < 2; i++)
        b[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                       .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                       .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                       .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                       .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                       .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                       .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = S.hudless_img[i].img,
                                       .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2,
                          .pImageMemoryBarriers = b};
    vkCmdPipelineBarrier2(cb, &d);
    S.hudless_ok[0] = S.hudless_ok[1] = 0;
    return 1;
}

// Made frames that reached the display, over the whole run: the display thread's (Auto, 3x to 8x) and vk_fg_show's
// (2x). The performance overlay turns it into a rate (vk_fg_made_total) to show the frames on screen beside the game's.
static volatile uint64_t g_made_shown;

uint64_t vk_fg_made_total(void) { return __atomic_load_n(&g_made_shown, __ATOMIC_RELAXED); }

static void log_stats(uint64_t now) {
    if (!S.t0) S.t0 = now;
    if (now - S.t0 < 5000000000ull) return;
    double s = (double)(now - S.t0) / 1e9;
    if (S.frames)   // Auto and 3x to 8x: the display thread shows the frames and counts what it shows (display_main)
        rt_log("fg: %.1f s: real %.1f fps, made %u (%.1f a second); game frames without made ones: no history %u, hitch %u, "
               "over refresh %u, crop %u; waited for a set %u", s, (double)S.real / s, (unsigned)S.made_n,
               (double)S.made_n / s, (unsigned)S.no_hist, (unsigned)S.hitch, (unsigned)S.over, (unsigned)S.crop,
               (unsigned)S.set_waits);
    else
        rt_log("fg: %.1f s: real %.1f fps, shown %.1f fps, made %u (by AMD FSR 3.1 %u, by AMD FSR 4 %u, by DLSS Frame Generation %u; "
               "%u of them with the frames without their HUD); skipped: no history %u, hitch %u, over refresh %u, "
               "crop %u; real cut short %u, shown during the next frame %u; late >2 ms %u; without depth and motion %u",
               s, (double)S.real / s, (double)(S.real + S.made_n) / s, (unsigned)S.made_n, (unsigned)S.by_fsr,
               (unsigned)S.by_fsr4, (unsigned)S.by_dlss, (unsigned)S.hudless_used, (unsigned)S.no_hist, (unsigned)S.hitch, (unsigned)S.over, (unsigned)S.crop,
               (unsigned)S.cut, (unsigned)S.owed, (unsigned)S.late, (unsigned)S.no_inputs);
    S.no_inputs = 0;
    S.t0 = now, S.real = S.made_n = S.by_fsr = S.by_fsr4 = S.by_dlss = S.hudless_used = S.no_hist = S.hitch = S.over = S.crop = S.cut = S.owed = S.late = S.set_waits = 0;
}

// The display thread (Hookshot vk_framegen.cpp display_main): takes the sets in the order they were made and shows
// their frames on the pacer's line (fg_pace_show_due). Its 5 s line is Hookshot's, so the two logs compare directly.
static void display_main(void *arg) {
    (void)arg;
    int64_t interval = 16666667, last_at = 0, next_show = 0, shown_at = 0, since = 0;
    int on_time = 0, late = 0, skipped = 0, hist[6] = {0};
    plat_mutex_lock(&D.mu);
    for (;;) {
        while (!D.count) plat_cond_wait(&D.cv, &D.mu);
        const int si = D.jobs[D.at_head];
        const int64_t at = D.job_at[D.at_head];
        const uint64_t gen = D.gen;
        D.at_head = (D.at_head + 1) % SETS, D.count--;
        plat_mutex_unlock(&D.mu);
        Set *st = &S.sets[si];
        if (last_at) {
            const int64_t d = at - last_at;
            if (d > 0 && !fg_pace_hitch(d)) interval = fg_pace_interval(interval, d);
        }
        last_at = at;
        if (!since) since = at;
        if (at - since > 5000000000ll) {
            rt_log("fg: frame interpolation: %d frames shown on time, %d late (over 2 ms), %d made ones left out (the game's "
                   "next frame waiting); shown apart: <7 ms %d, 7-9 %d, 9-12 %d, 12-17 %d, 17-25 %d, over 25 %d", on_time,
                   late, skipped, hist[0], hist[1], hist[2], hist[3], hist[4], hist[5]);
            memset(hist, 0, sizeof hist);
            on_time = late = skipped = 0, since = at;
        }
        const int timed = st->timed, shown = st->n;
        // The frame that stands for the game's: its own when the set shows it, else the set's last frame, the one nearest
        // it (Auto shows the game's frame only when a refresh falls on it). It names the flight thumbnail
        // and, like the game's own frame, is never left out for a waiting set.
        int tag = shown - 1;
        for (int k = 0; k < shown; k++)
            if (st->game[k]) tag = k;
        const int64_t step = interval / (shown > 1 ? shown : 1);
        for (int k = 0; k < shown; k++) {
            // A made frame is left out when the next set is already waiting: the display thread behind the game holds
            // its sets, and the game waits for them. The frame that stands for the game's (tag) is always shown.
            if (!st->game[k] && k != tag) {
                plat_mutex_lock(&D.mu);
                const int newer = D.count > 0;
                plat_mutex_unlock(&D.mu);
                if (newer) {
                    skipped++;
                    continue;
                }
            }
            const int64_t now = (int64_t)kern_now_ns();
            const int64_t due = fg_pace_show_due(timed, st->due[k], next_show, now, at, interval, step);
            vk_wait_until((uint64_t)due);
            const int64_t t = (int64_t)kern_now_ns();
            // The start lock (gfx_window_start) before the present lock, never under it: the exit holds the start lock
            // while vk_present_release waits for the present lock (vk_present_image_held).
            gfx_window_start();
            vk_present_lock();   // the release frees the images under this lock and sets D.dead first
            plat_mutex_lock(&D.mu);   // g_pl, then D.mu: the release's order
            const int live = !D.dead && gen == D.gen;
            plat_mutex_unlock(&D.mu);
            int pr = 0;
            if (live) {
                pr = vk_present_image_held(st->frame[k].img, VK_IMAGE_LAYOUT_GENERAL, st->fmt, (int)st->w, (int)st->h,
                                           NULL, k == tag ? st->frame_no : 0, st->game[k] ? st->antilag : 0);
                if (pr > 0 && !st->game[k]) __atomic_add_fetch(&g_made_shown, 1, __ATOMIC_RELAXED);
            }
            vk_present_unlock();
            if (pr < 0) {
                rt_log("fg: present stalled on frame %d/%d of set %d; dropping rest of set", k + 1, shown, si);
                skipped += shown - k - 1;   // the rest of the set, the game frame among them, is not shown
                break;
            }
            if (!pr) continue;   // nothing went to the display
            if (shown_at) {
                const int64_t d = t - shown_at;
                hist[d < 7000000 ? 0 : d < 9000000 ? 1 : d < 12000000 ? 2 : d < 17000000 ? 3 : d < 25000000 ? 4 : 5]++;
            }
            shown_at = t;
            next_show = t + step;
            if (t - due > 2000000) late++;
            else on_time++;
        }
        plat_mutex_lock(&D.mu);
        st->busy = 0;
        plat_cond_broadcast(&D.cv);
    }
}

// DKB_FG_DUMP=<n> (debug): the n-th made 2x frame of the run is written to fg-dump in the log's folder
// (sysinfo_log_folder: logs next to the executable in a game run) with the two frames it stands between, as
// 0-before.png, 1-made-<who made it>.png and 2-after.png, so what a generator made can be looked at and compared with
// another's at the same point of a scripted run. The three are copied into one mapped buffer in the frame's own command
// buffer (fg_dump_record) and written out when the next frame has waited for that command buffer's fence
// (fg_dump_write). Frames of the game's own HDR picture are written twice: the 10-bit PQ words as they are
// (.a2b10g10r10, width x height little-endian words) and an sRGB picture of them (vk_hdr_to_srgb8, what a screenshot
// of an HDR10 window gets).
static struct {
    int asked;             // the setting has been read
    uint64_t at, count;    // which made frame is wanted (0: none), and how many were made so far
    VkBuffer buf;
    VmaAllocation alloc;
    uint8_t *map;
    uint32_t w, h;
    int pending;           // copied by a command buffer that may not be done yet
    int pq;                // the frames hold PQ code values in A2B10G10R10
    int n;                 // how many pictures were copied: 3, or 4 with the newer frame's picture without its HUD
    const char *who;
} DU;

static void fg_dump_record(VkCtx *c, VkCommandBuffer cb, int prev, int cur, uint32_t w, uint32_t h, int pq,
                           const char *who) {
    if (!DU.asked) {
        const char *e = cfg_get("DKB_FG_DUMP");
        DU.asked = 1, DU.at = e ? strtoull(e, NULL, 10) : 0;
    }
    if (!DU.at || ++DU.count != DU.at) return;
    DU.pq = pq;
    DU.n = S.hudless_ok[cur] ? 4 : 3;   // with the newer frame's picture without its HUD, when it was made
    const VkDeviceSize one = (VkDeviceSize)w * h * 4;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 4 * one,
                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO};
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &DU.buf, &DU.alloc, &info) != VK_SUCCESS) {
        DU.buf = VK_NULL_HANDLE;
        rt_log("fg: DKB_FG_DUMP: the buffer for four %ux%u frames was not made", w, h);
        return;
    }
    DU.map = info.pMappedData, DU.w = w, DU.h = h, DU.who = who, DU.pending = 1;
    const VkImage img[4] = {S.hist[prev].img, S.made.img, S.hist[cur].img, S.hudless_img[cur].img};
    full_barrier(cb);   // the made frame's passes
    for (int k = 0; k < DU.n; k++) {
        const VkBufferImageCopy r = {.bufferOffset = (VkDeviceSize)k * one,
                                     .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                     .imageExtent = {w, h, 1}};
        vkCmdCopyImageToBuffer(cb, img[k], VK_IMAGE_LAYOUT_GENERAL, DU.buf, 1, &r);
    }
}

static void fg_dump_write(VkCtx *c) {   // the command buffer that copied the frames is done
    static const char *const part[4] = {"0-before", "1-made", "2-after", "3-after-without-hud"};
    const size_t one = (size_t)DU.w * DU.h * 4;
    vmaInvalidateAllocation(c->vma, DU.alloc, 0, VK_WHOLE_SIZE);
    // The log's folder, not the working directory: the pictures are the game's, and a run started from a checkout
    // must not leave them in it. With no folder to name (sysinfo_log_folder fails), nothing is written.
    char dir[PLAT_PATH_MAX * 3], path[PLAT_PATH_MAX * 3 + 96];
    if (!sysinfo_log_folder(dir, sizeof dir - 16)) {
        rt_log("fg: DKB_FG_DUMP: made frame %llu not written: no log folder", (unsigned long long)DU.at);
    } else {
        snprintf(dir + strlen(dir), 16, "/fg-dump");
        plat_file_mkdir_p(dir);
        for (int k = 0; k < DU.n; k++) {
            uint8_t *px = DU.map + (size_t)k * one;
            if (DU.pq) {
                snprintf(path, sizeof path, "%s/%llu-%s.a2b10g10r10", dir, (unsigned long long)DU.at, part[k]);
                FILE *raw = fopen(path, "wb");
                if (raw) fwrite(px, 1, one, raw), fclose(raw);
                vk_hdr_to_srgb8(px, px, one / 4, 0);   // in place: a pixel is read whole before it is written
            }
            for (size_t i = 3; i < one; i += 4) px[i] = 255;   // the alpha is whatever the passes left
            snprintf(path, sizeof path, "%s/%llu-%s%s%s.png", dir, (unsigned long long)DU.at, part[k],
                     k == 1 ? "-" : "", k == 1 ? DU.who : "");
            rt_write_png(path, px, DU.w, DU.h);
        }
        rt_log("fg: DKB_FG_DUMP: made frame %llu (%s) and the two around it are in %s", (unsigned long long)DU.at,
               DU.who, dir);
    }
    vmaDestroyBuffer(c->vma, DU.buf, DU.alloc);
    DU.buf = VK_NULL_HANDLE, DU.pending = 0;
}

// Waits for S.fence, for at most five seconds. With flip, an owed flip (g_owed) is made at its time meanwhile: the
// caller holds the present lock then (vk_fg_show).
static VkResult wait_fence(VkCtx *c, int flip) {
    for (;;) {
        const int64_t now = (int64_t)kern_now_ns();
        if (flip && fg_owed_take(&g_owed, now, 0)) vk_present_flip();
        const int owed = flip && g_owed.owed;
        const VkResult r = vkWaitForFences(c->device, 1, &S.fence, VK_TRUE,
                                           (uint64_t)fg_owed_wait(owed ? &g_owed : &(FgOwed){0}, now, 5000000000ll));
        if (r != VK_TIMEOUT || !owed) return r;
    }
}

// Submits the parts of the last frame that are still to go (S.parts), each one when the one before it is done, so the
// game's submissions get in between. Under fgl. Returns 0 when one could not be waited for or submitted: the caller
// gives frame generation up (fail), as for the first part.
static int finish_parts(VkCtx *c, int flip) {
    const int n = S.parts;
    S.parts = 0;
    for (int k = 0; k < n; k++) {
        if (wait_fence(c, flip) != VK_SUCCESS) return 0;
        VkCommandBufferSubmitInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                                         .commandBuffer = S.part_cb[k]};
        VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1,
                            .pCommandBufferInfos = &cbi};
        vkResetFences(c->device, 1, &S.fence);
        vk_queue_lock();
        const VkResult r = vkQueueSubmit2(c->gfx_queue, 1, &si, S.fence);
        vk_queue_unlock();
        if (r != VK_SUCCESS) {
            vk_device_fault_report(r);
            return 0;
        }
    }
    return 1;
}

static int record(VkImage src, VkFormat fmt, int w, int h, const int crop[4], const VkFiInputs *fi, uint64_t frame_no,
                  uint64_t antilag) {
    VkCtx *c = vk_ctx();
    if (S.dead || !c) return 0;
    if (gfx_window_closing()) return 0;   // the exit is about to free everything below
    const int mode = fg_mode();
    if (!mode) {   // off, or turned off while running: hand the images back once the display thread showed its sets
        if (S.w) {
            display_idle();
            vk_queue_lock();
            vkDeviceWaitIdle(c->device);
            vk_queue_unlock();
            free_images(c);
        }
        S.last_at = 0;
        return 0;
    }
    // the crop as vk_present_image reads it
    int cx = 0, cy = 0, cw = w, ch = h;
    if (crop && crop[2] > 0 && crop[3] > 0) cx = crop[0], cy = crop[1], cw = crop[2], ch = crop[3];
    if (cx < 0) cx = 0;
    if (cy < 0) cy = 0;
    if (cx + cw > w) cw = w - cx;
    if (cy + ch > h) ch = h - cy;
    if (cw <= 0 || ch <= 0) return 0;
    // Where no frames are made (one log line each): TotK, whose back-edge pacing (vk_backend.c present_hold) the paced
    // show replaces; window textures that are neither 8-bit UNORM nor the game's own HDR picture; that picture on a GPU
    // without HIST_FMT_PQ's features; and FIFO, where the two acquires and presents of a job would block the present
    // thread and halve the game's rate (the display thread's presents would block on the display and hold the sets
    // back).
    const char *pmode = gfx_window_present_mode();
    const int pq = fmt == HIST_FMT_PQ && hdr_native_on();   // the game's own HDR picture: PQ code values, 10 bits
    int skip = 0;
    if (rt_game_version != 0) skip = 1, say(SAY_GAME, "fg: not Bananza: no made frames", 0);
    else if (!pq && fmt != VK_FORMAT_R8G8B8A8_UNORM && fmt != VK_FORMAT_B8G8R8A8_UNORM)
        skip = 1, say(SAY_FMT, "fg: window texture format %d is not 8-bit UNORM: no made frames", (int)fmt);
    else if (pq && !pq_format_ok(c))
        skip = 1, say(SAY_HDR, "fg: A2B10G10R10 lacks storage, linear filtering or blits here: no made frames from the "
                               "game's own HDR picture", 0);
    else if (!*pmode) skip = 1;   // no swapchain yet
    else if (strcmp(pmode, "mailbox") && strcmp(pmode, "immediate"))
        skip = 1, say(SAY_MODE, "fg: present mode fifo: no made frames (needs mailbox or immediate)", 0);
    if (skip) {
        S.have_prev = 0, S.last_at = 0;
        return 0;
    }
    if (!S.tried) {
        if (!init(c)) return 0;
        // a device made again after a release: the display thread presents again. D.mu only: vk_present_release holds
        // the present lock and then takes fgl, so taking the present lock here, under fgl, would invert that order.
        plat_mutex_lock(&D.mu);
        D.dead = 0;
        plat_mutex_unlock(&D.mu);
    }
    if (fmt != S.fmt_ok) {
        if (fmt != S.fmt_bad) {
            VkFormatProperties fp;
            vkGetPhysicalDeviceFormatProperties(c->phys, fmt, &fp);
            S.fmt_bad = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) ? 0 : fmt;
        }
        if (fmt == S.fmt_bad) {   // this texture only: the frame goes out plain
            say(SAY_BLIT, "fg: format %d has no blit source: no made frames", (int)fmt);
            S.have_prev = 0, S.last_at = 0;
            return 0;
        }
        S.fmt_ok = fmt;
    }
    uint64_t now = kern_now_ns();
    const uint64_t before = S.last_at;
    int64_t gap = S.last_at ? (int64_t)(now - S.last_at) : 0;
    int hitch = S.last_at && fg_pace_hitch(gap);
    S.last_at = now;
    log_stats(now);
    if (gap && !hitch) S.interval = fg_pace_interval(S.interval, gap);
    if (S.w && ((uint32_t)cw != S.w || (uint32_t)ch != S.h)) S.crop++;
    if (hitch) S.hitch++;
    const double hz = gfx_window_refresh_hz();
    // the images are made once for the most a game frame may be given: Auto's cap, or the multiplier's frames (2x: one)
    const int frames = mode == 2 ? 0 : mode == 1 ? fg_pace_auto_cap(hz) : mode;
    if (!ensure_images(c, (uint32_t)cw, (uint32_t)ch, frames, mode, pq ? HIST_FMT_PQ : HIST_FMT)) return 0;
    int blend = S.have_prev && !hitch;   // ensure_images cleared have_prev on a new size, count or format
    if (!frames && blend && fg_pace_over_refresh(S.interval, hz)) blend = 0, S.over++;   // the display cannot show 2x
    if (!blend && !hitch && !S.fresh && !S.have_prev) S.no_hist++;
    S.real++;

    // Auto and 3x to 8x: the set to fill. It waits while the display thread still shows all three (the game is held back
    // then, as by Hookshot's sets).
    Set *st = NULL;
    float t[FG_MAX_MULT];
    int n = 0, any_made = blend;
    if (frames) {
        plat_mutex_lock(&D.mu);
        const uint64_t wait0 = kern_now_ns();
        S.set_waits += S.sets[S.next_set].busy && !D.dead;   // the game frame waits for the display thread
        while (S.sets[S.next_set].busy && !D.dead) plat_cond_wait_ms(&D.cv, &D.mu, 100);
        const uint64_t waited = kern_now_ns() - wait0;
        const int dead = D.dead;
        const int queued = D.count;
        st = &S.sets[S.next_set];
        st->busy = !dead;
        S.next_set = (S.next_set + 1) % SETS;
        plat_mutex_unlock(&D.mu);
        if (dead) return 0;
        if (waited > 1000000000ull)
            rt_log("fg: set %d waited %.0f ms for the display thread (queued=%d)", (int)(st - S.sets),
                   (double)waited / 1e6, queued);

        // the set: its frames' places between the last game frame and this one in t (1: this game frame)
        st->timed = mode == 1;
        if (blend && mode == 1) {   // Auto: a frame for each of the display's refreshes, at its own time
            int64_t at[FG_MAX_MULT];
            n = fg_pace_auto_slots((int64_t)before, (int64_t)now, (int64_t)(1e9 / (hz > 0 ? hz : 60.0)), &S.slot_next, t, at,
                                   S.frames);
            for (int k = 0; k < n; k++) st->game[k] = t[k] > 0.999f, st->due[k] = at[k] + S.interval;
        } else if (blend) {   // a fixed multiplier: the made frames at k / n, then the game's own
            n = fg_pace_fixed_frames(mode, hz, S.interval);
            if (n != S.said_n && (!S.said_n || now - S.said_at > 5000000000ull)) {
                if (n < mode)
                    rt_log("fg: %dx asked, %dx made: the display's %.0f Hz over the game's %.0f fps (the game keeps its rate)",
                           mode, n, hz, S.interval > 0 ? 1e9 / (double)S.interval : 0.0);
                else if (S.said_n) rt_log("fg: %dx made", n);
                S.said_n = n, S.said_at = now;
            }
            if (n < 2) S.over++;   // the display shows the game's frames alone
            for (int k = 0; k < n; k++) st->game[k] = k == n - 1, t[k] = (float)(k + 1) / (float)n;
        } else {   // nothing to blend from: the game's frame, and Auto's timeline starts at it
            n = 1, st->game[0] = 1, t[0] = 1.0f, st->due[0] = (int64_t)now + S.interval;
            S.slot_next = (int64_t)now + (int64_t)(1e9 / (hz > 0 ? hz : 60.0));
        }
        st->n = n, st->w = (uint32_t)cw, st->h = (uint32_t)ch, st->fmt = S.img_fmt, st->frame_no = frame_no, st->antilag = antilag;
        any_made = 0;
        for (int k = 0; k < n; k++) any_made |= !st->game[k];
    }

    // Parts vk_fg_show did not get to submit (the frame was not shown): they go out now, since the passes' history
    // needs them, before this frame's.
    if (S.parts && !finish_parts(c, 0)) {
        if (st) {
            plat_mutex_lock(&D.mu);
            st->busy = 0;
            plat_cond_broadcast(&D.cv);
            plat_mutex_unlock(&D.mu);
        }
        return fail(c, "a part of the FSR 4 passes was not submitted");
    }
    S.slow = 0;
    // the previous job's command buffer is done long ago; the wait is for the fence's sake
    const uint64_t fwait0 = kern_now_ns();
    VkResult fwr = vkWaitForFences(c->device, 1, &S.fence, VK_TRUE, 5000000000ull);
    const uint64_t fwaited = kern_now_ns() - fwait0;
    if (fwr != VK_SUCCESS) {
        rt_log("fg: S.fence wait %s (%d, waited %.0f ms)", fwr == VK_TIMEOUT ? "timed out" : "failed", (int)fwr,
               (double)fwaited / 1e6);
        if (st) {
            plat_mutex_lock(&D.mu);
            st->busy = 0;
            plat_cond_broadcast(&D.cv);
            plat_mutex_unlock(&D.mu);
        }
        return fail(c, "fence wait timed out");
    }
    if (fwaited > 1000000000ull)
        rt_log("fg: S.fence wait took %.0f ms", (double)fwaited / 1e6);
    if (DU.pending && g_parts_dropped) {   // its copies were in a dropped part: nothing to write
        rt_log("fg: DKB_FG_DUMP: made frame %llu was dropped with the frame generation's images",
               (unsigned long long)DU.at);
        vmaDestroyBuffer(c->vma, DU.buf, DU.alloc);
        DU.buf = VK_NULL_HANDLE, DU.pending = 0;
    }
    g_parts_dropped = 0;
    if (DU.pending) fg_dump_write(c);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkResetCommandBuffer(S.cb, 0);
    vkBeginCommandBuffer(S.cb, &bi);
    VkCommandBuffer cb = S.cb;
    if (S.fresh) to_general(cb);
    S.fresh = 0;
    const int cur = S.cur, prev = cur ^ 1;
    const uint32_t uw = (uint32_t)cw, uh = (uint32_t)ch, qw = (uw + 3) / 4, qh = (uh + 3) / 4, fw = (qw + 3) / 4,
                   fh = (qh + 3) / 4;
    // the game's writes (earlier submissions), and the earlier presents' reads of our images, which went to the same
    // queue before this
    full_barrier(cb);
    VkImageBlit region = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .srcOffsets = {{cx, cy, 0}, {cx + cw, cy + ch, 1}},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0, 0, 0}, {cw, ch, 1}}};
    vkCmdBlitImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, S.hist[cur].img, VK_IMAGE_LAYOUT_GENERAL, 1, &region, VK_FILTER_NEAREST);
    full_barrier(cb);
    const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
    // the passes' comparisons on the SDR picture's scale (shaders/fg_luma.comp, fg_synth.comp): pq says the frames hold
    // PQ code values, white the paper white their light is taken over
    const int32_t pq_push = pq;
    const float white = pq ? vk_hdr_game_nits() : 0.0f;
    const struct { int32_t pq; float white; } luma_push = {pq_push, white};
    VkDescriptorImageInfo in[3];
    in[0] = (VkDescriptorImageInfo){S.nearest, S.hist[cur].view, G};
    pass(cb, &S.luma, in, S.luma_img[cur].view, qw, qh, &luma_push, sizeof luma_push);
    // 2x with frame_gen_by = fsr3: AMD's interpolation makes the frame where the upscaler gave this frame's depth and
    // motion (vk_fsr3fi.c; a size that is not the 3D's shape, a first frame after a gap and a camera cut it refuses).
    // With frame_gen_by = dlss, NVIDIA's DLSS Frame Generation makes it from the same inputs (vk_dlssg.cpp). The flow
    // With frame_gen_by = fsr4, the passes of AMD's machine-learning frame generation make it, from a pack the user
    // made (vk_fsr4fi.c; it keeps the frame before itself, so it is handed every frame, also one it then refuses). The
    // flow and synthesis passes below then run only for a frame none of them made (the luma above always runs: the built-in
    // flow of a later frame reads it).
    int by_amd = 0, by_amd4 = 0, by_nv = 0, nv_hudless = 0;
    const int dlss = vk_dlssg_wanted();
    const int fsr4 = !dlss && vk_fsr4fi_wanted();
    // AMD FSR 3.1's and NVIDIA's passes take an SDR picture here, so with them a PQ history (the game's own HDR
    // picture) goes to the built-in interpolation. The FSR 4 passes take it as it is (fsr4fi_consts.h, the frame
    // block), and the picture before the HUD below is made for it too, in its own encoding (fg_hudless.comp repeats
    // the game's HDR final pass: fg_hudless.h fg_hudless_pq_rows).
    S.hudless_ok[cur] = 0;   // set below when this frame's picture without its HUD is made
    VkCommandBuffer open_part = VK_NULL_HANDLE;   // the last of the FSR 4 passes' parts, still open (below)
    if (!frames && any_made && (!pq || fsr4) && (dlss || fsr4 || vk_fsr3fi_wanted())) {
        if (fi && fi->valid) {
            // The frame without its HUD (shaders/fg_hudless.comp), from the upscaled picture copied before the game
            // drew its HUD into it (vk_fsr3fi_note_picture). The game's last draw scales that picture to the whole
            // window texture, so it is made only for an uncropped frame of the picture's shape. With it for this frame
            // and the one before, AMD's passes interpolate the scene alone and put the HUD back as it is shown;
            // without, they take the frames as shown.
            VkImageView hl = VK_NULL_HANDLE, hl_prev = VK_NULL_HANDLE;
            if (fg_hudless_wanted(fi->picture != VK_NULL_HANDLE, cx, cy, cw, ch, w, h, fi->picture_w, fi->picture_h) &&
                hudless_images(c, cb)) {
                // tol and row: fg_hudless.h; the rows are the HDR final pass's matrix, unused for an SDR picture
                struct { float tol; int32_t pq; float pad[2]; float row[3][4]; } hp = {
                    fg_hudless_tol(pq), pq_push, {0, 0}, {{0}}};
                if (pq) fg_hudless_pq_rows(white, hp.row);
                in[0] = (VkDescriptorImageInfo){S.linear, fi->picture, G};
                in[1] = (VkDescriptorImageInfo){S.nearest, S.hist[cur].view, G};
                pass(cb, &S.hudless, in, S.hudless_img[cur].view, uw, uh, &hp, sizeof hp);
                S.hudless_ok[cur] = 1;
                if (S.hudless_ok[prev]) hl = S.hudless_img[cur].view, hl_prev = S.hudless_img[prev].view;
            }
            if (dlss) {
                // NVIDIA keeps the frame before itself: this frame's picture without its HUD is all it is given
                VkDlssgSet set = {.color = S.hist[cur].img, .hudless = S.hudless_ok[cur] ? S.hudless_img[cur].img : VK_NULL_HANDLE,
                                  .w = uw, .h = uh, .depth = fi->depth, .motion = fi->motion_image,
                                  .rw = fi->render_width, .rh = fi->render_height,
                                  .to_prev = fi->has_to_prev ? fi->to_prev : NULL,
                                  .jitter = {fi->jitter[0], fi->jitter[1]}, .reset = fi->reset,
                                  .sequence = fi->sequence, .out = S.made.img};
                memcpy(set.proj, fi->proj, sizeof set.proj);
                memcpy(set.view, fi->view, sizeof set.view);
                by_nv = vk_dlssg_record(cb, &set);
                nv_hudless = set.hudless != VK_NULL_HANDLE;   // counted once the made frame is sent, below
            } else if (fsr4) {
                // this frame's picture before the HUD alone: the passes hold the one before, and restart when a frame
                // has one and the frame before had none (fsr4fi_plan.h fsr4fi_step)
                const int own = S.hudless_ok[cur];
                by_amd4 = vk_fsr4fi_generate(cb, fi, pq ? HIST_FMT_PQ : HIST_FMT, S.hist[cur].img, S.hist[cur].view,
                                             own ? S.hudless_img[cur].img : VK_NULL_HANDLE,
                                             own ? S.hudless_img[cur].view : VK_NULL_HANDLE, S.made.view, uw, uh,
                                             vk_hdr_peak_nits(), FG_PARTS);
                // the parts after the first: recorded now, submitted by vk_fg_show (finish_parts). The last one is
                // left open: what reads the made frame in this job (DKB_FG_DUMP) is recorded behind it.
                const int left = by_amd4 ? vk_fsr4fi_parts_left() : 0;
                for (int k = 0; k < left; k++) {
                    vkResetCommandBuffer(S.part_cb[k], 0);
                    vkBeginCommandBuffer(S.part_cb[k], &bi);
                    vk_fsr4fi_part(S.part_cb[k], k + 1);
                    if (k < left - 1) vkEndCommandBuffer(S.part_cb[k]);
                    else open_part = S.part_cb[k];
                }
                S.parts = left, S.slow = by_amd4;
                if (by_amd4 && own) S.hudless_used++;
            } else {
                by_amd = vk_fsr3fi_generate(cb, fi, S.hist[cur].view, S.hist[prev].view, hl, hl_prev, S.made.view, uw, uh);
                if (by_amd && hl) S.hudless_used++;
            }
        } else {
            S.no_inputs++;
            say(SAY_NOFI, "fg: frame_gen_by = fsr3, fsr4 or dlss needs the depth and motion of a temporal upscaler (upscaler "
                          "= dlss, fsr3 or fsr4, with the 3D drawn below the output size): the built-in interpolation "
                          "makes this frame", 0);
        }
    } else if (any_made && (dlss || fsr4 || vk_fsr3fi_wanted())) {
        // frame_gen_by asks for another generator and this frame cannot go to it: say once which setting it is
        if (frames)
            say(SAY_NOT2X, "fg: frame_gen_by = fsr3, fsr4 or dlss makes one frame a game frame (frame_gen = 2x): with "
                           "this frame_gen the built-in interpolation makes the frames", 0);
        else
            say(SAY_PQ, "fg: frame_gen_by = fsr3 or dlss takes an SDR picture: with the game's own HDR picture "
                        "(hdr_native) the built-in interpolation makes the frames", 0);
    }
    if (by_amd) S.made_n++, S.by_fsr++;
    if (by_amd4) S.made_n++, S.by_fsr4++;
    if (any_made && !by_amd && !by_amd4 && !by_nv) {
        in[0] = (VkDescriptorImageInfo){S.nearest, S.luma_img[prev].view, G};
        in[1] = (VkDescriptorImageInfo){S.nearest, S.luma_img[cur].view, G};
        pass(cb, &S.flow, in, S.flow_img[0].view, fw, fh, NULL, 0);
        in[0] = (VkDescriptorImageInfo){S.nearest, S.flow_img[0].view, G};
        pass(cb, &S.median, in, S.flow_img[1].view, fw, fh, NULL, 0);
        in[0] = (VkDescriptorImageInfo){S.linear, S.hist[prev].view, G};
        in[1] = (VkDescriptorImageInfo){S.linear, S.hist[cur].view, G};
        in[2] = (VkDescriptorImageInfo){S.nearest, S.flow_img[1].view, G};
        if (!frames) {
            const struct { float t; int32_t pq; float white; } half = {0.5f, pq_push, white};
            pass(cb, &S.synth, in, S.made.view, uw, uh, &half, sizeof half);
            S.made_n++;
        }
        for (int k = 0; k < n; k++)
            if (!st->game[k]) {
                const struct { float t; int32_t pq; float white; } sp = {t[k], pq_push, white};
                pass(cb, &S.synth, in, st->frame[k].view, uw, uh, &sp, sizeof sp);
                S.made_n++;
            }
    }
    // the game's own frame goes into the set too: the history image is written again two frames on, while the set may
    // still be waiting its turn
    for (int k = 0; k < n; k++)
        if (st->game[k]) {
            const VkImageCopy cp = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                    {0, 0, 0}, {uw, uh, 1}};
            vkCmdCopyImage(cb, S.hist[cur].img, G, st->frame[k].img, G, 1, &cp);
        }
    if (!frames && any_made && !by_nv)   // DKB_FG_DUMP; NVIDIA's frame is copied in after this command buffer
        fg_dump_record(c, open_part ? open_part : cb, prev, cur, uw, uh, pq, by_amd4 ? "fsr4" : by_amd ? "fsr3" : "builtin");
    if (open_part) vkEndCommandBuffer(open_part);
    // the last barrier orders later writes to the game's texture (the next submissions) after our blit's read of it, and
    // the display thread's blits of the set after its writes
    if (frames) full_barrier(cb);
    vkEndCommandBuffer(cb);
    VkCommandBufferSubmitInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbi};
    vkResetFences(c->device, 1, &S.fence);
    vk_queue_lock();
    // a DLSS frame: the D3D12 work and the copy of the made frame go out behind this submission
    int nv_made = 0;
    VkResult r = by_nv ? vk_dlssg_submit(c->gfx_queue, &si, S.fence, &nv_made) : vkQueueSubmit2(c->gfx_queue, 1, &si, S.fence);
    vk_queue_unlock();
    if (r != VK_SUCCESS) {
        vk_device_fault_report(r);
        if (st) {
            plat_mutex_lock(&D.mu);
            st->busy = 0;
            plat_mutex_unlock(&D.mu);
        }
        char msg[64];
        snprintf(msg, sizeof msg, "submit failed (%d)", (int)r);
        return fail(c, msg);
    }
    S.shown = cur;
    S.cur = prev;
    S.have_prev = 1;
    if (by_nv && nv_made) S.made_n++, S.by_dlss++, S.hudless_used += nv_hudless;
    // A DLSS frame whose D3D12 work or copy back did not go out left the made frame as it was, and the built-in
    // passes did not run for it: the caller presents the game's frame alone (vk_backend.c), as for a frame with
    // nothing to blend from. The route is given up then, so the next frames are the built-in interpolation's.
    if (by_nv && !nv_made) return 0;
    if (!frames) return blend;
    // Auto and 3x to 8x: to the display thread, which starts with the first set
    plat_mutex_lock(&D.mu);
    if (!D.started) {
        if (!plat_thread_spawn(display_main, NULL, "vk fg display", 0)) {
            st->busy = 0;
            plat_mutex_unlock(&D.mu);   // fail waits on the display queue under this lock
            return fail(c, "cannot start the display thread");
        }
        D.started = 1;
    }
    const int tail = (D.at_head + D.count) % SETS;
    D.jobs[tail] = (int)(st - S.sets), D.job_at[tail] = (int64_t)now, D.count++;
    plat_cond_broadcast(&D.cv);
    plat_mutex_unlock(&D.mu);
    return 2;   // Auto: also a set of no frames, when the game outruns the display and this frame has no refresh
}

int vk_fg_record(VkImage src, VkFormat fmt, int w, int h, const int crop[4], const VkFiInputs *fi, uint64_t frame_no,
                 uint64_t antilag) {
    plat_mutex_lock(&fgl);
    int r = record(src, fmt, w, h, crop, fi, frame_no, antilag);
    // a frame the display thread does not get is presented by the caller (or by vk_fg_show): the sets before it go out first
    if (r != 2) display_idle();
    plat_mutex_unlock(&fgl);
    return r;
}

void vk_fg_show(int (*pending)(void), uint64_t frame, uint64_t antilag) {
    // The present lock first, as the release takes the two (vk_present.c release, then vk_fg_release): an owed flip is
    // made under fgl below.
    vk_present_lock();
    plat_mutex_lock(&fgl);
    VkImage made = S.made.img, real = S.hist[S.shown].img;
    int w = (int)S.w, h = (int)S.h;
    const VkFormat fmt = S.img_fmt;
    int64_t interval = S.interval;
    const int slow = S.slow;
    VkCtx *c = vk_ctx();
    // The FSR 4 passes: the rest of the frame's parts, then the wait for the last one, so the made frame is presented
    // when it is done and the game's frame is timed from then. Without the wait the made frame's present would go out
    // about 11 ms before its picture, and the game's frame, due half an interval after that present, would take its
    // place on the screen at once or within a millisecond (measured: at 45 and at 40 frames a second the made frame's
    // work was not even done when the game's frame was released, in a third to a half of the frames).
    // fail() can run here, under the present lock and fgl. Its display_idle does not wait on the display thread, which
    // needs the present lock to show a set (display_main): this is a 2x job (record returns 1 only when it fills no
    // set), vk_fg_record ran display_idle after it and that returned, and until the next record, on this thread,
    // nothing makes a set busy, queues one, clears D.dead or starts the display thread, so it returns at once again.
    // Its device wait takes the queue lock after the present lock, the order vk_present.c vk_present_release keeps.
    int ok = made && real && c;
    if (ok && S.parts && !finish_parts(c, 1)) ok = 0, fail(c, "a part of the FSR 4 passes was not submitted");
    if (ok && slow && wait_fence(c, 1) != VK_SUCCESS) ok = 0, fail(c, "the FSR 4 passes' fence wait timed out");
    plat_mutex_unlock(&fgl);
    // the game's frame of the job before goes out before this job's made frame, at its time or now
    if (g_owed.owed) {
        int64_t left;
        while ((left = fg_owed_wait(&g_owed, (int64_t)kern_now_ns(), 1000000)) > 0) plat_wait_ns((uint64_t)left);
        if (fg_owed_take(&g_owed, 0, 1)) vk_present_flip();
    }
    vk_present_unlock();
    if (!ok) return;   // released meanwhile, or given up
    // A skipped blit leaves the same present slot in place. After a fence timeout, retrying it with the game's frame
    // can wait on that fence for another five seconds. Leave the next attempt to the next game frame.
    if (vk_present_image(made, VK_IMAGE_LAYOUT_GENERAL, fmt, w, h, NULL) <= 0) return;
    __atomic_add_fetch(&g_made_shown, 1, __ATOMIC_RELAXED);
    uint64_t made_at = kern_now_ns();
    if (vk_present_blit(real, VK_IMAGE_LAYOUT_GENERAL, fmt, w, h, NULL, frame, antilag, 0) <= 0) return;
    // the game's frame goes out half an interval after the made one, or at once when a newer job waits: the present
    // thread must not hold it back (vk_backend.c present_hold). After a slow made frame the flip is owed instead
    // (fg_pace.h FgOwed): made at its time while the next job's passes run, so the two stay evenly spaced.
    uint64_t due = (uint64_t)fg_pace_due((int64_t)made_at, interval), now;
    int cut = 0;
    while ((now = kern_now_ns()) < due) {
        if (pending()) {
            cut = 1;
            break;
        }
        uint64_t step = due - now;
        plat_wait_ns(step > 1000000 ? 1000000 : step);
    }
    if (cut && slow) fg_owed_set(&g_owed, (int64_t)due);
    else vk_present_flip();
    plat_mutex_lock(&fgl);
    if (slow) S.owed += cut;
    else S.cut += cut;
    S.late += now > due + 2000000;
    plat_mutex_unlock(&fgl);
}

// The flip vk_fg_show owes, now: before the present thread presents anything that is not a made frame of the next job
// (vk_backend.c present_main), so no frame is left out. It reads g_owed without the present lock; the comment at
// g_owed says why a release running beside it does no harm.
void vk_fg_owed_flip(void) {
    if (fg_owed_take(&g_owed, 0, 1)) vk_present_flip();
}

void vk_fg_release(void) {   // under the present lock, device idle
    plat_mutex_lock(&D.mu);
    D.gen++;
    D.dead = 1;   // first: the display thread presents nothing more, and nothing waits on it
    for (int s = 0; s < SETS; s++) S.sets[s].busy = 0;
    D.count = 0;
    plat_cond_broadcast(&D.cv);
    plat_mutex_unlock(&D.mu);
    VkCtx *c = vk_ctx();
    plat_mutex_lock(&fgl);
    g_owed.owed = 0;   // its blit's swapchain goes away unpresented (vk_present.c release)
    if (c && S.tried) {
        free_all(c);
        memset(&S, 0, sizeof S);
    }
    if (c && DU.buf) vmaDestroyBuffer(c->vma, DU.buf, DU.alloc);   // a dump the device went away under
    DU.buf = VK_NULL_HANDLE, DU.pending = 0;
    plat_mutex_unlock(&fgl);
}
