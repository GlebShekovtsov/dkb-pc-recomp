// SPDX-License-Identifier: GPL-3.0-or-later
// Stereoscopic 3D in the Vulkan back end: the state of the two walks, the eyes' camera blocks and the depth grid of
// the auto-convergence. See vk_stereo.h; the images are vk_texture.c's, the cameras stereo.c's.
#include "vk_stereo.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "platform/platform.h"
#include "vk_exec.h"

#include "stereo_depth_spv.h"

int vk_eye;

static struct {
    int active;                  // the images are kept per eye
    int touched;                 // the left walk drew into an image that exists per eye (any recording thread)
    uint64_t walk;               // counts walks: the camera blocks made for one are not the next one's
    // The scene's depth target, noted at the draws with the scene's camera: the largest one of the walk. Another thread
    // may let the texture go before the walk ends: vk_stereo_gone.
    const VkTexImage *depth;
    uint32_t dw, dh, dlevel, dlayer;
    VkFormat dfmt;
    uint64_t n_walks, n_right;
} V;

static PlatMutex v_lock = PLAT_MUTEX_INIT;

// ---- the eyes' camera blocks
#define BLK_N 512
typedef struct { uint64_t walk, addr, cam; uint32_t size; int none; VkDescriptorBufferInfo bi; } Blk;
static Blk blk[BLK_N];
static PlatMutex blk_lock = PLAT_MUTEX_INIT;

static uint32_t blk_at(uint64_t addr, uint64_t cam) {
    return (uint32_t)((addr ^ cam * 0xc2b2ae3d27d4eb4full) * 0x9E3779B97F4A7C15ull >> 55) % BLK_N;
}

int vk_stereo_block_find(uint64_t addr, uint32_t size, uint64_t cam, VkDescriptorBufferInfo *out) {
    int r = 0;
    plat_mutex_lock(&blk_lock);
    for (uint32_t k = blk_at(addr, cam), n = 0; n < 8; n++, k = (k + 1) % BLK_N) {
        const Blk *b = &blk[k];
        if (b->walk != V.walk) break;
        if (b->addr != addr || b->cam != cam || b->size != size) continue;
        if (b->none) r = 2;
        else *out = b->bi, r = 1;
        break;
    }
    plat_mutex_unlock(&blk_lock);
    return r;
}

void vk_stereo_block_put(uint64_t addr, uint32_t size, uint64_t cam, const VkDescriptorBufferInfo *bi) {
    plat_mutex_lock(&blk_lock);
    uint32_t k0 = blk_at(addr, cam), at = k0;
    for (uint32_t k = k0, n = 0; n < 8; n++, k = (k + 1) % BLK_N) {
        at = k;
        if (blk[k].walk != V.walk || (blk[k].addr == addr && blk[k].cam == cam && blk[k].size == size)) break;
    }
    blk[at] = (Blk){V.walk, addr, cam, size, !bi, bi ? *bi : (VkDescriptorBufferInfo){0}};
    plat_mutex_unlock(&blk_lock);
}

// ---- marks
void vk_stereo_touch(void) { __atomic_store_n(&V.touched, 1, __ATOMIC_RELAXED); }

int vk_stereo_targets(const VkExec *ex) {
    for (uint32_t i = 0; i < 9; i++) {
        const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
        if ((i == 8 || i < ex->pass_ncolor) && t->image && vk_stereo_is(t->img)) return 1;
    }
    return 0;
}

void vk_stereo_mark_targets(VkExec *ex, int cam) {
    vk_stereo_touch();
    for (uint32_t i = 0; i < 9; i++) {
        const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
        if ((i == 8 || i < ex->pass_ncolor) && t->image) vk_stereo_mark(t->img);
    }
    const VkExecTarget *z = &ex->depth;
    if (!cam || !z->image || !z->img || z->samples > 1 || !(z->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) || !ex->pipe.ds.dw) return;
    uint32_t w = z->width, h = z->height;
    if (ex->has_vp && fabsf(ex->vp[0][0]) < 1 && fabsf(ex->vp[0][2]) >= 1 && fabsf(ex->vp[0][3]) >= 1) {
        if (fabsf(ex->vp[0][2]) < (float)w) w = (uint32_t)fabsf(ex->vp[0][2]);
        if (fabsf(ex->vp[0][3]) < (float)h) h = (uint32_t)fabsf(ex->vp[0][3]);
    }
    if (__atomic_load_n(&V.depth, __ATOMIC_RELAXED) == z->img && w <= V.dw) return;
    plat_mutex_lock(&v_lock);
    if (vk_stereo_is(z->img) && (!V.depth || (uint64_t)w * h > (uint64_t)V.dw * V.dh))
        V.depth = z->img, V.dw = w, V.dh = h, V.dlevel = z->level, V.dlayer = z->base_layer, V.dfmt = z->format;
    plat_mutex_unlock(&v_lock);
}

void vk_stereo_gone(const VkTexImage *img) {
    plat_mutex_lock(&v_lock);
    if (V.depth == img) V.depth = NULL;
    plat_mutex_unlock(&v_lock);
}

// ---- the depth grid: a compute shader samples the left eye's depth at 48x27 points into a buffer the CPU reads once
// the submission is done. Nothing waits for it: the auto-convergence follows a few frames behind (stereo.c).
#define GRIDS 8
static struct {
    int tried, ok, released;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    VkSampler samp;
    struct { VkBuffer buf; VmaAllocation mem; const float *map; uint64_t fence, tag; } g[GRIDS];
    unsigned head, tail;         // [tail, head) are on their way
} G;

static int grid_init(void) {
    G.tried = 1;
    VkCtx *c = vk_ctx();
    VkDevice d = c->device;
    VkDescriptorSetLayoutBinding b[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                          .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                          .bindingCount = 2, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &G.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = sizeof stereo_depth_spv, .pCode = stereo_depth_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (!vk_pipeline_push_fn() || vkCreateDescriptorSetLayout(d, &di, NULL, &G.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(d, &li, NULL, &G.pl) != VK_SUCCESS || vkCreateSampler(d, &si, NULL, &G.samp) != VK_SUCCESS ||
        vkCreateShaderModule(d, &mi, NULL, &m) != VK_SUCCESS)
        goto fail;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = G.pl};
    VkResult r = vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, NULL, &G.pipe);
    vkDestroyShaderModule(d, m, NULL);
    if (r != VK_SUCCESS) goto fail;
    for (int i = 0; i < GRIDS; i++) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = STEREO_GRID_W * STEREO_GRID_H * 4,
                                 .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        if (vmaCreateBuffer(c->vma, &bi, &ai, &G.g[i].buf, &G.g[i].mem, &info) != VK_SUCCESS) goto fail;
        G.g[i].map = info.pMappedData;
    }
    return G.ok = 1;
fail:
    rt_log("stereo: the depth grid could not be set up: the convergence stays fixed");
    return G.ok = 0;
}

static void grid_poll(void) {
    uint64_t done = vk_sync_fence_done();
    while (G.tail != G.head) {
        int i = (int)(G.tail % GRIDS);
        if (G.g[i].fence > done) break;
        vmaInvalidateAllocation(vk_ctx()->vma, G.g[i].mem, 0, VK_WHOLE_SIZE);
        stereo_depth_grid(G.g[i].map, STEREO_GRID_W, STEREO_GRID_H, G.g[i].tag);
        G.tail++;
    }
}

static void grid_take(VkExec *ex) {
    if (G.released || (!G.tried && !grid_init()) || !G.ok || G.head - G.tail >= GRIDS) return;
    vk_texture_lock();   // against a texture going on another thread, which clears V.depth under it
    const VkTexImage *z = V.depth;
    VkImageView zv = z && vk_stereo_is(z) && (z->usage & VK_IMAGE_USAGE_SAMPLED_BIT)
                         ? vk_exec_target_view(z, V.dfmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, V.dlevel,
                                               V.dlayer, 1, 0)
                         : VK_NULL_HANDLE;
    vk_texture_unlock();
    if (!zv) return;
    int i = (int)(G.head++ % GRIDS);
    G.g[i].fence = ex->fence, G.g[i].tag = stereo_depth_tag();
    VkDescriptorImageInfo zi = {G.samp, zv, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo bi = {G.g[i].buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &zi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi}};
    uint32_t pc[4] = {V.dw, V.dh, STEREO_GRID_W, STEREO_GRID_H};
    vkCmdBindPipeline(ex->cb, VK_PIPELINE_BIND_POINT_COMPUTE, G.pipe);
    rec_push(vk_pipeline_push_fn(), ex->cb, VK_PIPELINE_BIND_POINT_COMPUTE, G.pl, 0, 2, w);
    vkCmdPushConstants(ex->cb, G.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(ex->cb, (STEREO_GRID_W + 7) / 8, (STEREO_GRID_H + 7) / 8, 1);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT, .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(ex->cb, &di);
    ex->recorded++;
}

// ---- the two walks
static int log_on(void) {
    static int on = -1;
    if (on < 0) on = cfg_bool("DKB_STEREO_LOG");
    return on;
}

int vk_stereo_begin(VkExec *ex) {
    // A grid may change the eyes' distance: taken before the frame's first submission only, so that all of it is drawn
    // with one pair of cameras.
    static uint64_t polled = ~0ull;
    const uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (G.ok && frame != polled) polled = frame, grid_poll();
    stereo_begin_submit(frame);
    int on = stereo_on();
    if (on && !V.active) {
        V.active = 1;
        vk_stereo_own_memory(ex->cb);
        ex->recorded++;
    } else if (!on && V.active) {
        V.active = 0;
        vk_stereo_drop();
    }
    vk_eye = on ? -1 : 0;
    if (!on) return 0;
    V.walk++, V.n_walks++;
    V.depth = NULL, V.dw = V.dh = 0;
    __atomic_store_n(&V.touched, 0, __ATOMIC_RELAXED);
    return 1;
}

int vk_stereo_right(VkExec *ex) {
    if (!__atomic_load_n(&V.touched, __ATOMIC_RELAXED)) return 0;
    if (stereo_auto()) grid_take(ex);
    if (!vk_stereo_twins(ex->cb)) return 0;
    ex->recorded++;
    vk_stereo_swap();
    V.walk++, V.n_right++;
    vk_eye = 1;
    if (log_on() && (V.n_right == 60 || V.n_right % 1800 == 0)) vk_stereo_log_images();
    return 1;
}

void vk_stereo_end(VkExec *ex) {
    (void)ex;
    if (vk_eye > 0) vk_stereo_swap();
    vk_eye = 0;
}

void vk_stereo_release(void) {
    VkCtx *c = vk_ctx();
    G.released = 1, G.ok = 0;
    if (!c || !G.tried) return;
    for (int i = 0; i < GRIDS; i++)
        if (G.g[i].buf) vmaDestroyBuffer(c->vma, G.g[i].buf, G.g[i].mem);
    if (G.pipe) vkDestroyPipeline(c->device, G.pipe, NULL);
    if (G.pl) vkDestroyPipelineLayout(c->device, G.pl, NULL);
    if (G.dsl) vkDestroyDescriptorSetLayout(c->device, G.dsl, NULL);
    if (G.samp) vkDestroySampler(c->device, G.samp, NULL);
    memset(&G, 0, sizeof G);
    G.released = 1;
}
