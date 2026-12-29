// Output-resolution Vulkan sidecar render-target pool for pre-tonemap temporal upscaling.
//
// Ownership and lifetime:
// - vk_sidecar.c owns every sidecar VkImage, VmaAllocation, and cached VkImageView in g_entries (guarded by g_lock).
//   Allocations are host-only device-local images separate from NVN guest pools, keyed by guest image, address,
//   format, extents, mip/layer counts, aspect, and storage usage so guest pool aliasing never collides.
// - Live entries are reused across frames; post_epoch scopes which sidecars are visible in STAGE_POST_UPSCALE of
//   the current frame.
// - When a guest texture is destroyed (vk_sidecar_image_gone via vk_exec_image_gone) or the swapchain/mode rebuilds
//   (vk_sidecar_invalidate via vk_present.c create_swapchain), retired entries defer-free their VkImageView and
//   VkImage+VmaAllocation via vk_defer_view/vk_defer_image until in-flight GPU work finishes, and bump g_sidecar_gen.
// - On device teardown (vk_sidecar_release via vk_device.c destroy_all after vkDeviceWaitIdle), all remaining views
//   and images are destroyed immediately via vkDestroyImageView/vmaDestroyImage.
#include "vk.h"

#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "stereo.h"

#define DLSS_HDR_SIDECAR_ADDR 0x444C5353484452ULL

typedef struct {
    VkImageViewType view_type;
    VkFormat format;
    VkImageAspectFlags aspect;
    uint32_t base_mip, mip_count;
    uint32_t base_layer, layer_count;
    uint8_t swz[4];
    VkImageView view;
} SidecarView;

typedef struct {
    VkSidecarKey key;
    VkImage image;
    VmaAllocation alloc;
    VkImageUsageFlags usage;
    uint8_t layout_general;
    uint32_t post_guest_gen;
    uint64_t post_epoch;
    SidecarView *views;
    int nviews, cap_views;
} SidecarEntry;

static PlatMutex g_lock = PLAT_MUTEX_INIT;
static SidecarEntry **g_entries;
static int g_nentries, g_cap_entries;
static uint64_t g_post_epoch;
static uint32_t g_sidecar_gen = 1;
static uint32_t g_teardown_gen = 1;
static VkImage g_active_scene_image;
static struct {
    uint32_t ver;
    int pre_tonemap;
    int dof_post;
} g_cfg_cache;

static void refresh_cfg_cache(void) {
    uint32_t v = cfg_version() + 1u;
    if (__atomic_load_n(&g_cfg_cache.ver, __ATOMIC_ACQUIRE) == v) return;
    // Only with DLSS as the upscaler: after a live switch to FSR the option must go inactive, or dlss_upscale
    // returns before FSR runs. vk_dlss_wanted() caches DKB_UPSCALER once, so read it here (version bump refreshes).
    const char *up = cfg_value("DKB_UPSCALER");
    int pre = cfg_bool("DKB_DLSS_PRE_TONEMAP") && up && strcmp(up, "dlss") == 0;
    const char *dof = cfg_value("DKB_DLSS_PRE_TONEMAP_DOF");
    int dp = dof && strcmp(dof, "post") == 0;
    __atomic_store_n(&g_cfg_cache.pre_tonemap, pre, __ATOMIC_RELAXED);
    __atomic_store_n(&g_cfg_cache.dof_post, dp, __ATOMIC_RELAXED);
    __atomic_store_n(&g_cfg_cache.ver, v, __ATOMIC_RELEASE);
}

int vk_pre_tonemap_active(void) {
    if (stereo_mode()) return 0;   // no DLSS in 3D: it would reach the left eye alone
    refresh_cfg_cache();
    if (!__atomic_load_n(&g_cfg_cache.pre_tonemap, __ATOMIC_RELAXED) || !vk_dlss_wanted()) return 0;
    if (strcmp(rt_game_target, "dkb458752") != 0) {
        static int warned;
        if (!__atomic_exchange_n(&warned, 1, __ATOMIC_RELAXED))
            rt_log("dlss: pre-tonemap DLSS requires Bananza 3.2.0 (dkb458752); %s stays on standard post-tonemap DLSS",
                   rt_game_target);
        return 0;
    }
    return 1;
}

int vk_pre_tonemap_dof_post(void) {
    return vk_pre_tonemap_active() && __atomic_load_n(&g_cfg_cache.dof_post, __ATOMIC_RELAXED);
}

uint32_t vk_sidecar_scale_dim(uint32_t dim, uint32_t scene_dim, uint32_t out_dim) {
    if (!dim || !scene_dim || !out_dim) return dim ? dim : 1;
    if (dim == scene_dim) return out_dim;
    uint64_t scaled = ((uint64_t)dim * (uint64_t)out_dim + (uint64_t)((scene_dim - 1) / 2)) / (uint64_t)scene_dim;
    return scaled ? (uint32_t)scaled : 1u;
}

uint32_t vk_sidecar_mip_levels(uint32_t in_levels, uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h) {
    if (in_levels <= 1) return 1;
    uint32_t max_mips = 1;
    uint32_t w = out_w ? out_w : 1, h = out_h ? out_h : 1;
    while (w > 1 || h > 1) {
        w = w > 1 ? w >> 1 : 1;
        h = h > 1 ? h >> 1 : 1;
        max_mips++;
    }
    (void)in_w;
    (void)in_h;
    return in_levels <= max_mips ? in_levels : max_mips;
}

static VkImageUsageFlags sidecar_usage(const VkCtx *c, VkFormat fmt, VkImageAspectFlags aspect, int want_storage) {
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(c->phys, fmt, &fp);
    VkFormatFeatureFlags feat = fp.optimalTilingFeatures;
    int is_ds = (aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;

    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (feat & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!is_ds && (feat & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) {
        usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (c->feedback == VK_FEEDBACK_LAYOUT) usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
    }
    if (is_ds && (feat & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
        usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        if (c->feedback == VK_FEEDBACK_LAYOUT) usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
    }
    if (want_storage && (feat & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    return usage;
}

static int key_eq(const VkSidecarKey *a, const VkSidecarKey *b) {
    return a->guest_image == b->guest_image && a->addr == b->addr && a->format == b->format &&
           a->in_w == b->in_w && a->in_h == b->in_h && a->out_w == b->out_w && a->out_h == b->out_h &&
           a->levels == b->levels && a->layers == b->layers && a->aspect == b->aspect &&
           a->want_storage == b->want_storage;
}

static void fill_tex_image(const SidecarEntry *e, VkTexImage *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    out->image = e->image;
    out->format = e->key.format;
    out->type = VK_IMAGE_TYPE_2D;
    out->view_type = e->key.layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    out->aspect = e->key.aspect;
    out->usage = e->usage;
    out->width = e->key.out_w;
    out->height = e->key.out_h;
    out->depth = 1;
    out->levels = e->key.levels;
    out->layers = e->key.layers;
    out->samples = 1;
    out->addr = e->key.addr;
    out->gpu_owned = 1;
    out->chan[0] = 0;
    out->chan[1] = 1;
    out->chan[2] = 2;
    out->chan[3] = 3;
    out->swz[0] = NVN_TEXTURE_SWIZZLE_R;
    out->swz[1] = NVN_TEXTURE_SWIZZLE_G;
    out->swz[2] = NVN_TEXTURE_SWIZZLE_B;
    out->swz[3] = NVN_TEXTURE_SWIZZLE_A;
}

static SidecarEntry *find_by_image_locked(VkImage sidecar_image) {
    for (int i = 0; i < g_nentries; i++) {
        if (g_entries[i]->image == sidecar_image) return g_entries[i];
    }
    return NULL;
}

static void retire_entry_deferred(SidecarEntry *e) {
    for (int i = 0; i < e->nviews; i++) {
        if (e->views[i].view) vk_defer_view(e->views[i].view);
    }
    free(e->views);
    if (e->image) vk_defer_image(e->image, e->alloc);
    free(e);
}

static void destroy_entry_now(const VkCtx *c, SidecarEntry *e) {
    for (int i = 0; i < e->nviews; i++) {
        if (e->views[i].view && c->device) vkDestroyImageView(c->device, e->views[i].view, NULL);
    }
    free(e->views);
    if (e->image && c->vma) vmaDestroyImage(c->vma, e->image, e->alloc);
    free(e);
}

int vk_sidecar_acquire(const VkSidecarKey *raw_key, VkTexImage *out_tex) {
    VkCtx *c = vk_ctx();
    if (!c || !c->device || !c->vma || !raw_key || !raw_key->out_w || !raw_key->out_h) return 0;

    VkSidecarKey k = *raw_key;
    if (!k.levels) k.levels = 1;
    if (!k.layers) k.layers = 1;
    if (!k.aspect) k.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    k.want_storage = k.want_storage ? 1 : 0;

    plat_mutex_lock(&g_lock);
    for (int i = 0; i < g_nentries; i++) {
        if (key_eq(&g_entries[i]->key, &k)) {
            fill_tex_image(g_entries[i], out_tex);
            plat_mutex_unlock(&g_lock);
            return 1;
        }
    }

    VkImageUsageFlags usage = sidecar_usage(c, k.format, k.aspect, k.want_storage);
    int is_ds = (k.aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
    VkImageCreateFlags flags = (!is_ds && k.guest_image != VK_NULL_HANDLE) ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
    if (flags && (usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
        // Storage images with mutable views must also check extended usage compatibility; keep views compatible cleanly.
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(c->phys, k.format, &fp);
        if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
    }

    VkImageCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = flags,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = k.format,
        .extent = {k.out_w, k.out_h, 1},
        .mipLevels = k.levels,
        .arrayLayers = k.layers,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    VkImage img = VK_NULL_HANDLE;
    VmaAllocation alloc = NULL;
    VkResult r = vmaCreateImage(c->vma, &ci, &ai, &img, &alloc, NULL);
    if (r != VK_SUCCESS) {
        plat_mutex_unlock(&g_lock);
        rt_log("sidecar: vmaCreateImage(%ux%u fmt=%d mips=%u layers=%u) failed (%d)", k.out_w, k.out_h, (int)k.format,
               k.levels, k.layers, (int)r);
        return 0;
    }

    SidecarEntry *e = calloc(1, sizeof *e);
    if (!e) {
        plat_mutex_unlock(&g_lock);
        vmaDestroyImage(c->vma, img, alloc);
        return 0;
    }
    e->key = k;
    e->image = img;
    e->alloc = alloc;
    e->usage = usage;

    if (g_nentries == g_cap_entries) {
        int new_cap = g_cap_entries ? g_cap_entries * 2 : 32;
        SidecarEntry **grown = realloc(g_entries, (size_t)new_cap * sizeof *g_entries);
        if (!grown) {
            plat_mutex_unlock(&g_lock);
            destroy_entry_now(c, e);
            return 0;
        }
        g_entries = grown;
        g_cap_entries = new_cap;
    }
    g_entries[g_nentries++] = e;
    fill_tex_image(e, out_tex);
    plat_mutex_unlock(&g_lock);
    return 1;
}

int vk_sidecar_dlss_hdr_output(uint32_t out_w, uint32_t out_h, VkTexImage *out_tex) {
    VkSidecarKey k = {
        .guest_image = VK_NULL_HANDLE,
        .addr = DLSS_HDR_SIDECAR_ADDR,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .in_w = out_w,
        .in_h = out_h,
        .out_w = out_w,
        .out_h = out_h,
        .levels = 1,
        .layers = 1,
        .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
        .want_storage = 1,
    };
    return vk_sidecar_acquire(&k, out_tex);
}

static VkComponentSwizzle swz_of(uint8_t s) {
    switch (s) {
    case NVN_TEXTURE_SWIZZLE_ZERO: return VK_COMPONENT_SWIZZLE_ZERO;
    case NVN_TEXTURE_SWIZZLE_ONE: return VK_COMPONENT_SWIZZLE_ONE;
    case NVN_TEXTURE_SWIZZLE_R: return VK_COMPONENT_SWIZZLE_R;
    case NVN_TEXTURE_SWIZZLE_G: return VK_COMPONENT_SWIZZLE_G;
    case NVN_TEXTURE_SWIZZLE_B: return VK_COMPONENT_SWIZZLE_B;
    default: return VK_COMPONENT_SWIZZLE_A;
    }
}

VkImageView vk_sidecar_view_swz(VkImage sidecar_image, VkImageViewType view_type, VkFormat format,
                                VkImageAspectFlags aspect, uint32_t base_mip, uint32_t mip_count,
                                uint32_t base_layer, uint32_t layer_count, const uint8_t swz[4]) {
    VkCtx *c = vk_ctx();
    if (!c || !c->device || sidecar_image == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    if (!mip_count) mip_count = 1;
    if (!layer_count) layer_count = 1;
    uint8_t sw[4] = {NVN_TEXTURE_SWIZZLE_R, NVN_TEXTURE_SWIZZLE_G, NVN_TEXTURE_SWIZZLE_B, NVN_TEXTURE_SWIZZLE_A};
    if (swz) memcpy(sw, swz, 4);

    plat_mutex_lock(&g_lock);
    SidecarEntry *e = find_by_image_locked(sidecar_image);
    if (!e) {
        plat_mutex_unlock(&g_lock);
        return VK_NULL_HANDLE;
    }
    if (format == VK_FORMAT_UNDEFINED) format = e->key.format;
    if (!aspect) aspect = e->key.aspect;

    for (int i = 0; i < e->nviews; i++) {
        const SidecarView *v = &e->views[i];
        if (v->view_type == view_type && v->format == format && v->aspect == aspect &&
            v->base_mip == base_mip && v->mip_count == mip_count &&
            v->base_layer == base_layer && v->layer_count == layer_count &&
            !memcmp(v->swz, sw, 4)) {
            VkImageView hit = v->view;
            plat_mutex_unlock(&g_lock);
            return hit;
        }
    }

    VkImageViewCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = sidecar_image,
        .viewType = view_type,
        .format = format,
        .components = {swz_of(sw[0]), swz_of(sw[1]), swz_of(sw[2]), swz_of(sw[3])},
        .subresourceRange = {aspect, base_mip, mip_count, base_layer, layer_count},
    };
    VkImageView view = VK_NULL_HANDLE;
    VkResult r = vkCreateImageView(c->device, &vi, NULL, &view);
    if (r != VK_SUCCESS) {
        plat_mutex_unlock(&g_lock);
        rt_log("sidecar: vkCreateImageView(fmt=%d) failed (%d)", (int)format, (int)r);
        return VK_NULL_HANDLE;
    }

    if (e->nviews == e->cap_views) {
        int new_cap = e->cap_views ? e->cap_views * 2 : 4;
        SidecarView *grown = realloc(e->views, (size_t)new_cap * sizeof *e->views);
        if (!grown) {
            plat_mutex_unlock(&g_lock);
            vkDestroyImageView(c->device, view, NULL);
            return VK_NULL_HANDLE;
        }
        e->views = grown;
        e->cap_views = new_cap;
    }
    e->views[e->nviews] = (SidecarView){
        .view_type = view_type,
        .format = format,
        .aspect = aspect,
        .base_mip = base_mip,
        .mip_count = mip_count,
        .base_layer = base_layer,
        .layer_count = layer_count,
        .view = view,
    };
    memcpy(e->views[e->nviews].swz, sw, 4);
    e->nviews++;
    plat_mutex_unlock(&g_lock);
    return view;
}

VkImageView vk_sidecar_view(VkImage sidecar_image, VkImageViewType view_type, VkFormat format,
                            VkImageAspectFlags aspect, uint32_t base_mip, uint32_t mip_count,
                            uint32_t base_layer, uint32_t layer_count) {
    return vk_sidecar_view_swz(sidecar_image, view_type, format, aspect, base_mip, mip_count, base_layer, layer_count,
                               NULL);
}

void vk_sidecar_barrier(VkCommandBuffer cb, VkImage image, VkImageAspectFlags aspect, VkImageLayout old_layout,
                        VkImageLayout new_layout, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                        VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    if (!cb || image == VK_NULL_HANDLE) return;
    VkImageMemoryBarrier2 b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = src_stage,
        .srcAccessMask = src_access,
        .dstStageMask = dst_stage,
        .dstAccessMask = dst_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = {aspect ? aspect : VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0,
                             VK_REMAINING_ARRAY_LAYERS},
    };
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                          .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

void vk_sidecar_ensure_general(VkCommandBuffer cb, VkImage sidecar_image) {
    if (!cb || sidecar_image == VK_NULL_HANDLE) return;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    int need_init = 0;

    plat_mutex_lock(&g_lock);
    SidecarEntry *e = find_by_image_locked(sidecar_image);
    if (e && !e->layout_general) {
        e->layout_general = 1;
        aspect = e->key.aspect;
        need_init = 1;
    }
    plat_mutex_unlock(&g_lock);

    if (need_init) {
        vk_sidecar_barrier(cb, sidecar_image, aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                           VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    }
}

uint64_t vk_sidecar_begin_post_epoch(void) {
    plat_mutex_lock(&g_lock);
    uint64_t epoch = ++g_post_epoch;
    if (!epoch) epoch = ++g_post_epoch;
    __atomic_add_fetch(&g_sidecar_gen, 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&g_lock);
    return epoch;
}

void vk_sidecar_mark_post(VkImage sidecar_image, uint64_t post_epoch, uint32_t guest_gen) {
    if (sidecar_image == VK_NULL_HANDLE || !post_epoch) return;
    plat_mutex_lock(&g_lock);
    SidecarEntry *e = find_by_image_locked(sidecar_image);
    if (e && (e->post_epoch != post_epoch || e->post_guest_gen != guest_gen)) {
        e->post_epoch = post_epoch;
        e->post_guest_gen = guest_gen;
        __atomic_add_fetch(&g_sidecar_gen, 1, __ATOMIC_RELEASE);
    }
    plat_mutex_unlock(&g_lock);
}

int vk_sidecar_find_post(const VkTexImage *guest_tex, uint64_t post_epoch, uint32_t scene_w, uint32_t scene_h,
                         uint32_t out_w, uint32_t out_h, VkTexImage *out_tex) {
    if (!guest_tex || !post_epoch || !scene_w || !scene_h || !out_w || !out_h) return 0;
    uint32_t want_w = vk_sidecar_scale_dim(guest_tex->width, scene_w, out_w);
    uint32_t want_h = vk_sidecar_scale_dim(guest_tex->height, scene_h, out_h);

    uint32_t guest_gen = vk_tex_guest_gen(guest_tex);
    plat_mutex_lock(&g_lock);
    for (int i = 0; i < g_nentries; i++) {
        const SidecarEntry *e = g_entries[i];
        if (e->post_epoch == post_epoch && e->post_guest_gen == guest_gen &&
            e->key.guest_image == guest_tex->image &&
            e->key.addr == guest_tex->addr && e->key.format == guest_tex->format &&
            e->key.in_w == guest_tex->width && e->key.in_h == guest_tex->height &&
            e->key.out_w == want_w && e->key.out_h == want_h) {
            if (out_tex) {
                fill_tex_image(e, out_tex);
                out_tex->alpha_one = guest_tex->alpha_one;
                memcpy(out_tex->chan, guest_tex->chan, sizeof out_tex->chan);
                memcpy(out_tex->swz, guest_tex->swz, sizeof out_tex->swz);
            }
            plat_mutex_unlock(&g_lock);
            return 1;
        }
    }
    plat_mutex_unlock(&g_lock);
    return 0;
}

uint32_t vk_sidecar_gen(void) {
    return __atomic_load_n(&g_sidecar_gen, __ATOMIC_ACQUIRE);
}

uint32_t vk_sidecar_teardown_gen(void) {
    return __atomic_load_n(&g_teardown_gen, __ATOMIC_ACQUIRE);
}

uint32_t vk_sidecar_set_active_scene(VkImage scene_image) {
    plat_mutex_lock(&g_lock);
    g_active_scene_image = scene_image;
    uint32_t gen = __atomic_load_n(&g_teardown_gen, __ATOMIC_RELAXED);
    plat_mutex_unlock(&g_lock);
    return gen;
}

void vk_sidecar_image_gone(VkImage guest_image) {
    if (guest_image == VK_NULL_HANDLE) return;
    plat_mutex_lock(&g_lock);
    int out = 0, dropped = 0;
    for (int i = 0; i < g_nentries; i++) {
        SidecarEntry *e = g_entries[i];
        if (e->key.guest_image == guest_image) {
            retire_entry_deferred(e);
            dropped = 1;
        } else {
            g_entries[out++] = e;
        }
    }
    g_nentries = out;
    if (g_active_scene_image == guest_image) {
        g_active_scene_image = VK_NULL_HANDLE;
        __atomic_add_fetch(&g_teardown_gen, 1, __ATOMIC_RELEASE);
    }
    if (dropped) __atomic_add_fetch(&g_sidecar_gen, 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&g_lock);
}

void vk_sidecar_invalidate(void) {
    plat_mutex_lock(&g_lock);
    int dropped = g_nentries > 0;
    for (int i = 0; i < g_nentries; i++) retire_entry_deferred(g_entries[i]);
    g_nentries = 0;
    g_active_scene_image = VK_NULL_HANDLE;
    __atomic_add_fetch(&g_teardown_gen, 1, __ATOMIC_RELEASE);
    if (dropped) __atomic_add_fetch(&g_sidecar_gen, 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&g_lock);
}

void vk_sidecar_release(void) {
    VkCtx *c = vk_ctx();
    plat_mutex_lock(&g_lock);
    if (c) {
        for (int i = 0; i < g_nentries; i++) destroy_entry_now(c, g_entries[i]);
    }
    free(g_entries);
    g_entries = NULL;
    g_nentries = g_cap_entries = 0;
    g_active_scene_image = VK_NULL_HANDLE;
    __atomic_add_fetch(&g_teardown_gen, 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&g_lock);
}
