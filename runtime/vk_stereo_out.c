// SPDX-License-Identifier: GPL-3.0-or-later
// Stereoscopic 3D, the way out: see vk_stereo_out.h.
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk_stereo_out.h"

typedef struct { VkImage img; VmaAllocation mem; VkImageView view; VkFormat fmt; uint32_t w, h; int bad; } Pic;
static Pic g_pair, g_out;   // the game's two crops side by side; the pair at the window's size

static void drop(Pic *p) {
    VkCtx *c = vk_ctx();
    if (p->view) vkDestroyImageView(c->device, p->view, NULL);
    if (p->img) vmaDestroyImage(c->vma, p->img, p->mem);
    memset(p, 0, sizeof *p);
}

// p is an image of w x h and format fmt afterwards. A size that could not be made is not tried again.
static int make(Pic *p, VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage) {
    if (p->fmt == fmt && p->w == w && p->h == h) return !p->bad;
    VkCtx *c = vk_ctx();
    if (p->img) {   // earlier presents may still read it
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
    }
    drop(p);
    p->fmt = fmt, p->w = w, p->h = h;
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
                            .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (w > c->props.limits.maxImageDimension2D || vmaCreateImage(c->vma, &ci, &ai, &p->img, &p->mem, NULL) != VK_SUCCESS) {
        p->img = VK_NULL_HANDLE;
        p->bad = 1;
        rt_log("stereo: no image of %ux%u (format %d) for the two eyes; the picture goes out flat", w, h, (int)fmt);
        return 0;
    }
    if (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) {
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = p->img,
                                    .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (vkCreateImageView(c->device, &vi, NULL, &p->view) != VK_SUCCESS) p->view = VK_NULL_HANDLE;
    }
    return 1;
}

void vk_stereo_out_eye(int mode, uint32_t w, uint32_t h, uint32_t *ew, uint32_t *eh) {
    *ew = mode == STEREO_SBS_FULL && w > 1 ? w / 2 : w;
    *eh = mode == STEREO_OU_FULL && h > 1 ? h / 2 : h;
}

int vk_stereo_out_target(VkFormat fmt, uint32_t ew, uint32_t eh, VkImage *image, VkImageView *view) {
    if (!make(&g_out, fmt, 2 * ew, eh, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) return 0;
    *image = g_out.img, *view = g_out.view;
    return 1;
}

static void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 ss,
                    VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = ss, .srcAccessMask = sa,
                               .dstStageMask = ds, .dstAccessMask = da, .oldLayout = from, .newLayout = to,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img,
                               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                          .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

VkImage vk_stereo_out_pair(VkCommandBuffer cb, VkImage left, VkImage right, VkFormat fmt, const int crop[4], int swap,
                           uint32_t ew, uint32_t eh, int *w, int *h) {
    const int cw = crop[2], ch = crop[3];
    int pw = cw, ph = ch;   // a cell
    if (strcmp(cfg_value("DKB_ASPECT"), "stretch")) {
        if ((int64_t)ew * ch > (int64_t)eh * cw) pw = (int)(((int64_t)ch * ew + eh / 2) / eh);
        else ph = (int)(((int64_t)cw * eh + ew / 2) / ew);
        // a picture a pixel or two off the window's shape fills it, as gfx_fit_rect has it
        if (pw - cw <= 2) pw = cw;
        if (ph - ch <= 2) ph = ch;
        pw += (pw - cw) & 1, ph += (ph - ch) & 1;
    }
    if (!make(&g_pair, fmt, 2 * (uint32_t)pw, (uint32_t)ph,
              VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
        return VK_NULL_HANDLE;
    if (!right) right = left;
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    // the game's writes become visible to the copies; the last present's reads of the pair are done (its content goes)
    const VkImage src[2] = {swap ? right : left, swap ? left : right};
    for (int e = 0; e < (left == right ? 1 : 2); e++)
        barrier(cb, src[e], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, XF,
                VK_ACCESS_2_TRANSFER_READ_BIT);
    barrier(cb, g_pair.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, ALL, 0, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    if (pw != cw || ph != ch) {
        VkClearColorValue black = {.float32 = {0, 0, 0, 1}};
        VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cb, g_pair.img, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &all);
        barrier(cb, g_pair.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, XF,
                VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }
    for (int e = 0; e < 2; e++) {
        VkImageCopy r = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffset = {crop[0], crop[1], 0},
                         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                         .dstOffset = {e * pw + (pw - cw) / 2, (ph - ch) / 2, 0},
                         .extent = {(uint32_t)cw, (uint32_t)ch, 1}};
        vkCmdCopyImage(cb, src[e], VK_IMAGE_LAYOUT_GENERAL, g_pair.img, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    }
    for (int e = 0; e < (left == right ? 1 : 2); e++)   // later submissions that write the sources wait for the copies
        barrier(cb, src[e], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, XF, 0, ALL, 0);
    barrier(cb, g_pair.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, XF, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL,
            VK_ACCESS_2_MEMORY_READ_BIT);
    *w = 2 * pw, *h = ph;
    return g_pair.img;
}

void vk_stereo_out_show(VkCommandBuffer cb, int mode, int flat, VkImage window, uint32_t w, uint32_t h) {
    const int32_t ew = (int32_t)(g_out.w / 2), eh = (int32_t)g_out.h, W = (int32_t)w, H = (int32_t)h;
    const int over = mode == STEREO_OU || mode == STEREO_OU_FULL;
    VkImageBlit r[2];
    const int n = flat ? 1 : 2;
    for (int e = 0; e < n; e++) {
        r[e] = (VkImageBlit){.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                             .srcOffsets = {{e * ew, 0, 0}, {(e + 1) * ew, eh, 1}},
                             .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}};
        r[e].dstOffsets[0] = flat ? (VkOffset3D){0, 0, 0} : over ? (VkOffset3D){0, e * (H / 2), 0} : (VkOffset3D){e * (W / 2), 0, 0};
        r[e].dstOffsets[1] = flat ? (VkOffset3D){W, H, 1}
                           : over ? (VkOffset3D){W, e ? H : H / 2, 1} : (VkOffset3D){e ? W : W / 2, H, 1};
    }
    vkCmdBlitImage(cb, g_out.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, window, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   (uint32_t)n, r, VK_FILTER_LINEAR);
}

void vk_stereo_out_idle(void) {
    if (!g_pair.w && !g_out.w) return;
    if (g_pair.img || g_out.img) {
        vk_queue_lock();
        vkDeviceWaitIdle(vk_ctx()->device);
        vk_queue_unlock();
    }
    drop(&g_pair);
    drop(&g_out);
}

void vk_stereo_out_release(void) {   // the device is idle
    drop(&g_pair);
    drop(&g_out);
}
