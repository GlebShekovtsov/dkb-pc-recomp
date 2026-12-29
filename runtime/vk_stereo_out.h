// SPDX-License-Identifier: GPL-3.0-or-later
// Stereoscopic 3D, the way out: the two eyes' pictures into one window (stereo.h has the layouts). The present path
// (vk_present.c) runs its chain of colour, scaling, anti-aliasing, HDR and menu on one image twice as wide as an eye's
// picture, the left eye in its left half, and this file makes that image from the game's two and puts its halves where
// the display wants them. Present path only, under its lock.
#ifndef VK_STEREO_OUT_H
#define VK_STEREO_OUT_H
#include "stereo.h"
#include "vk.h"

// The size of one eye's picture for a w x h window. The half-width and half-height layouts and the LeiaSR display have
// pictures of the window's size (the display stretches them back, or the weave takes every pixel of both), the full
// ones pictures of half the window.
void vk_stereo_out_eye(int mode, uint32_t w, uint32_t h, uint32_t *ew, uint32_t *eh);

// The image the chain draws both eyes into, 2 ew x eh of format fmt, usable as a swapchain image is. 0: none (no
// memory), the picture goes out flat.
int vk_stereo_out_target(VkFormat fmt, uint32_t ew, uint32_t eh, VkImage *image, VkImageView *view);

// The crops of the two source images (GENERAL layout) side by side in one, each centred in a cell of the shape of an
// eye's picture (black beside or above and below it, none with DKB_ASPECT=stretch), so the chain can scale both at
// once. swap: the eyes are exchanged. Returns that image, in GENERAL, and its size; VK_NULL_HANDLE when there is none.
VkImage vk_stereo_out_pair(VkCommandBuffer cb, VkImage left, VkImage right, VkFormat fmt, const int crop[4], int swap,
                           uint32_t ew, uint32_t eh, int *w, int *h);

// The pair (vk_stereo_out_target's image, in TRANSFER_SRC) into the window's image (in TRANSFER_DST). flat: the left
// eye alone over the whole window, for a LeiaSR display that is not there or not ready.
void vk_stereo_out_show(VkCommandBuffer cb, int mode, int flat, VkImage window, uint32_t w, uint32_t h);

void vk_stereo_out_idle(void);      // 3D is off: the images go
void vk_stereo_out_release(void);   // before the device goes away
#endif
