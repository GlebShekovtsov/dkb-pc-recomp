// SPDX-License-Identifier: GPL-3.0-or-later
// Stereoscopic 3D on LeiaSR displays (stereo = leiasr): the display's own runtime weaves the two eyes' pictures into the
// window's (vk_leia.c on Windows, vk_leia_linux.c on Linux). Adapted from smrpg-recomp, runtime/nvn/vulkan/vk_leia.c
// (MIT, Copyright (c) 2026 Peiikai and smrpg-recomp contributors; THIRD_PARTY_NOTICES.md).
#ifndef VK_LEIA_H
#define VK_LEIA_H
#include "vk.h"

// ---- any thread
int vk_leia_installed(void);           // the display's software is on this PC; looked for once, the first time asked
const char *vk_leia_status(void);      // why the display shows a flat picture; "" while it weaves or was not tried yet

// ---- the present path, under its lock
// Each frame while the setting asks for the display: 1 when a w x h window of format fmt can be woven. Makes the
// runtime's context, the shared images and the weaver, over some frames. While it says 0 the game draws one view
// (stereo.h stereo_leia_ready).
int vk_leia_ready(uint32_t w, uint32_t h, VkFormat fmt);
// The two eyes side by side (2w x h, in TRANSFER_SRC) go into the runtime's image, and where the runtime weaves with
// Vulkan it does so in cb.
void vk_leia_take(VkCommandBuffer cb, VkImage pair);
// 1: the weave runs between two submissions of the present (Windows, Direct3D): the first, with vk_leia_take in it,
// signals *value on *sem (VK_NULL_HANDLE: vk_leia_weave waits for the queue itself), then vk_leia_weave, then the
// second waits for vk_leia_woven. 0: all was recorded by vk_leia_take.
int vk_leia_split(VkSemaphore *sem, uint64_t *value);
int vk_leia_weave(void);               // 0: it failed, this frame and the next ones are flat
uint64_t vk_leia_woven(void);
// The woven picture into the window's image (in TRANSFER_DST), pixel for pixel: nothing may scale, filter or recolour
// it after that.
void vk_leia_give(VkCommandBuffer cb, VkImage window);

void vk_leia_idle(void);               // the setting asks for something else: all is released, the display goes to 2D
void vk_leia_release(void);            // before the device goes away
#endif
