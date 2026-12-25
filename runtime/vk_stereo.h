// SPDX-License-Identifier: GPL-3.0-or-later
// Stereoscopic 3D in the Vulkan back end: which walk of a submission is being recorded, the eyes' camera blocks, the
// images that exist once per eye and the depth grid of the auto-convergence. stereo.h has the cameras. The replay
// thread walks a submission for the left eye, then again for the right (vk_exec.c record_impl); vk_texture.c keeps the
// second image of every texture that depends on the camera and exchanges the two around the second walk, so whatever
// resolves a texture there gets the right eye's.
#ifndef VK_STEREO_H
#define VK_STEREO_H
#include "stereo.h"
#include "vk.h"

struct VkExec;

// The walk being recorded: -1 the left eye's, 1 the right eye's, 0 with 3D off. Changed by the replay thread while no
// slice of a parallel pass is being recorded; read by every recording thread.
extern int vk_eye;
#define VK_EYE_ANY (__builtin_expect(vk_eye != 0, 0))
#define VK_EYE_LEFT (__builtin_expect(vk_eye < 0, 0))
#define VK_EYE_RIGHT (__builtin_expect(vk_eye > 0, 0))

// ---- the two walks (vk_exec.c record_impl, the replay thread)
// Takes the frame's settings; 1 when the submission is to be walked per eye. When 3D has just come on, textures bound
// into shared pool memory get memory of their own: the second walk reads images after the first drew everything, and
// one drawn over another's memory would have replaced it.
int vk_stereo_begin(struct VkExec *ex);
// After the left walk, outside any pass and behind a full barrier: takes the depth grid, makes the right images still
// missing and exchanges the eyes' images. 0: nothing of the submission depends on the camera, no second walk.
int vk_stereo_right(struct VkExec *ex);
void vk_stereo_end(struct VkExec *ex);   // after the last walk: the left images are back

// ---- the draw path (vk_exec_draw.c, any recording thread)
// A pass of the left walk draws into an image that exists per eye (vk_exec.c resolve_rt), or a dispatch depends on the
// eye: the submission needs its second walk.
void vk_stereo_touch(void);
// A draw of the left walk uses the scene's camera (cam) or samples an image that exists per eye: the targets of its
// pass exist per eye from now on.
void vk_stereo_mark_targets(struct VkExec *ex, int cam);
int vk_stereo_targets(const struct VkExec *ex);   // any target of the resolved pass exists per eye
// The eye's copy of the camera block at addr, made once per walk and shared by the recording threads. find: 1 when
// there is one, in *out, 2 when the block is known to hold no scene camera, 0 when nobody looked yet.
int vk_stereo_block_find(uint64_t addr, uint32_t size, uint64_t cam, VkDescriptorBufferInfo *out);
void vk_stereo_block_put(uint64_t addr, uint32_t size, uint64_t cam, const VkDescriptorBufferInfo *bi);   // NULL: none

// ---- the images (vk_texture.c)
int vk_stereo_is(const VkTexImage *img);   // the image exists per eye
int vk_stereo_has(VkImage image);          // the same by the left walk's handle, without a lock
void vk_stereo_mark(const VkTexImage *img);
int vk_stereo_twins(VkCommandBuffer cb);   // makes the missing right images, with the left's content; how many exist
void vk_stereo_swap(void);                 // exchanges the eyes' images in the registry
void vk_stereo_drop(void);                 // 3D is off: every image is one again
int vk_stereo_own_memory(VkCommandBuffer cb);
void vk_stereo_gone(const VkTexImage *img);   // vk_stereo.c: the image goes, or is one for both eyes again (texture lock held)
// The two images of a texture as the present shows them; *right is VK_NULL_HANDLE when there is one for both.
const VkTexImage *vk_stereo_eyes(const tex_t *t, VkImage *left, VkImage *right);
void vk_stereo_log_images(void);

void vk_stereo_release(void);              // vk_device.c destroy_all
#endif
