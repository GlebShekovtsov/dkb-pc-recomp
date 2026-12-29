// SPDX-License-Identifier: GPL-3.0-or-later
// Stereoscopic 3D on LeiaSR displays, Linux: the two eyes' pictures woven by the LeiaSR runtime for Linux
// (github.com/LeiaInc/LeiaSR-Runtime, 1.39 and later: a package with the SR service, the eye tracker and
// libLeiaSR_runtime.so). Adapted from SMO-Recomp, runtime/nvn/vulkan/leiasr_linux.c (MIT, Copyright (c) 2026 Peiikai;
// THIRD_PARTY_NOTICES.md).
//
// Unlike the software for Windows (vk_leia.c: C++ classes and Direct3D 11), this runtime has a C API with a Vulkan
// weaver, so all stays on the game's own device: both eyes go into one image side by side, the weaver records its pass
// into the present's command buffer, into an image of the window's size, and that image is copied into the window pixel
// for pixel.
//
// The runtime is loaded when the mode is first used, found as Leia's own loader finds it: SR_RUNTIME_PATH, the
// "library_path" of /etc/leia/sr/1/active_runtime.json (the package writes it), the library search path.
// srNegotiateVersion and srGetDispatchTable hand over a table of functions whose order is the API's frozen ABI (the
// SDK's sr_loader.h: slots are only ever appended), so the few used here are declared at their place and no SDK file is
// needed.
//
// Where the weave lands on the panel decides which pixels each eye sees. X11 and XWayland: the weaver reads the
// window's place from its X11 id. Native Wayland tells a client nothing of the kind, so only a window that fills the 3D
// screen is woven there (origin 0, 0), as in Leia's own example. The window has to be in the panel's own pixels: under
// XWayland with a fractional desktop scale it isn't (SDL_VIDEO_DRIVER=wayland and full screen then).
//
// Encoded values in and out (UNORM): the weaver derives its sRGB conversions from the formats it is told, so it weaves
// in linear light, which its crosstalk correction needs (vk_leia.c).
//
// DKB_LEIASR_TEST=1: a stand-in for the runtime, the left half of the window from the left eye's picture and the right
// half from the right eye's.
#ifdef __linux__
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <SDL3/SDL.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "stereo.h"
#include "vk_leia.h"
#include "platform/platform.h"

SDL_Window *gfx_window_sdl(void);   // gfx_window_sdl.c

// ---- the API (sr_*.h, 1.0): results are 0 for success, negative for errors
typedef int32_t SrResult;
typedef void *SrHandle;
enum { SR_TYPE_INSTANCE = 1, SR_TYPE_DISPLAY = 2, SR_TYPE_WEAVER_VULKAN = 9, SR_TYPE_LENS = 10 };
#define SR_API_VERSION_1_0 (1ull << 48)
typedef struct { int32_t type; const void *next; uint64_t api_version; int32_t network_mode; uint32_t lens_preference; const char *name; } SrInstanceInfo;
typedef struct { int32_t type; const void *next; void *more[2]; } SrDisplayInfo;   // more: room, nothing of it is used
typedef struct { int32_t type; const void *next; uint32_t admin; } SrLensInfo;
typedef struct { int32_t type; const void *next; VkDevice device; VkPhysicalDevice phys; VkQueue queue; VkCommandPool pool; uint64_t window; } SrWeaverInfo;

typedef void (*SrSlot)(void);
typedef struct {   // the table's order on every platform but Windows, up to the last one used
    SrResult (*CreateInstance)(const SrInstanceInfo *, SrHandle *);                               // 0
    SrSlot s1;
    SrResult (*Initialize)(SrHandle inst);                                                        // 2
    SrResult (*GetRuntimeVersion)(SrHandle inst, char *, uint32_t);                               // 3
    SrResult (*CreateDisplay)(SrHandle inst, const SrDisplayInfo *, SrHandle *);                  // 4
    SrSlot s5[2];
    SrResult (*DisplayGetPhysicalResolution)(SrHandle display, int32_t *, int32_t *);             // 7
    SrSlot s8[5];
    SrResult (*DisplayIsValid)(SrHandle display, uint32_t *);                                     // 13
    SrSlot s14[13];
    SrResult (*WeaverWeave)(SrHandle weaver);                                                     // 27
    SrSlot s28[14];
    SrResult (*CreateLens)(SrHandle inst, const SrLensInfo *, SrHandle *);                        // 42
    SrSlot s43;
    SrResult (*LensEnable)(SrHandle lens);                                                        // 44
    SrResult (*LensDisable)(SrHandle lens);                                                       // 45
    SrSlot s46[12];
    SrResult (*CreateWeaverVulkan)(SrHandle inst, const SrWeaverInfo *, SrHandle *);              // 58
    SrResult (*WeaverSetInputTextureVulkan)(SrHandle weaver, VkImageView, int32_t w, int32_t h, VkFormat);
    SrResult (*WeaverSetOutputFrameBufferVulkan)(SrHandle weaver, VkFramebuffer, int32_t w, int32_t h, VkFormat);
    SrResult (*WeaverSetCommandBufferVulkan)(SrHandle weaver, VkCommandBuffer);
    SrResult (*WeaverSetViewportVulkan)(SrHandle weaver, int32_t left, int32_t top, int32_t right, int32_t bottom);
    SrResult (*WeaverSetScissorRectVulkan)(SrHandle weaver, int32_t left, int32_t top, int32_t right, int32_t bottom);
    SrResult (*WeaverSetPresentOrigin)(SrHandle weaver, int32_t x, int32_t y);                    // 64
} SrTable;
#define SLOT_IS(f, n) _Static_assert(offsetof(SrTable, f) == (n) * sizeof(void *), #f)
SLOT_IS(Initialize, 2); SLOT_IS(DisplayGetPhysicalResolution, 7); SLOT_IS(DisplayIsValid, 13); SLOT_IS(WeaverWeave, 27);
SLOT_IS(CreateLens, 42); SLOT_IS(LensEnable, 44); SLOT_IS(CreateWeaverVulkan, 58); SLOT_IS(WeaverSetPresentOrigin, 64);
_Static_assert(sizeof(SrInstanceInfo) == 40 && sizeof(SrWeaverInfo) == 56, "the LeiaSR ABI is 64-bit");

typedef struct { VkImage img; VmaAllocation mem; VkImageView view; } Pic;
static struct {
    int tried, failed;           // failed: nothing more is tried until the mode is chosen again
    char status[200];
    SrTable sr;
    SrHandle inst, display, lens, weaver;
    int wayland, display_ok;
    uint64_t display_ns;         // when the display was last asked about
    int32_t panel_w, panel_h;
    VkCommandPool pool;          // the weaver's own uploads
    VkRenderPass rp;
    Pic a, b;                    // both eyes side by side; the weaver's output, the window's size
    VkFramebuffer fb;            // b
    uint32_t w, h;
    VkFormat fmt;
    int lens_now;                // 1 on, -1 off, 0 not said yet
    int woven;                   // b holds this frame's picture
} L;

static int leia_test(void) {
    static int v = -1;
    if (v < 0) v = cfg_bool("DKB_LEIASR_TEST");
    return v;
}

static void say(const char *why) {   // the menu shows it; logged when it changes
    if (!strcmp(L.status, why)) return;
    snprintf(L.status, sizeof L.status, "%s", why);
    if (*why) rt_log("leiasr: off: %s", why);
}
static int fail(const char *why) { L.failed = 1; say(why); return 0; }
const char *vk_leia_status(void) {
    if (L.tried || leia_test()) return L.status;
    return vk_leia_installed() ? "" : "the display's software (the LeiaSR runtime for Linux) is not installed";
}

// ---- the runtime's library
static int runtime_path(char *out, size_t n) {
    const char *e = getenv("SR_RUNTIME_PATH");
    if (e && *e) { snprintf(out, n, "%s", e); return 1; }
    FILE *f = fopen("/etc/leia/sr/1/active_runtime.json", "rb");
    if (!f) return 0;
    char b[4096];
    b[fread(b, 1, sizeof b - 1, f)] = 0;
    fclose(f);
    char *p = strstr(b, "\"library_path\"");
    p = p ? strchr(p + 14, ':') : NULL;
    p = p ? strchr(p, '"') : NULL;
    char *end = p ? strchr(p + 1, '"') : NULL;
    if (!end || end == p + 1) return 0;
    *end = 0;
    snprintf(out, n, "%s", p + 1);
    return 1;
}
static SDL_SharedObject *runtime_open(void) {
    char path[1024];
    SDL_SharedObject *so = runtime_path(path, sizeof path) ? SDL_LoadObject(path) : NULL;
    return so ? so : SDL_LoadObject("libLeiaSR_runtime.so");
}
int vk_leia_installed(void) {   // asked once
    static volatile int have = -1;
    if (have < 0) {
        char path[1024];
        FILE *f = runtime_path(path, sizeof path) ? fopen(path, "rb") : NULL;
        int h = f != NULL;
        if (f) fclose(f);
        if (!h) {
            SDL_SharedObject *so = SDL_LoadObject("libLeiaSR_runtime.so");
            h = so != NULL;
            if (so) SDL_UnloadObject(so);
        }
        have = h;
    }
    return have > 0;
}

static int load_runtime(void) {
    // One answer for the whole run (vk_present.c leia_window)
    SDL_SharedObject *so = vk_leia_installed() ? runtime_open() : NULL;
    if (!so) {
        rt_log("leiasr: %s", vk_leia_installed() ? SDL_GetError() : "no runtime found when the game started");
        return fail("the display's software (the LeiaSR runtime for Linux) is not installed");
    }
    SrResult (*negotiate)(uint64_t) = (SrResult (*)(uint64_t))SDL_LoadFunction(so, "srNegotiateVersion");
    SrResult (*get_table)(SrTable *, size_t) = (SrResult (*)(SrTable *, size_t))SDL_LoadFunction(so, "srGetDispatchTable");
    if (!negotiate || !get_table || negotiate(SR_API_VERSION_1_0) < 0 || get_table(&L.sr, sizeof L.sr) < 0)
        return fail("this LeiaSR runtime's interface is not the one the game uses (1.39 or later is needed)");
    const SrTable *t = &L.sr;
    if (!t->CreateInstance || !t->Initialize || !t->CreateDisplay || !t->DisplayGetPhysicalResolution || !t->DisplayIsValid ||
        !t->WeaverWeave || !t->CreateLens || !t->LensEnable || !t->LensDisable || !t->CreateWeaverVulkan ||
        !t->WeaverSetInputTextureVulkan || !t->WeaverSetOutputFrameBufferVulkan || !t->WeaverSetCommandBufferVulkan ||
        !t->WeaverSetViewportVulkan || !t->WeaverSetScissorRectVulkan || !t->WeaverSetPresentOrigin)
        return fail("this LeiaSR runtime has no Vulkan weaver (1.39 or later is needed)");
    return 1;
}

static int start(void) {
    if (!load_runtime()) return 0;
    VkCtx *c = vk_ctx();
    SDL_Window *win = gfx_window_sdl();
    const char *drv = SDL_GetCurrentVideoDriver();
    L.wayland = drv && !strcmp(drv, "wayland");
    SrInstanceInfo ii = {.type = SR_TYPE_INSTANCE, .api_version = SR_API_VERSION_1_0, .name = "DKB Recomp"};
    SrResult r = L.sr.CreateInstance(&ii, &L.inst);
    if (r < 0 || !L.inst) { rt_log("leiasr: srCreateInstance: %d", r); return fail("the display's service is not running"); }
    char ver[64] = "";
    if (L.sr.GetRuntimeVersion) L.sr.GetRuntimeVersion(L.inst, ver, sizeof ver);
    SrDisplayInfo di = {.type = SR_TYPE_DISPLAY};
    r = L.sr.CreateDisplay(L.inst, &di, &L.display);
    if (r < 0 || !L.display) { rt_log("leiasr: srCreateDisplay: %d", r); return fail("no LeiaSR display was found"); }

    VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = c->gfx_family,
                                  .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT};
    if (!L.pool && vkCreateCommandPool(c->device, &pi, NULL, &L.pool) != VK_SUCCESS) return fail("no command pool for the weaver");
    // Wayland: the window is only a key to the weaver, its origin is said below
    uint64_t id = L.wayland ? (uint64_t)(uintptr_t)win
                            : (uint64_t)SDL_GetNumberProperty(SDL_GetWindowProperties(win), SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0);
    SrWeaverInfo wi = {SR_TYPE_WEAVER_VULKAN, NULL, c->device, c->phys, c->gfx_queue, L.pool, id};
    vk_queue_lock();   // it uploads its tables through the queue and waits for it
    r = L.sr.CreateWeaverVulkan(L.inst, &wi, &L.weaver);
    vk_queue_unlock();
    if (r < 0 || !L.weaver) {
        rt_log("leiasr: srCreateWeaverVulkan: %d", r);
        L.weaver = NULL;
        return fail("the display's weaver could not be made");
    }
    if (L.wayland) L.sr.WeaverSetPresentOrigin(L.weaver, 0, 0);
    SrLensInfo li = {.type = SR_TYPE_LENS};
    r = L.sr.CreateLens(L.inst, &li, &L.lens);
    if (r < 0) { rt_log("leiasr: srCreateLens: %d", r); L.lens = NULL; }   // no service: no lens to switch
    r = L.sr.Initialize(L.inst);
    if (r < 0) { rt_log("leiasr: srInitialize: %d", r); return fail("the LeiaSR runtime failed to start"); }
    rt_log("leiasr: runtime %s, %s window", *ver ? ver : "(no version)", L.wayland ? "Wayland" : "X11");
    return 1;
}

static void lens(int on) {
    const int want = on ? 1 : -1;
    if (!L.lens || L.lens_now == want) return;
    SrResult r = on ? L.sr.LensEnable(L.lens) : L.sr.LensDisable(L.lens);
    rt_log("leiasr: lens %s%s", on ? "on (3D)" : "off (2D)", r < 0 ? ": refused" : "");
    L.lens_now = want;
}

// ---- the images
static void pic_free(Pic *p) {
    VkCtx *c = vk_ctx();
    if (p->view) vkDestroyImageView(c->device, p->view, NULL);
    if (p->img) vmaDestroyImage(c->vma, p->img, p->mem);
    memset(p, 0, sizeof *p);
}
static int pic_make(Pic *p, uint32_t w, uint32_t h) {
    VkCtx *c = vk_ctx();
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = L.fmt,
                            .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ci, &ai, &p->img, &p->mem, NULL) != VK_SUCCESS) { p->img = VK_NULL_HANDLE; return 0; }
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = p->img, .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                .format = L.fmt, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &p->view) != VK_SUCCESS) { p->view = VK_NULL_HANDLE; return 0; }
    return 1;
}
static void images_free(void) {
    VkCtx *c = vk_ctx();
    if (!L.a.img && !L.b.img && !L.rp) return;
    vk_queue_lock();
    vkDeviceWaitIdle(c->device);
    vk_queue_unlock();
    if (L.fb) vkDestroyFramebuffer(c->device, L.fb, NULL);
    if (L.rp) vkDestroyRenderPass(c->device, L.rp, NULL);
    L.fb = VK_NULL_HANDLE, L.rp = VK_NULL_HANDLE;
    pic_free(&L.a);
    pic_free(&L.b);
    L.w = L.h = 0;
}
static int size_to(uint32_t w, uint32_t h, VkFormat fmt) {
    if (L.fb && L.w == w && L.h == h && L.fmt == fmt) return 1;
    VkCtx *c = vk_ctx();
    images_free();
    L.fmt = fmt;
    // what the weaver's pipeline is made for: one colour attachment, no subpass dependencies
    VkAttachmentDescription at = {.format = fmt, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                  .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                  .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                  .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                  .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub = {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1, .pColorAttachments = &ref};
    VkRenderPassCreateInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 1, .pAttachments = &at,
                                 .subpassCount = 1, .pSubpasses = &sub};
    VkFramebufferCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .attachmentCount = 1, .width = w, .height = h, .layers = 1};
    int ok = pic_make(&L.a, 2 * w, h) && pic_make(&L.b, w, h) && vkCreateRenderPass(c->device, &ri, NULL, &L.rp) == VK_SUCCESS;
    if (ok) {
        fi.renderPass = L.rp, fi.pAttachments = &L.b.view;
        ok = vkCreateFramebuffer(c->device, &fi, NULL, &L.fb) == VK_SUCCESS;
    }
    if (!ok) { images_free(); return fail("no images for the weaver"); }
    L.w = w, L.h = h;
    rt_log("leiasr: window %ux%u, two eyes of that size", w, h);
    return 1;
}

static int ready(uint32_t w, uint32_t h, VkFormat fmt) {
    if (L.failed) return 0;
    if (fmt != VK_FORMAT_B8G8R8A8_UNORM && fmt != VK_FORMAT_R8G8B8A8_UNORM) { say("the window's image format is not one the weaver takes"); return 0; }
    if (!leia_test()) {
        if (!L.tried) {
            L.tried = 1;
            if (!start()) return 0;
        }
        // The display is asked about twice a second: it can be switched on, off and unplugged.
        uint64_t now = plat_now_ns();
        if (!L.display_ns || now - L.display_ns > 500000000ull) {
            uint32_t valid = 0;
            L.display_ns = now;
            L.display_ok = L.sr.DisplayIsValid(L.display, &valid) >= 0 && valid;
            if (L.display_ok && L.sr.DisplayGetPhysicalResolution(L.display, &L.panel_w, &L.panel_h) < 0) L.panel_w = L.panel_h = 0;
        }
        if (!L.display_ok) { say("no LeiaSR display was found"); return 0; }
        if (L.wayland) {
            const int full = (SDL_GetWindowFlags(gfx_window_sdl()) & SDL_WINDOW_FULLSCREEN) != 0;
            const uint32_t pw = (uint32_t)L.panel_w, ph = (uint32_t)L.panel_h;
            if (!full || !(!pw || (w == pw && h == ph) || (w == ph && h == pw))) {
                say("on Wayland the window has to fill the 3D screen (borderless)");
                return 0;
            }
        }
    }
    if (!size_to(w, h, fmt)) return 0;
    say("");
    return 1;
}
int vk_leia_ready(uint32_t w, uint32_t h, VkFormat fmt) {
    const int ok = ready(w, h, fmt);
    lens(ok);
    stereo_leia_ready(ok);
    return ok;
}

static void layout(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, .oldLayout = from,
                               .newLayout = to, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img,
                               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

void vk_leia_take(VkCommandBuffer cb, VkImage pair) {
    const VkImageLayout SRC = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, DST = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        READ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, OUT = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    const int32_t w = (int32_t)L.w, h = (int32_t)L.h;
    if (leia_test()) {
        VkImageCopy r[2] = {{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {L.w / 2, L.h, 1}},
                            {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {w + w / 2, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {w / 2, 0, 0}, {L.w - L.w / 2, L.h, 1}}};
        layout(cb, L.b.img, VK_IMAGE_LAYOUT_UNDEFINED, DST);
        vkCmdCopyImage(cb, pair, SRC, L.b.img, DST, 2, r);
        layout(cb, L.b.img, DST, SRC);
        L.woven = 1;
        return;
    }
    VkImageCopy r = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {2 * L.w, L.h, 1}};
    layout(cb, L.a.img, VK_IMAGE_LAYOUT_UNDEFINED, DST);
    vkCmdCopyImage(cb, pair, SRC, L.a.img, DST, 1, &r);
    layout(cb, L.a.img, DST, READ);
    layout(cb, L.b.img, VK_IMAGE_LAYOUT_UNDEFINED, OUT);
    const SrTable *sr = &L.sr;
    sr->WeaverSetInputTextureVulkan(L.weaver, L.a.view, 2 * w, h, L.fmt);
    sr->WeaverSetOutputFrameBufferVulkan(L.weaver, L.fb, w, h, L.fmt);
    sr->WeaverSetViewportVulkan(L.weaver, 0, 0, w, h);   // edges, not sizes
    sr->WeaverSetScissorRectVulkan(L.weaver, 0, 0, w, h);
    sr->WeaverSetCommandBufferVulkan(L.weaver, cb);
    vk_queue_lock();   // it waits for the queue when its tables changed: another display, a new calibration
    SrResult res = sr->WeaverWeave(L.weaver);
    vk_queue_unlock();
    layout(cb, L.b.img, OUT, SRC);
    L.woven = res >= 0;
    if (res < 0) {
        rt_log("leiasr: srWeaverWeave: %d", res);
        fail("the display's weaver failed while weaving");
        stereo_leia_ready(0);
    }
}

int vk_leia_split(VkSemaphore *sem, uint64_t *value) { (void)sem, (void)value; return 0; }
int vk_leia_weave(void) { return L.woven; }
uint64_t vk_leia_woven(void) { return 0; }

void vk_leia_give(VkCommandBuffer cb, VkImage window) {
    VkImageCopy r = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {L.w, L.h, 1}};
    vkCmdCopyImage(cb, L.b.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, window, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
}

// The runtime's objects stay for the next time (its weaver is made once per window); the lens goes to 2D and the
// images go. After a failure the mode chosen again tries again.
void vk_leia_idle(void) {
    if (!L.tried && !L.a.img) return;
    lens(0);
    images_free();
    if (L.failed && !L.weaver) L.tried = 0;
    L.failed = 0;
    L.status[0] = 0;
    stereo_leia_ready(0);
}
void vk_leia_release(void) {
    vk_leia_idle();
    if (L.pool && !L.weaver) { vkDestroyCommandPool(vk_ctx()->device, L.pool, NULL); L.pool = VK_NULL_HANDLE; }
}
#endif
