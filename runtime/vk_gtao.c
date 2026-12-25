// Ambient occlusion (DKB_AO = off|medium|high, F1 Display; off by default; Bananza). Bananza's own scene has no
// screen-space occlusion of this kind, so this is an addition, as in Super Odyssey PC Recomp (its
// runtime/nvn/vulkan/gtao.c, MIT, whose shaders runtime/shaders/gtao.comp and gtao_fs.frag adapt): XeGTAO-style horizon
// occlusion from the scene's depth and the game's camera projection, the same depth and camera block the temporal
// upscalers note at the scene's draws (vk_dlss.c vk_dlss_scene_draw, vk_scene_depth).
//
// Where: at the game's upscaler dispatch (vk_exec_draw.c op_dispatch, gtao_on_input), before it reads its input, the
// graded 3D picture at the scene's size without the HUD. Two steps at that size:
//   1. compute: the visibility per pixel and its distance into an RG16F image (medium: one result per 2x2 pixels);
//   2. a full-screen draw into the upscaler's input: a depth-aware average of step 1, faded out with distance,
//      multiplied into the colour by the blend. Where the game has moved the picture since it drew the depth (the
//      wardrobe, vk_dlss.c vk_scene_moved), each pixel takes the occlusion of the place it came from.
// The upscaler, DLSS or FSR then scale the occluded picture. Not run with DKB_DLSS_PRE_TONEMAP (its input there is
// the sidecar's), nor when the noted depth is not the input's size (a frame without the scene: menus, loads).
// Tuning knobs, read once: DKB_AO_RADIUS (world units, default 3), DKB_AO_STRENGTH (0.85), DKB_AO_POWER (1.6),
// DKB_AO_FADE (distance where it starts to fade, gone at twice it; 80), DKB_AO_DEBUG=1 (the occlusion alone).
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "vk.h"
#include "vk_exec.h"

#include "gtao_fs_spv.h"
#include "gtao_spv.h"
#include "gtao_vs_spv.h"

#define NPIPE 4

static struct {
    int tried, ok, released;
    VkDescriptorSetLayout cdsl, gdsl;
    VkPipelineLayout cpl, gpl;
    VkPipeline cpipe;
    struct { VkFormat f; VkPipeline p; } g[NPIPE];
    VkSampler samp;
    VkImage img;
    VmaAllocation mem;
    VkImageView view;
    uint32_t w, h;
    float radius, strength, power, fade;
    int debug;
} A;

static float knob(const char *name, float def) {
    const char *e = getenv(name);
    return e && *e ? (float)atof(e) : def;
}

// 0 off, 1 medium (step 1 at half the size each way), 2 high. Read once a frame: vk_gtao_wanted runs at every draw
// (vk_scene_wanted), on the replay thread and the DKB_REPLAY_PAR helpers, and cfg_value is a getenv and a table scan.
static int level(void) {
    static uint64_t seen = ~0ull;
    static int lv;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (f != __atomic_load_n(&seen, __ATOMIC_RELAXED)) {
        const char *v = cfg_value("DKB_AO");
        __atomic_store_n(&lv, !strcmp(v, "high") ? 2 : !strcmp(v, "medium") ? 1 : 0, __ATOMIC_RELAXED);
        __atomic_store_n(&seen, f, __ATOMIC_RELAXED);
    }
    return __atomic_load_n(&lv, __ATOMIC_RELAXED);
}

static int usable(void) {
    return !__atomic_load_n(&A.released, __ATOMIC_RELAXED) &&
           (!__atomic_load_n(&A.tried, __ATOMIC_RELAXED) || __atomic_load_n(&A.ok, __ATOMIC_RELAXED));
}

int vk_gtao_wanted(void) { return !rt_game_version && level() > 0 && usable(); }

static VkShaderModule module(VkDevice d, const uint32_t *code, size_t size) {
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
    VkShaderModule m = VK_NULL_HANDLE;
    return vkCreateShaderModule(d, &mi, NULL, &m) == VK_SUCCESS ? m : VK_NULL_HANDLE;
}

static int init(void) {
    A.tried = 1;
    VkDevice d = vk_ctx()->device;
    A.radius = knob("DKB_AO_RADIUS", 3.0f), A.strength = knob("DKB_AO_STRENGTH", 0.85f);
    A.power = knob("DKB_AO_POWER", 1.6f), A.fade = knob("DKB_AO_FADE", 80.0f);
    A.debug = getenv("DKB_AO_DEBUG") && atoi(getenv("DKB_AO_DEBUG"));
    VkDescriptorSetLayoutBinding cb[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutBinding gb[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 2, .pBindings = cb};
    VkDescriptorSetLayoutCreateInfo gci = dci;
    gci.pBindings = gb;
    VkPushConstantRange cpr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 64}, gpr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 48};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    if (!vk_pipeline_push_fn() || vkCreateDescriptorSetLayout(d, &dci, NULL, &A.cdsl) != VK_SUCCESS ||
        vkCreateDescriptorSetLayout(d, &gci, NULL, &A.gdsl) != VK_SUCCESS ||
        vkCreateSampler(d, &si, NULL, &A.samp) != VK_SUCCESS)
        goto fail;
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &A.cdsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &cpr};
    if (vkCreatePipelineLayout(d, &li, NULL, &A.cpl) != VK_SUCCESS) goto fail;
    li.pSetLayouts = &A.gdsl, li.pPushConstantRanges = &gpr;
    if (vkCreatePipelineLayout(d, &li, NULL, &A.gpl) != VK_SUCCESS) goto fail;
    VkShaderModule m = module(d, gtao_spv, sizeof gtao_spv);
    if (!m) goto fail;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = A.cpl};
    VkResult r = vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, NULL, &A.cpipe);
    vkDestroyShaderModule(d, m, NULL);
    if (r != VK_SUCCESS) goto fail;
    return A.ok = 1;
fail:
    rt_log("ao: the ambient occlusion passes could not be set up: off for this run");
    return A.ok = 0;
}

// Step 2's pipeline for the picture's format: the picture times the occlusion (debug: the occlusion alone)
static VkPipeline apply_pipeline(VkFormat fmt) {
    int i = 0;
    for (; i < NPIPE && A.g[i].p; i++)
        if (A.g[i].f == fmt) return A.g[i].p;
    if (i == NPIPE) return VK_NULL_HANDLE;
    VkDevice d = vk_ctx()->device;
    VkShaderModule vs = module(d, gtao_vs_spv, sizeof gtao_vs_spv), fs = module(d, gtao_fs_spv, sizeof gtao_fs_spv);
    VkPipeline p = VK_NULL_HANDLE;
    if (vs && fs) {
        VkPipelineShaderStageCreateInfo st[2] = {
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
             .module = vs, .pName = "main"},
            {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
             .module = fs, .pName = "main"}};
        VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                     .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
        VkPipelineViewportStateCreateInfo vps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                     .polygonMode = VK_POLYGON_MODE_FILL,
                                                     .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f};
        VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                                   .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
        VkPipelineDepthStencilStateCreateInfo ds = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState ba = {
            .blendEnable = !A.debug, .srcColorBlendFactor = VK_BLEND_FACTOR_ZERO,
            .dstColorBlendFactor = VK_BLEND_FACTOR_SRC_COLOR, .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO, .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT};
        VkPipelineColorBlendStateCreateInfo cbs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                                   .attachmentCount = 1, .pAttachments = &ba};
        VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT};
        VkPipelineDynamicStateCreateInfo dy = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                               .dynamicStateCount = 2, .pDynamicStates = dyn};
        VkPipelineRenderingCreateInfo ri = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                            .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt};
        VkGraphicsPipelineCreateInfo gi = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &ri,
                                           .stageCount = 2, .pStages = st, .pVertexInputState = &vi,
                                           .pInputAssemblyState = &ia, .pViewportState = &vps,
                                           .pRasterizationState = &rs, .pMultisampleState = &ms,
                                           .pDepthStencilState = &ds, .pColorBlendState = &cbs, .pDynamicState = &dy,
                                           .layout = A.gpl};
        if (vkCreateGraphicsPipelines(d, VK_NULL_HANDLE, 1, &gi, NULL, &p) != VK_SUCCESS) p = VK_NULL_HANDLE;
    }
    if (vs) vkDestroyShaderModule(d, vs, NULL);
    if (fs) vkDestroyShaderModule(d, fs, NULL);
    if (!p) {
        rt_log("ao: no blend pipeline for the picture's format %d: ambient occlusion off for this run", (int)fmt);
        A.ok = 0;
        return VK_NULL_HANDLE;
    }
    A.g[i].f = fmt, A.g[i].p = p;
    return p;
}

static void free_image(void) {
    VkCtx *c = vk_ctx();
    if (A.view) vkDestroyImageView(c->device, A.view, NULL);
    if (A.img) vmaDestroyImage(c->vma, A.img, A.mem);
    A.view = VK_NULL_HANDLE, A.img = VK_NULL_HANDLE, A.w = A.h = 0;
}

static int make_image(uint32_t w, uint32_t h) {
    if (A.img && A.w == w && A.h == h) return 1;
    VkCtx *c = vk_ctx();
    if (A.img) {   // a new size (rare): the old image goes once the work recorded with it is done
        vk_defer_view(A.view);
        vk_defer_image(A.img, A.mem);
        A.view = VK_NULL_HANDLE, A.img = VK_NULL_HANDLE, A.w = A.h = 0;
    }
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R16G16_SFLOAT, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ci, &ai, &A.img, &A.mem, NULL) != VK_SUCCESS) {
        A.img = VK_NULL_HANDLE;
        return 0;
    }
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = A.img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = ci.format,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &A.view) != VK_SUCCESS) {
        A.view = VK_NULL_HANDLE;
        free_image();
        return 0;
    }
    A.w = w, A.h = h;
    return 1;
}

static void full_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}

int vk_gtao_record(VkCommandBuffer cb, const VkTexImage *color) {
    if (A.released || (!A.tried && !init())) return 0;
    if (!A.ok) return 0;
    VkImageView zv;
    float pj[16];
    int moved[2] = {0, 0};
    // first, so the note is used up even when this input cannot take the pass
    if (!vk_scene_depth(color->width, color->height, &zv, pj, moved) ||
        !(color->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        return 0;
    // the camera block's projection (vk_dlss.c CAM_BLOCK): OpenGL style, row-major, its z row 0 0 p10 p11
    if (!(fabsf(pj[0]) > 1e-4f && fabsf(pj[5]) > 1e-4f && fabsf(pj[11]) > 1e-6f && isfinite(pj[10]))) return 0;
    VkPipeline gp = apply_pipeline(color->format);
    VkImageView cv = vk_exec_target_view(color, color->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    int step = level() == 1 ? 2 : 1;
    uint32_t w = color->width, h = color->height, aw = (w + step - 1) / step, ah = (h + step - 1) / step;
    if (!gp || !cv || !make_image(aw, ah)) return 0;
    static int logged;
    if (!logged++) {
        float n = fabsf(pj[11] / (pj[10] - 1)), f = fabsf(pj[11] / (pj[10] + 1));
        rt_log("ao: on at %ux%u (%s), near %.2f far %.1f, fov %.1f deg, radius %.2f strength %.2f%s", w, h,
               cfg_value("DKB_AO"), n, f, 2 * atanf(1 / fabsf(pj[5])) * 57.2958f, A.radius, A.strength,
               A.debug ? " (debug view)" : "");
    }
    static int moved_logged;
    if ((moved[0] || moved[1]) && !moved_logged++)
        rt_log("ao: the game moved the picture by %d,%d pixels after drawing it; the occlusion follows", moved[0], moved[1]);
    PFN_vkCmdPushDescriptorSetKHR push = vk_pipeline_push_fn();
    full_barrier(cb);
    // step 1
    VkDescriptorImageInfo zi = {A.samp, zv, VK_IMAGE_LAYOUT_GENERAL}, oi = {VK_NULL_HANDLE, A.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &zi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi}};
    // the image's previous contents are not needed (UNDEFINED); it stays in GENERAL for both steps
    VkImageMemoryBarrier2 ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = A.img,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                           .pImageMemoryBarriers = &ib};
    vkCmdPipelineBarrier2(cb, &di);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, A.cpipe);
    rec_push(push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, A.cpl, 0, 2, wr);
    float c[16] = {pj[0], pj[5], pj[2], pj[6], pj[10], pj[11], A.radius, 0.6f,
                   (float)w, (float)h, 0.12f * (float)h, A.power, 0.0f, (float)step, 0.0f, 0.0f};
    vkCmdPushConstants(cb, A.cpl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof c, c);
    vkCmdDispatch(cb, (aw + 7) / 8, (ah + 7) / 8, 1);
    full_barrier(cb);
    // step 2
    VkDescriptorImageInfo ai = {A.samp, A.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet gw[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ai},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &zi}};
    VkRenderingAttachmentInfo att = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = cv,
                                     .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
                                     .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
    VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {w, h}}, .layerCount = 1,
                          .colorAttachmentCount = 1, .pColorAttachments = &att};
    vkCmdBeginRendering(cb, &ri);
    VkViewport vp = {0, 0, (float)w, (float)h, 0, 1};
    VkRect2D sc = {{0, 0}, {w, h}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gp);
    vkCmdSetViewportWithCount(cb, 1, &vp);
    vkCmdSetScissorWithCount(cb, 1, &sc);
    rec_push(push, cb, VK_PIPELINE_BIND_POINT_GRAPHICS, A.gpl, 0, 2, gw);
    float a[12] = {A.strength, A.fade, A.fade * 2.0f, (float)A.debug, pj[10], pj[11], (float)step, 0.0f,
                   (float)moved[0], (float)moved[1], 0.0f, 0.0f};
    vkCmdPushConstants(cb, A.gpl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof a, a);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    full_barrier(cb);
    return 1;
}

// From vk_device.c destroy_all, after the replay has drained (as vk_fsr_destroy): nothing records with these any more.
void vk_gtao_release(void) {
    VkCtx *c = vk_ctx();
    A.released = 1;
    if (!c || !A.tried) return;
    free_image();
    for (int i = 0; i < NPIPE; i++)
        if (A.g[i].p) vkDestroyPipeline(c->device, A.g[i].p, NULL);
    if (A.cpipe) vkDestroyPipeline(c->device, A.cpipe, NULL);
    if (A.cpl) vkDestroyPipelineLayout(c->device, A.cpl, NULL);
    if (A.gpl) vkDestroyPipelineLayout(c->device, A.gpl, NULL);
    if (A.cdsl) vkDestroyDescriptorSetLayout(c->device, A.cdsl, NULL);
    if (A.gdsl) vkDestroyDescriptorSetLayout(c->device, A.gdsl, NULL);
    if (A.samp) vkDestroySampler(c->device, A.samp, NULL);
    memset(&A, 0, sizeof A);
    A.released = 1;   // a late call from the replay does not set the passes up again
}
