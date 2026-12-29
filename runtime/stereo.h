// SPDX-License-Identifier: GPL-3.0-or-later
// Stereoscopic 3D: the settings, the two eyes' cameras and the auto-convergence. No Vulkan here: vk_stereo.c keeps the
// second eye's images and puts the two pictures together, vk_exec.c walks each submission once per eye.
//
// How it works. The game draws one view. With 3D on, the replay records each of the game's submissions twice, first
// for the left eye and then for the right, each into its own images. The two walks differ in the camera alone: the
// game hands its shaders the camera as matrices in a few uniform blocks (below), and the copy of such a block that a
// draw binds gets those matrices replaced by the eye's. What a shader derives from the camera (positions, screen
// coordinates, a position rebuilt from the depth buffer, the light clusters) is then that eye's, so lighting, fog,
// decals and shadows come out right without fixes per shader. Whatever does not depend on the camera (shadow maps,
// environment cubemaps, particle simulation, texture generation) is drawn once and shared.
//
// One thing made for the game's camera reaches the shaders ready-made: the grid that tells which lamps and other local
// lights reach a part of the view, which the game's CPU code fills. Each eye gets its own (stereo_light_grid); with the
// game's, a light ended at a straight edge once the pictures were more than a cell apart.
//
// The eye's camera is the game's moved sideways by s with its frustum sheared back (parallel axes, no toe-in):
// view x' = x - e s, P02' = P02 - e S, with e = -1 for the left eye and +1 for the right, S the separation (the
// parallax of an infinitely far point as a share of the picture's width) and s = S C / P00. A point at the view depth C
// (the convergence) lands at the same place in both pictures, the plane of the screen; a farther one goes into the
// screen, a nearer one comes out of it.
//
// The auto-convergence is adapted from smrpg-recomp (runtime/nvn/stereo.c, MIT, Copyright (c) 2026 Peiikai and
// smrpg-recomp contributors; THIRD_PARTY_NOTICES.md).
#ifndef STEREO_H
#define STEREO_H
#include <stddef.h>
#include <stdint.h>

enum { STEREO_OFF, STEREO_SBS, STEREO_SBS_FULL, STEREO_OU, STEREO_OU_FULL, STEREO_LEIA };
enum { STEREO_GRID_W = 48, STEREO_GRID_H = 27 };

// The replay thread, at the start of every submission: the settings and the eyes' distance for the frame being
// recorded (gfx_counters.frames), taken once per frame so that both eyes and every submission of it agree.
void stereo_begin_submit(uint64_t frame);
int stereo_mode(void);      // the mode this frame is recorded with (STEREO_OFF: one view)
int stereo_setting(void);   // the mode the settings ask for now (any thread)
int stereo_wanted(void);    // the same, but STEREO_OFF for a LeiaSR display that is not there or not ready: one view
void stereo_leia_ready(int on);   // the present path: the display's runtime can weave (vk_leia.h)
static inline int stereo_on(void) { return stereo_mode() != STEREO_OFF; }
int stereo_swapped(void);   // the eyes are exchanged on the way out
float stereo_zoom(void);    // how much closer both eyes look than the game's widened camera (0 with 3D off)
extern _Thread_local int stereo_read_right;   // a texture read of this thread takes the right eye's image (test shots)

// The camera blocks of the game (Bananza 3.2.0), told by their size and contents.
enum {
    STEREO_BLK_NONE,
    STEREO_BLK_MAIN,      // c3, 0x980 bytes: the camera of the graphics stages
    STEREO_BLK_COMPUTE,   // c3, 0x300 bytes: the camera of the light clusters and other screen compute work
    STEREO_BLK_PARTICLE,  // c8, 0x250 bytes: the particles' camera
    STEREO_BLK_DECAL,     // c14, 0xc0 bytes: a volume's box, with the camera's view folded into its matrix
};
// What block a uniform binding of n bytes in bank `bank` (3, 8, 14) may hold, by size alone; the contents decide.
static inline int stereo_block_size_kind(int bank, uint64_t n) {
    return bank == 3 ? (n == 0x980 ? STEREO_BLK_MAIN : n == 0x300 ? STEREO_BLK_COMPUTE : STEREO_BLK_NONE)
         : bank == 8 && n == 0x250 ? STEREO_BLK_PARTICLE
         : bank == 14 && n == 0xc0 ? STEREO_BLK_DECAL : STEREO_BLK_NONE;
}
// 1 when the block holds a camera that looks at the scene through a screen-shaped lens (not a shadow map's, a cubemap
// face's or the interface's). cam: for a decal block the STEREO_BLK_MAIN block of the same draw.
int stereo_block_is_camera(int kind, const float *b, const float *cam);
// Replaces the camera in b by the eye's (-1 left, 1 right).
void stereo_block_patch(int kind, float *b, const float *cam, int eye);

// Effects whose place on the screen the game works out on the CPU, for its own camera. Told by the vertex stage's origin
// (NVN 2 program hash, Bananza 3.2.0; every variant in the game's shader archives), corrected in a copy of the block c3.
enum {
    STEREO_FX_NONE,
    STEREO_FX_FLARE,        // the lens flare's glows: at the depth of the sun
    STEREO_FX_FLARE_SEEN,   // the draw that finds out how much of the sun is hidden
    STEREO_FX_BLUR,         // radial blur: around the same thing in both eyes
    STEREO_FX_HEAT,         // the shimmer of hot air: its noise far away and not on the screen
    STEREO_FX_BOX,          // boxes drawn to ask the GPU whether they are hidden
    STEREO_FX_CLOUD,        // clouds marched through along the view rays: stereo_cloud_patch and not stereo_fx_patch
};
int stereo_fx_of(uint64_t vs_origin);
static inline uint32_t stereo_fx_bytes(int fx) {   // the part of the block that is read here
    return fx == STEREO_FX_FLARE_SEEN ? 0x100 : fx == STEREO_FX_BLUR || fx == STEREO_FX_FLARE ? 0x20 : 0x40;
}
int stereo_fx_patch(int fx, float *c3, uint32_t size, int eye);   // 0: not the scene's camera, left as it is
// The clouds' blocks of 0x60 bytes or more. bank 3 (c3, STEREO_BLK_MAIN, as the game made it): the eye's camera for the
// fragment stage, which rebuilds a position from the depth buffer as if the lens was centred. Any other bank: the clouds'
// own block, the view-projection and the camera's position, whichever bank holds it. 0: neither, left as it is.
int stereo_cloud_patch(int bank, float *b, uint32_t size, int eye);
// A darkened edge around the picture is a frame at the depth of the screen, in front of a scene that goes into it: 3D
// leaves these draws out unless DKB_STEREO_VIGNETTE asks for them.
int stereo_fx_is_vignette(uint64_t vs_origin, uint64_t fs_origin);

// The light grid: 16 x 10 cells over the picture (from the lower left) by 30 slices of depth. A uniform block of
// STEREO_LIGHTS bytes, bound as c7, holds the lights, the slices' distances and a word per cell with the numbers of
// lights of five kinds, four bits each; a storage buffer of STEREO_LIGHT_LISTS bytes has 16 bytes per kind and cell,
// the lights' indices.
enum { STEREO_LIGHTS = 0x7c00, STEREO_LIGHT_LISTS = 0x67240, STEREO_LIGHT_CELLS = 16 * 10 * 30 };
// How many bytes of lists the eyes' copy of this block needs: 0 when no cell has a light or both eyes see what the
// game's camera sees, and the game's own two buffers serve.
uint32_t stereo_light_bytes(const uint32_t *block);
// Fills out (stereo_light_bytes) with the eye's lists, made from the game's in lists, and puts their counts into block.
// A cell gets the lights of all cells of the game's that some point seen through it lies in.
void stereo_light_grid(uint32_t *block, const uint8_t *lists, uint8_t *out, int eye);
// The same; a grid made before from the same lights and cameras is copied: the submissions of a frame share theirs.
// One thread at a time.
void stereo_light_grid_kept(uint32_t *block, const uint8_t *lists, uint8_t *out, uint32_t bytes, int eye);

// ---- auto-convergence
// The frame's first scene camera, before anything is patched with it: gives the view depth of a depth buffer value and
// tells a camera cut, after which the separation is 0 until the new shot's depth is known.
void stereo_note_camera(int kind, const float *b);
uint64_t stereo_depth_tag(void);   // names the frame a depth grid is taken in
void stereo_depth_grid(const float *z, int w, int h, uint64_t tag);
int stereo_vignette(void);         // the game's vignettes stay (below)

typedef struct { float separation, convergence, target, spread; int hold, camera; } StereoState;
void stereo_state(StereoState *o);
#endif
