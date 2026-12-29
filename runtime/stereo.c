// SPDX-License-Identifier: GPL-3.0-or-later
// Stereoscopic 3D: the settings, the two eyes' cameras and the auto-convergence. See stereo.h for how the parts fit
// together. The auto-convergence (stereo_note_camera, stereo_depth_grid, frame_update) is adapted from smrpg-recomp,
// runtime/nvn/stereo.c (MIT, Copyright (c) 2026 Peiikai and smrpg-recomp contributors).
#include "stereo.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"

// The separation, as the parallax it gives: how far apart a point lands in the two pictures, as a share of the
// picture's width. "3D depth" (stereo_depth, 0..300) is the parallax of an infinitely far point: 3 % of the width at
// 100. With the auto-convergence the pair is also spread to fit the scene: a room whose walls are only twice as far as
// the character would look flat with the pair that suits a landscape. The pair is spread until the scene's bulk has the
// asked parallax, SPREAD times at most, and never past sep_limit: a sky behind a shallow scene would otherwise land
// farther apart than a viewer's eyes are, and on glasses-free displays a large parallax is what ghosting is made of
// (the leaked picture lies that far from the real one). The limit goes with the strength (stereo_limit is for a strength
// of 50), so that the strength changes the picture in every scene, also where the limit holds the spread back. A scene
// seldom asks for more than stereo_limit 50 allows, so above 50 (up to 300) the limit widens the pair by as much itself:
// every step of it deepens every scene.
#define DEPTH_PARALLAX 0.03f
#define SPREAD 3.0
// Farther than this is the sky: the game draws its dome with a depth of its own, 4,000 to 9,500 units away, while the
// farthest scenery of a layer lies some 1,300 away. A shot of the sky with a few leaves in it would otherwise have its
// screen on the sky and the leaves far out of it.
#define SKY 2500.0
// Nothing but the nearest 2 % of the picture comes out of the screen by more than this share of what the far part goes in.
#define FRONT_OUT 1.0
static float sep_base(int depth) { return DEPTH_PARALLAX * (float)depth / 100.0f; }

static struct {
    int mode, swap, auto_on, depth, limit, vignette;
    float sep, conv, zoom;       // S and C of stereo.h; zoom: how much closer both eyes look (frame_update)
    double target, spread;       // (auto) where the latest depth grid puts the screen, and the pair's spread
    int have_target;
    double fast;                 // (auto) seconds left of catching up fast, after a camera cut
    // (auto) A camera cut: the convergence of the shot before means nothing for this one. From the cut's own frame on
    // both eyes get the same picture until the depth of the new shot is back (a grid of a frame from the cut on); then
    // the convergence is the new shot's at once and the separation comes back in.
    int hold;
    uint64_t hold_tag;
    double hold_left;            // seconds before the wait is given up: a shot that draws no depth
    double flat;                 // the depth of a picture that is all at one depth, or 0
    double near3[3], spread3[3]; // (auto) the last three grids' answers: the middle one is used
    int n3;
    uint64_t frame;              // the presented-frame count this state is for
    uint64_t ns;                 // when it was taken
    int cam_ok, prev_ok;
    double cam_pos[3], cam_fwd[3], prev_pos[3], prev_fwd[3], cam_lens, prev_lens;
    double prev_vel[3];          // how far the camera went in the last frame
    int cam_cut;                 // this frame's camera came after a cut
    int vel_ok;                  // prev_vel is known: 0 for the first frame after a cut
    double nocam;                // seconds since a scene camera was seen
    double za, zb;               // depth buffer value to view depth with the latest camera: za / (raw - zb)
    float seen[STEREO_GRID_W * STEREO_GRID_H];   // the latest depth grid as view depths, 0 where nothing was drawn
    int seen_w, seen_h;
} S = {.conv = 12.0f, .spread = 1.0, .frame = ~0ull};

// The replay thread and, for the camera, the slice threads of a parallel pass write S; the depth grid comes from the
// replay thread too.
static PlatMutex sl = PLAT_MUTEX_INIT;

// The cameras of the last frames, by frame: a depth grid comes back a few frames after it was taken.
static struct { uint64_t tag; double a, b; int ok; } cam_ring[8];

_Thread_local int stereo_read_right;

int stereo_mode(void) { return __atomic_load_n(&S.mode, __ATOMIC_RELAXED); }
int stereo_swapped(void) { return __atomic_load_n(&S.swap, __ATOMIC_RELAXED); }
float stereo_zoom(void) { return S.zoom; }
int stereo_vignette(void) { return __atomic_load_n(&S.vignette, __ATOMIC_RELAXED); }

int stereo_setting(void) {
    static const char *const name[] = {"off", "sbs", "sbs_full", "ou", "ou_full", "leiasr"};
    const char *v = cfg_value("DKB_STEREO");
    for (int i = 1; i < (int)(sizeof name / sizeof *name); i++) {
        if (strcmp(v, name[i])) continue;
        if (!strcmp(rt_game_target, "dkb458752")) return i;
        // The camera blocks and the light grid (stereo.h) are laid out as Bananza 3.2.0 has them
        static int told;
        if (!__atomic_exchange_n(&told, 1, __ATOMIC_RELAXED))
            rt_log("stereo: 3D is for game 3.2.0 only, untested on %s; it stays off", rt_game_display);
        return STEREO_OFF;
    }
    return STEREO_OFF;
}

static int leia_up;   // a LeiaSR display takes our pictures (vk_leia.c)
void stereo_leia_ready(int on) { __atomic_store_n(&leia_up, on != 0, __ATOMIC_RELEASE); }
int stereo_wanted(void) {
    const int m = stereo_setting();
    return m == STEREO_LEIA && !__atomic_load_n(&leia_up, __ATOMIC_ACQUIRE) ? STEREO_OFF : m;
}

static int log_on(void) {
    static int on = -1;
    if (on < 0) on = cfg_bool("DKB_STEREO_LOG");
    return on;
}

static int clamp_to(int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; }
static int clamp100(int v) { return clamp_to(v, 100); }

// The screen's plane without the auto-convergence: 2 to 200 of the game's world units away, evenly in ratio (the
// camera follows the player from some 8 to 15 units).
static float conv_of_setting(int v) { return 2.0f * powf(10.0f, (float)v / 50.0f); }

// With a fixed plane the strength alone decides how far apart the eyes are (s in stereo.h): moving the plane slides the
// two pictures over each other and leaves every distance between two depths as it is. The strength's share of the width
// is the far parallax with the plane at the default setting; nearer than that the far part goes deeper, up to SEP_MAX.
#define CONV_DEFAULT 50
#define SEP_MAX 0.3f

static void frame_update(double dt) {
    int was = S.mode != STEREO_OFF;
    __atomic_store_n(&S.mode, stereo_wanted(), __ATOMIC_RELAXED);
    __atomic_store_n(&S.swap, cfg_bool("DKB_STEREO_SWAP"), __ATOMIC_RELAXED);
    __atomic_store_n(&S.vignette, cfg_bool("DKB_STEREO_VIGNETTE"), __ATOMIC_RELAXED);
    S.depth = clamp_to(cfg_int("DKB_STEREO_DEPTH"), 300);
    S.limit = clamp_to(cfg_int("DKB_STEREO_LIMIT"), 300);
    __atomic_store_n(&S.auto_on, S.mode != STEREO_OFF && cfg_bool("DKB_STEREO_AUTO"), __ATOMIC_RELAXED);
    float base = sep_base(S.depth) * (S.limit > 50 ? (float)S.limit / 50.0f : 1.0f);
    float lim = 0.00001f * (float)S.limit * (float)S.depth;   // 100 at 50: 5 % of the width
    if (base > lim) base = lim;
    // An eye sees S (1 - C / d) of the half width past one edge of the game's picture. The game leaves out what its own
    // camera does not see, so that camera gets a view this much wider (dkb_wide_fov_eyes) and both eyes look as much
    // closer: the picture keeps its framing, and its edges are full. The settings alone decide the amount, so nothing
    // breathes with the scene's depth or at a camera cut.
    float zoom = 1.5f * base < lim ? 1.5f * base : lim;
    if (dt < 0) dt = 0;
    if (dt > 0.25) dt = 0.25;
    if (!S.auto_on) {
        // A picture all at one depth (a film on a plane) sits at the screen whatever the fixed distance is.
        const float plane = conv_of_setting(clamp100(cfg_int("DKB_STEREO_CONVERGENCE"))), own = sep_base(S.depth);
        float sep = own * conv_of_setting(CONV_DEFAULT) / plane;
        if (sep > SEP_MAX) sep = SEP_MAX;
        zoom = sep > 1.5f * own ? sep : 1.5f * own;
        S.conv = S.flat > 0 ? (float)S.flat : plane;
        S.sep = S.flat > 0 && sep > own ? own : sep;
        S.have_target = 0, S.hold = 0;
    } else if (S.hold) {
        S.sep = 0;
        S.hold_left -= dt;
        if (S.hold_left <= 0) {   // nothing but sky or water: all of it goes behind the screen
            S.hold = 0;
            if (S.conv > 12.0f) S.conv = 12.0f;
        }
    } else if (!S.have_target || !(S.target > 0)) {
        if (!was) S.sep = 0;   // just turned on: in from flat once the scene's depth is known
    } else {
        // Towards the target, the convergence in ratio (twice as far and half as far are the same step), with a time
        // constant: slow enough that a character walking up to the camera does not make the depth pump; the separation
        // faster while it comes back in after a cut.
        // A small difference is followed more slowly still: the grid's answer trembles by a few percent as grass and
        // water move, and the depth must not breathe with it.
        double err = log(S.target) - log((double)S.conv), q = err / 0.06;
        double a = 1.0 - exp(-dt / (0.35 * (1.0 + 5.0 / (1.0 + q * q)))), as = 1.0 - exp(-dt / (S.fast > 0 ? 0.12 : 0.35));
        S.conv = (float)exp(log((double)S.conv) + a * err);
        S.fast = S.fast > dt ? S.fast - dt : 0;
        double want = (double)base * S.spread;
        if (want > (double)lim) want = (double)lim;
        S.sep += (float)(as * (want - (double)S.sep));
    }
    if (!(S.conv > 0.05f)) S.conv = 0.05f;
    if (S.mode == STEREO_OFF) zoom = 0, S.have_target = 0, S.hold = 0, S.flat = 0, S.seen_w = 0;
    if (zoom != S.zoom) dkb_wide_fov_eyes(1.0f + zoom);
    S.zoom = zoom;
    // The last camera seen holds over a quarter second without one: with the replay running behind the game, a frame
    // count may pass that no scene was drawn in, which is no cut.
    if (S.cam_ok) {
        for (int i = 0; i < 3; i++) S.prev_vel[i] = S.cam_pos[i] - S.prev_pos[i];
        S.vel_ok = S.prev_ok && !S.cam_cut;
        S.prev_ok = 1, S.nocam = 0, S.cam_cut = 0;
        memcpy(S.prev_pos, S.cam_pos, sizeof S.prev_pos);
        memcpy(S.prev_fwd, S.cam_fwd, sizeof S.prev_fwd);
        S.prev_lens = S.cam_lens;
    } else if ((S.nocam += dt) > 0.25) {
        S.prev_ok = 0;
    }
    __atomic_store_n(&S.cam_ok, 0, __ATOMIC_RELEASE);
    if (was != (S.mode != STEREO_OFF))
        rt_log("stereo: 3D %s (mode %d, depth %d, convergence %s)", S.mode ? "on" : "off", S.mode, S.depth,
               S.auto_on ? "automatic" : "fixed");
}

void stereo_begin_submit(uint64_t frame) {
    if (S.frame == frame) return;
    uint64_t now = kern_now_ns();
    double dt = S.ns ? (double)(now - S.ns) / 1e9 : 0;
    plat_mutex_lock(&sl);
    S.frame = frame, S.ns = now;
    frame_update(dt);
    plat_mutex_unlock(&sl);
}

void stereo_state(StereoState *o) {
    plat_mutex_lock(&sl);
    *o = (StereoState){S.sep, S.conv, (float)S.target, (float)S.spread, S.hold, S.cam_ok || S.prev_ok};
    plat_mutex_unlock(&sl);
}

// ---- the camera blocks (rows of four floats, row-major; the camera looks down -z, so w = -z)
// STEREO_BLK_MAIN: 0-2 view, 3-6 view-projection, 7-10 projection, 11-13 inverse view, 16.w P00, 17 = tan of half the
// field of view in x and y, half the field of view, P11. Rows 42-49 take world positions to the shadow maps and hold
// for both eyes. STEREO_BLK_COMPUTE: 3 = tan x, tan y, half the field of view; 4-6 view, 7-9 inverse view, 10-13
// projection, 14-17 inverse projection, 18-21 the corner rays at z = -1, 22-25 the same at the far plane, 26 = -2 tan x,
// 2 tan y, tan x, tan y, 27.yz P00 and P11, 28-30 view, 31-34 projection, 35-37 this frame's view space to the last
// one's, 43 = 4/3 P00, 2 P11. STEREO_BLK_PARTICLE: 0-3 view, 4-7 projection, 8-11 view-projection, 12-15 inverse view,
// 16-19 inverse projection, 20-23 inverse view-projection, 29 the eye's position. STEREO_BLK_DECAL: 1-3 box to world,
// 4-6 view space to box, 8 the box's centre in view space.
#define ROW(b, r) ((b) + 4 * (r))

static int near_eq(float a, float b, float eps) { return fabsf(a - b) <= eps; }

static int is_scene_lens(const float *p) {   // four rows of a projection
    const float *w = ROW(p, 3);
    if (w[0] != 0 || w[1] != 0 || !near_eq(w[2], -1, 1e-5f) || w[3] != 0) return 0;
    if (!(p[0] > 0.02f) || !(p[5] > 0.02f) || p[1] != 0 || p[4] != 0) return 0;
    float aspect = p[5] / p[0];
    return aspect > 1.2f && aspect < 5.0f;   // a cubemap face's and a spot light's are 1
}

int stereo_block_is_camera(int kind, const float *b, const float *cam) {
    switch (kind) {
    case STEREO_BLK_MAIN: return is_scene_lens(ROW(b, 7));
    case STEREO_BLK_COMPUTE: return is_scene_lens(ROW(b, 10));
    case STEREO_BLK_PARTICLE: return is_scene_lens(ROW(b, 4));
    case STEREO_BLK_DECAL: {
        if (!cam || !is_scene_lens(ROW(cam, 7))) return 0;
        const float *l = ROW(b, 7);
        if (l[0] != 0 || l[1] != 0 || l[2] != 0 || !near_eq(l[3], 1, 1e-5f)) return 0;
        // (view to box) (world to view) (box to world) is the identity when rows 4-6 were made with this camera
        const float *m = ROW(b, 1), *v = cam, *q = ROW(b, 4);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double s = 0;
                for (int k = 0; k < 3; k++) {
                    double t = 0;
                    for (int n = 0; n < 3; n++) t += (double)v[4 * k + n] * (double)m[4 * n + j];
                    s += (double)q[4 * i + k] * t;
                }
                if (fabs(s - (i == j)) > 0.02) return 0;
            }
        return 1;
    }
    default: return 0;
    }
}

typedef struct { float eS, dx, k, z; } Eye;   // e S, the view's shift in x, P02' / P00', the zoom factor

static Eye eye_of(float p00, int eye) {
    Eye e;
    e.z = 1.0f + S.zoom;
    e.eS = (float)eye * S.sep;
    e.dx = -e.eS * S.conv / (p00 * e.z);
    e.k = -e.eS / (p00 * e.z);
    return e;
}

static void fix_view(float *v, const Eye *e) { v[3] += e->dx; }

static void fix_proj(float *p, const Eye *e) {
    p[0] *= e->z, p[1] *= e->z, p[2] = p[2] * e->z - e->eS;
    p[4] *= e->z, p[5] *= e->z, p[6] *= e->z;
}

static void fix_viewproj(float *m, const Eye *e) {   // row 0 = z row 0 + e S (row 3 - C (0, 0, 0, 1))
    for (int j = 0; j < 4; j++) {
        m[j] = m[j] * e->z + e->eS * (m[12 + j] - (j == 3 ? S.conv : 0.0f));
        m[4 + j] *= e->z;
    }
}

static void fix_inv_view(float *v, const Eye *e) {
    for (int i = 0; i < 3; i++) v[4 * i + 3] -= e->dx * v[4 * i];
}

static void fix_inv_proj(float *p, const Eye *e) {
    p[0] /= e->z, p[5] /= e->z;
    p[3] = p[3] / e->z + e->k;
    p[7] /= e->z;
}

static void fix_ray(float *r, const Eye *e) { r[0] = r[0] / e->z - e->k * r[2], r[1] /= e->z; }

static void mul4(const float *a, const float *b, float *o) {
    float t[16];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            double s = 0;
            for (int k = 0; k < 4; k++) s += (double)a[4 * i + k] * (double)b[4 * k + j];
            t[4 * i + j] = (float)s;
        }
    memcpy(o, t, sizeof t);
}

void stereo_block_patch(int kind, float *b, const float *cam, int eye) {
    if (kind == STEREO_BLK_MAIN) {
        Eye e = eye_of(ROW(b, 7)[0], eye);
        fix_view(ROW(b, 0), &e);
        fix_viewproj(ROW(b, 3), &e);
        fix_proj(ROW(b, 7), &e);
        fix_inv_view(ROW(b, 11), &e);
        ROW(b, 16)[3] *= e.z;
        float *l = ROW(b, 17);
        l[0] /= e.z, l[1] /= e.z, l[2] = 2.0f * atanf(l[1]), l[3] *= e.z;
    } else if (kind == STEREO_BLK_COMPUTE) {
        Eye e = eye_of(ROW(b, 10)[0], eye);
        float *l = ROW(b, 3);
        l[0] /= e.z, l[1] /= e.z, l[2] = 2.0f * atanf(l[1]);
        fix_view(ROW(b, 4), &e);
        fix_inv_view(ROW(b, 7), &e);
        fix_proj(ROW(b, 10), &e);
        fix_inv_proj(ROW(b, 14), &e);
        for (int r = 18; r < 26; r++) fix_ray(ROW(b, r), &e);
        l = ROW(b, 26);
        l[0] /= e.z, l[1] /= e.z, l[2] = l[2] / e.z - e.k, l[3] /= e.z;
        ROW(b, 27)[1] *= e.z, ROW(b, 27)[2] *= e.z;
        fix_view(ROW(b, 28), &e);
        fix_proj(ROW(b, 31), &e);
        float *m = ROW(b, 35);   // T(dx) M T(-dx): each eye's last frame was the same eye's
        for (int i = 0; i < 3; i++) m[4 * i + 3] -= e.dx * m[4 * i];
        m[3] += e.dx;
        ROW(b, 43)[0] *= e.z, ROW(b, 43)[1] *= e.z;
    } else if (kind == STEREO_BLK_PARTICLE) {
        Eye e = eye_of(ROW(b, 4)[0], eye);
        fix_view(ROW(b, 0), &e);
        fix_proj(ROW(b, 4), &e);
        fix_viewproj(ROW(b, 8), &e);
        fix_inv_view(ROW(b, 12), &e);
        fix_inv_proj(ROW(b, 16), &e);
        mul4(ROW(b, 12), ROW(b, 16), ROW(b, 20));
        for (int i = 0; i < 3; i++) ROW(b, 29)[i] = ROW(b, 12)[4 * i + 3];
    } else if (kind == STEREO_BLK_DECAL) {
        // The shader takes the lens for a centred one: its x is d ndc tan x, the eye's is that - k z, and the game's
        // view space is dx less again.
        Eye e = eye_of(ROW(cam, 7)[0], eye);
        for (int r = 4; r < 7; r++) {
            float *m = ROW(b, r);
            m[3] -= e.dx * m[0], m[2] -= e.k * m[0];
        }
        ROW(b, 8)[0] += e.dx;
    }
}

// ---- screen effects

int stereo_fx_of(uint64_t vs) {
    switch (vs) {
    case 0x0283b8fde1b1b35full: case 0x3e7d294e2207cb04ull: case 0x94a1d6463372797dull: case 0xb9ab9df5fd191ef4ull:
    case 0x9b9b8571c349e8c0ull: case 0x07aff770f48eadfdull: case 0xbf086757eb5cdae8ull: case 0xc483e836a048a17cull:
    case 0x6c5386c2024b3dcaull: case 0xc0462ccd9dadacedull: case 0xeaaafde9ab06b31bull: case 0xa0adc06c879a76d2ull:
    case 0xe0a451c68f2226ddull: case 0xf3344c87150501a3ull: case 0x0b413ef62da7d134ull: case 0xa1cdc521d4eca1ecull:
    case 0xb15ca503d894f584ull: case 0x036e3e16950c2931ull: case 0xf764c35bff479a23ull: case 0xf2a8a8505a53cd6bull:
    case 0x0448701aba51056eull: case 0x922f9ebd2979872full: case 0x126097bc60b0957aull: case 0xdd06ff2ecd55e685ull:
    case 0x93a2e821d2c4dac6ull: case 0x2c69aa3f8983de30ull: case 0x71326cfa2901aed2ull: case 0x809f94cb01c9480cull:
    case 0x1d6279595fd3457dull: case 0x0b7b902e10f05197ull: case 0x3bc58c038d164fa4ull: case 0x608a12599b205dc6ull:
    case 0x8981124b8c0e9f3aull: case 0xb8375cb98553962cull: case 0x2053466fe43a12e2ull: case 0xe187cb6e775f193cull:
    case 0x1ae5a04a2eacbb34ull: case 0xf42f58d573c1b04aull:
        return STEREO_FX_FLARE;
    case 0x44342302db96bb49ull: case 0x4abdadf2dafda873ull: case 0x3ce1a2967a80a67cull: case 0xeef63abba7c6b34cull:
        return STEREO_FX_FLARE_SEEN;
    case 0xaf052d43c9a55cbdull: case 0x37d693716b8efe10ull: case 0xe28e3f83c0d7c9c9ull: case 0x650129271211bfd0ull:
    case 0x21393459432eb5d2ull: case 0x3d4f0576071ab88aull: case 0x5912350ce9656a1dull: case 0x78386d664f5aa3efull:
    case 0x5df41253b558e527ull: case 0x732fbe81001a2914ull:
        return STEREO_FX_BLUR;
    case 0x557c37f5e70084c6ull: return STEREO_FX_HEAT;
    case 0x4fe09ef86164106bull: case 0x3f95186e9e322b4eull: case 0x8d8e562391636943ull:
        return STEREO_FX_BOX;
    case 0xdadb68d96f3e1c41ull: case 0xf5035585329a05ceull: case 0x9f6116431573dc25ull: return STEREO_FX_CLOUD;
    default: return STEREO_FX_NONE;
    }
}

int stereo_fx_is_vignette(uint64_t vs, uint64_t fs) { return vs == 0x50c8863c66eea8dfull || fs == 0x2362b82f5f3d0115ull; }

// The view depth of what is at that place of the picture (-1 to 1, y up), from the latest depth grid: the middle one of
// the samples around it. Infinity for the sky and before the first grid.
static double depth_at(double x, double y) {
    if (!S.seen_w) return INFINITY;
    int cx = (int)floor((x + 1) * S.seen_w / 2), cy = (int)floor((1 - y) * S.seen_h / 2), n = 0;
    double d[9];
    for (int j = cy - 1; j <= cy + 1; j++)
        for (int i = cx - 1; i <= cx + 1; i++) {
            int u = i < 0 ? 0 : i >= S.seen_w ? S.seen_w - 1 : i, v = j < 0 ? 0 : j >= S.seen_h ? S.seen_h - 1 : j, at = n++;
            double s = (double)S.seen[v * S.seen_w + u];
            if (!(s > 0)) s = INFINITY;
            for (; at > 0 && d[at - 1] > s; at--) d[at] = d[at - 1];
            d[at] = s;
        }
    return d[4];
}

static void fx_log(int fx) {
    if (!log_on()) return;
    static const char *const name[] = {"", "lens flare", "lens flare's hidden part", "radial blur", "hot air", "boxes", "clouds"};
    static uint32_t seen;
    if (!(__atomic_fetch_or(&seen, 1u << fx, __ATOMIC_RELAXED) >> fx & 1)) rt_log("stereo: placed per eye: %s", name[fx]);
}

// Four rows of a view-projection through the scene's lens: of three axes at right angles the last is as long as the view's.
static int is_scene_viewproj(const float *m) {
    double l[4] = {0};
    for (int r = 0; r < 4; r++)
        for (int j = 0; j < 3; j++) l[r] += (double)ROW(m, r)[j] * (double)ROW(m, r)[j];
    return fabs(l[3] - 1) <= 0.01 && l[1] > 1.4 * l[0] && l[1] <= 25 * l[0];
}

int stereo_cloud_patch(int bank, float *b, uint32_t size, int eye) {
    if (bank == 3) {
        if (size != 0x980 || !stereo_block_is_camera(STEREO_BLK_MAIN, b, NULL)) return 0;
        const Eye e = eye_of(ROW(b, 7)[0], eye);
        stereo_block_patch(STEREO_BLK_MAIN, b, NULL, eye);
        for (int r = 11; r < 14; r++) ROW(b, r)[2] -= e.k * ROW(b, r)[0];   // as for a decal: x is d ndc tan x - k z
        return 1;
    }
    if (size < 0x60 || !is_scene_viewproj(b)) return 0;   // 0-3 view-projection, 5 the camera's position
    float *p = ROW(b, 5);
    const float *x = ROW(b, 0), *y = ROW(b, 1), *w = ROW(b, 3);
    const double p00 = sqrt((double)x[0] * (double)x[0] + (double)x[1] * (double)x[1] + (double)x[2] * (double)x[2]);
    const float *const row[] = {x, y, w};
    for (int i = 0; i < 3; i++) {   // that camera is where it is in the middle and at no distance
        double s = (double)row[i][3], far = fabs(s);
        for (int j = 0; j < 3; j++) s += (double)row[i][j] * (double)p[j], far += fabs((double)row[i][j] * (double)p[j]);
        if (fabs(s) > 0.05 + 1e-4 * far) return 0;
    }
    const Eye e = eye_of((float)p00, eye);
    for (int j = 0; j < 3; j++) p[j] -= e.dx * (float)((double)x[j] / p00);
    fix_viewproj(b, &e);
    fx_log(STEREO_FX_CLOUD);
    return 1;
}

int stereo_fx_patch(int fx, float *b, uint32_t size, int eye) {
    if (size < stereo_fx_bytes(fx)) return 0;
    fx_log(fx);
    const Eye e = eye_of(1, eye);
    switch (fx) {
    case STEREO_FX_FLARE:   // 1.xy the centre: the sun's place, or a share of it, so as far away as the sun
        ROW(b, 1)[0] = ROW(b, 1)[0] * e.z + e.eS, ROW(b, 1)[1] *= e.z;
        return 1;
    case STEREO_FX_FLARE_SEEN: {   // 7-9 view, 10-13 projection, 15.w how far around the sun the depth is looked at
        if (!is_scene_lens(ROW(b, 10))) return 0;
        const Eye v = eye_of(ROW(b, 10)[0], eye);
        fix_view(ROW(b, 7), &v), fix_proj(ROW(b, 10), &v);
        ROW(b, 15)[3] *= v.z;
        return 1;
    }
    case STEREO_FX_BLUR: {   // 0.xy the centre, 0.z its depth in clip space or -1, 1.xy the mesh's half size
        float *c = ROW(b, 0), *s = ROW(b, 1);
        plat_mutex_lock(&sl);
        double d = INFINITY, k = S.za / (0.5 * (double)c[2] + 0.5 - S.zb);
        if (c[2] > -0.9999f && S.za != 0 && k > 0) d = k;
        else if (!(c[2] > -0.9999f)) d = depth_at((double)(c[0] * e.z), (double)(c[1] * e.z));   // the grid is of the zoomed picture
        plat_mutex_unlock(&sl);
        const float by = e.eS * (float)(1.0 - (double)S.conv / d);
        c[0] = c[0] * e.z + by, c[1] *= e.z;
        // Moved aside, the mesh still has to cover what it covered.
        const float f = e.z * (s[0] > 0.01f ? 1.0f + fabsf(by) / s[0] : 1.0f);
        s[0] *= f, s[1] *= f;
        return 1;
    }
    case STEREO_FX_HEAT: {   // 2 and 3 take the place on the screen, x times 1.z, to the noise: noise that lies far away
        const float at = 0.5f * e.eS / e.z * ROW(b, 1)[2];
        for (int r = 2; r < 4; r++) {
            float *m = ROW(b, r);
            m[0] /= e.z, m[1] /= e.z;
            m[2] -= at * m[0] * e.z;
        }
        return 1;
    }
    case STEREO_FX_BOX: {   // 0-3 view-projection
        if (!is_scene_viewproj(b)) return 0;
        fix_viewproj(b, &e);
        return 1;
    }
    default: return 0;
    }
}

// ---- the light grid

enum { GX = 16, GY = 10, GZ = 30, G_SLICE = 0x3030 / 4, G_COUNT = 0x3040 / 4, G_LIST = 24, G_STEP = 88, G_KINDS = 5 };

static int slice_lit(const uint32_t *count, int k) {
    uint32_t any = 0;
    for (int i = 0; i < GX * GY; i++) any |= count[k * GX * GY + i];
    return any != 0;
}

uint32_t stereo_light_bytes(const uint32_t *block) {
    if (S.sep == 0 && S.zoom == 0) return 0;
    int k = GZ;
    while (k > 0 && !slice_lit(block + G_COUNT, k - 1)) k--;
    return k ? (uint32_t)(k * GX * GY * G_STEP + 16 * G_KINDS + G_LIST - G_STEP) : 0;
}

// The cells of n that the part from a to b (-1 to 1 over the picture) lies in; beyond the picture's edge, the edge's.
static void cells_of(double a, double b, int n, int *c0, int *c1) {
    double p = floor((a + 1) * n / 2 + 1e-4), q = ceil((b + 1) * n / 2 - 1e-4) - 1;
    *c0 = p < 0 ? 0 : p > n - 1 ? n - 1 : (int)p;
    *c1 = q < 0 ? 0 : q > n - 1 ? n - 1 : (int)q;
    if (*c1 < *c0) *c1 = *c0;
}

void stereo_light_grid(uint32_t *block, const uint8_t *lists, uint8_t *out, int eye) {
    static _Thread_local uint32_t src[GX * GY];
    float p[3];
    memcpy(p, block + G_SLICE, sizeof p);   // slice = log2(depth p0 + p1) p2 + 1
    const double z = 1.0 + (double)S.zoom, es = (double)eye * (double)S.sep, conv = (double)S.conv;
    int r0[GY], r1[GY];
    for (int j = 0; j < GY; j++) cells_of((2.0 * j / GY - 1) / z, (2.0 * (j + 1) / GY - 1) / z, GY, &r0[j], &r1[j]);
    for (int k = 0; k < GZ; k++) {
        uint32_t *cnt = block + G_COUNT + k * GX * GY;
        if (!slice_lit(cnt, 0)) continue;
        memcpy(src, cnt, sizeof src);
        // An eye sees a point of the depth d at z x + e S (1 - C / d), x being where the game's camera sees it (Eye).
        double near = k ? (exp2((k - 1) / (double)p[2]) - (double)p[1]) / (double)p[0] : 1.0, far = (exp2(k / (double)p[2]) - (double)p[1]) / (double)p[0];
        double a = es * (1 - conv / fmax(near, 1.0)), b = k == GZ - 1 ? es : es * (1 - conv / fmax(far, 1.0));
        double lo = fmin(a, b), hi = fmax(a, b);
        for (int i = 0; i < GX; i++) {
            int c0, c1;
            cells_of((2.0 * i / GX - 1 - hi) / z, (2.0 * (i + 1) / GX - 1 - lo) / z, GX, &c0, &c1);
            for (int j = 0; j < GY; j++) {
                uint8_t *to = out + (size_t)((k * GY + j) * GX + i) * G_STEP + G_LIST;
                uint32_t n[G_KINDS] = {0}, rest = 0;
                uint8_t id[G_KINDS][16];
                for (int s = 0; s <= c1 - c0; s++) {   // from the middle out: a full list drops the farthest cells' lights
                    int c = (c0 + c1) / 2 + (s & 1 ? (s + 1) / 2 : -(s / 2));
                    for (int r = r0[j]; r <= r1[j]; r++) {
                        uint32_t w = src[r * GX + c];
                        if (!w) continue;
                        rest |= w >> (4 * G_KINDS) << (4 * G_KINDS);
                        const uint8_t *from = lists + (size_t)((k * GY + r) * GX + c) * G_STEP + G_LIST;
                        uint32_t left = w & ((1u << (4 * G_KINDS)) - 1);
                        for (int t = 0; left; t++, left >>= 4)
                            for (uint32_t m = 0; m < (left & 15); m++) {
                                uint8_t v = from[16 * t + m];
                                uint32_t q = 0;
                                while (q < n[t] && id[t][q] != v) q++;
                                if (q == n[t] && n[t] < 15) id[t][n[t]++] = v;
                            }
                    }
                }
                for (int t = 0; t < G_KINDS; t++) {
                    if (!n[t]) continue;
                    rest |= n[t] << (4 * t);
                    memcpy(to + 16 * t, id[t], 16);
                }
                cnt[j * GX + i] = rest;
            }
        }
    }
}

void stereo_light_grid_kept(uint32_t *block, const uint8_t *lists, uint8_t *out, uint32_t bytes, int eye) {
    static struct {   // two eyes, and two grids of the game's in turn
        int eye;
        uint32_t bytes;
        float sep, conv, zoom;
        uint64_t used;
        uint32_t in[STEREO_LIGHTS / 4], made[STEREO_LIGHTS / 4];
        uint8_t from[STEREO_LIGHT_LISTS], to[STEREO_LIGHT_LISTS];
    } kept[4];
    static uint64_t clock;
    int old = 0;
    for (int i = 0; i < 4; i++) {
        typeof(kept[0]) *k = &kept[i];
        if (k->eye == eye && k->bytes == bytes && k->sep == S.sep && k->conv == S.conv && k->zoom == S.zoom &&
            !memcmp(k->in, block, STEREO_LIGHTS) && !memcmp(k->from, lists, bytes)) {
            k->used = ++clock;
            memcpy(block, k->made, STEREO_LIGHTS);
            memcpy(out, k->to, bytes);
            return;
        }
        if (k->used < kept[old].used) old = i;
    }
    typeof(kept[0]) *k = &kept[old];
    memcpy(k->in, block, STEREO_LIGHTS);
    memcpy(k->from, lists, bytes);
    stereo_light_grid(block, k->from, k->to, eye);
    memcpy(k->made, block, STEREO_LIGHTS);
    memcpy(out, k->to, bytes);
    k->eye = eye, k->bytes = bytes, k->sep = S.sep, k->conv = S.conv, k->zoom = S.zoom, k->used = ++clock;
}

// ---- auto-convergence

static double dot3(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

void stereo_note_camera(int kind, const float *b) {
    if (__atomic_load_n(&S.cam_ok, __ATOMIC_ACQUIRE)) return;
    const float *v, *p;
    if (kind == STEREO_BLK_MAIN) v = ROW(b, 0), p = ROW(b, 7);
    else if (kind == STEREO_BLK_COMPUTE) v = ROW(b, 4), p = ROW(b, 10);
    else return;
    plat_mutex_lock(&sl);
    if (S.cam_ok) {
        plat_mutex_unlock(&sl);
        return;
    }
    double pos[3], fwd[3];
    for (int i = 0; i < 3; i++) {
        pos[i] = -((double)v[i] * v[3] + (double)v[4 + i] * v[7] + (double)v[8 + i] * v[11]);
        fwd[i] = -(double)v[8 + i];
    }
    memcpy(S.cam_pos, pos, sizeof pos);
    memcpy(S.cam_fwd, fwd, sizeof fwd);
    S.cam_lens = p[5];
    int slot = (int)(S.frame % 8);
    S.za = 0.5 * (double)p[11], S.zb = 0.5 * (1.0 - (double)p[10]);
    cam_ring[slot].tag = S.frame, cam_ring[slot].ok = 1;
    cam_ring[slot].a = S.za, cam_ring[slot].b = S.zb;
    // A cut: the camera somewhere else, looking elsewhere or through another lens from one frame to the next, or the
    // first camera after none (a loading screen). Moving along with a character or panning is a small step per frame
    // next to the distance of what it looks at.
    int cut = !S.prev_ok;
    if (S.prev_ok) {
        double d[3] = {pos[0] - S.prev_pos[0], pos[1] - S.prev_pos[1], pos[2] - S.prev_pos[2]};
        double a[3] = {d[0] - S.prev_vel[0], d[1] - S.prev_vel[1], d[2] - S.prev_vel[2]};
        double step = 0.3 * (double)S.conv + 0.5;
        // A camera that falls or flies fast takes long steps too, but each like the one before. The step after a cut has
        // none to be measured by and is taken as the new shot's own.
        int jump = sqrt(dot3(d, d)) > step && S.vel_ok && sqrt(dot3(a, a)) > step + 0.5 * sqrt(dot3(S.prev_vel, S.prev_vel));
        cut = jump || dot3(fwd, S.prev_fwd) < 0.94 ||
              (S.prev_lens > 0 && (S.cam_lens > 1.15 * S.prev_lens || S.cam_lens < S.prev_lens / 1.15));
    }
    S.cam_cut = cut;
    if (cut && S.auto_on) {
        S.hold = 1, S.hold_tag = S.frame, S.hold_left = 0.5;
        S.sep = 0;   // from this frame on: nothing of it has been drawn with the camera yet
        if (log_on()) rt_log("stereo: camera cut at frame %llu (convergence was %.2f)", (unsigned long long)S.frame, (double)S.conv);
    }
    __atomic_store_n(&S.cam_ok, 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&sl);
}

uint64_t stereo_depth_tag(void) { return S.frame; }

typedef struct { float d, w; } DepthSample;
static int sample_cmp(const void *a, const void *b) {
    float x = ((const DepthSample *)a)->d, y = ((const DepthSample *)b)->d;
    return x < y ? -1 : x > y;
}

static double mid3(const double *a) {
    return a[0] < a[1] ? (a[1] < a[2] ? a[1] : a[0] < a[2] ? a[2] : a[0]) : (a[0] < a[2] ? a[0] : a[1] < a[2] ? a[2] : a[1]);
}

// Where the plane of the screen should be for this picture: at the near part of what is in it, so that the scene goes
// into the screen from there and almost nothing comes out towards the viewer (what does is cut by the screen's edges,
// which is what makes 3D uncomfortable), while the interface, drawn at the screen's depth, stays in front of the scene.
// "The near part" is the depth below which an eighth of the picture lies, counting the middle of the screen more than
// its edges: a few near pixels (a particle, a blade of grass at the bottom edge) do not pull it in.
void stereo_depth_grid(const float *z, int w, int h, uint64_t tag) {
    static DepthSample sm[STEREO_GRID_W * STEREO_GRID_H];
    plat_mutex_lock(&sl);
    int slot = (int)(tag % 8);
    if (!cam_ring[slot].ok || cam_ring[slot].tag != tag || w * h > STEREO_GRID_W * STEREO_GRID_H) {
        plat_mutex_unlock(&sl);
        return;
    }
    // At the view depth d clip z / w is P23 / d - P22, from -1 to 1 (NVN's NEAR_IS_MINUS_W, which Bananza sets), and the
    // depth buffer holds half of that plus a half.
    double za = cam_ring[slot].a, zb = cam_ring[slot].b, total = 0, far_w = 0;
    int n = 0;
    S.seen_w = w, S.seen_h = h;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float raw = z[y * w + x];
            double d = za / ((double)raw - zb);
            double fx = (x + 0.5) / w * 2 - 1, fy = (y + 0.5) / h * 2 - 1;
            double wt = exp(-1.2 * (fx * fx + fy * fy));
            // nothing drawn there (the sky, the clear value): not part of what is in the picture
            const int none = raw == 0.0f || raw == 1.0f || !isfinite(d) || d <= 0 || d > SKY;
            S.seen[y * w + x] = none ? 0 : (float)d;
            if (none) { far_w += wt; continue; }
            sm[n].d = (float)d, sm[n].w = (float)wt;
            total += wt;
            n++;
        }
    if (n < 6) {   // an empty picture: the convergence stays
        S.flat = 0;
        plat_mutex_unlock(&sl);
        return;
    }
    qsort(sm, (size_t)n, sizeof sm[0], sample_cmp);
    if (total < 0.05 * (total + far_w)) {
        // Hardly anything but sky or water, a character falling through it: the convergence stays, unless that little is
        // far out of the screen with it.
        S.flat = 0;
        double most = (1.0 + FRONT_OUT) * sm[n / 8].d;
        if (S.auto_on && !S.hold && S.have_target && (double)S.conv > most) {
            S.target = most, S.spread = 1, S.n3 = 0;
            if ((double)S.conv > 2 * most) S.conv = (float)most, S.sep = 0, S.fast = 0.5;
        }
        plat_mutex_unlock(&sl);
        return;
    }
    S.flat = far_w < 0.05 * total && sm[n - 1].d - sm[0].d < 0.005 * sm[0].d ? sm[n / 2].d : 0;
    // The depths below which 2 %, an eighth and 60 % of the picture lie (what was not drawn counts as farthest).
    double acc = 0, all = total + far_w, front = sm[0].d, near = sm[0].d, bulk = INFINITY;
    int got_front = 0, got_near = 0;
    for (int i = 0; i < n; i++) {
        acc += sm[i].w;
        if (!got_front && acc >= 0.02 * total) front = sm[i].d, got_front = 1;
        if (!got_near && acc >= 0.125 * total) near = sm[i].d, got_near = 1;
        if (acc >= 0.60 * all) { bulk = sm[i].d; break; }
    }
    if (near > (1.0 + FRONT_OUT) * front) near = (1.0 + FRONT_OUT) * front;
    if (!(near > 0.05)) near = 0.05;
    // The spread that gives the scene's bulk the asked parallax: S (1 - C / d) = base at d = bulk. A scene that reaches
    // far (a landscape) needs none; a shallow one, more. And not so wide that the nearest part comes out of the screen
    // by more than the far part goes in.
    double spread = isfinite(bulk) && bulk > near * 1.0001 ? 1.0 / (1.0 - near / bulk) : SPREAD;
    if (!isfinite(bulk) || S.flat > 0) spread = 1;
    if (front < near * 0.999) {
        double out = FRONT_OUT / (near / front - 1.0);
        if (spread > out) spread = out;
    }
    spread = spread < 1 ? 1 : spread > SPREAD ? SPREAD : spread;
    // The middle of the last three grids' answers is what the eyes follow: one grid unlike its neighbours moves
    // nothing. The first grid after a cut, just below, is taken as it is.
    if ((S.auto_on && S.hold && tag >= S.hold_tag) || !S.have_target) S.n3 = 0;
    S.near3[S.n3 % 3] = near, S.spread3[S.n3 % 3] = spread;
    S.n3++;
    if (S.n3 >= 3) S.target = mid3(S.near3), S.spread = mid3(S.spread3);
    else S.target = near, S.spread = spread;
    if (S.auto_on) {
        if (!S.have_target && !S.hold) S.conv = (float)near;   // the first depth there is: nothing to come from
        if (S.hold && tag >= S.hold_tag) {   // the first depth of the shot after a cut: its convergence, at once
            if (log_on())
                rt_log("stereo: the new shot's depth %llu frames after the cut: convergence %.2f",
                       (unsigned long long)(S.frame - S.hold_tag), near);
            S.conv = (float)near;
            S.hold = 0;
            S.fast = 0.5;
        } else if (!S.hold && S.have_target && S.n3 >= 3 && S.target < (double)S.conv / 3) {
            // a cut not seen as one (the camera where it was, the scene another): far out of the screen with the old
            // convergence. Flat for the next frame, then in again.
            S.conv = (float)S.target;
            S.sep = 0;
            S.fast = 0.5;
        }
    }
    S.have_target = 1;
    if (log_on()) {
        static int nlog;
        if (nlog++ % 30 == 0)
            rt_log("stereo: frame %llu, depth of %d samples: nearest %.2f, an eighth below %.2f, bulk %.2f, farthest %.2f -> "
                   "convergence %.2f (now %.2f), spread %.2f (separation %.2f%% of the width)", (unsigned long long)tag, n, (double)sm[0].d, near,
                   bulk, (double)sm[n - 1].d, S.target, (double)S.conv, S.spread, 100.0 * (double)S.sep);
    }
    plat_mutex_unlock(&sl);
}
