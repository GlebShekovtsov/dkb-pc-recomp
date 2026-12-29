// SPDX-License-Identifier: GPL-3.0-or-later
// The effects the game places on the screen for its own camera (runtime/stereo.c stereo_fx_patch) and the depth settings
// (frame_update): random cameras and points. An effect must land where the eye's own camera sees the thing it belongs to.
#include "../runtime/stereo.c"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

const int rt_game_version;
const char rt_game_target[] = "dkb458752", rt_game_display[] = "3.2.0";
static int depth = 50, limit = 50, conv = 50, automatic;
int cfg_int(const char *k) {
    return !strcmp(k, "DKB_STEREO_DEPTH") ? depth : !strcmp(k, "DKB_STEREO_LIMIT") ? limit : !strcmp(k, "DKB_STEREO_CONVERGENCE") ? conv : 0;
}
int cfg_bool(const char *k) { return !strcmp(k, "DKB_STEREO_AUTO") && automatic; }
const char *cfg_value(const char *k) { return !strcmp(k, "DKB_STEREO") ? "sbs" : ""; }
void rt_log(const char *f, ...) { (void)f; }
void plat_mutex_lock(PlatMutex *m) { (void)m; }
void plat_mutex_unlock(PlatMutex *m) { (void)m; }
uint64_t kern_now_ns(void) { return 0; }
static float wide;
int dkb_wide_fov_eyes(float k) { return wide = k, 1; }

static uint32_t rs = 12345;
static float rnd(float a, float b) { return a + (b - a) * (float)((rs = rs * 1664525u + 1013904223u) / 4294967296.0); }
static int same(float a, float b) { return fabsf(a - b) < 2e-3f; }

static float P[16];
// Where a camera with the view shift dx and the projection p sees the view-space point v, x and y in clip space.
static void see(const float *p, float dx, const float *v, float out[2]) {
    float w = -v[2];
    out[0] = (p[0] * (v[0] + dx) + p[2] * v[2]) / w, out[1] = (p[5] * v[1] + p[6] * v[2]) / w;
}
static void eye_sees(int eye, const float *v, float out[2]) {
    Eye e = eye_of(P[0], eye);
    float p[16];
    memcpy(p, P, sizeof p);
    fix_proj(p, &e);
    see(p, e.dx, v, out);
}

// The clouds: their mesh lies where the eye's camera sees it, they are marched from where the eye is, and the position
// their fragment stage rebuilds from the depth buffer is the point the eye sees there.
static void clouds(int eye) {
    float yaw = rnd(-3, 3), pitch = rnd(-1.4f, 1.4f), at[3] = {rnd(-900, 900), rnd(-100, 100), rnd(-900, 900)};
    float r[9] = {cosf(yaw), 0, -sinf(yaw), sinf(yaw) * sinf(pitch), cosf(pitch), cosf(yaw) * sinf(pitch),
                  sinf(yaw) * cosf(pitch), -sinf(pitch), cosf(yaw) * cosf(pitch)};   // the view's axes in the world
    float m[0x980 / 4] = {0}, own[0x100 / 4] = {0}, keep[0x100 / 4];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) m[4 * i + j] = m[44 + 4 * j + i] = r[3 * i + j], m[4 * i + 3] -= r[3 * i + j] * at[j];
        m[44 + 4 * i + 3] = at[i];
    }
    float v4[16];
    memcpy(v4, m, 48), v4[12] = v4[13] = v4[14] = 0, v4[15] = 1;
    memcpy(m + 28, P, sizeof P), mul4(P, v4, m + 12);
    m[17 * 4] = 1 / P[0], m[17 * 4 + 1] = 1 / P[5], m[17 * 4 + 3] = P[5];
    memcpy(own, m + 12, 64), memcpy(own + 20, at, 12), own[23] = 100;

    float d = rnd(2, 300), v[3] = {rnd(-1, 1) * d, rnd(-1, 1) * d, -d}, x[3], want[2];
    for (int j = 0; j < 3; j++) x[j] = r[j] * v[0] + r[3 + j] * v[1] + r[6 + j] * v[2] + at[j];
    eye_sees(eye, v, want);
    assert(stereo_cloud_patch(4, own, sizeof own, eye) && own[23] == 100);
    float c[4];
    for (int i = 0; i < 4; i++) c[i] = own[4 * i] * x[0] + own[4 * i + 1] * x[1] + own[4 * i + 2] * x[2] + own[4 * i + 3];
    assert(fabsf(c[0] / c[3] - want[0]) < 5e-3f && fabsf(c[1] / c[3] - want[1]) < 5e-3f);
    const Eye e = eye_of(P[0], eye);
    for (int j = 0; j < 3; j++) assert(fabsf(own[20 + j] - (at[j] - e.dx * r[j])) < 1e-2f);

    assert(stereo_cloud_patch(3, m, sizeof m, eye));
    float q[3] = {d * want[0] * m[17 * 4], d * want[1] * m[17 * 4 + 1], -d};
    for (int j = 0; j < 3; j++) {
        const float *o = m + 44 + 4 * j;
        assert(fabsf(o[0] * q[0] + o[1] * q[1] + o[2] * q[2] + o[3] - x[j]) < 1e-3f * (d + 10));
    }

    // Blocks that are something else stay as they are: another camera's position, no matrix, a square lens.
    memset(own, 0, sizeof own), own[0] = 15, own[1] = 10, own[12] = 2, own[13] = 1.8f, own[14] = 1.9f;
    memcpy(keep, own, sizeof own);
    assert(!stereo_cloud_patch(5, own, sizeof own, eye) && !memcmp(keep, own, sizeof own));
    mul4(P, v4, own), memcpy(own + 20, at, 12), own[21] += 1, memcpy(keep, own, sizeof own);
    assert(!stereo_cloud_patch(4, own, sizeof own, eye) && !memcmp(keep, own, sizeof own));
    own[21] -= 1;
    assert(!stereo_cloud_patch(4, own, 0x50, eye));
    m[33] = m[28];
    assert(!stereo_cloud_patch(3, m, sizeof m, eye) && !stereo_cloud_patch(3, m, 0x100, eye));
}

int main(void) {
    S.mode = STEREO_SBS;
    for (int run = 0; run < 2000; run++) {
        int eye = run & 1 ? 1 : -1;
        S.sep = rnd(0, 0.2f), S.conv = rnd(2, 60), S.zoom = rnd(0, 0.3f);
        float a = rnd(0.4f, 1.6f), n = 1, f = 5000;
        memset(P, 0, sizeof P);
        P[0] = a, P[5] = a * 16 / 9, P[10] = -(f + n) / (f - n), P[11] = -2 * f * n / (f - n), P[14] = -1;
        S.za = 0.5 * (double)P[11], S.zb = 0.5 * (1.0 - (double)P[10]);
        float v[3] = {rnd(-1, 1), rnd(-1, 1), -1}, g[2], want[2], b[0x200 / 4], c[2];

        clouds(eye);

        // Lens flare: the sun's direction, any distance far away.
        for (int i = 0; i < 3; i++) v[i] *= 1e7f;
        see(P, 0, v, g), eye_sees(eye, v, want);
        memset(b, 0, sizeof b), b[4] = g[0], b[5] = g[1];
        assert(stereo_fx_patch(STEREO_FX_FLARE, b, 0x80, eye) && same(b[4], want[0]) && same(b[5], want[1]));

        // Hot air: the eye reads the noise the game's camera reads for the same far point.
        float m[16] = {0, 0, 0, 0, 0, 0, 16.f / 9, 0, rnd(-3, 3), rnd(-3, 3), rnd(-3, 3), 0, rnd(-3, 3), rnd(-3, 3), rnd(-3, 3), 0}, q[16];
        memcpy(q, m, sizeof q);
        assert(stereo_fx_patch(STEREO_FX_HEAT, q, 0x1000, eye));
        for (int r = 8; r < 16; r += 4) {
            float x = m[r + 1] * g[1] / 2 + m[r] * g[0] / 2 * m[6] + m[r + 2];
            float y = q[r + 1] * want[1] / 2 + q[r] * want[0] / 2 * q[6] + q[r + 2];
            assert(fabsf(x - y) < 5e-3f * (1 + fabsf(x)));
        }

        // Radial blur: around a point at a depth that its mesh or the last depth grid tells.
        float d = rnd(2, 300), z;
        v[0] = rnd(-1, 1) * d, v[1] = rnd(-1, 1) * d, v[2] = -d;
        see(P, 0, v, g), eye_sees(eye, v, want);
        z = (P[10] * -d + P[11]) / d;
        S.seen_w = STEREO_GRID_W, S.seen_h = STEREO_GRID_H;
        for (int i = 0; i < STEREO_GRID_W * STEREO_GRID_H; i++) S.seen[i] = d;
        for (int by_grid = 0; by_grid < 2; by_grid++) {
            memset(b, 0, sizeof b), b[0] = g[0], b[1] = g[1], b[2] = by_grid ? -1 : z, b[4] = c[0] = rnd(0.1f, 2), b[5] = c[1] = rnd(0.1f, 2);
            assert(stereo_fx_patch(STEREO_FX_BLUR, b, 0x1000, eye));
            assert(fabsf(b[0] - want[0]) < 0.01f && same(b[1], want[1]) && b[2] == (by_grid ? -1 : z));
            float still = g[0] * (1 + S.zoom), e1 = c[0] * (1 + S.zoom);   // what the game's own mesh covered, seen by the eye
            assert(b[0] - b[4] <= still - e1 + 1e-3f && b[0] + b[4] >= still + e1 - 1e-3f && b[5] >= c[1] * (1 + S.zoom) - 1e-3f);
        }

        // Boxes and the flare's own look at the depth buffer: with the matrices of the eye.
        memset(b, 0, sizeof b), memcpy(b, P, sizeof P);
        assert(stereo_fx_patch(STEREO_FX_BOX, b, 0x40, eye));
        float x = b[0] * v[0] + b[1] * v[1] + b[2] * v[2] + b[3], w = b[12] * v[0] + b[13] * v[1] + b[14] * v[2] + b[15];
        assert(same(x / w, want[0]));
        memset(b, 0, sizeof b), b[28] = b[33] = b[38] = 1, memcpy(b + 40, P, sizeof P);
        assert(stereo_fx_patch(STEREO_FX_FLARE_SEEN, b, 0x140, eye));
        see(b + 40, b[31], v, g);
        assert(same(g[0], want[0]) && same(g[1], want[1]));
        memset(b, 0, sizeof b), b[0] = b[5] = 1, b[14] = -1;   // a square lens: a light's
        assert(!stereo_fx_patch(STEREO_FX_BOX, b, 0x40, eye) && b[0] == 1 && !stereo_fx_patch(STEREO_FX_FLARE, b, 0x10, eye));
    }

    // A fixed convergence: the parallax between two depths depends on the strength alone, the limit on nothing.
    for (depth = 0; depth <= 300; depth += 25) {
        float between = 0;
        for (conv = 40; conv <= 100; conv += 10)
            for (limit = 0; limit <= 300; limit += 150) {
                frame_update(0.016);
                float p = S.sep * (1 - S.conv / 30) - S.sep * (1 - S.conv / 10);
                if (conv == 40 && !limit) between = p;
                assert(fabsf(p - between) < 1e-5f && wide == 1 + S.zoom && S.zoom >= S.sep);
            }
        assert(fabsf(between - 0.0003f * (float)depth * 20 * (1.f / 10 - 1.f / 30)) < 1e-5f);
    }
    // The automatic one keeps its limit.
    automatic = 1, depth = 100, limit = 50;
    frame_update(0.016);
    float z50 = S.zoom;
    limit = 100, frame_update(0.016);
    assert(S.zoom > 1.9f * z50);
    assert(stereo_fx_of(0x6c5386c2024b3dcaull) == STEREO_FX_FLARE && stereo_fx_of(0x5df41253b558e527ull) == STEREO_FX_BLUR &&
           stereo_fx_of(0x557c37f5e70084c6ull) == STEREO_FX_HEAT && stereo_fx_of(0xf5035585329a05ceull) == STEREO_FX_CLOUD && stereo_fx_of(1) == STEREO_FX_NONE);
    puts("stereo effects: ok");
    return 0;
}
