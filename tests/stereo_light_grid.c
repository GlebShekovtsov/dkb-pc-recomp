// SPDX-License-Identifier: GPL-3.0-or-later
// The eyes' light grids (runtime/stereo.c stereo_light_grid): random grids and cameras. Whatever an eye sees at a point
// must find every light the game listed for the cell that point has in the game's own view.
#include "../runtime/stereo.c"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

const char rt_game_target[] = "dkb458752", rt_game_display[] = "3.2.0";
int cfg_int(const char *k) { (void)k; return 0; }
int cfg_bool(const char *k) { (void)k; return 0; }
const char *cfg_value(const char *k) { (void)k; return ""; }
void rt_log(const char *f, ...) { (void)f; }
void plat_mutex_lock(PlatMutex *m) { (void)m; }
void plat_mutex_unlock(PlatMutex *m) { (void)m; }
uint64_t kern_now_ns(void) { return 0; }
int dkb_wide_fov_eyes(float k) { (void)k; return 1; }

static uint32_t rs = 12345;
static double rnd(void) { return (rs = rs * 1664525u + 1013904223u) / 4294967296.0; }
static int at(double ndc, int n) { int c = (int)floor((ndc + 1) * n / 2); return c < 0 ? 0 : c > n - 1 ? n - 1 : c; }

int main(void) {
    static uint32_t game[STEREO_LIGHTS / 4], eye[STEREO_LIGHTS / 4];
    static uint8_t lists[STEREO_LIGHT_LISTS], out[STEREO_LIGHT_LISTS];
    const float slice[4] = {0.16129278f, 0.19353615f, 2.7215638f, 1};   // the game's: 5 to 10,000 units
    long checked = 0;
    for (int run = 0; run < 24; run++) {
        for (size_t i = 0; i < sizeof game / 4; i++) game[i] = (uint32_t)(rnd() * 4294967295.0);
        memcpy(game + G_SLICE, slice, sizeof slice);
        int last = run % 3 ? GZ : 17;
        for (int f = 0; f < STEREO_LIGHT_CELLS; f++) {   // at most two lights of a kind: no list overflows
            uint32_t w = 0;
            for (int t = 0; t < G_KINDS; t++)
                if (f < last * GX * GY && rnd() < 0.3) w |= (uint32_t)(rnd() * 3) << (4 * t);
            game[G_COUNT + f] = w;
            for (int t = 0; t < G_KINDS; t++)
                for (int m = 0; m < 16; m++) lists[f * G_STEP + G_LIST + 16 * t + m] = (uint8_t)(rnd() * 7);
        }
        S.sep = 0, S.zoom = 0, S.conv = 12;
        assert(stereo_light_bytes(game) == 0);   // flat: the game's own buffers serve
        S.sep = (float)(rnd() * (run % 2 ? 0.9 : 0.05)), S.zoom = (float)(0.9 * S.sep), S.conv = (float)(2 + 40 * rnd());
        uint32_t bytes = stereo_light_bytes(game);
        assert(bytes > 0 && bytes <= sizeof out && bytes == (uint32_t)(last * GX * GY * G_STEP + 16));
        for (int e = -1; e <= 1; e += 2) {
            memcpy(eye, game, sizeof eye);
            memset(out, 0xee, sizeof out);
            stereo_light_grid(eye, lists, out, e);
            for (size_t i = bytes; i < sizeof out; i++) assert(out[i] == 0xee);
            static uint32_t again[STEREO_LIGHTS / 4];
            static uint8_t out2[STEREO_LIGHT_LISTS];
            for (int turn = 0; turn < 2; turn++) {   // made, then copied: the same counts and the same lights
                memcpy(again, game, sizeof again);
                stereo_light_grid_kept(again, lists, out2, bytes, e);
                assert(!memcmp(again, eye, sizeof eye));
                for (int f = 0; f < last * GX * GY; f++)
                    for (int t = 0; t < G_KINDS; t++)
                        assert(!memcmp(out + f * G_STEP + G_LIST + 16 * t, out2 + f * G_STEP + G_LIST + 16 * t,
                                       eye[G_COUNT + f] >> (4 * t) & 15));
            }
            for (int i = 0; i < G_COUNT; i++) assert(eye[i] == game[i]);
            for (int n = 0; n < 40000; n++) {
                double x = 2 * rnd() - 1, y = 2 * rnd() - 1, d = pow(10, 4 * rnd());
                double s = log2(d * slice[0] + slice[1]) * slice[2] + 1;
                int k = s < 0 ? 0 : s > 29.99 ? 29 : (int)s;
                double gx = (x - e * (double)S.sep * (1 - (double)S.conv / d)) / (1 + (double)S.zoom), gy = y / (1 + (double)S.zoom);
                if (gx < -1 || gx > 1) continue;   // the game's camera does not see it
                int fe = (k * GY + at(y, GY)) * GX + at(x, GX), fg = (k * GY + at(gy, GY)) * GX + at(gx, GX);
                uint32_t we = eye[G_COUNT + fe], wg = game[G_COUNT + fg];
                for (int t = 0; t < G_KINDS; t++) {
                    const uint8_t *le = out + fe * G_STEP + G_LIST + 16 * t, *lg = lists + fg * G_STEP + G_LIST + 16 * t;
                    uint32_t ne = we >> (4 * t) & 15, ng = wg >> (4 * t) & 15;
                    for (uint32_t a = 0; a < ng; a++) {
                        uint32_t b = 0;
                        while (b < ne && le[b] != lg[a]) b++;
                        assert(b < ne);
                    }
                    for (uint32_t a = 0; a < ne; a++)   // no light twice: it would shine twice
                        for (uint32_t b = 0; b < a; b++) assert(le[a] != le[b]);
                }
                checked++;
            }
        }
    }
    for (int f = 0; f < STEREO_LIGHT_CELLS; f++) {   // full lists of different lights: 15 stay, nothing beyond them
        game[G_COUNT + f] = 0xfffff;
        for (int m = 0; m < 16 * G_KINDS; m++) lists[f * G_STEP + G_LIST + m] = (uint8_t)(f * 15 + m % 16);
    }
    memcpy(eye, game, sizeof eye);
    stereo_light_grid(eye, lists, out, 1);
    for (int f = 0; f < STEREO_LIGHT_CELLS; f++) assert(eye[G_COUNT + f] == 0xfffff);
    memset(game + G_COUNT, 0, STEREO_LIGHT_CELLS * 4);
    assert(stereo_light_bytes(game) == 0);   // no lights
    printf("light grid: %ld points checked\n", checked);
    return 0;
}
