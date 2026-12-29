// Bananza HUD elements shown, hidden or dynamic (#704): hud_counters, hud_consumables, hud_objective, hud_hearts,
// hud_meter, hud_whistle and hud_opacity in dkb.ini.
//
// The game's pane builder (patch set hudpanes, recomp/patches-dkb100.txt and patches-dkb458752.txt) calls pane_built
// through patch page +0x2d0 with each new nn::ui2d pane in x0. Two of them lead to the elements:
//   HudMain's N_ReturnBalloon_00, whose siblings under N_All are the counters (N_Gold_00, N_Chip_00, ...) and the
//     objective line (N_Hint_00); each counter has a T_Num_00 text box and the objective a T_Hint_00 inside its parts;
//   HudStatus's L_Hp_00, the hearts' parts pane (GaugeHp_L), whose parent N_Hp_00 holds the hearts; N_Hp_00's siblings
//     are the Bananergy ring (N_Adrenaline_00, GaugeAdrenaline_L), the Bananza badges and the D-pad guide (the meter).
// Each present (dkb_hud_tick, nvn_api_obj.c nvnQueuePresentTexture) fades an element by its pane alpha (+0x59): the
// game's In/Out animations write that byte only while they run, and the pane's children take its alpha (the panes
// carry the influenced-alpha flag), so a write lasts until the game's own next In or Out. A value that differs from
// the one written last is the game's; it becomes the element's base and the fade multiplies it, so the game's Out
// (cutscenes, photo mode, hud_minimal) still wins. A hidden element gets alpha 0: 1 is not enough, since the HUD is
// drawn with its alpha lifted (#704: 1 of 255 showed the hidden counters and objective at about 15%). The game's Out
// ends at 0 too, so a 0 read back where we also wrote 0 counts as the game's when it was lowering the alpha in the last
// tenth of a second (OUT_NS): its Out steps down a little every frame, and then its base becomes 0. Dynamic shows
// an element for a few seconds after it changes, and when the HUD is built:
//   counters and objective: their text (UTF-16 at the text box's +0xd8) differs from the last present's;
//   hearts: the gauge's N_All moved (the Damage animation shakes it) or N_Shortage_00 is visible (low health);
//   meter: the ring's N_All moved or changed scale (Reject shakes it, Up scales it on a gain) or N_Fire_00 (full) or
//     N_FireInfinite_00 changed visibility. "full" counts only N_Fire_00 appearing. Both show it while L and R are held.
// hud_whistle brings elements that are not "shown" back while L is held. L and R are the buttons of the game's last
// controller read (ov_input.c ov_hid_buttons).
// hud_opacity scales the alpha of a shown element.
// Pane fields (3.2.0 and 1.0.0): name at +0xb0 (24 bytes), parent at +0x18, child list head at +0x20 (first child's
// node at +0x28, each node at child+8, next at node+8), translate at +0x30, flags at +0x58 (bit 0 visible).
// A pane is re-checked before every write: readable, same vtable and name, same parent, and still in that parent's
// child list, so a freed pane (its vtable and name survive the free) is dropped, not written.
// The game's In animations write the alpha before each draw, so the alpha alone let a faded element show for the 10
// frames of an In (after a cutscene or a menu). No animation moves these panes' scale, so a fully faded element also
// gets scale 0,0 (+0x48), its own scale back as soon as it has to show, with the pane's global-matrix dirty bit (0x10
// of +0x58) set as the game's own writes of +0x30 and +0x48 do (3.2.0 main+0x18a4024: stp to +0x48, orr #0x10).
// ponytail: an opacity below 100 has no such cover: during those 10 frames a shown element is at the game's alpha.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "cfg.h"
#include "host.h"
#include "dispatch.h"
#include "input_map.h"

enum { MODE_SHOWN, MODE_DYNAMIC, MODE_HIDDEN, MODE_FULL };
enum { WHISTLE_OFF, WHISTLE_OBJECTIVE, WHISTLE_ALL };
enum { G_COUNTERS, G_CONSUMABLES, G_OBJECTIVE, G_HEARTS, G_METER, G_N };
static const char *const g_cfg[G_N] = {"DKB_HUD_COUNTERS", "DKB_HUD_CONSUMABLES", "DKB_HUD_OBJECTIVE", "DKB_HUD_HEARTS",
                                       "DKB_HUD_METER"};
static const uint64_t g_hold_ns[G_N] = {4000000000ull, 4000000000ull, 8000000000ull, 4000000000ull, 4000000000ull};
#define FADE_NS 250000000ull
#define OUT_NS 100000000ull   // the game lowered the alpha this recently: its Out is running
#define WHISTLE_NS 1000000000ull   // hud_whistle: how long the elements stay after L is released

typedef struct {
    const char *name, *text_name;   // pane under HudMain's N_All (or HudStatus's), its text box
    int group;
    // watch: the hearts' or ring's gauge N_All; text: a counter's text box, N_Shortage_00 or N_Fire_00; extra:
    // N_FireInfinite_00
    uint64_t pane, vt, parent, text, extra, watch;
    uint16_t last_text[24];
    float last_move[4];                        // the watch's translate x,y and scale x,y
    uint64_t changed_ns, full_ns, out_ns;      // out_ns: the game last lowered the alpha (its Out)
    float fade;                                // 1 shown .. 0 hidden; below 0: start at the mode's target
    float scale[2];                            // the pane's scale while it is collapsed
    uint8_t base, wrote, touched, shrunk, state;
} Elem;

static Elem el[] = {
    {"N_Gold_00", "T_Num_00", G_COUNTERS},             {"N_Chip_00", "T_Num_00", G_COUNTERS},
    {"N_Item_00", "T_Num_00", G_COUNTERS},             {"N_ReturnBalloon_00", "T_Num_00", G_CONSUMABLES},
    {"N_BottleLife_00", "T_Num_00", G_CONSUMABLES},    {"N_BottleAdrenaline_00", "T_Num_00", G_CONSUMABLES},
    {"N_CannonBarrel_00", "T_Num_00", G_COUNTERS},     {"N_Hint_00", "T_Hint_00", G_OBJECTIVE},
    {"N_Hp_00", NULL, G_HEARTS},                       {"N_Adrenaline_00", NULL, G_METER},
    {"N_Style_00", NULL, G_METER},                     {"N_KeyGuide_00", NULL, G_METER},
};
enum { NE = sizeof el / sizeof el[0], HEARTS = 8, METER = 9, NCAND = 4 };
// The last NCAND HudMain N_ReturnBalloon_00 and HudStatus L_Hp_00 panes built (another layout may use the name), and
// a count of them: a HudMain rebuilt at the same address is still a new one.
static _Atomic uint64_t hud_cand[NCAND], hp_cand[NCAND];
static _Atomic unsigned hud_gen, hp_gen;
static int hud_on;   // the patch set is in this build (Bananza)

static int ok(uint64_t p, uint64_t n) { return p && mem_guest_readable(p, n) == 1; }
static int name_is(uint64_t p, const char *n) { return !strncmp((const char *)(uintptr_t)(p + 0xb0), n, 24); }

static void pane_built(Cpu *c) {
    uint64_t p = c->x[0];
    if (!ok(p, 0xc8)) return;
    const char *n = (const char *)(uintptr_t)(p + 0xb0);
    if (n[0] == 'N' && name_is(p, "N_ReturnBalloon_00")) hud_cand[hud_gen++ % NCAND] = p;
    else if (n[0] == 'L' && name_is(p, "L_Hp_00")) hp_cand[hp_gen++ % NCAND] = p;
}

// The child of p named n, searching depth more levels below the children; *budget caps the nodes visited in all, so
// a list in freed memory (a node linked to itself) ends the search.
static uint64_t child_named(uint64_t p, const char *n, int depth, int *budget) {
    if (!ok(p, 0xc8)) return 0;
    uint64_t head = p + 0x20, node = LD64(p + 0x28);
    for (; node != head && --*budget > 0 && ok(node, 16); node = LD64(node + 8)) {
        uint64_t ch = node - 8;
        if (!ok(ch, 0xc8)) return 0;
        if (name_is(ch, n)) return ch;
        if (depth > 0) {
            uint64_t r = child_named(ch, n, depth - 1, budget);
            if (r) return r;
        }
    }
    return 0;
}

static uint64_t find(uint64_t p, const char *n, int depth) {
    int budget = 512;
    return child_named(p, n, depth, &budget);
}

static int changed(Elem *e, uint64_t now);

static void bind(Elem *e, uint64_t p, uint64_t text, uint64_t extra, uint64_t watch) {
    // Another layout's pane of the same name makes resolve() bind the same HUD again: what was written stays ours.
    int same = p && p == e->pane && e->touched && LD8(p + 0x59) == e->wrote;
    memset(e->last_text, 0, sizeof e->last_text);
    memset(e->last_move, 0, sizeof e->last_move);
    e->state = 0;
    e->pane = p, e->vt = p ? LD64(p) : 0, e->parent = p ? LD64(p + 0x18) : 0, e->text = text, e->extra = extra;
    e->watch = watch;
    if (!same) e->touched = 0, e->shrunk = 0, e->fade = -1;   // no fade at a stage load
    changed(e, 0);                                            // the first values to compare with
    e->changed_ns = kern_now_ns();                            // dynamic: shown for a moment when the HUD appears
    e->full_ns = 0;                                           // full: not for a ring that is already full
}

// Still the pane bound: readable, same vtable, name and parent, and listed among the parent's children.
static int alive(const Elem *e) {
    uint64_t p = e->pane;
    return ok(p, 0xc8) && LD64(p) == e->vt && name_is(p, e->name) && LD64(p + 0x18) == e->parent &&
           find(e->parent, e->name, 0) == p;
}

// Binds the newest candidates that are linked into their layouts; one that never links (another layout's pane of the
// same name, or one already freed) is skipped when a newer one comes, and costs one check a present until then.
static void resolve(void) {
    static unsigned hud_seen, hp_seen;
    unsigned g = hud_gen;
    for (unsigned k = 0; g != hud_seen && k < NCAND && k < g; k++) {
        uint64_t h = hud_cand[(g - 1 - k) % NCAND];
        if (!ok(h, 0xc8) || !name_is(h, "N_ReturnBalloon_00")) continue;
        uint64_t all = LD64(h + 0x18);
        if (!ok(all, 0xc8) || !name_is(all, "N_All") || !find(all, "N_Gold_00", 0) || !find(all, "N_Chip_00", 0)) continue;
        hud_seen = g;   // HudMain's, built and linked
        for (int i = 0; i < NE; i++) {
            if (el[i].group == G_HEARTS || el[i].group == G_METER) continue;
            uint64_t p = find(all, el[i].name, 0);
            bind(&el[i], p, p ? find(p, el[i].text_name, 6) : 0, 0, 0);
        }
        rt_log("hud: HudMain panes found (counters, objective)");
    }
    g = hp_gen;
    for (unsigned k = 0; g != hp_seen && k < NCAND && k < g; k++) {
        uint64_t s = hp_cand[(g - 1 - k) % NCAND];
        if (!ok(s, 0xc8) || !name_is(s, "L_Hp_00")) continue;
        uint64_t hp = LD64(s + 0x18);
        if (!ok(hp, 0xc8) || !name_is(hp, "N_Hp_00")) continue;
        uint64_t gauge_all = find(s, "N_All", 3);
        if (!gauge_all) continue;
        hp_seen = g;
        bind(&el[HEARTS], hp, find(s, "N_Shortage_00", 3), 0, gauge_all);
        uint64_t all = LD64(hp + 0x18), ring = find(all, "N_Adrenaline_00", 0);
        uint64_t ring_all = ring ? find(ring, "N_All", 3) : 0;
        uint64_t fire = ring_all ? find(ring_all, "N_Fire_00", 2) : 0;
        uint64_t endless = ring_all ? find(ring_all, "N_FireInfinite_00", 2) : 0;
        for (int i = METER; i < NE; i++) bind(&el[i], find(all, el[i].name, 0), fire, endless, ring_all);
        rt_log("hud: HudStatus hearts found");
    }
}

static int visible(uint64_t p) { return ok(p, 0x60) && (LD8(p + 0x58) & 1); }

static int changed(Elem *e, uint64_t now) {
    if (e->group == G_HEARTS || e->group == G_METER) {
        int moved = 0;
        if (ok(e->watch, 0x50)) {
            float m[4] = {0};
            memcpy(m, (const void *)(uintptr_t)(e->watch + 0x30), 8);
            if (e->group == G_METER) memcpy(m + 2, (const void *)(uintptr_t)(e->watch + 0x48), 8);
            moved = memcmp(m, e->last_move, sizeof m) != 0;
            memcpy(e->last_move, m, sizeof m);
        }
        if (e->group == G_HEARTS) return moved || visible(e->text);   // N_Shortage_00: low health
        uint8_t state = (uint8_t)(visible(e->text) | visible(e->extra) << 1);
        if (state & 1 && !(e->state & 1)) e->full_ns = now;
        moved |= state != e->state;
        e->state = state;
        return moved;
    }
    if (!ok(e->text, 0xe0)) return 0;
    uint64_t s = LD64(e->text + 0xd8);
    if (!ok(s, sizeof e->last_text)) return 0;
    uint16_t text[24];
    memcpy(text, (const void *)(uintptr_t)s, sizeof text);
    for (int k = 0; k < 24; k++)
        if (!text[k]) { memset(text + k, 0, (size_t)(24 - k) * 2); break; }
    int d = memcmp(text, e->last_text, sizeof text) != 0;
    memcpy(e->last_text, text, sizeof text);
    return d;
}

static int mode_of(const char *v) {
    return !v ? MODE_SHOWN : !strcmp(v, "dynamic") ? MODE_DYNAMIC : !strcmp(v, "hidden") ? MODE_HIDDEN
         : !strcmp(v, "full") ? MODE_FULL : MODE_SHOWN;
}

// Scale 0,0 while fully faded out, and the scale it had back as soon as it has to show.
static void collapse(Elem *e, int gone) {
    if (!gone && !e->shrunk) return;
    float s[2], zero[2] = {0, 0};
    memcpy(s, (const void *)(uintptr_t)(e->pane + 0x48), sizeof s);
    const float *to = NULL;
    if (gone && (s[0] != 0 || s[1] != 0)) memcpy(e->scale, s, sizeof s), to = zero, e->shrunk = 1;
    if (!gone) {
        if (s[0] == 0 && s[1] == 0) to = e->scale;
        e->shrunk = 0;
    }
    if (!to) return;
    memcpy((void *)(uintptr_t)(e->pane + 0x48), to, 8);
    // Global matrix dirty. In one step: the game's threads change the visible bit of the same byte.
    __atomic_fetch_or((uint8_t *)(uintptr_t)(e->pane + 0x58), 0x10, __ATOMIC_RELAXED);
}

void dkb_hud_tick(void) {
    if (!hud_on) return;
    static int mode[G_N], whistle, opacity, any, read;
    static unsigned seen_ver;
    static uint64_t last_ns, whistle_ns;
    unsigned ver = cfg_version();
    if (!read || ver != seen_ver) {
        seen_ver = ver, read = 1;
        const char *v = cfg_value("DKB_HUD_OPACITY");
        opacity = v ? atoi(v) : 100;
        if (opacity < 10 || opacity > 100) opacity = 100;
        any = opacity != 100;
        for (int g = 0; g < G_N; g++) {
            v = cfg_value(g_cfg[g]);
            mode[g] = g == G_CONSUMABLES && (!v || !strcmp(v, "same")) ? mode[G_COUNTERS] : mode_of(v);
            any |= mode[g] != MODE_SHOWN;
        }
        v = cfg_value("DKB_HUD_WHISTLE");
        whistle = !v ? WHISTLE_OFF : !strcmp(v, "objective") ? WHISTLE_OBJECTIVE : !strcmp(v, "all") ? WHISTLE_ALL
                : WHISTLE_OFF;
    }
    int touched = 0;
    for (int i = 0; i < NE; i++) touched |= el[i].touched;
    resolve();   // also with every element shown: a later switch finds the panes bound
    if (!any && !touched) return;   // the game's HUD as it is: nothing to read or write
    uint64_t now = kern_now_ns(), dt = last_ns ? now - last_ns : 0;
    last_ns = now;
    float step = (float)dt / (float)FADE_NS;
    float dim = (float)opacity / 100.0f;
    uint64_t held = ov_hid_buttons();
    if (held & 1u << B_L) whistle_ns = now;
    int lr = (held & (1u << B_L | 1u << B_R)) == (1u << B_L | 1u << B_R);
    int calling = whistle_ns && now - whistle_ns < WHISTLE_NS;
    for (int i = 0; i < NE; i++) {
        Elem *e = &el[i];
        int m = mode[e->group];
        if (!e->pane) continue;
        if (!alive(e)) { e->pane = 0; continue; }
        if (changed(e, now)) e->changed_ns = now;
        if (m == MODE_SHOWN && opacity == 100 && !e->touched) continue;   // never written: the game's alpha as it is
        uint64_t since = m == MODE_FULL ? e->full_ns : e->changed_ns;
        float want = m == MODE_SHOWN ? 1 : m == MODE_HIDDEN ? 0 : since && now - since < g_hold_ns[e->group] ? 1 : 0;
        if (e->group == G_METER && lr && (m == MODE_DYNAMIC || m == MODE_FULL)) want = 1;
        if (calling && (whistle == WHISTLE_ALL || (whistle == WHISTLE_OBJECTIVE && e->group == G_OBJECTIVE))) want = 1;
        if (e->fade < 0) e->fade = want;
        e->fade = want > e->fade ? (e->fade + step > want ? want : e->fade + step)
                                 : (e->fade - step < want ? want : e->fade - step);
        uint8_t a = LD8(e->pane + 0x59);
        if (!e->touched || a != e->wrote) {   // the game wrote it since: its In/Out is the base
            if (e->touched && a < e->base) e->out_ns = now;
            e->base = a;
        } else if (!a && e->base && now - e->out_ns < OUT_NS) {
            e->base = 0;   // the game's Out reached 0 where we also wrote 0
        }
        uint8_t out = (uint8_t)(e->base * e->fade * dim + 0.5f);
        if (!out && e->base && e->fade >= 1) out = 1;   // the lowest opacities still show
        if (out != a) ST8(e->pane + 0x59, out);
        e->wrote = out, e->touched = 1;
        collapse(e, want == 0 && e->fade <= 0);
        if (m == MODE_SHOWN && opacity == 100 && e->fade >= 1) e->touched = 0;   // back to the game's alpha
    }
}

void dkb_hud_init(void) {
    if (rt_patch_set("hudpanes") < 0) return;   // another game, or generated code predating the patch
    hud_on = 1;
    rt_register_host((uint64_t)(uintptr_t)rt_patch_page() + 0x2d0, pane_built);
}
