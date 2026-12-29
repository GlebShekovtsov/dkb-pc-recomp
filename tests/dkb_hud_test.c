// runtime/dkb_hud.c's tick against fake nn::ui2d panes: the modes, the collapsed scale, the meter, the whistle and the
// opacity. Built and run by tests/dkb_hud_test.py.
#include <stdio.h>
#include <string.h>
#include "../runtime/dkb_hud.c"

static uint64_t now = 100000000000ull, buttons;
static unsigned version = 1;
static const char *cfg_keys[8], *cfg_vals[8];
static int ncfg;
static char page[4096];
static GuestFn built;

uint64_t kern_now_ns(void) { return now; }
uint64_t ov_hid_buttons(void) { return buttons; }
unsigned cfg_version(void) { return version; }
const char *cfg_value(const char *k) {
    for (int i = 0; i < ncfg; i++)
        if (!strcmp(k, cfg_keys[i])) return cfg_vals[i];
    return NULL;
}
int mem_guest_readable(uint64_t a, uint64_t n) { return 1; }
int rt_patch_set(const char *name) { return 0; }
void *rt_patch_page(void) { return page; }
void rt_register_host(uint64_t a, GuestFn fn) { built = fn; }
void rt_log(const char *fmt, ...) {}

static void set(const char *k, const char *v) {
    int i = 0;
    while (i < ncfg && strcmp(k, cfg_keys[i])) i++;
    if (i == ncfg) ncfg++;
    cfg_keys[i] = k, cfg_vals[i] = v, version++;
}

typedef struct { _Alignas(8) uint8_t b[0x100]; } Pane;
static Pane panes[64];
static int npanes;

static uint64_t at(const Pane *p) { return (uint64_t)(uintptr_t)p; }
static float *f32(Pane *p, int off) { return (float *)(p->b + off); }

static Pane *pane(Pane *parent, const char *name) {
    Pane *p = &panes[npanes++];
    uint64_t head = at(p) + 0x20;
    ST64(at(p), 0x1234);   // vtable
    ST64(head, head), ST64(head + 8, head);
    strcpy((char *)p->b + 0xb0, name);
    p->b[0x58] = 1, p->b[0x59] = 255;
    f32(p, 0x48)[0] = f32(p, 0x48)[1] = 1;
    if (parent) {   // append to the parent's child list
        uint64_t end = at(parent) + 0x20, node = at(p) + 8, last = LD64(end);
        while (last != end && LD64(last + 8) != end) last = LD64(last + 8);
        ST64(node + 8, end);
        ST64(last == end ? end + 8 : last + 8, node);
        if (last == end) ST64(end, node);
        ST64(at(p) + 0x18, at(parent));
    }
    return p;
}

static void build(Pane *p) {
    Cpu c;
    c.x[0] = at(p);
    built(&c);
}

// n presents, 100 ms apart
static void run(int n) {
    while (n--) now += 100000000ull, dkb_hud_tick();
}

static int fails;
#define CHECK(x) ((x) ? (void)0 : (void)(printf("line %d: %s\n", __LINE__, #x), fails++))

static int alpha(Pane *p) { return p->b[0x59]; }
static float scale(Pane *p) { return f32(p, 0x48)[0]; }

int main(void) {
    dkb_hud_init();
    Pane *main_all = pane(NULL, "N_All");
    Pane *gold = pane(main_all, "N_Gold_00");
    pane(main_all, "N_Chip_00");
    Pane *balloon = pane(main_all, "N_ReturnBalloon_00");
    Pane *hint = pane(main_all, "N_Hint_00");
    Pane *status = pane(NULL, "N_All");
    Pane *ring = pane(status, "N_Adrenaline_00");
    Pane *gauge = pane(pane(ring, "RootPane"), "N_All");
    Pane *change = pane(gauge, "N_Change_00");
    Pane *fire = pane(change, "N_Fire_00");
    fire->b[0x58] = 0;
    Pane *guide = pane(status, "N_KeyGuide_00");
    Pane *hp = pane(status, "N_Hp_00");
    Pane *l_hp = pane(hp, "L_Hp_00");
    pane(pane(l_hp, "RootPane"), "N_All");
    build(balloon);
    build(l_hp);

    run(3);
    CHECK(alpha(gold) == 255 && alpha(ring) == 255 && scale(gold) == 1);   // defaults: nothing written

    set("DKB_HUD_COUNTERS", "hidden");
    run(5);
    CHECK(alpha(gold) == 0 && scale(gold) == 0 && (gold->b[0x58] & 0x10));
    CHECK(alpha(balloon) == 0 && scale(balloon) == 0);   // consumables follow the counters
    gold->b[0x59] = 200;                                 // the game's In writes the alpha
    run(1);
    CHECK(alpha(gold) == 0 && scale(gold) == 0);
    buttons = 1u << B_L;
    run(3);
    CHECK(alpha(gold) == 0);   // whistle off
    set("DKB_HUD_WHISTLE", "all");
    run(3);
    CHECK(alpha(gold) == 200 && scale(gold) == 1);
    buttons = 0;
    run(5);
    CHECK(alpha(gold) == 200);   // shortly after the release
    run(10);
    CHECK(alpha(gold) == 0 && scale(gold) == 0);
    set("DKB_HUD_CONSUMABLES", "shown");
    run(3);
    CHECK(alpha(balloon) == 255 && scale(balloon) == 1 && alpha(gold) == 0);
    set("DKB_HUD_COUNTERS", "shown");
    run(3);
    CHECK(alpha(gold) == 200 && scale(gold) == 1);

    set("DKB_HUD_WHISTLE", "objective");
    set("DKB_HUD_OBJECTIVE", "hidden");
    set("DKB_HUD_METER", "hidden");
    run(3);
    CHECK(alpha(hint) == 0 && alpha(ring) == 0);
    buttons = 1u << B_L;
    run(3);
    CHECK(alpha(hint) == 255 && alpha(ring) == 0);
    buttons = 0;

    set("DKB_HUD_METER", "dynamic");
    run(50);
    CHECK(alpha(ring) == 0 && alpha(guide) == 0 && scale(ring) == 0);
    f32(gauge, 0x48)[0] = 1.2f;   // Up: a gain
    run(3);
    CHECK(alpha(ring) == 255 && alpha(guide) == 255 && scale(ring) == 1);
    run(50);
    CHECK(alpha(ring) == 0);
    f32(gauge, 0x30)[0] = 5;   // Reject
    run(3);
    CHECK(alpha(ring) == 255);
    run(50);
    buttons = 1u << B_L | 1u << B_R;
    run(3);
    CHECK(alpha(ring) == 255);
    buttons = 0;

    set("DKB_HUD_METER", "full");
    run(50);
    f32(gauge, 0x48)[0] = 1.4f;
    run(3);
    CHECK(alpha(ring) == 0);   // a gain alone does not count
    fire->b[0x58] = 1;
    run(3);
    CHECK(alpha(ring) == 255);
    run(50);
    CHECK(alpha(ring) == 0);

    set("DKB_HUD_METER", "shown");
    set("DKB_HUD_OBJECTIVE", "shown");
    set("DKB_HUD_OPACITY", "50");
    run(5);
    CHECK(alpha(ring) == 128 && alpha(hint) == 128 && scale(ring) == 1);
    set("DKB_HUD_OPACITY", "10");
    run(2);
    CHECK(alpha(ring) == 26);
    set("DKB_HUD_OPACITY", "100");
    run(2);
    CHECK(alpha(ring) == 255 && alpha(hint) == 255);

    // another layout's N_ReturnBalloon_00 makes the same HUD bind again while collapsed
    set("DKB_HUD_OBJECTIVE", "hidden");
    run(5);
    build(pane(pane(NULL, "N_Other"), "N_ReturnBalloon_00"));
    run(3);
    set("DKB_HUD_OBJECTIVE", "shown");
    run(5);
    CHECK(alpha(hint) == 255 && scale(hint) == 1);

    printf(fails ? "dkb_hud: %d checks failed\n" : "dkb_hud: all checks passed\n", fails);
    return fails != 0;
}
