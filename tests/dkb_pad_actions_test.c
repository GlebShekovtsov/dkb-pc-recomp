// The trigger effects of DK's animations (runtime/dkb_pad_actions.c, #802), run on the animation names the game gives:
// the file itself is included, and the settings, the clock, the patch set and RenHDrum's side are stubs.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include "../runtime/dkb_pad_actions.c"

static uint64_t now_ns = 1000000000ull;
static int strength[2] = {70, 50}, set_on = 1, hosts, paused;
static struct { int preset, calls; float level; } pad[2];
static uint64_t page[128];

uint64_t kern_now_ns(void) { return now_ns; }
int cfg_int(const char *name) { return strength[!strcmp(name, "DKB_TRIGGER_EFFECT_RIGHT")]; }
const char *cfg_get(const char *name) { (void)name; return NULL; }
void rt_log(const char *fmt, ...) { (void)fmt; }
int rt_patch_set(const char *name) { return !strcmp(name, "padactions") ? 0 : -1; }
int rt_patch_enabled(int set) { return set == 0 && set_on; }
void *rt_patch_page(void) { return page; }
void rt_register_host(uint64_t va, GuestFn fn) {
    uint64_t at = va - (uint64_t)(uintptr_t)page;
    hosts += (at == 0x2e0 && fn == body_action) || (at == 0x2f0 && fn == part_action) || (at == 0x300 && fn == player_step);
}
void input_hd_trigger(int side, int preset, float level) {
    pad[side].preset = preset, pad[side].level = level, pad[side].calls++;
}

static Cpu cpu;
static void body(const char *n) { cpu.x[1] = (uint64_t)(uintptr_t)n; body_action(&cpu); }
static void part(const char *n) { cpu.x[1] = (uint64_t)(uintptr_t)n; part_action(&cpu); }
static void run_ms(int ms) {
    for (int t = 0; t < ms; t += 16) {
        if (!paused) player_step(&cpu);
        dkb_pad_actions_tick(), now_ns += 16000000ull;
    }
}

#define CHECK(c) do { if (!(c)) { printf("line %d: %s (L2 %d, R2 %d)\n", __LINE__, #c, pad[0].preset, pad[1].preset); exit(1); } } while (0)

int main(void) {
    body("RollingStart"), run_ms(32);
    CHECK(!pad[LEFT].calls);          // before init (another game, or a build without the patch) nothing is sent
    body("Wait"), set_on = 0, dkb_pad_actions_init(), set_on = 1;
    CHECK(!hosts && !actions_on);     // the set is switched off
    dkb_pad_actions_init();
    CHECK(hosts == 3 && actions_on);

    // L2: the whole roll, and nothing after it
    static const char *const roll[] = {"RollingStart", "Rolling", "RollingStart2", "Rolling2", "RollingLast"};
    for (int i = 0; i < 5; i++) { body(roll[i]), run_ms(100); CHECK(pad[LEFT].preset == TRIG_ENGINE); }
    CHECK(pad[LEFT].level > 0.69f && pad[LEFT].level < 0.71f && !pad[RIGHT].calls);
    static const char *const ends[] = {"RollingEnd", "RollingDamage", "RollingDamageLand", "WaitRollingEnd", "Jump", "Move"};
    for (int i = 0; i < 6; i++) {
        body("Rolling"), run_ms(32); CHECK(pad[LEFT].preset == TRIG_ENGINE);
        body(ends[i]), run_ms(32); CHECK(pad[LEFT].preset == TRIG_OFF);
    }
    // a sustained effect is repeated within RenHDrum's 500 ms, and an ended one is not sent again
    body("Rolling"), run_ms(16);
    int calls = pad[LEFT].calls;
    run_ms(2000); CHECK(pad[LEFT].calls - calls >= 8 && pad[LEFT].calls - calls <= 12);
    body("Move"), run_ms(16);
    calls = pad[LEFT].calls;
    run_ms(2000); CHECK(pad[LEFT].calls == calls);

    // R2: dig, carry (both ways the game picks a chunk up), aim, throw
    part("ShovelDown"), run_ms(100); CHECK(pad[RIGHT].preset == TRIG_ABS_BRAKE && pad[RIGHT].level == 0.5f);
    part("AfterShovelHoldUpStart"), run_ms(32); CHECK(pad[RIGHT].preset == TRIG_HEAVY_LOAD);
    part("HoldUp"), body("Move"), run_ms(5000); CHECK(pad[RIGHT].preset == TRIG_HEAVY_LOAD);
    part("HoldUpThrowSign"), run_ms(32); CHECK(pad[RIGHT].preset == TRIG_TENSION);
    part("ThrowFront"), run_ms(100); CHECK(pad[RIGHT].preset == TRIG_IMPACT);   // plays out before anything follows it
    run_ms(200); CHECK(pad[RIGHT].preset == TRIG_OFF);
    part("ShovelDown"), part("GrabEndGround"), run_ms(32); CHECK(pad[RIGHT].preset == TRIG_HEAVY_LOAD);
    part("ReleaseUp"), run_ms(32); CHECK(pad[RIGHT].preset == TRIG_OFF);

    // a dig that bounces off hard ground knocks once; a punch that does is no dig
    part("ShovelDown"), run_ms(200), part("PunchReflectDown"), run_ms(100); CHECK(pad[RIGHT].preset == TRIG_KNOCK);
    run_ms(200); CHECK(pad[RIGHT].preset == TRIG_OFF);
    calls = pad[RIGHT].calls;
    part("PunchDown"), run_ms(100), part("PunchReflectDown"), run_ms(300); CHECK(pad[RIGHT].calls == calls);
    // the next dig right after the knock still starts
    part("ShovelDown"), run_ms(100), part("PunchReflectDown"), run_ms(32), part("ShovelDown"), run_ms(300);
    CHECK(pad[RIGHT].preset == TRIG_ABS_BRAKE);
    // a dig cut short by a fall starts no upper-body animation: its pulses end by themselves, and the next dig has its own
    body("Fall"), run_ms(1600); CHECK(pad[RIGHT].preset == TRIG_OFF);
    part("ShovelDown"), run_ms(32); CHECK(pad[RIGHT].preset == TRIG_ABS_BRAKE);
    // a dig that follows another at once has its full time too
    run_ms(1000), part("ShovelDown"), run_ms(1000); CHECK(pad[RIGHT].preset == TRIG_ABS_BRAKE);
    // long after a dig cut short, a punch that bounces off is no dig
    body("Fall"), run_ms(6600); CHECK(pad[RIGHT].preset == TRIG_OFF);
    calls = pad[RIGHT].calls;
    part("PunchReflectDown"), run_ms(300); CHECK(pad[RIGHT].calls == calls);
    part("HoldUp"), run_ms(32);

    // the pause menu and the map stop the player's step: the trigger lets go, stays free, and pulls again afterwards
    CHECK(pad[RIGHT].preset == TRIG_HEAVY_LOAD);
    paused = 1, run_ms(200); CHECK(pad[RIGHT].preset == TRIG_HEAVY_LOAD);   // a hit stop is no pause
    run_ms(100); CHECK(pad[RIGHT].preset == TRIG_OFF);
    calls = pad[RIGHT].calls;
    run_ms(20000); CHECK(pad[RIGHT].calls == calls);
    paused = 0, run_ms(32); CHECK(pad[RIGHT].preset == TRIG_HEAVY_LOAD);

    // each strength is live and its own; 0 is off
    strength[RIGHT] = 0, body("Rolling"), run_ms(32);
    CHECK(pad[RIGHT].preset == TRIG_OFF && pad[LEFT].preset == TRIG_ENGINE);
    calls = pad[RIGHT].calls;
    part("ThrowFront"), run_ms(300); CHECK(pad[RIGHT].calls == calls);
    strength[RIGHT] = 500, part("HoldUp"), run_ms(32); CHECK(pad[RIGHT].preset == TRIG_HEAVY_LOAD && pad[RIGHT].level == 1.0f);
    // an action without a name asks for nothing
    strength[RIGHT] = 50, body("Rolling"), part("HoldUp"), run_ms(32), body(NULL), part(NULL), run_ms(32);
    CHECK(pad[LEFT].preset == TRIG_OFF && pad[RIGHT].preset == TRIG_OFF);
    puts("pad actions ok");
    return 0;
}
