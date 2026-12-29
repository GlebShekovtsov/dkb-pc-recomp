// DualSense trigger effects that follow DK's actions (#802): trigger_effect_left and trigger_effect_right in dkb.ini.
//
// The game sends no trigger effects, but its player animator starts every animation by name. The patch set padactions
// (recomp/patches-dkb458752.txt) calls body_action through patch page +0x2e0 with each full-body animation's name in
// x1 (Move, Jump, RollingStart, Rolling, ...) and part_action through +0x2f0 with each upper-body one (ShovelDown,
// HoldUp, HoldUpThrowSign, ThrowBack, ...). Both only note what the triggers should do; dkb_pad_actions_tick, once a
// present (nvn_api_obj.c nvnQueuePresentTexture), hands it to RenHDrum's trigger presets (input.c input_hd_trigger).
//   L2: a vibration while DK rolls.
//   R2: pulses while he digs a chunk out, a heavy pull while he carries it, a growing pull while he aims it, a kick
//       when he throws it, and a knock when the ground is too hard to dig.
// RenHDrum lets go of a preset that is not set again within half a second, so a sustained one is repeated: a game that
// stops presenting frees the triggers by itself. RenHDrum also softens each after some seconds (Heavy load: 12).
// The third call-out, player_step through +0x300, runs each frame the player is updated. The pause menu and the map stop
// it without starting an animation, so an effect only lasts while it keeps coming, and returns when play goes on.
#include <stdatomic.h>
#include <string.h>
#include "cfg.h"
#include "input.h"
#include "host.h"
#include "dispatch.h"

// RenHDrum's preset numbers (renhdrum.h RENHDRUM_TRIG_*, which this file does not include: macOS builds without it).
enum { TRIG_OFF = 0, TRIG_TENSION = 1, TRIG_ABS_BRAKE = 8, TRIG_HEAVY_LOAD = 11, TRIG_IMPACT = 12, TRIG_ENGINE = 13, TRIG_KNOCK = 14 };
enum { LEFT, RIGHT };
#define REPEAT_NS 200000000ull   // well inside RenHDrum's 500 ms
#define STEP_NS 250000000ull     // no player step for this long: a menu, the map or a load (hit stops are shorter)
#define DIG_NS 1500000000ull     // longer than any dig: one cut short (a fall) starts no animation that would end it
#define SHOT_NS 200000000ull     // a one-shot (at most 150 ms) plays out before the sustained preset is set again

static const char *const strength_cfg[2] = {"DKB_TRIGGER_EFFECT_LEFT", "DKB_TRIGGER_EFFECT_RIGHT"};
static _Atomic int hold[2];   // the sustained preset an action asks for
static _Atomic int shot[2];   // a one-shot preset to play once
static _Atomic uint64_t dig_end;   // when the dig going on is over at the latest; 0 when the last upper-body animation was no dig
static _Atomic uint64_t stepped;   // the last player step
static int actions_on, trace;

static int starts(const char *s, const char *prefix) { return !strncmp(s, prefix, strlen(prefix)); }

// The animation's name, in x1 at both call-outs. The game takes an action without one (its own code tests the name for
// null before it uses it), so here it is an action that asks for nothing.
static const char *action_name(const Cpu *c) { return c->x[1] ? (const char *)(uintptr_t)c->x[1] : ""; }

static void player_step(Cpu *c) { (void)c; stepped = kern_now_ns(); }

static void body_action(Cpu *c) {
    const char *n = action_name(c);
    if (trace) rt_log("pad actions: body %.48s", n);
    // RollingStart, Rolling, Rolling2.., RollingLast; RollingEnd and every other animation end the roll.
    hold[LEFT] = starts(n, "Rolling") && !starts(n, "RollingEnd") && !starts(n, "RollingDamage") ? TRIG_ENGINE : TRIG_OFF;
}

static void part_action(Cpu *c) {
    const char *n = action_name(c);
    if (trace) rt_log("pad actions: part %.48s", n);
    int h = TRIG_OFF, digging = starts(n, "Shovel");
    uint64_t now = kern_now_ns();
    int dug = now < atomic_exchange(&dig_end, digging ? now + DIG_NS : 0);   // each dig has its own time
    if (dug && starts(n, "PunchReflect")) shot[RIGHT] = TRIG_KNOCK;   // the ground is too hard: the dig bounces off
    else if (digging) h = TRIG_ABS_BRAKE;
    else if (starts(n, "HoldUpThrowSign")) h = TRIG_TENSION;
    else if (starts(n, "HoldUp") || starts(n, "AfterShovelHoldUp") || starts(n, "GrabEnd")) h = TRIG_HEAVY_LOAD;
    else if (starts(n, "Throw")) shot[RIGHT] = TRIG_IMPACT;
    hold[RIGHT] = h;
}

void dkb_pad_actions_tick(void) {
    static uint64_t next[2];
    static int sent[2];
    if (!actions_on) return;
    uint64_t now = kern_now_ns();
    for (int side = 0; side < 2; side++) {
        int strength = cfg_int(strength_cfg[side]);
        strength = strength < 0 ? 0 : strength > 100 ? 100 : strength;
        int one = atomic_exchange(&shot[side], TRIG_OFF);
        int want = strength && now < stepped + STEP_NS ? hold[side] : TRIG_OFF;
        if (want == TRIG_ABS_BRAKE && now >= dig_end) want = TRIG_OFF;
        if (one && strength) {
            input_hd_trigger(side, one, strength / 100.0f);
            if (trace) rt_log("pad actions: trigger %c preset %d once", side ? 'R' : 'L', one);
            sent[side] = one, next[side] = now + SHOT_NS;
        } else if (sent[side] == TRIG_IMPACT || sent[side] == TRIG_KNOCK ? now >= next[side]
                                                                       : want != sent[side] || (want && now >= next[side])) {
            input_hd_trigger(side, want, strength / 100.0f);
            if (trace && want != sent[side]) rt_log("pad actions: trigger %c preset %d", side ? 'R' : 'L', want);
            sent[side] = want, next[side] = now + REPEAT_NS;
        }
    }
}

void dkb_pad_actions_init(void) {
    if (!rt_patch_enabled(rt_patch_set("padactions"))) return;   // another game, 1.0.0, or generated code predating the patch
    const char *t = cfg_get("DKB_PAD_ACTIONS_TRACE");
    trace = t && *t == '1';
    actions_on = 1;
    uint64_t page = (uint64_t)(uintptr_t)rt_patch_page();
    rt_register_host(page + 0x2e0, body_action);
    rt_register_host(page + 0x2f0, part_action);
    rt_register_host(page + 0x300, player_step);
}
