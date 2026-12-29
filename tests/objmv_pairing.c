// Run the motion store on synthetic draws. No guest data, Vulkan loader or device is needed.
// The program table's four test points (vk_objmv.c OBJMV_TEST_SEAM), where table_takeover and table_reader put a
// takeover
static void objmv_seam(int point, void *e);
#define OBJMV_TEST_SEAM(point, e) objmv_seam(point, e)
#include "vk_objmv.c"
#ifdef _WIN32
#include <malloc.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#endif
#include <stdarg.h>

static int failures;   // counted atomically: table_threads checks on several threads
static void check_failed(int line, const char *what) {
    fprintf(stderr, "line %d: %s\n", line, what);
    __atomic_add_fetch(&failures, 1, __ATOMIC_RELAXED);
}
#define CHECK(c) do { if (!(c)) check_failed(__LINE__, #c); } while (0)

// prog_lock (vk_objmv.c, the program table): one lock, which a thread that holds it never takes again (a PlatMutex is
// not recursive, so that would hang: it is counted as a failure instead), and under which nothing logs or allocates
// (rt_log and plat_aligned_alloc check it): assumption c of the table. lock_held counts the threads inside it,
// lock_calls the calls to plat_mutex_lock (table_reader: the draws that took it).
static _Thread_local int lock_depth;
static int lock_held, lock_calls;
#ifdef _WIN32
static SRWLOCK test_lock = SRWLOCK_INIT;
#else
static pthread_mutex_t test_lock = PTHREAD_MUTEX_INITIALIZER;
#endif
void plat_mutex_lock(PlatMutex *m) {
    __atomic_add_fetch(&lock_calls, 1, __ATOMIC_RELAXED);
    CHECK(m == &prog_lock && !lock_depth);
    if (lock_depth++) return;
#ifdef _WIN32
    AcquireSRWLockExclusive(&test_lock);
#else
    pthread_mutex_lock(&test_lock);
#endif
    CHECK(__atomic_add_fetch(&lock_held, 1, __ATOMIC_RELAXED) == 1);
}
void plat_mutex_unlock(PlatMutex *m) {
    CHECK(m == &prog_lock && lock_depth > 0);
    if (lock_depth <= 0 || --lock_depth) return;
    __atomic_sub_fetch(&lock_held, 1, __ATOMIC_RELAXED);
#ifdef _WIN32
    ReleaseSRWLockExclusive(&test_lock);
#else
    pthread_mutex_unlock(&test_lock);
#endif
}

GfxStats gfx_counters;
// The log lines that count draws whose object matrix held a NaN or an infinity (stats_log), and the last of them
static int nf_lines;
static char nf_line[256];
void rt_log(const char *fmt, ...) {
    CHECK(!lock_depth);
    char line[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    if (strstr(line, "draws had an object matrix")) nf_lines++, snprintf(nf_line, sizeof nf_line, "%s", line);
}
uint64_t kern_now_ns(void) { return 1; }
const char *cfg_value(const char *key) { (void)key; return "2"; }
const char *cfg_get(const char *key) { (void)key; return NULL; }
int vk_dlss_wanted(void) { return 1; }
int vk_fsr3_wanted(void) { return 0; }
int vk_fsr4_wanted(void) { return 0; }
int vk_xess_wanted(void) { return 0; }
int stereo_mode(void) { return 0; }   // stereoscopic 3D off (stereo.h)
void vk_objmv_pass_log(const char *what) { (void)what; }
uint64_t vk_usnap_drops(void) { return 0; }
const void *vk_usnap_bytes(uint64_t addr, uint64_t size) {
    (void)size;
    return addr == 1 ? NULL : (const void *)(uintptr_t)addr;
}
const uint32_t *gfx_shader_spirv(const GfxShader *s, uint64_t *n) { (void)s; (void)n; abort(); }
VkFormat vk_vertex_format(int fmt, int *type) { (void)fmt; (void)type; abort(); }
void *plat_aligned_alloc(size_t size, size_t align) {
    CHECK(!lock_depth);
#ifdef _WIN32
    return _aligned_malloc(size, align);
#else
    return aligned_alloc(align, size);
#endif
}
void plat_aligned_free(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

static VkExec ex;
static float palette[NEAREST_MAX + 2][2 * BONE / sizeof(float)];
static unsigned ndraw;

static void frame(void) {
    gfx_counters.frames++;
    ndraw = 0;
    vk_objmv_submit(1, gfx_counters.frames);
}

static void draw(float x, uint32_t size, int missing) {
    float *m = palette[ndraw];
    m[3] = m[15] = x;
    ex.ubo[NVN_SHADER_STAGE_VERTEX][1] = (p_bind_buf){.addr = missing ? 1 : (uintptr_t)m, .size = size};
    const p_draw mesh = {.count = 3};
    CHECK(vk_objmv_draw(&ex, OP_DRAW, &mesh) == ndraw);
    ndraw++;
}

static void skin(float x) { draw(x, BONE, 0); }

// Leave one previous draw at the origin, with a frame gap between cases.
static void one(void) { gfx_counters.frames++; frame(); skin(0); frame(); }

// Supply a moving stream for a paired synthetic palette; the fixture has no vertex buffers.
static void moving(uint32_t id) {
    Frame *f = &fr[fi];
    Rec *r = rec_at(f, id);
    CHECK(r->skv && r->tgi != TGI_NONE && !(r->flags & REC_MOVING));
    r->flags |= REC_MOVING;
    f->tc[r->tgi].moving++;
}

static void expect_at(int line, uint32_t id, int status, uint32_t partner) {
    VkObjmvDraw d;
    VkObjmvXform now, prev;
    int paired = vk_objmv_prev(id, &now, &prev);
    if (!vk_objmv_get(id, &d) || (int)d.status != status || paired != (status == VK_OBJMV_PAIRED) ||
        (paired && (partner == VK_OBJMV_NONE || prev.m != rec_at(&fr[fi ^ 1], partner)->m))) {
        fprintf(stderr, "line %d: draw %u expected status %d, previous draw %u\n", line, id, status, partner);
        failures++;
    }
}
#define expect(id, status, partner) expect_at(__LINE__, id, status, partner)

// ---- the program table's writers under prog_lock (vk_objmv.c, the comment above PROGS: assumptions a to c)

static const GfxShaderRes tres[3] = {{.slot = 3}, {.slot = 4}, {.slot = 5}};
static const VkPipeBinding tbind[3] = {{.kind = GFX_RES_UBO, .stage = GFX_STAGE_VS, .res = &tres[0]},
                                       {.kind = GFX_RES_UBO, .stage = GFX_STAGE_VS, .res = &tres[1]},
                                       {.kind = GFX_RES_UBO, .stage = GFX_STAGE_VS, .res = &tres[2]}};
static uint8_t vs_control[0x718];   // a vertex stage's control: stage 0 at 0x714, where stage_codes reads it
static prog_t tprog[1024];          // program serial i + 1: its vertex stage code code_of, its uniform slots ubo_of

static uint64_t code_of(uint64_t serial) { return 0x10000 + serial; }
// The first 1, 2 or 3 bindings of tbind by serial: slot 3; slots 3 and 4; slots 3, 4 and 5
static uint32_t nbind_of(uint64_t serial) { return 1 + (uint32_t)((serial - 1) % 3); }
static uint32_t ubo_of(uint64_t serial) { return ((1u << nbind_of(serial)) - 1) << 3; }

static void note_prog(uint64_t serial) {
    vk_objmv_note_info(&tprog[serial - 1], &(VkPipeInfo){.n_bindings = nbind_of(serial), .bindings = tbind}, NULL);
}

static uint32_t window_of(uint64_t s) { return (uint32_t)mix(0, s) & progs_mask; }   // prog_ent's first probe
static int in_window(uint64_t s, uint32_t i) { return ((i - window_of(s)) & progs_mask) < PROG_PROBE; }

// Claims every free entry of serial's probe window except keep for other programs used in this frame, so that serial
// can only take an entry PROG_STALE frames old there.
static void fill_window(uint64_t serial, uint32_t keep) {
    static uint64_t other = 1u << 20;
    for (uint32_t k = 0, i = window_of(serial); k < PROG_PROBE; k++, i = (i + 1) & progs_mask)
        if (!progs[i].serial && i != keep) progs[i].serial = other++, progs[i].used = prog_frame();
}

// A program with nb bindings whose probe window holds entry i but does not start there (so that the program owning i
// keeps free entries past this window in its own)
static uint64_t taker_for(uint32_t i, uint32_t nb) {
    uint64_t t = 1;
    while (t <= 1024 && !(nbind_of(t) == nb && in_window(t, i) && window_of(t) != i)) t++;
    CHECK(t <= 1024);
    return t <= 1024 ? t : 1;
}

static ProgEnt *entry_of(uint64_t serial) {
    for (uint32_t i = 0; i <= progs_mask; i++)
        if (progs[i].serial == serial) return &progs[i];
    return NULL;
}

static void table_clear(void) {
    memset(progs, 0, sizeof progs);
    progs_mask = 255;   // DKB_OBJMV_PROGS's floor, so that the windows overlap
}

// OBJMV_TEST_SEAM: armed for one point once, it makes the entry look PROG_STALE frames old (as to a taker that read its
// frame before this thread's touch) and lets program seam_taker take it there.
static int seam_point;
static uint64_t seam_taker;
static ProgEnt *seam_entry;
static int seam_codes_only;   // the taker stops after prog_ent: it has the entry and its codes, and no PE_INFO yet
// The entry looks older than any other (frame 0), so that a taker whose window holds it takes it rather than another
// stale one: table_reader_random, where most entries have gone unused for far longer than PROG_STALE frames
static int seam_oldest;
static void objmv_seam(int point, void *e) {
    if (point != seam_point) return;
    seam_point = 0;
    seam_entry = e;
    __atomic_store_n(&seam_entry->used, seam_oldest ? 0 : prog_frame() - PROG_STALE, __ATOMIC_RELAXED);
    if (seam_codes_only) CHECK(prog_ent(&tprog[seam_taker - 1]) == seam_entry);
    else note_prog(seam_taker);
}

// The takeovers the lock orders, driven by hand on this thread. Program s reads slots 3 and 4, t slot 3 only, so their
// ubo and codes differ.
static void table_takeover(void) {
    for (uint32_t i = 0; i < 1024; i++)
        tprog[i] = (prog_t){.nstage = 1, .sd = {{.data = code_of(i + 1), .control = vs_control}}, .serial = i + 1};
    gfx_counters.frames += 2 * PROG_STALE;

    // Case A, the late PE_INFO writer: s's entry, with its codes only, is taken for t between prog_ent's answer and the
    // write of s's facts. The entry keeps t's facts, and s learns its own at its next draw in another entry.
    table_clear();
    uint64_t s = 2;
    ProgEnt *e = prog_ent(&tprog[s - 1]);
    CHECK(e && e->serial == s && e->state == PE_CODES && e->vs == code_of(s));
    uint64_t t = taker_for((uint32_t)(e - progs), 1);
    fill_window(t, UINT32_MAX);
    uint64_t taken = progs_taken;
    seam_point = 1, seam_taker = t;
    note_prog(s);
    CHECK(!seam_point && seam_entry == e && progs_taken == taken + 1);
    CHECK(e->serial == t && e->ubo == ubo_of(t) && e->state == (PE_CODES | PE_INFO) && e->vs == code_of(t));
    note_prog(s);
    ProgEnt *f = entry_of(s);
    CHECK(f && f != e && f->ubo == ubo_of(s) && f->state == (PE_CODES | PE_INFO) && f->vs == code_of(s));
    CHECK(e->serial == t && e->ubo == ubo_of(t) && e->vs == code_of(t));

    // Case A2, the same with a taker that has not published yet: t has the entry and its codes, and no PE_INFO, when
    // s's slow path reaches the lock. Only the serial check under the lock stops s there (in case A the PE_INFO t had
    // set would stop it too): the entry gets none of s's facts, and t's own at t's next draw.
    table_clear();
    e = prog_ent(&tprog[s - 1]);
    CHECK(e && e->serial == s && e->state == PE_CODES);
    t = taker_for((uint32_t)(e - progs), 1);
    fill_window(t, UINT32_MAX);
    taken = progs_taken;
    seam_point = 1, seam_taker = t, seam_codes_only = 1;
    note_prog(s);
    seam_codes_only = 0;
    CHECK(!seam_point && seam_entry == e && progs_taken == taken + 1);
    CHECK(e->serial == t && e->state == PE_CODES && !e->ubo && e->vs == code_of(t));
    note_prog(t);
    CHECK(e->serial == t && e->state == (PE_CODES | PE_INFO) && e->ubo == ubo_of(t));
    note_prog(s);
    f = entry_of(s);
    CHECK(f && f != e && f->ubo == ubo_of(s) && f->state == (PE_CODES | PE_INFO));

    // Case B, the unfilled claim: the entry s has just claimed (its frame still the one before) is taken for t before
    // s's codes are written. It keeps t's codes, the lookup for s gives no entry under another serial, and s learns its
    // own at its next draw.
    table_clear();
    s = 5;
    const uint32_t i0 = window_of(s);   // the first free entry of s's window: the one it claims
    t = taker_for(i0, 1);
    fill_window(t, i0);
    taken = progs_taken;
    seam_point = 2, seam_taker = t;
    ProgEnt *got = prog_ent(&tprog[s - 1]);
    CHECK(!seam_point && seam_entry == &progs[i0] && progs_taken == taken + 1);
    CHECK(progs[i0].serial == t && progs[i0].vs == code_of(t) && progs[i0].ubo == ubo_of(t));
    CHECK(!got || (got->serial == s && got->vs == code_of(s)));
    note_prog(s);
    f = entry_of(s);
    CHECK(f && f != &progs[i0] && f->ubo == ubo_of(s) && f->state == (PE_CODES | PE_INFO) && f->vs == code_of(s));
    CHECK(progs[i0].serial == t && progs[i0].vs == code_of(t) && progs[i0].ubo == ubo_of(t));

    // Case C, two takers of one entry: u's probe found s's entry stale, and t takes it before u's lock. The takeover
    // sets the entry's frame under the lock and u reads it again there, so u leaves t's entry alone (its window holds
    // nothing else stale: u is not learnt this draw) instead of taking an entry given out in this same frame.
    table_clear();
    s = 8;
    note_prog(s);
    e = entry_of(s);
    CHECK(e && e->state == (PE_CODES | PE_INFO));
    t = taker_for((uint32_t)(e - progs), 1);
    const uint64_t u = taker_for((uint32_t)(e - progs), 3);
    fill_window(t, UINT32_MAX), fill_window(u, UINT32_MAX);
    e->used = prog_frame() - PROG_STALE;
    taken = progs_taken;
    progs_full = 0;
    seam_point = 3, seam_taker = t;
    note_prog(u);
    CHECK(!seam_point && seam_entry == e && progs_taken == taken + 1);
    CHECK(e->serial == t && e->ubo == ubo_of(t) && e->state == (PE_CODES | PE_INFO) && e->vs == code_of(t));
    CHECK(e->used == prog_frame() && !entry_of(u));
    // u's window was not seen full of programs in use (its one stale entry went to t meanwhile): no "table is full"
    // line. u's next lookup, which does find it full, logs it.
    CHECK(!progs_full);
    CHECK(!prog_ent(&tprog[u - 1]) && progs_full);

    // Case D, two takers of one entry for the same program (two threads noting u): the second finds under the lock
    // that the entry is u's already. It is u's entry, as a lookup would find it: returned, taken once, nothing logged.
    table_clear();
    note_prog(s);
    e = entry_of(s);
    CHECK(e && e->state == (PE_CODES | PE_INFO));
    fill_window(u, UINT32_MAX);
    e->used = prog_frame() - PROG_STALE;
    taken = progs_taken;
    progs_full = 0;
    seam_point = 3, seam_taker = u, seam_codes_only = 1;
    CHECK(prog_ent(&tprog[u - 1]) == e);
    seam_codes_only = 0;
    CHECK(!seam_point && seam_entry == e && progs_taken == taken + 1 && !progs_full);
    CHECK(e->serial == u && e->state == PE_CODES && e->vs == code_of(u) && e->used == prog_frame());
}

// ---- note's copy of a program's facts (vk_objmv.c, prog_facts): the cases of a draw's program entry, one block each

// The kind objmv_classify gives a draw of program serial with the uniforms ex binds now
static int kind_of(uint64_t serial) {
    uint8_t slot;
    uint64_t addr;
    uint32_t size;
    return objmv_classify(&ex, ubo_of(serial), 0, 0, 0, &slot, &addr, &size);
}

// A draw of program serial with an object block in c4 (a rigid draw if the program reads c4, else another): its record,
// NULL when the store did not note it (the fixture's draw counts that as a failure too). locks: the calls to
// plat_mutex_lock the draw made.
static const Rec *reader_draw(uint64_t serial, int *locks) {
    ex.prog = &tprog[serial - 1];
    const uint32_t id = ndraw;
    const int n0 = lock_calls;
    draw(0, OBJ_BLOCK, 0);
    if (locks) *locks = lock_calls - n0;
    const Frame *f = &fr[fi];
    return f->frame == gfx_counters.frames + 1 && id < f->nrec ? rec_at(f, id) : NULL;
}

// A draw of ex.prog straight through vk_objmv_draw: its id, VK_OBJMV_NONE when the store did not note it
static uint32_t reader_raw(void) {
    static const p_draw mesh = {.count = 3};
    ex.ubo[NVN_SHADER_STAGE_VERTEX][1] = (p_bind_buf){.addr = (uintptr_t)palette[ndraw], .size = OBJ_BLOCK};
    return vk_objmv_draw(&ex, OP_DRAW, &mesh);
}

// Programs whose serial is 2 or 0 mod 3 read c3 and c4 (a rigid draw here), 1 mod 3 c3 only (another kind). Each case
// starts from an empty table and a new frame, with programs no earlier case drew.
static void table_reader(void) {
    const prog_t *const prog0 = ex.prog;
    const Rec *r, *r0, *r1;
    int locks;

    // Complete, the same program as the last draw: the copy taken at the first draw serves the second with no lock, and
    // the program's entry is still noted as used (so that it is not taken while the program draws)
    table_clear(), frame();
    uint64_t s = 20;
    note_prog(s);
    ProgEnt *e = entry_of(s);
    CHECK(reader_draw(s, NULL) && e && e->serial == s);
    e->used = prog_frame() - 1;
    r = reader_draw(s, &locks);
    CHECK(r && r->vs == code_of(s) && r->fs == 0 && r->kind == kind_of(s) && r->kind == VK_OBJMV_RIGID);
    CHECK(locks == 0);
    CHECK(e->used == prog_frame());

    // Complete, another program than the last draw: one lock, that program's facts
    table_clear(), frame();
    s = 21;
    uint64_t t = 22;
    note_prog(s), note_prog(t);
    CHECK(reader_draw(s, NULL));
    r = reader_draw(t, &locks);
    CHECK(r && r->vs == code_of(t) && r->fs == 0 && r->kind == kind_of(t) && r->kind == VK_OBJMV_OTHER);
    CHECK(locks == 1);

    // Codes only: the draw's own lookup claims the entry and gives it the codes, PE_INFO comes later. Kind unknown with
    // the entry's codes, and the next draw, once PE_INFO is there, takes the lock again and classifies
    table_clear(), frame();
    s = 23;
    r = reader_draw(s, NULL);
    CHECK(r && r->kind == VK_OBJMV_UNKNOWN && r->vs == code_of(s) && r->fs == 0);
    note_prog(s);
    r = reader_draw(s, &locks);
    CHECK(r && r->kind == kind_of(s) && r->kind == VK_OBJMV_RIGID && r->vs == code_of(s));
    CHECK(locks == 1);

    // Taken by another program between the lookup and the copy (seam 4): t, reading c3 only, takes s's complete entry.
    // The draw is noted with kind unknown and s's own codes, and nothing of t's
    table_clear(), frame();
    s = 26;
    note_prog(s);
    e = entry_of(s);
    CHECK(e && e->state == (PE_CODES | PE_INFO));
    t = taker_for((uint32_t)(e - progs), 1);
    fill_window(t, UINT32_MAX);
    uint64_t taken = progs_taken;
    seam_point = 4, seam_taker = t;
    r = reader_draw(s, NULL);
    CHECK(!seam_point && seam_entry == e && progs_taken == taken + 1 && e->serial == t);
    CHECK(r && r->vs == code_of(s) && r->fs == 0 && r->kind == VK_OBJMV_UNKNOWN);
    CHECK(r && r->vs != code_of(t) && r->fs != code_of(t));

    // Taken after the copy, and the same program draws on: its draws keep its own facts, and the entry, t's now, is not
    // noted as used by them (it was last used a frame ago, as far as t's draws go)
    table_clear(), frame();
    s = 29;
    note_prog(s);
    e = entry_of(s);
    r0 = reader_draw(s, NULL);
    CHECK(e && r0 && r0->vs == code_of(s) && r0->kind == kind_of(s) && r0->kind == VK_OBJMV_RIGID);
    t = taker_for((uint32_t)(e - progs), 1);
    fill_window(t, UINT32_MAX);
    e->used = prog_frame() - PROG_STALE;
    note_prog(t);
    CHECK(e->serial == t && e->state == (PE_CODES | PE_INFO) && e->vs == code_of(t));
    e->used = prog_frame() - 1;
    r = reader_draw(s, NULL);
    CHECK(r0 && r && r->vs == r0->vs && r->fs == r0->fs && r->kind == r0->kind);
    CHECK(e->used == prog_frame() - 1);

    // No entry: no program, serial 0 or PROG_BUSY, twice each after a complete copy, and a program whose window is full
    // of programs used this frame. None is noted (and none takes the copy of the program before it); once the window
    // frees an entry (one goes PROG_STALE frames unused), the program's next draw is noted
    table_clear(), frame();
    s = 32;
    note_prog(s);
    CHECK(reader_draw(s, NULL));
    static const prog_t none = {.serial = 0}, busy = {.serial = PROG_BUSY};
    const prog_t *const odd[] = {NULL, &none, &busy};
    for (int k = 0; k < 3; k++) {
        ex.prog = odd[k];
        CHECK(reader_raw() == VK_OBJMV_NONE);
        CHECK(reader_raw() == VK_OBJMV_NONE);
    }
    table_clear(), frame();
    s = 33;
    fill_window(s, UINT32_MAX);
    ex.prog = &tprog[s - 1];
    CHECK(reader_raw() == VK_OBJMV_NONE);
    progs[window_of(s)].used = prog_frame() - PROG_STALE;
    r = reader_draw(s, NULL);
    CHECK(r && r->vs == code_of(s) && r->kind == VK_OBJMV_UNKNOWN);

    // A, B, A in turn: each draw its own program's facts
    table_clear(), frame();
    s = 35, t = 37;
    note_prog(s), note_prog(t);
    r0 = reader_draw(s, NULL), r1 = reader_draw(t, NULL), r = reader_draw(s, NULL);
    CHECK(r0 && r0->vs == code_of(s) && r0->kind == kind_of(s) && r0->kind == VK_OBJMV_RIGID);
    CHECK(r1 && r1->vs == code_of(t) && r1->kind == kind_of(t) && r1->kind == VK_OBJMV_OTHER);
    CHECK(r && r->vs == code_of(s) && r->kind == kind_of(s));

    ex.prog = prog0;
    table_clear();
}

// The same over random draws, against a plain reference: 1,024 programs through a 256-entry table, the frame advanced
// by 0 to PROG_STALE frames a round so that entries go stale and are taken all the time, a quarter of the draws by a
// program not learnt just before (no vk_objmv_note_info), half of them by the last round's program (runs of draws share
// one), and an eighth met by a takeover at seam 4 by another program. The reference never loses a program: it knows
// each one's codes and uniforms (code_of, ubo_of) and whether its facts were ever published (complete: once
// vk_objmv_note_info ran for it and its entry then had PE_INFO). Each record must have its program's codes and a kind
// that is unknown or the one its program's uniforms give; unknown when the program was never complete or its entry was
// taken at the seam. The run must reach the cases it is about: takeovers at the seam, classified draws, and draws that
// reuse the copy (no lock).
#define READER_ROUNDS 8192
static void table_reader_random(void) {
    static const uint32_t seeds[] = {1, 0x2545f491u, 0x9e3779b9u, 0x85ebca6bu};
    static const p_draw mesh = {.count = 3};
    static uint8_t complete[1025];
    const prog_t *const prog0 = ex.prog;
    uint64_t takeovers = 0, classified = 0, reused = 0;
    // note's copy outlives the table (table_clear) and still holds table_reader's last program, whose facts the
    // reference never saw published: a draw with no program clears it. complete is kept from seed to seed, as the copy.
    ex.prog = NULL;
    CHECK(vk_objmv_draw(&ex, OP_DRAW, &mesh) == VK_OBJMV_NONE);
    for (unsigned k = 0; k < sizeof seeds / sizeof seeds[0]; k++) {
        table_clear();
        uint32_t x = seeds[k];
        uint64_t p = 1;
        for (int round = 0; round < READER_ROUNDS; round++) {
#define NEXT() (x ^= x << 13, x ^= x >> 17, x ^= x << 5)
            gfx_counters.frames += NEXT() % (PROG_STALE + 1);
            if (NEXT() % 2) p = 1 + NEXT() % 1024;
            if (NEXT() % 4) {
                note_prog(p);
                const ProgEnt *e = entry_of(p);
                if (e && (e->state & PE_INFO)) complete[p] = 1;
            }
            uint64_t q = 0;
            if (!(NEXT() % 8)) {
                do q = 1 + NEXT() % 1024;
                while (q == p);
                seam_point = 4, seam_taker = q, seam_oldest = 1;
            }
#undef NEXT
            ex.prog = &tprog[p - 1];
            ex.ubo[NVN_SHADER_STAGE_VERTEX][1] = (p_bind_buf){.addr = (uintptr_t)palette[0], .size = OBJ_BLOCK};
            const int n0 = lock_calls;
            const uint32_t id = vk_objmv_draw(&ex, OP_DRAW, &mesh);
            const int taken = q && !seam_point && seam_entry->serial != p;
            seam_point = 0, seam_oldest = 0;
            if (q) {
                const ProgEnt *e = entry_of(q);
                if (e && (e->state & PE_INFO)) complete[q] = 1;
            }
            if (id == VK_OBJMV_NONE) continue;
            const Rec *r = rec_at(&fr[fi], id);
            CHECK(r->vs == code_of(p) && r->fs == 0);
            CHECK(r->kind == VK_OBJMV_UNKNOWN || (complete[p] && r->kind == kind_of(p)));
            CHECK(!taken || r->kind == VK_OBJMV_UNKNOWN);
            takeovers += (uint64_t)taken, classified += r->kind != VK_OBJMV_UNKNOWN, reused += lock_calls == n0;
        }
    }
    CHECK(takeovers > 0 && classified > 0 && reused > 0);
    ex.prog = prog0;
    table_clear();
}

// Threads that note 1,024 programs into a table of 256 entries, with the frame advanced so that entries go stale and
// are taken again all the time. Afterwards every entry holds its own program's facts, none is left PROG_BUSY, and no
// thread holds prog_lock. A guard: the races it can meet are rarer than the hand-driven cases above.
#define TABLE_THREADS 4
#define TABLE_ROUNDS 2000
static void table_rounds(uint32_t seed) {
    uint32_t x = seed * 0x9e3779b9u + 1;
    for (int r = 0; r < TABLE_ROUNDS; r++) {
        x ^= x << 13, x ^= x >> 17, x ^= x << 5;
        note_prog(1 + x % 1024);
        if (r % 16 == 15) __atomic_add_fetch(&gfx_counters.frames, PROG_STALE, __ATOMIC_RELAXED);
    }
    CHECK(!lock_depth);
}
#ifdef _WIN32
static DWORD WINAPI table_thread(LPVOID arg) {
    table_rounds((uint32_t)(uintptr_t)arg);
    return 0;
}
#else
static void *table_thread(void *arg) {
    table_rounds((uint32_t)(uintptr_t)arg);
    return NULL;
}
#endif

static void table_threads(void) {
    table_clear();
#ifdef _WIN32
    HANDLE th[TABLE_THREADS];
    for (uintptr_t k = 0; k < TABLE_THREADS; k++)
        if (!(th[k] = CreateThread(NULL, 0, table_thread, (LPVOID)k, 0, NULL))) abort();
    for (int k = 0; k < TABLE_THREADS; k++) {
        WaitForSingleObject(th[k], INFINITE);
        CloseHandle(th[k]);
    }
#else
    pthread_t th[TABLE_THREADS];
    for (uintptr_t k = 0; k < TABLE_THREADS; k++)
        if (pthread_create(&th[k], NULL, table_thread, (void *)k)) abort();
    for (int k = 0; k < TABLE_THREADS; k++) pthread_join(th[k], NULL);
#endif
    CHECK(!__atomic_load_n(&lock_held, __ATOMIC_RELAXED));
    for (uint32_t i = 0; i <= progs_mask; i++) {
        const ProgEnt *pe = &progs[i];
        CHECK(pe->serial != PROG_BUSY);
        if (pe->serial < 1 || pe->serial > 1024) continue;
        if (pe->state & PE_INFO) CHECK(pe->ubo == ubo_of(pe->serial));
        if (pe->state & PE_CODES) CHECK(pe->vs == code_of(pe->serial));
    }
}

int main(void) {
    static const prog_t prog = {.serial = 1};
    static const tex_t target = {.d = {.width = 128, .height = 128, .samples = 1}};
    const GfxShaderRes slots[] = {{.slot = 3}, {.slot = 4}};
    const VkPipeBinding bindings[] = {{.kind = GFX_RES_UBO, .stage = GFX_STAGE_VS, .res = &slots[0]},
                                      {.kind = GFX_RES_UBO, .stage = GFX_STAGE_VS, .res = &slots[1]}};
    vk_objmv_init();
    vk_objmv_note_info(&prog, &(VkPipeInfo){.n_bindings = 2, .bindings = bindings}, NULL);
    ex.prog = &prog;
    ex.rt = (p_set_rt){.n = 1, .color = {&target}, .depth = &target};
    ex.ubo_hi[NVN_SHADER_STAGE_VERTEX] = 2;
    ex.ubo[NVN_SHADER_STAGE_VERTEX][0] = (p_bind_buf){.addr = 1, .size = CAM_BLOCK};

    one();
    skin(2);
    expect(0, VK_OBJMV_PAIRED, 0);
    moving(0);
    CHECK(vk_objmv_moving_partner(0) == 0);
    rec_at(&fr[fi ^ 1], 0)->flags |= REC_MOVING;
    skin(0.25f); skin(0.1f);
    expect(0, VK_OBJMV_JUMPED, VK_OBJMV_NONE);
    VkObjmvDraw released;
    CHECK(vk_objmv_get(0, &released) && !released.prev.m && !released.prev.size);
    CHECK(rec_at(&fr[fi], 0)->partner == VK_OBJMV_NONE && !(rec_at(&fr[fi], 0)->flags & REC_MOVING));
    CHECK(vk_objmv_moving_partner(0) == VK_OBJMV_NONE && fr[fi].tc[0].moving == 0);
    expect(1, VK_OBJMV_PAIRED, 0);
    expect(2, VK_OBJMV_NEW, VK_OBJMV_NONE);
    CHECK(rec_at(&fr[fi ^ 1], 0)->flags == (REC_MOVING | REC_TAKEN));
    CHECK(fr[fi].tc[0].st[VK_OBJMV_PAIRED] == 1 && fr[fi].tc[0].st[VK_OBJMV_JUMPED] == 1);

    one();
    skin(2); skin(1.25f); skin(0.5f);
    expect(0, VK_OBJMV_JUMPED, VK_OBJMV_NONE);
    expect(1, VK_OBJMV_NEW, VK_OBJMV_NONE);
    expect(2, VK_OBJMV_PAIRED, 0);

    one();
    skin(2);
    moving(0);
    CHECK(vk_objmv_frame_draws(gfx_counters.frames + 1) == 1);
    skin(0.25f);
    expect(0, VK_OBJMV_PAIRED, 0);
    CHECK(vk_objmv_moving_partner(0) == 0 && fr[fi].tc[0].moving == 1);
    expect(1, VK_OBJMV_NEW, VK_OBJMV_NONE);

    one();
    skin(0.8f); skin(0);
    expect(0, VK_OBJMV_PAIRED, 0);
    expect(1, VK_OBJMV_NEW, VK_OBJMV_NONE);

    one();
    skin(5); draw(0, BONE, 1); draw(0, 2 * BONE, 0); draw(0, OBJ_BLOCK, 0); skin(0);
    expect(0, VK_OBJMV_JUMPED, VK_OBJMV_NONE);
    expect(1, VK_OBJMV_NO_DATA, VK_OBJMV_NONE);
    expect(2, VK_OBJMV_NEW, VK_OBJMV_NONE);
    expect(3, VK_OBJMV_NEW, VK_OBJMV_NONE);
    expect(4, VK_OBJMV_PAIRED, 0);

    frame(); draw(0, BONE, 1);
    frame(); skin(9); skin(0);
    expect(0, VK_OBJMV_MISMATCH, VK_OBJMV_NONE);
    expect(1, VK_OBJMV_NEW, VK_OBJMV_NONE);

    one();
    skin(99);
    palette[1][7] = 0.00035f;
    skin(1);   // just outside JUMP, even though sqrtf of the squared distance rounds to 1
    palette[1][7] = 0;
    skin(1);
    expect(1, VK_OBJMV_NEW, VK_OBJMV_NONE);
    expect(2, VK_OBJMV_PAIRED, 0);

    frame(); skin(0); skin(10);
    frame(); skin(100); skin(10); skin(0);
    expect(0, VK_OBJMV_JUMPED, VK_OBJMV_NONE);
    expect(1, VK_OBJMV_PAIRED, 1);
    expect(2, VK_OBJMV_PAIRED, 0);

    frame(); skin(0); skin(2.5f);
    frame(); skin(2.6f); skin(0.1f);
    expect(0, VK_OBJMV_PAIRED, 1);
    expect(1, VK_OBJMV_PAIRED, 0);

    frame(); skin(0); skin(0.75f);
    frame(); skin(99); skin(100); skin(0.5f);
    expect(2, VK_OBJMV_NEW, VK_OBJMV_NONE);   // two plausible unclaimed palettes

    frame();
    for (unsigned i = 0; i < NEAREST_MAX; i++) skin(10.0f * i);
    frame();
    skin(-99);
    for (unsigned i = 1; i < NEAREST_MAX; i++) skin(10.0f * i);
    skin(0);
    expect(NEAREST_MAX, VK_OBJMV_NEW, VK_OBJMV_NONE);   // crowd beyond the search budget

    // A block with a NaN or an infinity (lost 3) keeps the camera's motion as one the snapshot lacks (lost 1) does, and
    // each is counted apart once its frame is (frame_for counts a frame at the first draw of the next one). The totals
    // are the window's and the run's together, as a window may close between two rows.
    static const struct { float bad; int missing; uint8_t lost; } nf[] = {
        {0, 0, 0}, {NAN, 0, 3}, {INFINITY, 0, 3}, {0, 1, 1},
    };
    for (unsigned i = 0; i < sizeof nf / sizeof nf[0]; i++) {
        one();
        const uint64_t bad0 = win.nonfinite + run.nonfinite, snap0 = win.no_snap + run.no_snap;
        palette[0][5] = nf[i].bad;
        draw(0, BONE, nf[i].missing);
        palette[0][5] = 0;
        CHECK(rec_at(&fr[fi], 0)->lost == nf[i].lost);
        if (nf[i].lost) expect(0, VK_OBJMV_NO_DATA, VK_OBJMV_NONE);
        else expect(0, VK_OBJMV_PAIRED, 0);
        frame(); skin(0);
        CHECK(win.nonfinite + run.nonfinite - bad0 == (uint64_t)(nf[i].lost == 3));
        CHECK(win.no_snap + run.no_snap - snap0 == (uint64_t)(nf[i].lost == 1));
    }
    // The summary prints the count only when it is not 0 (no line on a clean run), and the run's total at exit adds
    // the window's to the closed windows'.
    Stats st = {.frames = 1};
    nf_lines = 0;
    stats_log(&st, "test", 1);
    CHECK(nf_lines == 0);
    st.nonfinite = 2;
    stats_log(&st, "test", 1);
    CHECK(nf_lines == 1 && !strcmp(nf_line, "objmv: 2 draws had an object matrix with a NaN or an infinity and kept "
                                            "the camera's motion"));
    nf_lines = 0;
    vk_objmv_exit_log();
    CHECK(nf_lines == 1 && !strncmp(nf_line, "objmv: 2 draws had", 18));

    // Last: these clear the program table and shrink it to 256 entries
    table_takeover();
    table_reader();
    table_reader_random();
    table_threads();

    if (!failures) puts("Object motion pairing checks passed");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
