// SPDX-License-Identifier: GPL-3.0-or-later
// Stereoscopic 3D on LeiaSR displays (Acer SpatialLabs, Samsung Odyssey 3D, Dimenco and Leia "Simulated Reality"
// panels), Windows. Adapted from smrpg-recomp, runtime/nvn/vulkan/vk_leia.c (MIT, Copyright (c) 2026 Peiikai and
// smrpg-recomp contributors; THIRD_PARTY_NOTICES.md); the lens switch from SMO-Recomp, runtime/nvn/vulkan/leiasr.c
// (MIT, Copyright (c) 2026 Peiikai).
//
// Such a display shows each eye its own picture without glasses: a lens sheet over the panel sends alternate
// subpixels to the left and to the right eye, and a camera on the display follows the viewer's eyes. Which subpixel
// goes to which eye depends on where the eyes are and on where on the panel the picture is, so the two pictures are
// interleaved ("woven") for every frame by the display's own runtime, the SR Platform that its software installs
// (LeiaSR, Acer SpatialLabs or Samsung Odyssey 3D Hub). None of it is in this repository or in the releases: its DLLs
// are loaded from that installation, and without it (or without such a display) the game shows its normal picture.
//
// The runtime for Windows weaves with Direct3D or OpenGL, not Vulkan, so the frame makes a detour:
//   1. Vulkan puts both eyes side by side, at full size each, into an image A (2w x h) that is a Direct3D 11 texture
//      shared with Vulkan (VK_KHR_external_memory_win32);
//   2. that work is submitted; a Direct3D 11 device on the same GPU runs the runtime's weaver from A into a second
//      shared texture B (w x h);
//   3. Vulkan copies B into the window, pixel for pixel (the weave is per subpixel: no scaling, no filtering, no HDR
//      encoding after it), and presents as always.
// The two APIs take turns through a Direct3D fence shared with Vulkan as a timeline semaphore (leia_fence): Vulkan's
// submission signals a value, Direct3D's queue waits for it, weaves and signals the next, which Vulkan's copy waits
// for, all on the GPU. Where the driver can't share the fence, the CPU waits instead.
//
// The runtime's interface is C++ (MSVC): classes exported by name from SimulatedRealityCore.dll and
// SimulatedRealityDirectX.dll. The functions used here are plain exported member functions (not virtual), called as C
// functions with the object first, as the x64 calling convention has it. The context is created by the DLL's own
// function, the weaver by its exported constructor in memory of ours. Checked against SR Platform 1.34.10; a runtime
// without one of the needed names is reported as not usable. The runtime reports errors by throwing C++ exceptions,
// which this C code can't catch as such: sr_guard runs a call with a net under it and turns an exception nobody
// handled into "false".
//
// Crosstalk. The lens leaks some of each eye's picture into the other eye, and the weaver takes that light off again.
// Light adds up in linear values, and the picture handed over is sRGB encoded: weaving the encoded values takes off
// too much in the dark and too little in the bright, seen as ghosts beside bright edges. So the weaver is told to
// decode what it reads and to encode what it writes (setShaderSRGBConversion; DKB_LEIASR_LINEAR=0 is the other way, to
// compare). The brightness is the same either way. The other half of the matter is how far apart the two pictures are:
// the depth settings (stereo.c) keep the parallax small.
#include "vk_leia.h"
#include "stereo.h"

#ifdef _WIN32
#define COBJMACROS
#include <windows.h>
#include <d3d11.h>
#include <d3d11_4.h>
#include <dxgi1_2.h>
#include <vulkan/vulkan_win32.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "input_win.h"
#include "platform/platform.h"

typedef struct {
    ID3D11Texture2D *tex;
    HANDLE handle;
    VkImage img;
    VkDeviceMemory mem;
    int fresh;           // not in the GENERAL layout yet
} SharedImage;

enum { ST_IDLE, ST_READY, ST_STARTING, ST_FAILED };
static struct {
    volatile int state;  // ST_*; FAILED (status says why): not tried again until the mode is chosen again
    char status[200];
    HMODULE core, dx, displays;
    // the runtime's functions (see the header comment)
    void *(*ctx_create)(int mode);
    void (*ctx_initialize)(void *ctx);
    void (*ctx_delete)(void *ctx);
    void *(*weaver_ctor)(void *self, void *ctx, ID3D11Device *dev, ID3D11DeviceContext *dc, unsigned w, unsigned h, HWND hwnd);
    void (*weaver_dtor)(void *self);
    void (*weaver_set_input)(void *self, ID3D11ShaderResourceView *srv);
    void (*weaver_weave)(void *self, unsigned w, unsigned h);
    void (*weaver_set_latency)(void *self, unsigned long long frames);
    // ... and those a runtime may lack
    void (*weaver_srgb)(void *self, bool read, bool write);
    void (*weaver_late)(void *self, bool on);
    bool (*weaver_is_late)(const void *self);
    int (*weaver_act)(const void *self);
    float (*weaver_ct_static)(const void *self);
    float (*weaver_ct_dynamic)(const void *self);
    void *(*lens_new)(void *ctx);
    void (*lens_on)(void *lens);
    void (*lens_off)(void *lens);
    void (*lens_delete)(void *lens);
    void *ctx, *lens;
    void *weaver;        // the object, in weaver_mem
    void *weaver_mem;
    // Direct3D 11, on the GPU Vulkan uses
    ID3D11Device *dev;
    ID3D11DeviceContext *dc;
    ID3D11Query *done;
    // the fence the weave waits on and signals (leia_fence); NULL: the CPU waits instead
    ID3D11DeviceContext4 *dc4;
    ID3D11Fence *fence;
    VkSemaphore sem;     // the same fence for Vulkan
    uint64_t fval;       // its last value given out
    SharedImage a, b;    // both eyes; the woven picture
    ID3D11ShaderResourceView *sa;
    ID3D11RenderTargetView *rb;
    uint32_t w, h;
    VkFormat fmt;
    HWND hwnd;
} L;
enum { WEAVER_BYTES = 65536 };   // the object's size is not known here: generous, zeroed

// DKB_LEIASR_TEST=1: everything but the display's runtime (the shared images, the fence, Direct3D and the way back)
// with a stand-in for the weaver: the left half of the window from the left eye's picture and the right half from the
// right eye's. On a PC without a LeiaSR display this is what can be checked.
static int leia_test(void) {
    static int v = -1;
    if (v < 0) v = cfg_bool("DKB_LEIASR_TEST");
    return v;
}

static void state_set(int s) {
    L.state = s;
    stereo_leia_ready(s == ST_READY);
}

static void fail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(L.status, sizeof L.status, fmt, ap);
    va_end(ap);
    state_set(ST_FAILED);
    rt_log("leiasr: off: %s", L.status);
}

// ---- the net under the runtime's calls
// An exception nobody handled reaches the process's unhandled-exception filter; ours, in place once a guarded call has
// run, jumps back to the guard on the thread that armed it (other threads' crashes go on to the usual filter,
// platform/win32.c). The call's stack is abandoned as it is: after a false the runtime is not called again, except
// for the optional calls below.
static _Thread_local void *sr_jb[5];
static _Thread_local volatile bool sr_armed;
static volatile DWORD sr_code;
static LPTOP_LEVEL_EXCEPTION_FILTER sr_prev;
static LONG WINAPI sr_filter(EXCEPTION_POINTERS *ep) {
    if (sr_armed) {
        sr_armed = false;
        sr_code = ep->ExceptionRecord->ExceptionCode;
        __builtin_longjmp(sr_jb, 1);
    }
    return sr_prev ? sr_prev(ep) : EXCEPTION_CONTINUE_SEARCH;
}
typedef void (*SrCall)(void *arg);
static __attribute__((noinline)) bool sr_guard(SrCall fn, void *arg) {
    volatile bool ok = true;
    static LONG installed;   // once, for good: the present thread and the worker both guard calls
    if (!InterlockedExchange(&installed, 1)) sr_prev = SetUnhandledExceptionFilter(sr_filter);
    if (__builtin_setjmp(sr_jb) == 0) {
        sr_armed = true;
        fn(arg);
        sr_armed = false;
    } else {
        ok = false;
    }
    return ok;
}

// ---- the runtime
// Where its DLLs are: DKB_LEIASR_DIR (tests), the runtime's own folder, which may be newer than a display maker's copy,
// then the makers' folders, then the folders of PATH (the installers add theirs). Never by name alone: Windows then looks
// into the current folder too, where any DLL of that name would be run.
static bool sr_path(const char *name, char *path, size_t cap) {
    static const char *const dirs[] = {"%ProgramFiles%\\LeiaSR\\Platform\\bin",
                                       "%ProgramFiles%\\Acer\\SpatialLabs\\Platform\\bin",
                                       "%ProgramFiles%\\Samsung\\Odyssey 3D Hub\\Platform\\bin",
                                       "%ProgramFiles%\\Simulated Reality\\Platform\\bin",
                                       "%ProgramFiles(x86)%\\Simulated Reality\\Platform\\bin",
                                       "%ProgramFiles%\\Simulated Reality\\bin",
                                       "%ProgramFiles%\\Dimenco\\Simulated Reality\\bin"};
    const char *own = cfg_get("DKB_LEIASR_DIR");
    for (int i = own && *own ? -1 : 0; i < (int)(sizeof dirs / sizeof *dirs); i++) {
        char dir[MAX_PATH];
        if (i < 0) snprintf(dir, sizeof dir, "%s", own);
        else {
            DWORD n = ExpandEnvironmentStringsA(dirs[i], dir, sizeof dir);
            if (!n || n > sizeof dir || dir[0] == '%') continue;
        }
        snprintf(path, cap, "%s\\%s", dir, name);
        if (GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES) return true;
    }
    const char *env = getenv("PATH");
    const DWORD n = env && *env ? SearchPathA(env, name, NULL, (DWORD)cap, path, NULL) : 0;
    return n && n < cap;
}

// The version of a loaded file ("1.34.10.0"): the display makers ship different ones, and what the weaver can do
// differs with them.
static void log_version(HMODULE m) {
    char path[MAX_PATH], ver[64] = "version unknown";
    if (!GetModuleFileNameA(m, path, sizeof path)) return;
    HMODULE v = LoadLibraryExA("version.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (v) {
        DWORD (WINAPI *size)(LPCSTR, LPDWORD) = (DWORD (WINAPI *)(LPCSTR, LPDWORD))(void *)GetProcAddress(v, "GetFileVersionInfoSizeA");
        BOOL (WINAPI *info)(LPCSTR, DWORD, DWORD, LPVOID) = (BOOL (WINAPI *)(LPCSTR, DWORD, DWORD, LPVOID))(void *)GetProcAddress(v, "GetFileVersionInfoA");
        BOOL (WINAPI *query)(LPCVOID, LPCSTR, LPVOID *, PUINT) = (BOOL (WINAPI *)(LPCVOID, LPCSTR, LPVOID *, PUINT))(void *)GetProcAddress(v, "VerQueryValueA");
        DWORD n = size ? size(path, NULL) : 0;
        void *buf = n ? malloc(n) : NULL;
        VS_FIXEDFILEINFO *f = NULL;
        UINT fn = 0;
        if (buf && info && query && info(path, 0, n, buf) && query(buf, "\\", (LPVOID *)&f, &fn) && f && fn >= sizeof *f)
            snprintf(ver, sizeof ver, "%u.%u.%u.%u", (unsigned)HIWORD(f->dwFileVersionMS), (unsigned)LOWORD(f->dwFileVersionMS),
                     (unsigned)HIWORD(f->dwFileVersionLS), (unsigned)LOWORD(f->dwFileVersionLS));
        free(buf);
        FreeLibrary(v);
    }
    rt_log("leiasr: %s, %s", path, ver);
}

static HMODULE load_sr(const char *name, int required) {
    char path[MAX_PATH];
    HMODULE m = NULL;
    // its own folder first for what it loads in turn: the runtime's other DLLs and its C++ runtime. Software installed
    // since the first look is for the next start: the window may be HDR10 by now (vk_present.c leia_window).
    const int there = vk_leia_installed() && sr_path(name, path, sizeof path);
    if (there) m = LoadLibraryExA(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!m && required && there) rt_log("leiasr: %s not loaded (Windows error %lu)", name, GetLastError());
    else if (!m && required) rt_log("leiasr: %s not found%s", name, vk_leia_installed() ? "" : " when the game started");
    return m;
}

int vk_leia_installed(void) {
    static volatile int found = -1;
    if (found < 0) {
        char path[MAX_PATH];
        found = sr_path("SimulatedRealityDirectX.dll", path, sizeof path);
    }
    return found > 0;
}

const char *vk_leia_status(void) {
    const int s = L.state;
    if (s == ST_STARTING) return "waiting for the display to answer (is a LeiaSR display connected?)";
    if (s == ST_FAILED) return L.status;
    if (s == ST_READY || leia_test()) return "";
    return vk_leia_installed() ? "" : "the display's software (LeiaSR, Acer SpatialLabs or Samsung Odyssey 3D Hub) is not installed";
}

#define SR_OPT(lib, field, name) (*(FARPROC *)&L.field = (lib) ? GetProcAddress(lib, name) : NULL)
#define SR_FN(lib, field, name) \
    do { \
        if (!SR_OPT(lib, field, name)) { fail("this version of the display's software lacks %s", #field); return false; } \
    } while (0)
static bool sr_load(void) {
    if (!L.core) {
        L.core = load_sr("SimulatedRealityCore.dll", 1);
        if (L.core) log_version(L.core);
    }
    if (!L.dx) L.dx = load_sr("SimulatedRealityDirectX.dll", 1);
    if (!L.displays) L.displays = load_sr("SimulatedRealityDisplays.dll", 0);
    if (!L.core || !L.dx) {
        fail("the display's software (LeiaSR, Acer SpatialLabs or Samsung Odyssey 3D Hub) is not installed");
        return false;
    }
    SR_FN(L.core, ctx_create, "?create@SRContext@SR@@SAPEAV12@W4NetworkMode@12@@Z");
    SR_FN(L.core, ctx_initialize, "?initialize@SRContext@SR@@QEAAXXZ");
    SR_FN(L.core, ctx_delete, "?deleteSRContext@SRContext@SR@@SAXPEAV12@@Z");
    SR_FN(L.dx, weaver_ctor, "??0PredictingDX11Weaver@SR@@QEAA@AEAVSRContext@1@PEAUID3D11Device@@PEAUID3D11DeviceContext@@IIPEAUHWND__@@@Z");
    SR_FN(L.dx, weaver_dtor, "??1PredictingDX11Weaver@SR@@QEAA@XZ");
    SR_FN(L.dx, weaver_set_input, "?setInputFrameBuffer@DX11WeaverBase@SR@@QEAAXPEAUID3D11ShaderResourceView@@@Z");
    SR_FN(L.dx, weaver_weave, "?weave@DX11WeaverBase@SR@@QEAAXII@Z");
    SR_FN(L.dx, weaver_set_latency, "?setLatencyInFrames@PredictingDX11Weaver@SR@@QEAAX_K@Z");
    SR_OPT(L.dx, weaver_srgb, "?setShaderSRGBConversion@DX11WeaverBase@SR@@QEAAX_N0@Z");
    SR_OPT(L.dx, weaver_late, "?enableLateLatching@DX11WeaverBase@SR@@QEAAX_N@Z");
    SR_OPT(L.dx, weaver_is_late, "?isLateLatchingEnabled@DX11WeaverBase@SR@@QEBA_NXZ");
    SR_OPT(L.dx, weaver_act, "?getACTMode@DX11WeaverBase@SR@@QEBA?AW4WeaverACTMode@@XZ");
    SR_OPT(L.dx, weaver_ct_static, "?getCrosstalkStaticFactor@DX11WeaverBase@SR@@QEBAMXZ");
    SR_OPT(L.dx, weaver_ct_dynamic, "?getCrosstalkDynamicFactor@DX11WeaverBase@SR@@QEBAMXZ");
    SR_OPT(L.displays, lens_new, "createSwitchableLensHint");
    SR_OPT(L.displays, lens_on, "lensEnableHint");
    SR_OPT(L.displays, lens_off, "lensDisableHint");
    SR_OPT(L.displays, lens_delete, "deleteSwitchableLensHint");
    return true;
}

static void call_ctx_create(void *arg) {
    (void)arg;
    L.ctx = L.ctx_create(5);   // SRContext's default network mode: what its default constructor passes
}
static void call_weaver_create(void *arg) {
    (void)arg;
    memset(L.weaver_mem, 0, WEAVER_BYTES);
    // the picture it weaves from: both eyes side by side, 2w x h
    L.weaver_ctor(L.weaver_mem, L.ctx, L.dev, L.dc, L.w * 2, L.h, L.hwnd);
    L.weaver = L.weaver_mem;
    L.weaver_set_input(L.weaver, L.sa);
    // the frame is shown two frames after the eyes were measured: the detour through Direct3D and back
    L.weaver_set_latency(L.weaver, 2);
}
// The calls a runtime may refuse, each guarded alone: a refusal costs that option, not the weaver
static void call_srgb(void *arg) { L.weaver_srgb(L.weaver, *(int *)arg != 0, *(int *)arg != 0); }
static void call_late(void *arg) { L.weaver_late(L.weaver, *(int *)arg != 0); }
static void call_state(void *arg) {
    float *o = arg;
    if (L.weaver_is_late) o[0] = L.weaver_is_late(L.weaver);
    if (L.weaver_act) o[1] = (float)L.weaver_act(L.weaver);
    if (L.weaver_ct_static) o[2] = L.weaver_ct_static(L.weaver);
    if (L.weaver_ct_dynamic) o[3] = L.weaver_ct_dynamic(L.weaver);
}
static void call_initialize(void *arg) {
    (void)arg;
    L.ctx_initialize(L.ctx);
}
static void call_lens(void *arg) {   // a panel whose lens can be switched off shows 2D until someone asks for 3D
    const int on = *(int *)arg;
    if (on && !L.lens && L.lens_new && L.lens_on) L.lens = L.lens_new(L.ctx);
    if (L.lens && (on ? L.lens_on : L.lens_off)) (on ? L.lens_on : L.lens_off)(L.lens);
}
static void call_lens_delete(void *arg) {
    (void)arg;
    if (L.lens_off) L.lens_off(L.lens);
    if (L.lens_delete) L.lens_delete(L.lens);
}
// Making the weaver waits for the display: with the runtime installed and no LeiaSR display connected, its
// constructor asks the display's service for the display again and again, for as long as it takes. So it is made on a
// thread of its own while the game goes on in 2D, and a display connected later is picked up when it answers.
// work: 0 none, 1 running, 2 made, 3 failed.
static volatile LONG work;
static DWORD WINAPI worker_main(LPVOID arg) {
    (void)arg;
    bool ok = L.ctx || (sr_guard(call_ctx_create, NULL) && L.ctx);
    if (ok) ok = sr_guard(call_weaver_create, NULL);
    if (ok) {
        int linear = cfg_bool("DKB_LEIASR_LINEAR"), late = cfg_bool("DKB_LEIASR_LATE");
        const int srgb = L.weaver_srgb && sr_guard(call_srgb, &linear);
        const int asked = L.weaver_late && sr_guard(call_late, &late);
        ok = sr_guard(call_initialize, NULL);
        int on = 1;
        if (ok && !sr_guard(call_lens, &on)) L.lens = NULL;
        float st[4] = {-1, -1, -1, -1};
        if (ok) sr_guard(call_state, st);
        rt_log("leiasr: weaving %s; late latching %s (asked for: %s); crosstalk mode %g, static %g, dynamic %g; lens switch %s",
               !srgb ? "as the runtime has it (it takes no sRGB setting)" : linear ? "in linear light" : "in encoded values",
               st[0] > 0 ? "on" : st[0] == 0 ? "off" : "unknown", asked ? late ? "yes" : "no" : "not possible", st[1], st[2],
               st[3], L.lens ? "on" : "not there");
    }
    InterlockedExchange(&work, ok ? 2 : 3);
    return 0;
}

static void call_weave(void *arg) {
    (void)arg;
    L.weaver_weave(L.weaver, L.w, L.h);
}
static void call_weaver_destroy(void *arg) {
    (void)arg;
    L.weaver_dtor(L.weaver);
}
static void call_ctx_delete(void *arg) {
    (void)arg;
    L.ctx_delete(L.ctx);
}

// ---- Direct3D 11 on Vulkan's GPU, loaded when the mode is first used, like the display's runtime
static const GUID iid_factory1 = {0x770aae78, 0xf26f, 0x4dba, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};
static const GUID iid_resource1 = {0x30961379, 0x4609, 0x4a41, {0x99, 0x8e, 0x54, 0xfe, 0x56, 0x7e, 0xe0, 0xc1}};
static HRESULT (WINAPI *p_CreateDXGIFactory1)(REFIID, void **);
static HRESULT (WINAPI *p_D3D11CreateDevice)(IDXGIAdapter *, D3D_DRIVER_TYPE, HMODULE, UINT, const D3D_FEATURE_LEVEL *, UINT, UINT,
                                             ID3D11Device **, D3D_FEATURE_LEVEL *, ID3D11DeviceContext **);

// The fence shared by the two APIs (see the header comment). Needs Direct3D 11.4 (Windows 10 1703) and
// VK_KHR_external_semaphore_win32 taking a Direct3D 11 fence as a timeline semaphore. Without it, or with
// DKB_LEIASR_CPU_WAIT=1, the CPU waits.
static const GUID iid_device5 = {0x8ffde202, 0xa0e7, 0x45df, {0x9e, 0x01, 0xe8, 0x37, 0x80, 0x1b, 0x5e, 0xa0}};
static const GUID iid_context4 = {0x917600da, 0xf58c, 0x4c33, {0x98, 0xd8, 0x3e, 0x15, 0xb3, 0x90, 0xfa, 0x24}};
static const GUID iid_fence = {0xaffde9d1, 0x1df7, 0x4bb7, {0x8a, 0x34, 0x0f, 0x46, 0x25, 0x1d, 0xab, 0x80}};
static void leia_fence(void) {
    VkCtx *c = vk_ctx();
    const char *why = NULL;
    ID3D11Device5 *dev5 = NULL;
    HANDLE h = NULL;
    if (cfg_bool("DKB_LEIASR_CPU_WAIT")) why = "DKB_LEIASR_CPU_WAIT";
    else if (FAILED(ID3D11Device_QueryInterface(L.dev, &iid_device5, (void **)&dev5))) why = "no Direct3D 11.4 device";
    else if (FAILED(ID3D11DeviceContext_QueryInterface(L.dc, &iid_context4, (void **)&L.dc4))) why = "no Direct3D 11.4 context";
    else if (FAILED(ID3D11Device5_CreateFence(dev5, 0, D3D11_FENCE_FLAG_SHARED, &iid_fence, (void **)&L.fence))) why = "no shared Direct3D fence";
    else if (FAILED(ID3D11Fence_CreateSharedHandle(L.fence, NULL, GENERIC_ALL, NULL, &h))) why = "the fence can't be shared";
    if (!why) {
        VkSemaphoreTypeCreateInfo tc = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
        VkPhysicalDeviceExternalSemaphoreInfo qi = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO, .pNext = &tc,
                                                    .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D11_FENCE_BIT};
        VkExternalSemaphoreProperties ep = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
        vkGetPhysicalDeviceExternalSemaphoreProperties(c->phys, &qi, &ep);
        PFN_vkImportSemaphoreWin32HandleKHR imp =
            (PFN_vkImportSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(c->device, "vkImportSemaphoreWin32HandleKHR");
        VkSemaphoreCreateInfo sc = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &tc};
        VkImportSemaphoreWin32HandleInfoKHR ii = {.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR,
                                                  .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D11_FENCE_BIT, .handle = h};
        if (!(ep.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT) || !imp)
            why = "the driver can't import a Direct3D fence";
        else if (vkCreateSemaphore(c->device, &sc, NULL, &L.sem) != VK_SUCCESS)
            why = "no timeline semaphore", L.sem = VK_NULL_HANDLE;
        else if ((ii.semaphore = L.sem, imp(c->device, &ii)) != VK_SUCCESS)
            why = "the driver did not take the Direct3D fence";
    }
    if (h) CloseHandle(h);   // Vulkan keeps its own reference
    if (dev5) ID3D11Device5_Release(dev5);
    if (why) {
        if (L.sem) { vkDestroySemaphore(c->device, L.sem, NULL); L.sem = VK_NULL_HANDLE; }
        if (L.fence) { ID3D11Fence_Release(L.fence); L.fence = NULL; }
        if (L.dc4) { ID3D11DeviceContext4_Release(L.dc4); L.dc4 = NULL; }
        rt_log("leiasr: the CPU waits between Vulkan and Direct3D: %s", why);
        return;
    }
    L.fval = 0;
    rt_log("leiasr: Vulkan and Direct3D take turns through a shared fence");
}

static bool d3d_create(void) {
    if (!p_D3D11CreateDevice) {
        HMODULE dxgi = LoadLibraryExA("dxgi.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32),
                d3d = LoadLibraryExA("d3d11.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (dxgi) *(FARPROC *)&p_CreateDXGIFactory1 = GetProcAddress(dxgi, "CreateDXGIFactory1");
        if (d3d) *(FARPROC *)&p_D3D11CreateDevice = GetProcAddress(d3d, "D3D11CreateDevice");
        if (!p_CreateDXGIFactory1 || !p_D3D11CreateDevice) { p_D3D11CreateDevice = NULL; fail("Direct3D 11 is not available"); return false; }
    }
    VkPhysicalDeviceIDProperties idp = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &idp};
    vkGetPhysicalDeviceProperties2(vk_ctx()->phys, &p2);
    IDXGIFactory1 *fac = NULL;
    if (FAILED(p_CreateDXGIFactory1(&iid_factory1, (void **)&fac))) { fail("Direct3D is not available (no DXGI)"); return false; }
    IDXGIAdapter1 *ad = NULL, *pick = NULL;
    for (UINT i = 0; !pick && IDXGIFactory1_EnumAdapters1(fac, i, &ad) == S_OK; i++) {
        DXGI_ADAPTER_DESC1 d;
        if (SUCCEEDED(IDXGIAdapter1_GetDesc1(ad, &d)) && idp.deviceLUIDValid && !memcmp(&d.AdapterLuid, idp.deviceLUID, sizeof d.AdapterLuid))
            pick = ad;
        else
            IDXGIAdapter1_Release(ad);
    }
    IDXGIFactory1_Release(fac);
    if (!pick) { fail("the graphics card Vulkan uses was not found by Direct3D"); return false; }
    static const D3D_FEATURE_LEVEL lv[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    HRESULT hr = p_D3D11CreateDevice((IDXGIAdapter *)pick, D3D_DRIVER_TYPE_UNKNOWN, NULL, D3D11_CREATE_DEVICE_BGRA_SUPPORT, lv, 2,
                                     D3D11_SDK_VERSION, &L.dev, NULL, &L.dc);
    if (hr == E_INVALIDARG)   // Windows without the 11.1 level in its list
        hr = p_D3D11CreateDevice((IDXGIAdapter *)pick, D3D_DRIVER_TYPE_UNKNOWN, NULL, D3D11_CREATE_DEVICE_BGRA_SUPPORT, lv + 1, 1,
                                 D3D11_SDK_VERSION, &L.dev, NULL, &L.dc);
    IDXGIAdapter1_Release(pick);
    if (FAILED(hr)) { fail("a Direct3D 11 device could not be made (%08lx)", (unsigned long)hr); return false; }
    D3D11_QUERY_DESC qd = {D3D11_QUERY_EVENT, 0};
    if (FAILED(ID3D11Device_CreateQuery(L.dev, &qd, &L.done))) L.done = NULL;
    leia_fence();
    return true;
}

// A Direct3D 11 texture (w x h, a render target that can be sampled) and the same memory as a Vulkan image
static bool shared_image(uint32_t w, uint32_t h, DXGI_FORMAT df, SharedImage *s) {
    VkCtx *c = vk_ctx();
    D3D11_TEXTURE2D_DESC td = {.Width = w, .Height = h, .MipLevels = 1, .ArraySize = 1, .Format = df, .SampleDesc = {1, 0},
                               .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE,
                               .MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE};
    HRESULT hr = ID3D11Device_CreateTexture2D(L.dev, &td, NULL, &s->tex);
    if (FAILED(hr)) { fail("a Direct3D texture of %ux%u could not be made (%08lx)", w, h, (unsigned long)hr); return false; }
    IDXGIResource1 *res = NULL;
    if (FAILED(hr = ID3D11Texture2D_QueryInterface(s->tex, &iid_resource1, (void **)&res)) ||
        FAILED(hr = IDXGIResource1_CreateSharedHandle(res, NULL, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, NULL, &s->handle))) {
        if (res) IDXGIResource1_Release(res);
        fail("the Direct3D texture can't be shared (%08lx)", (unsigned long)hr);
        return false;
    }
    IDXGIResource1_Release(res);
    const VkExternalMemoryHandleTypeFlagBits ht = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT;
    VkExternalMemoryImageCreateInfo emi = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, .handleTypes = ht};
    VkImageCreateInfo ic = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = &emi, .imageType = VK_IMAGE_TYPE_2D, .format = L.fmt,
                            .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    VkPhysicalDeviceExternalImageFormatInfo xi = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO, .handleType = ht};
    VkPhysicalDeviceImageFormatInfo2 fi = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, .pNext = &xi,
                                           .format = ic.format, .type = ic.imageType, .tiling = ic.tiling, .usage = ic.usage};
    VkExternalImageFormatProperties xp = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
    VkImageFormatProperties2 fp = {.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, .pNext = &xp};
    if (vkGetPhysicalDeviceImageFormatProperties2(c->phys, &fi, &fp) != VK_SUCCESS ||
        !(xp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) {
        fail("the graphics driver can't import a Direct3D 11 texture");
        return false;
    }
    VkResult r = vkCreateImage(c->device, &ic, NULL, &s->img);
    if (r != VK_SUCCESS) { s->img = VK_NULL_HANDLE; fail("the graphics driver did not take the shared image (%d)", r); return false; }
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(c->device, s->img, &mr);
    PFN_vkGetMemoryWin32HandlePropertiesKHR props =
        (PFN_vkGetMemoryWin32HandlePropertiesKHR)vkGetDeviceProcAddr(c->device, "vkGetMemoryWin32HandlePropertiesKHR");
    VkMemoryWin32HandlePropertiesKHR hp = {.sType = VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
    uint32_t types = mr.memoryTypeBits;
    if (props && props(c->device, ht, s->handle, &hp) == VK_SUCCESS && (types & hp.memoryTypeBits)) types &= hp.memoryTypeBits;
    uint32_t ti = 0;
    while (ti < 32 && !(types & (1u << ti))) ti++;
    VkMemoryDedicatedAllocateInfo da = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .image = s->img};
    VkImportMemoryWin32HandleInfoKHR ii = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, .pNext = &da,
                                           .handleType = ht, .handle = s->handle};
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &ii, .allocationSize = mr.size,
                               .memoryTypeIndex = ti};
    if (ti >= 32 || (r = vkAllocateMemory(c->device, &ai, NULL, &s->mem)) != VK_SUCCESS ||
        (r = vkBindImageMemory(c->device, s->img, s->mem, 0)) != VK_SUCCESS) {
        fail("the graphics driver did not take the shared image's memory (%d)", ti >= 32 ? -1 : (int)r);
        return false;
    }
    s->fresh = 1;
    return true;
}

static void shared_free(SharedImage *s) {   // the device is idle
    VkCtx *c = vk_ctx();
    if (s->img) vkDestroyImage(c->device, s->img, NULL);
    if (s->mem) vkFreeMemory(c->device, s->mem, NULL);
    if (s->tex) ID3D11Texture2D_Release(s->tex);
    if (s->handle) CloseHandle(s->handle);
    memset(s, 0, sizeof *s);
}

static void gpu_idle(void) {
    vk_queue_lock();
    vkDeviceWaitIdle(vk_ctx()->device);
    vk_queue_unlock();
}

// The weaver and the two images go (a new size, the mode left, a failure).
static void images_free(void) {
    if (L.weaver) { sr_guard(call_weaver_destroy, NULL); L.weaver = NULL; }
    if (L.a.img || L.b.img) gpu_idle();
    if (L.sa) ID3D11ShaderResourceView_Release(L.sa);
    if (L.rb) ID3D11RenderTargetView_Release(L.rb);
    L.sa = NULL, L.rb = NULL;
    shared_free(&L.a);
    shared_free(&L.b);
    L.w = L.h = 0;
}

static void all_free(void) {
    if (work == 1) return;   // the worker still waits for the display: what it uses stays until it answers
    if (work == 3) L.weaver = NULL;   // half made: not destroyed
    work = 0;
    if (L.dev || L.ctx) rt_log("leiasr: released");
    images_free();
    if (L.lens) { sr_guard(call_lens_delete, NULL); L.lens = NULL; }
    if (L.ctx) { sr_guard(call_ctx_delete, NULL); L.ctx = NULL; }
    if (L.done) { ID3D11Query_Release(L.done); L.done = NULL; }
    if (L.sem) { gpu_idle(); vkDestroySemaphore(vk_ctx()->device, L.sem, NULL); L.sem = VK_NULL_HANDLE; }
    if (L.fence) { ID3D11Fence_Release(L.fence); L.fence = NULL; }
    if (L.dc4) { ID3D11DeviceContext4_Release(L.dc4); L.dc4 = NULL; }
    if (L.dc) { ID3D11DeviceContext_Release(L.dc); L.dc = NULL; }
    if (L.dev) { ID3D11Device_Release(L.dev); L.dev = NULL; }
}

void vk_leia_idle(void) {
    if (L.state == ST_IDLE) return;
    all_free();
    if (work != 1) state_set(ST_IDLE);   // the mode chosen again: tried again
    else stereo_leia_ready(0);
}
void vk_leia_release(void) { vk_leia_idle(); }

// A failure while things are being made: the reason stays, the rest goes
static int give_up(void) {
    char why[sizeof L.status];
    snprintf(why, sizeof why, "%s", L.status);
    all_free();
    memcpy(L.status, why, sizeof why);
    state_set(ST_FAILED);
    return 0;
}

int vk_leia_ready(uint32_t w, uint32_t h, VkFormat fmt) {
    if (L.state == ST_FAILED) return 0;
    HWND hwnd = gfx_window_handle();
    if (L.state == ST_STARTING) {   // the worker's answer
        LONG ws = work;
        if (ws == 1) return 0;
        work = 0;
        if (ws != 2) {
            fail("the display's weaver could not be made (exception %08lx: no LeiaSR display connected?)", (unsigned long)sr_code);
            L.weaver = NULL;   // half made: not destroyed
            return give_up();
        }
        L.status[0] = 0;
        state_set(ST_READY);
        rt_log("leiasr: weaving %ux%u, two eyes of that size, for the display", L.w, L.h);
    }
    if (L.state == ST_READY && L.w == w && L.h == h && L.fmt == fmt && L.hwnd == hwnd) return 1;
    DXGI_FORMAT df = fmt == VK_FORMAT_B8G8R8A8_UNORM ? DXGI_FORMAT_B8G8R8A8_UNORM
                   : fmt == VK_FORMAT_R8G8B8A8_UNORM ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_UNKNOWN;
    if (!vk_ctx()->has_win32_share) { fail("the graphics driver can't share images with Direct3D"); return 0; }
    if (df == DXGI_FORMAT_UNKNOWN) { fail("the window's image format (%d) is not one the weaver takes", (int)fmt); return 0; }
    if (!hwnd && !leia_test()) { fail("there is no window to weave for"); return 0; }
    if (!L.dev) {
        if (!leia_test() && !sr_load()) return 0;
        if (!d3d_create()) return give_up();
    }
    images_free();
    L.w = w, L.h = h, L.fmt = fmt, L.hwnd = hwnd;
    if (!shared_image(2 * w, h, df, &L.a) || !shared_image(w, h, df, &L.b)) return give_up();
    HRESULT hr;
    if (FAILED(hr = ID3D11Device_CreateShaderResourceView(L.dev, (ID3D11Resource *)L.a.tex, NULL, &L.sa)) ||
        FAILED(hr = ID3D11Device_CreateRenderTargetView(L.dev, (ID3D11Resource *)L.b.tex, NULL, &L.rb))) {
        fail("no Direct3D views of the shared textures (%08lx)", (unsigned long)hr);
        return give_up();
    }
    if (leia_test()) {
        L.status[0] = 0;
        state_set(ST_READY);
        rt_log("leiasr: test: %ux%u through Direct3D without the display's weaver", w, h);
        return 1;
    }
    // the weaver: on the worker (see worker_main), 2D until it is there
    if (!L.weaver_mem) L.weaver_mem = _aligned_malloc(WEAVER_BYTES, 64);
    work = 1;
    state_set(ST_STARTING);
    HANDLE th = L.weaver_mem ? CreateThread(NULL, 0, worker_main, NULL, 0, NULL) : NULL;
    if (!th) {
        work = 0;
        fail("no thread for the display's weaver");
        return give_up();
    }
    CloseHandle(th);
    rt_log("leiasr: looking for the display (%ux%u)", w, h);
    return 0;
}

// Ownership of a shared image passes between Vulkan and the external API: Vulkan acquires it before its writes or
// reads and releases it after them.
static void hand(VkCommandBuffer cb, SharedImage *s, int acquire, VkAccessFlags2 access) {
    const uint32_t mine = vk_ctx()->gfx_family;
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               .srcAccessMask = acquire ? 0 : access, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               .dstAccessMask = acquire ? access : 0, .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .srcQueueFamilyIndex = acquire ? VK_QUEUE_FAMILY_EXTERNAL : mine,
                               .dstQueueFamilyIndex = acquire ? mine : VK_QUEUE_FAMILY_EXTERNAL, .image = s->img,
                               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (acquire && s->fresh) {
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        s->fresh = 0;
    }
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

static void copy(VkCommandBuffer cb, VkImage from, VkImageLayout fl, VkImage to, VkImageLayout tl, uint32_t w, uint32_t h) {
    VkImageCopy r = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .extent = {w, h, 1}};
    vkCmdCopyImage(cb, from, fl, to, tl, 1, &r);
}

void vk_leia_take(VkCommandBuffer cb, VkImage pair) {
    if (L.b.fresh) {   // B gets its layout before Direct3D first draws into it, which a change from UNDEFINED would undo
        hand(cb, &L.b, 1, VK_ACCESS_2_TRANSFER_READ_BIT);
        hand(cb, &L.b, 0, 0);
    }
    hand(cb, &L.a, 1, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    copy(cb, pair, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, L.a.img, VK_IMAGE_LAYOUT_GENERAL, 2 * L.w, L.h);
    hand(cb, &L.a, 0, VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

void vk_leia_give(VkCommandBuffer cb, VkImage window) {
    hand(cb, &L.b, 1, VK_ACCESS_2_TRANSFER_READ_BIT);
    copy(cb, L.b.img, VK_IMAGE_LAYOUT_GENERAL, window, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, L.w, L.h);
    hand(cb, &L.b, 0, 0);
}

int vk_leia_split(VkSemaphore *sem, uint64_t *value) {
    *sem = L.sem;
    *value = L.fval + 1;
    return 1;
}
uint64_t vk_leia_woven(void) { return L.fval; }

int vk_leia_weave(void) {
    if (L.state != ST_READY || (!L.weaver && !leia_test())) return 0;
    if (L.sem) ID3D11DeviceContext4_Wait(L.dc4, L.fence, L.fval + 1);   // Vulkan's frame in A
    else {
        vk_queue_lock();
        vkQueueWaitIdle(vk_ctx()->gfx_queue);
        vk_queue_unlock();
    }
    if (leia_test()) {
        D3D11_BOX left = {0, 0, 0, L.w / 2, L.h, 1}, right = {L.w + L.w / 2, 0, 0, 2 * L.w, L.h, 1};
        ID3D11DeviceContext_CopySubresourceRegion(L.dc, (ID3D11Resource *)L.b.tex, 0, 0, 0, 0, (ID3D11Resource *)L.a.tex, 0, &left);
        ID3D11DeviceContext_CopySubresourceRegion(L.dc, (ID3D11Resource *)L.b.tex, 0, L.w / 2, 0, 0, (ID3D11Resource *)L.a.tex, 0, &right);
    } else {
        D3D11_VIEWPORT vp = {0, 0, (FLOAT)L.w, (FLOAT)L.h, 0, 1};
        ID3D11DeviceContext_OMSetRenderTargets(L.dc, 1, &L.rb, NULL);
        ID3D11DeviceContext_RSSetViewports(L.dc, 1, &vp);
        if (!sr_guard(call_weave, NULL)) {
            fail("the display's weaver failed (exception %08lx)", (unsigned long)sr_code);
            L.weaver = NULL;   // its call was abandoned halfway: not touched again
            // Vulkan's second half waits for no value now (vk_present.c checks the result)
            return give_up();
        }
        ID3D11RenderTargetView *none = NULL;
        ID3D11DeviceContext_OMSetRenderTargets(L.dc, 1, &none, NULL);
    }
    // Direct3D is done with B before Vulkan reads it
    if (L.sem) {   // on the GPU: Vulkan's copy waits for this value
        L.fval += 2;
        ID3D11DeviceContext4_Signal(L.dc4, L.fence, L.fval);
        ID3D11DeviceContext_Flush(L.dc);
    } else {
        if (L.done) ID3D11DeviceContext_End(L.dc, (ID3D11Asynchronous *)L.done);
        ID3D11DeviceContext_Flush(L.dc);
        BOOL done = !L.done;
        uint64_t t0 = plat_now_ns();   // 0.2 s at most: a frame is shown late rather than never
        while (!done && plat_now_ns() - t0 < 200000000ull)
            if (ID3D11DeviceContext_GetData(L.dc, (ID3D11Asynchronous *)L.done, &done, sizeof done, 0) != S_OK) SwitchToThread();
    }
    return 1;
}

#elif !defined(__linux__)   // the display's runtime exists for Windows and Linux

int vk_leia_installed(void) { return 0; }
const char *vk_leia_status(void) { return "LeiaSR displays work on Windows and Linux only"; }
int vk_leia_ready(uint32_t w, uint32_t h, VkFormat fmt) { (void)w, (void)h, (void)fmt; return 0; }
void vk_leia_take(VkCommandBuffer cb, VkImage pair) { (void)cb, (void)pair; }
int vk_leia_split(VkSemaphore *sem, uint64_t *value) { (void)sem, (void)value; return 0; }
int vk_leia_weave(void) { return 0; }
uint64_t vk_leia_woven(void) { return 0; }
void vk_leia_give(VkCommandBuffer cb, VkImage window) { (void)cb, (void)window; }
void vk_leia_idle(void) {}
void vk_leia_release(void) {}

#endif
