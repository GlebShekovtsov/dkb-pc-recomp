// runtime/simd_nofma.h against the CPU's own fused multiply-add, bit for bit: every rounding mode, with and without
// FTZ|DAZ, on operands that cancel, sit on a rounding boundary, are tiny, huge, infinite or NaN. Needs a CPU with FMA3.
#include "simd_nofma.h"
#include <immintrin.h>
#include <stdio.h>
#include <string.h>

static uint64_t seed = 88172645463325252ull;
static uint32_t rnd(void) { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return (uint32_t)(seed >> 16); }
static float fl(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

__attribute__((target("fma"), noinline)) static void native(const float *a, const float *b, const float *c, float *r) {
    _mm_storeu_ps(r, _mm_fmadd_ps(_mm_loadu_ps(a), _mm_loadu_ps(b), _mm_loadu_ps(c)));
}
__attribute__((noinline)) static void ours(const float *a, const float *b, const float *c, float *r, float *one) {
    nofma4_f x, y, z;
    memcpy(&x, a, 16), memcpy(&y, b, 16), memcpy(&z, c, 16);
    nofma4_f v = simd_nofma(x, y, z);
    memcpy(r, &v, 16);
    *one = simd_nofma(a[0], b[0], c[0]);
}

static float pick(void) {
    static const uint32_t odd[] = {0, 1, 0x7fffff, 0x800000, 0x800001, 0x7f7fffff, 0x7f800000, 0x7fc00000, 0x3f800000, 0x3f800001, 0x3f7fffff};
    uint32_t r = rnd(), sign = rnd() & 0x80000000u;
    if (r % 16 == 0) return fl(odd[rnd() % 11] | sign);
    if (r % 4 == 1) return fl(sign | (rnd() % 60 + 97) << 23 | (rnd() & 0x7ff) << 12);   // few bits set: exact sums and ties
    if (r % 4 == 2) return fl(sign | (rnd() % 60 + 97) << 23 | (rnd() & 0x7fffff));
    return fl(rnd());
}

int main(void) {
    if (!__builtin_cpu_supports("fma")) { puts("SKIP: this CPU has no FMA3 to compare with"); return 77; }
    unsigned base = _mm_getcsr(), bad = 0;
    for (int mode = 0; mode < 8; mode++) {
        unsigned csr = (base & ~0x6000u) | (mode & 3) << 13 | (mode & 4 ? 0x8040 : 0);
        for (int n = 0; n < 4000000; n++) {
            float a[4], b[4], c[4], want[4], got[4], one;
            for (int i = 0; i < 4; i++) {
                a[i] = pick(), b[i] = pick(), c[i] = pick();
                uint32_t k = rnd() % 8;   // an addend next to the product: cancellation, and ties of the rounded sum
                if (k < 3) c[i] = fl(bits(-a[i] * b[i]) + (k ? rnd() % 5 - 2 : 0));
                else if (k == 3) c[i] = fl(bits(a[i] * b[i]) ^ (rnd() % 26 << 23));
            }
            _mm_setcsr(csr);
            native(a, b, c, want), ours(a, b, c, got, &one);
            _mm_setcsr(base);
            for (int i = 0; i < 4; i++) {
                // Any NaN counts as the same: simd_fp.h computes a NaN lane again by the ARM rules, whichever NaN it is.
                int same = bits(got[i]) == bits(want[i]) || (got[i] != got[i] && want[i] != want[i]);
                if (i == 0) same &= bits(one) == bits(got[0]) || one != one;
                if (!same && bad++ < 10)
                    printf("mode %d: fma(%a, %a, %a) = %a, want %a\n", mode, a[i], b[i], c[i], got[i], want[i]);
            }
        }
    }
    printf("simd_nofma: %u differences in 128 million\n", bad);
    return bad != 0;
}
