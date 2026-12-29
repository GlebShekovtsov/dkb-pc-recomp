// Single-precision fused multiply-add for a build without FMA3 (x86-64-v2). tools/build_game.py includes it before
// simd.h in such a build only. There Clang turns __builtin_elementwise_fma into one call of the C library's fmaf per
// lane, 20 to 45 ns each on Windows without FMA3, and the game's terrain code, which runs on four-lane FMLA, held a core
// for seconds (#842).
//
// The product of two floats is exact in double. The sum with the addend is rounded to odd there, and the conversion to
// float then rounds the exact value once: Boldo and Melquiond, "Emulation of a FMA and correctly rounded sums: proved
// algorithms using rounding to odd". The larger operand of the sum goes first, so that s - hi is exact and lo - (s - hi)
// has the sign of the error in every rounding mode (the slow paths of simd_fp.h run in the directed ones).
// FTZ and DAZ act as with FMA3: a denormal operand reads as zero in the conversion to double and a tiny result is
// flushed in the one back; nothing in between is denormal (the smallest value is 2^-298).
// Double precision, rare in the game, stays with the C library.
#pragma once
#include <math.h>
#include <stdint.h>
#include <x86intrin.h>   // before the macro below: the FMA3 and FMA4 intrinsics use the builtin on types of their own

#define NOFMA_FN static inline __attribute__((overloadable, always_inline))

#define NOFMA_DEFINE(name, N)                                                                                          \
    typedef float name##_f __attribute__((vector_size(4 * N)));                                                        \
    typedef double name##_d __attribute__((vector_size(8 * N)));                                                       \
    typedef int64_t name##_i __attribute__((vector_size(8 * N)));                                                      \
    static inline __attribute__((always_inline)) name##_f name(name##_f a, name##_f b, name##_f c) {                   \
        name##_d p = __builtin_convertvector(a, name##_d) * __builtin_convertvector(b, name##_d);                      \
        name##_d d = __builtin_convertvector(c, name##_d);                                                             \
        name##_i less = __builtin_elementwise_abs(p) < __builtin_elementwise_abs(d);                                   \
        name##_i swap = ((name##_i)p ^ (name##_i)d) & less;                                                            \
        name##_d hi = (name##_d)((name##_i)p ^ swap), lo = (name##_d)((name##_i)d ^ swap);                             \
        name##_d s = hi + lo, e = lo - (s - hi);                                                                       \
        /* inexact (never for an infinity or a NaN, whose e is a NaN) and s even: one step towards the exact value */  \
        name##_i odd = (name##_i)(__builtin_elementwise_abs(e) > 0) & (((name##_i)s & 1) == 0);                        \
        name##_i step = (((name##_i)e ^ (name##_i)s) < 0) | 1;                                                         \
        return __builtin_convertvector((name##_d)((name##_i)s + (step & odd)), name##_f);                              \
    }
NOFMA_DEFINE(nofma2, 2)
NOFMA_DEFINE(nofma4, 4)

typedef double nofma_vd __attribute__((vector_size(16)));
NOFMA_FN float simd_nofma(float a, float b, float c) {
    return nofma2((nofma2_f){a}, (nofma2_f){b}, (nofma2_f){c})[0];
}
NOFMA_FN nofma4_f simd_nofma(nofma4_f a, nofma4_f b, nofma4_f c) { return nofma4(a, b, c); }
NOFMA_FN double simd_nofma(double a, double b, double c) { return fma(a, b, c); }
NOFMA_FN nofma_vd simd_nofma(nofma_vd a, nofma_vd b, nofma_vd c) {
    return (nofma_vd){fma(a[0], b[0], c[0]), fma(a[1], b[1], c[1])};
}
#define __builtin_elementwise_fma(a, b, c) simd_nofma(a, b, c)
