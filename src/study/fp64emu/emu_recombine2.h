// CRT recombination, version 2: dot-product Garner with FP32-exact digits and
// the moduli count fixed at compile time. See SPEC.md, "Recombination,
// version 2". Target: gfx1201, wave32.
//
// One thread handles VEC consecutive output columns of one row (default VEC = 4;
// 2 and 1 are instantiated as well), so the residue planes are read with one
// VEC-byte load per modulus and every table entry is read once for VEC elements.
// Everything is unrolled: the digits live in float registers, and the
// per-element body is VALU FMAs whose operands are registers holding
// LDS-broadcast table values, never per-lane global loads.
//
// This file is self-contained. The host helpers at the bottom (tables, launch
// dispatch, self-check) also compile without HIP, where the kernels, launchers
// and dispatcher drop out and emu_recombine2_host_check() runs the same
// instantiated digit, load and Horner code the kernel runs on the CPU.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__)
#define EMU_RECOMBINE2_HAS_HIP 1
#include <hip/hip_runtime.h>
#endif

// The pure-math helpers are compiled for both sides: the device kernel and the
// host self-check share one implementation.
#ifdef EMU_RECOMBINE2_HAS_HIP
#define EMU_R2_HD __host__ __device__ __forceinline__
#else
#define EMU_R2_HD inline
#endif

// Every loop in this file is unrolled; only the host build needs the pragma to
// stay silent under compilers that do not know it.
#if defined(__clang__)
#define EMU_R2_UNROLL _Pragma("unroll")
#else
#define EMU_R2_UNROLL
#endif

namespace emu_recombine2_detail {

// Signed 128-bit value, hi * 2^64 + lo, in two's-complement form. Copied
// unchanged from emu_recombine.h (version 1); renamed only to keep the two
// headers from clashing when a translation unit includes both.
struct i128 {
    int64_t hi;
    uint64_t lo;
};

// x = x * m + v with 0 < m < 2^9 and |v| <= 2^8, exact while the result stays
// inside a signed 128-bit range (guaranteed by |X| < P/2 of the spec).
EMU_R2_HD void i128_mul_add(i128& x, int m, int v) {
    const uint64_t p0 = (x.lo & 0xFFFFFFFFull) * static_cast<uint64_t>(m);
    const uint64_t p1 = (x.lo >> 32) * static_cast<uint64_t>(m);
    const uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFull);  // < 2^32 + 2^8
    const uint64_t carry = (p1 >> 32) + (mid >> 32);         // < 2^8 + 1
    const uint64_t lo_mul = (p0 & 0xFFFFFFFFull) | (mid << 32);

    int64_t hi = x.hi * static_cast<int64_t>(m) + static_cast<int64_t>(carry);
    const uint64_t lo = lo_mul + static_cast<uint64_t>(static_cast<int64_t>(v));
    // Sign-extended add: v < 0 borrows from the high limb.
    hi += (v >= 0) ? static_cast<int64_t>(lo < lo_mul) : -static_cast<int64_t>(lo > lo_mul);
    x.hi = hi;
    x.lo = lo;
}

// (double) of the signed 128-bit value. A plain hi*2^64 + lo loses every bit
// when X is small and negative (hi = -1, lo near 2^64), so the low limb is split
// into 32-bit halves: the cancellation then happens in exact small integers and
// only the final fma rounds.
EMU_R2_HD double i128_to_double(i128 x) {
    const double hi = static_cast<double>(x.hi);
    const double lo_hi = static_cast<double>(static_cast<uint32_t>(x.lo >> 32));
    const double lo_lo = static_cast<double>(static_cast<uint32_t>(x.lo));
    return fma(fma(hi, 0x1p32, lo_hi), 0x1p32, lo_lo);
}

// Balanced representative of x modulo m, same range as the GEMM kernel's
// int8 output: [-(m>>1), m - (m>>1) - 1].
inline int balanced(long long x, int m) {
    long long r = x % static_cast<long long>(m);
    if (r < 0) r += m;
    const int half = m >> 1;
    const int upper = m - half - 1;
    if (r > upper) r -= m;
    return static_cast<int>(r);
}

// Modular inverse by extended Euclid. The moduli are pairwise coprime but some
// are composite, so no Fermat shortcut. Returns 0 if a and m are not coprime.
inline int inverse(int a, int m) {
    if (m <= 1) return 0;
    int t = 0;
    int newt = 1;
    int r = m;
    int newr = a % m;
    if (newr < 0) newr += m;
    while (newr != 0) {
        const int q = r / newr;
        const int tt = t - q * newt;
        t = newt;
        newt = tt;
        const int tr = r - q * newr;
        r = newr;
        newr = tr;
    }
    if (r != 1) return 0;
    if (t < 0) t += m;
    return t;
}

}  // namespace emu_recombine2_detail

// ---------------------------------------------------------------------------
// Exact-in-float32 pieces, shared by the kernel and the host self-check.
// ---------------------------------------------------------------------------

// Reduce an exact float t to a balanced representative of t mod m (|r| <= m/2).
// Exactness: |t| < 2^19, and the rounded 1/m plus the rounded product leave
// |t*(1/m) - t/m| <= (2^19/m) * 2^-23 <= 1/(16 m), well inside the 1/(2 m) gap
// between t/m and any half-integer, so rintf picks the right multiple of m.
// The quotient range (|q| <= 2^19/173) is far inside int32.
EMU_R2_HD float reduce_mod(float t, float m, float invm) {
    return fmaf(-rintf(t * invm), m, t);
}

// Balanced digits for VEC elements. c[e][k] are the balanced residues of the
// element (int8 range); w/r/mf/invm are the tables, w laid out so that the
// entries for one modulus are contiguous (w[k*16 + j] = W[j][k] as float).
//
// Per element: v_0 = c_0 (already balanced: |c_0| <= 128 = m_0/2), then for
// k = 1..N-1: S_k = sum_{j<k} v_j * W[j][k], t = c_k - S_k, v_k =
// reduce(reduce(t) * R_k). Bounds: |v_j| <= 128 and W < 256, so |S_k| <
// 15 * 2^15 < 2^19 and |c_k - S_k| < 2^19, exact in a float (24-bit mantissa);
// after the first reduce |t| <= m/2 <= 128, so t * R_k < 2^15 is exact too.
template <int N, int VEC>
EMU_R2_HD void digits(const int c[VEC][N], const float* __restrict__ w,
                      const float* __restrict__ r, const float* __restrict__ mf,
                      const float* __restrict__ invm, float v[VEC][N]) {
    static_assert(N >= 1 && N <= 16, "wk[16] and the w[k * 16 + j] stride assume N <= 16");
EMU_R2_UNROLL
    for (int e = 0; e < VEC; ++e) v[e][0] = static_cast<float>(c[e][0]);

EMU_R2_UNROLL
    for (int k = 1; k < N; ++k) {
        const float mk = mf[k];
        const float invk = invm[k];
        const float rk = r[k];

        // One shared-memory read per table entry, reused by all VEC elements.
        float wk[16];
EMU_R2_UNROLL
        for (int j = 0; j < k; ++j) wk[j] = w[k * 16 + j];

EMU_R2_UNROLL
        for (int e = 0; e < VEC; ++e) {
            float s = v[e][0] * wk[0];
EMU_R2_UNROLL
            for (int j = 1; j < k; ++j) s = fmaf(v[e][j], wk[j], s);
            s = reduce_mod(static_cast<float>(c[e][k]) - s, mk, invk);
            v[e][k] = reduce_mod(s * rk, mk, invk);
        }
    }
}

// Horner in a signed 128-bit integer (two 64-bit limbs).
template <int N, int VEC>
EMU_R2_HD void horner_int(const float v[VEC][N], const int* __restrict__ mi,
                          emu_recombine2_detail::i128 x[VEC]) {
EMU_R2_UNROLL
    for (int e = 0; e < VEC; ++e) {
        const int top = static_cast<int>(v[e][N - 1]);
        x[e].hi = (top < 0) ? -1 : 0;
        x[e].lo = static_cast<uint64_t>(static_cast<int64_t>(top));
EMU_R2_UNROLL
        for (int k = N - 2; k >= 0; --k)
            emu_recombine2_detail::i128_mul_add(x[e], mi[k], static_cast<int>(v[e][k]));
    }
}

// Horner in double with fma.
template <int N, int VEC>
EMU_R2_HD void horner_double(const float v[VEC][N], const float* __restrict__ mf,
                             double d[VEC]) {
EMU_R2_UNROLL
    for (int e = 0; e < VEC; ++e) {
        double x = static_cast<double>(v[e][N - 1]);
EMU_R2_UNROLL
        for (int k = N - 2; k >= 0; --k)
            x = fma(x, static_cast<double>(mf[k]), static_cast<double>(v[e][k]));
        d[e] = x;
    }
}

template <int N, bool INT128, int VEC>
EMU_R2_HD void horner(const float v[VEC][N], const float* __restrict__ mf,
                      const int* __restrict__ mi, double d[VEC]) {
    if constexpr (INT128) {
        emu_recombine2_detail::i128 x[VEC];
        horner_int<N, VEC>(v, mi, x);
EMU_R2_UNROLL
        for (int e = 0; e < VEC; ++e) d[e] = emu_recombine2_detail::i128_to_double(x[e]);
    } else {
        horner_double<N, VEC>(v, mf, d);
    }
}

// VEC consecutive output columns of one row: one VEC-byte load per modulus and
// one VEC-double store. The compiler keeps the load a single 32-bit global_load
// (it only splits a misaligned row start, which is still correct). That only
// covers where a row starts: the column count must be a multiple of VEC, because
// the last group would otherwise read and write past its row (emu_recombine2_launch
// takes VEC = 1 when it is not). Host-visible so that
// emu_recombine2_host_check() can run this exact path.
template <int N, bool INT128, int VEC>
EMU_R2_HD void run_group(const int8_t* __restrict__ Cres, size_t plane, size_t base,
                         int j0, const float* __restrict__ s_w,
                         const float* __restrict__ s_r, const float* __restrict__ s_m,
                         const float* __restrict__ s_inv, const int* __restrict__ s_mi,
                         int shift_a, const int* __restrict__ shiftB,
                         double* __restrict__ C) {
    int c[VEC][N];
EMU_R2_UNROLL
    for (int k = 0; k < N; ++k) {
        unsigned raw = 0;
        memcpy(&raw, Cres + static_cast<size_t>(k) * plane + base, VEC);
EMU_R2_UNROLL
        for (int e = 0; e < VEC; ++e)
            c[e][k] = static_cast<int>(static_cast<int8_t>(raw >> (8 * e)));
    }

    float v[VEC][N];
    digits<N, VEC>(c, s_w, s_r, s_m, s_inv, v);

    double d[VEC];
    horner<N, INT128, VEC>(v, s_m, s_mi, d);

EMU_R2_UNROLL
    for (int e = 0; e < VEC; ++e)
        C[base + e] = ldexp(d[e], -(shift_a + shiftB[j0 + e]));
}

#ifdef EMU_RECOMBINE2_HAS_HIP

// ---------------------------------------------------------------------------
// Device side
// ---------------------------------------------------------------------------

// N is the number of moduli and is compile-time: no runtime guard anywhere in
// the digit or Horner loops. W/R/mod_f/inv_m are copied into shared memory once
// per block, transposed so that the entries used for one modulus are adjacent
// (they merge into wider LDS reads) and broadcast to the whole wave, so the
// inner products are FMAs fed by LDS reads, not per-lane global reads.
//
// One thread handles one group of VEC columns of one row; the row comes from
// blockIdx.y/z and the column group from blockIdx.x, so there is no integer
// division and no loop around the body (a loop here would make the compiler
// hoist the whole table into registers and spill).
template <int N, bool INT128, int VEC = 4>
__global__ __launch_bounds__(256) void emu_recombine2(
    const int8_t* __restrict__ Cres, int M, int N_cols, const float* __restrict__ W,
    const float* __restrict__ R, const float* __restrict__ mod_f,
    const float* __restrict__ inv_m, const int* __restrict__ shiftA,
    const int* __restrict__ shiftB, double* __restrict__ C) {
    static_assert(N >= 1 && N <= 16, "tables are sized 16 and loaded by one 256-thread pass");
    // Precondition: N_cols % VEC == 0; emu_recombine2_launch guarantees it (VEC = 1 fallback).
    __shared__ __align__(16) float s_w[16 * 16];
    __shared__ float s_r[16];
    __shared__ float s_m[16];
    __shared__ float s_inv[16];
    __shared__ int s_mi[16];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < N * N) {
        const int j = tid / N;
        const int k = tid - j * N;
        s_w[k * 16 + j] = W[j * N + k];
    }
    if (tid < N) {
        s_r[tid] = R[tid];
        s_m[tid] = mod_f[tid];
        s_inv[tid] = inv_m[tid];
        s_mi[tid] = static_cast<int>(mod_f[tid]);
    }
    __syncthreads();

    const int i = static_cast<int>(blockIdx.y) + static_cast<int>(blockIdx.z) * 65535;
    const size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const int groups = (N_cols + VEC - 1) / VEC;
    if (i >= M || g >= static_cast<size_t>(groups)) return;

    const int j0 = static_cast<int>(g) * VEC;
    const size_t base = static_cast<size_t>(i) * static_cast<size_t>(N_cols) + j0;
    run_group<N, INT128, VEC>(Cres, static_cast<size_t>(M) * static_cast<size_t>(N_cols), base,
                              j0, s_w, s_r, s_m, s_inv, s_mi, shiftA[i], shiftB, C);
}

// C[i*N_cols + j] for M x N_cols elements, VEC columns per thread. blockIdx.y
// (with z for more than 65535 rows) is the row, blockIdx.x the column group.
// A column count that is not a multiple of VEC falls back to one column per
// thread, so no thread ever reads or writes past its row.
template <int N, bool INT128, int VEC = 4>
inline void emu_recombine2_launch(const int8_t* Cres, int M, int N_cols, const float* W,
                                  const float* R, const float* mod_f, const float* inv_m,
                                  const int* shiftA, const int* shiftB, double* C,
                                  hipStream_t stream = nullptr) {
    if (M <= 0 || N_cols <= 0) return;
    if (N_cols % VEC != 0) {
        emu_recombine2_launch<N, INT128, 1>(Cres, M, N_cols, W, R, mod_f, inv_m, shiftA, shiftB,
                                            C, stream);
        return;
    }
    const int block = 256;
    const int groups = N_cols / VEC;
    const dim3 grid((groups + block - 1) / block, M < 65535 ? M : 65535, (M + 65534) / 65535);
    emu_recombine2<N, INT128, VEC><<<grid, block, 0, stream>>>(
        Cres, M, N_cols, W, R, mod_f, inv_m, shiftA, shiftB, C);
}

// Picks the instantiation for n in {12, 14, 16}; false for any other n.
inline bool emu_recombine2_dispatch(int n, bool int128, const int8_t* Cres, int M, int N_cols,
                                    const float* W, const float* R, const float* mod_f,
                                    const float* inv_m, const int* shiftA, const int* shiftB,
                                    double* C, hipStream_t stream = nullptr) {
    switch (n) {
        case 12:
            if (int128)
                emu_recombine2_launch<12, true>(Cres, M, N_cols, W, R, mod_f, inv_m, shiftA,
                                                shiftB, C, stream);
            else
                emu_recombine2_launch<12, false>(Cres, M, N_cols, W, R, mod_f, inv_m, shiftA,
                                                 shiftB, C, stream);
            return true;
        case 14:
            if (int128)
                emu_recombine2_launch<14, true>(Cres, M, N_cols, W, R, mod_f, inv_m, shiftA,
                                                shiftB, C, stream);
            else
                emu_recombine2_launch<14, false>(Cres, M, N_cols, W, R, mod_f, inv_m, shiftA,
                                                 shiftB, C, stream);
            return true;
        case 16:
            if (int128)
                emu_recombine2_launch<16, true>(Cres, M, N_cols, W, R, mod_f, inv_m, shiftA,
                                                shiftB, C, stream);
            else
                emu_recombine2_launch<16, false>(Cres, M, N_cols, W, R, mod_f, inv_m, shiftA,
                                                 shiftB, C, stream);
            return true;
        default:
            return false;
    }
}

#endif  // EMU_RECOMBINE2_HAS_HIP

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

// W[j][k] = Q_j mod m_k with Q_j = m_0 * ... * m_{j-1} (Q_0 = 1), R[k] = inverse
// of Q_k mod m_k, both as floats; mod_f[k] = m_k, inv_m[k] = 1/m_k. Every step
// is exact integer arithmetic (products stay below 2^16), reduced as it goes.
inline void emu_recombine2_tables(int n, const int* moduli, std::vector<float>& W,
                                  std::vector<float>& R, std::vector<float>& mod_f,
                                  std::vector<float>& inv_m) {
    const size_t nn = n > 0 ? static_cast<size_t>(n) : 0;
    W.assign(nn * nn, 0.0f);
    R.assign(nn, 0.0f);
    mod_f.assign(nn, 0.0f);
    inv_m.assign(nn, 0.0f);
    if (n <= 0) return;

    // q[k] = product of m_0..m_{j-1} mod m_k for the current j.
    std::vector<int> q(nn, 1);
    for (int j = 0; j < n; ++j) {
        const int mj = moduli[j];
        for (int k = 0; k < n; ++k) W[static_cast<size_t>(j) * n + k] = static_cast<float>(q[k]);
        if (j > 0) R[j] = static_cast<float>(emu_recombine2_detail::inverse(q[j], moduli[j]));
        for (int k = 0; k < n; ++k)
            q[k] = static_cast<int>((static_cast<long long>(q[k]) * mj) % moduli[k]);
    }
    for (int k = 0; k < n; ++k) {
        mod_f[k] = static_cast<float>(moduli[k]);
        inv_m[k] = 1.0f / static_cast<float>(moduli[k]);
    }
    R[0] = 0.0f;  // unused: there is no correction step for k = 0
}

namespace emu_recombine2_detail {

// One batch of four elements through the instantiated digit and Horner code,
// compared against the exact integer. Returns false on any mismatch.
template <int N>
inline bool host_batch(const __int128* x, const int* moduli, const std::vector<float>& W,
                       const std::vector<float>& R, const std::vector<float>& mod_f,
                       const std::vector<float>& inv_m, double& max_fp64_ulp) {
    static_assert(N >= 1 && N <= 16, "w[16 * 16] and mi[16] assume N <= 16");
    constexpr int VEC = 4;
    float w[16 * 16];
    for (int k = 0; k < N; ++k)
        for (int j = 0; j < N; ++j) w[k * 16 + j] = W[static_cast<size_t>(j) * N + k];

    int mi[16];
    for (int k = 0; k < N; ++k) mi[k] = moduli[k];

    int c[VEC][N];
    for (int e = 0; e < VEC; ++e) {
        for (int k = 0; k < N; ++k) {
            const int m = moduli[k];
            long long r = static_cast<long long>(x[e] % static_cast<__int128>(m));
            if (r < 0) r += m;
            c[e][k] = balanced(r, m);
        }
    }

    float v[VEC][N];
    digits<N, VEC>(c, w, R.data(), mod_f.data(), inv_m.data(), v);

    i128 xi[VEC];
    horner_int<N, VEC>(v, mi, xi);
    double di[VEC];
    horner_double<N, VEC>(v, mod_f.data(), di);

    bool ok = true;
    for (int e = 0; e < VEC; ++e) {
        // Reference: plain __int128 Horner over the same digits.
        __int128 ref = static_cast<__int128>(static_cast<long long>(v[e][N - 1]));
        for (int k = N - 2; k >= 0; --k)
            ref = ref * static_cast<__int128>(moduli[k]) +
                  static_cast<__int128>(static_cast<long long>(v[e][k]));

        if (xi[e].hi != static_cast<int64_t>(x[e] >> 64) || xi[e].lo != static_cast<uint64_t>(x[e]))
            ok = false;
        if (ref != x[e]) ok = false;

        const double exact = static_cast<double>(x[e]);
        if (exact != 0.0) {
            const double ulp = std::ldexp(std::fabs(exact), -53);
            const double err = std::fabs(di[e] - exact) / ulp;
            if (!(err <= max_fp64_ulp)) max_fp64_ulp = err;  // NaN is kept, not dropped
        }
        if (!(std::fabs(di[e] - exact) <= 8.0 * std::ldexp(std::fabs(exact), -53))) ok = false;  // NaN fails
    }

    // The whole element path again through run_group: int8 residue plane, the
    // transposed table layout, the 4-byte load and the scaling. One row of VEC
    // columns, so this is exactly the vector code the kernel runs.
    {
        std::vector<int8_t> cres(static_cast<size_t>(N) * VEC);
        for (int k = 0; k < N; ++k)
            for (int e = 0; e < VEC; ++e) cres[static_cast<size_t>(k) * VEC + e] =
                static_cast<int8_t>(c[e][k]);
        const int shift_a = 37;
        const int shift_b[VEC] = {0, 5, 61, 124};
        auto whole = [&](auto tag) {
            constexpr bool I = decltype(tag)::value;
            double out[VEC];
            run_group<N, I, VEC>(cres.data(), VEC, 0, 0, w, R.data(), mod_f.data(), inv_m.data(),
                                 mi, shift_a, shift_b, out);
            for (int e = 0; e < VEC; ++e) {
                const double want = std::ldexp(static_cast<double>(x[e]), -(shift_a + shift_b[e]));
                if (!(std::fabs(out[e] - want) <= 8.0 * std::ldexp(std::fabs(want), -53))) ok = false;  // NaN fails
            }
        };
        whole(std::integral_constant<bool, true>{});
        whole(std::integral_constant<bool, false>{});
    }
    return ok;
}

}  // namespace emu_recombine2_detail

// Self-check without a GPU: builds the tables, draws random X in [-P/4, P/4],
// takes the balanced residues as the GEMM would, and runs the same float code
// the kernel runs -- digits, both Horner variants, the int8 plane load and the
// ldexp scaling. Returns true when, for every sample, the INT128 limb Horner, a
// plain __int128 Horner over the same digits, the full element path and X all
// agree (the FP64 variant must stay within 8 ulp). Valid for n <= 16 because P
// is held in an unsigned __int128.
inline bool emu_recombine2_host_check(int n, const int* moduli, uint64_t seed, int samples) {
    if (n < 1 || n > 16 || samples <= 0) return false;

    std::vector<float> W, R, mod_f, inv_m;
    emu_recombine2_tables(n, moduli, W, R, mod_f, inv_m);

    unsigned __int128 P = 1;
    for (int k = 0; k < n; ++k) P *= static_cast<unsigned>(moduli[k]);

    std::mt19937_64 rng(seed);
    double max_fp64_ulp = 0.0;
    bool ok = true;

    // Dispatch on n so the check runs the exact instantiations the launcher
    // would pick, in batches of VEC = 4 like the kernel.
    auto run = [&](auto tag) {
        constexpr int N = decltype(tag)::value;
        int done = 0;
        while (done < samples) {
            __int128 x[4];
            for (int e = 0; e < 4; ++e) {
                if (done + e >= samples) {  // padding element for a short last batch
                    x[e] = 0;
                    continue;
                }
                // Uniform in [0, P) from random mixed-radix digits, then mapped
                // to the balanced range and rejected outside [-P/4, P/4].
                for (;;) {
                    unsigned __int128 u = 0;
                    for (int k = N - 1; k >= 0; --k)
                        u = u * static_cast<unsigned>(moduli[k]) +
                            static_cast<unsigned __int128>(rng() % static_cast<uint64_t>(moduli[k]));
                    const unsigned __int128 half = P >> 1;
                    const __int128 xs =
                        (u >= half) ? -static_cast<__int128>(P - u) : static_cast<__int128>(u);
                    const unsigned __int128 mag =
                        (xs < 0) ? static_cast<unsigned __int128>(-xs)
                                 : static_cast<unsigned __int128>(xs);
                    if (mag <= (P >> 2)) {
                        x[e] = xs;
                        break;
                    }
                }
            }
            if (!emu_recombine2_detail::host_batch<N>(x, moduli, W, R, mod_f, inv_m,
                                                      max_fp64_ulp))
                ok = false;
            done += 4;
        }
    };

    switch (n) {
        case 12: run(std::integral_constant<int, 12>{}); break;
        case 14: run(std::integral_constant<int, 14>{}); break;
        case 16: run(std::integral_constant<int, 16>{}); break;
        default: return false;  // n has no instantiation to check
    }

    if (!(max_fp64_ulp <= 8.0)) ok = false;  // NaN fails
    return ok;
}
