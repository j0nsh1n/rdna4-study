// P13: can early loads, scheduling fences and scalar-base addressing, all written in plain HIP source (no inline asm
// in the timed loop), bring the compiled WMMA loop to within 5 % of the hand-written loop in mode 0?
// One block per CU of NW waves (CU mode; NW = 2 is one wave per SIMD, NW = 4 two waves per SIMD). A k-step is
// 4 independent FP16 WMMAs (2 A x 2 B fragments, 4 accumulators); the 4 fragments are 16-byte loads from a
// 48 KB L2-resident table, loaded S steps ahead into S rotating register sets. The wave reads SHADER_CYCLES_LO
// of its own SIMD around the loop; cycles per WMMA = region / (STEPS x 4); ideal 16 (one wave) or 32 (two).
// V0 is the existing expert_gemm early source pattern unchanged. V1 adds sched barriers around each load group
// so the compiler cannot sink the loads behind the WMMA group or merge the waits. V2 adds V1 plus scalar-base
// addressing: a wave-uniform 64-bit base per step in scalar registers and a per-lane byte offset (see its
// kernel). V3 keeps V1's fences and gets scalar addressing from a raw buffer descriptor instead: the
// per-lane byte offset and a scalar byte offset are separate builtin operands, so no address math is vector.
// V4 is the ablation: V3's buffer loads without the sched barriers (S=4 only).
// Usage: p13_srcsched [steps]
#include "../harness.h"

#include <algorithm>
#include <cstdint>
#include <vector>

typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned int v4u __attribute__((ext_vector_type(4)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;

// Raw buffer descriptor for the 48 KB fragment table (V3/V4): byte-addressed, stride 0 (linear), so
// num_records counts bytes. Word 3 follows emu_gemm2.h on gfx12: DST_SEL_* = 0, no ADD_TID, and
// bits 29:28 = OOB_SELECT 3 (zero-fill out of range; the format field is unused by raw loads).
constexpr unsigned kTableBytes = 24u * 2048u;
constexpr uint32_t kRsrcFlags = 0x31016000u;

#define WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((a), (b), (c))

// Shared body for V0 and V1: a fragment is loaded by element index from g, with the lane folded into a
// 64-bit address. V1 differs only by the sched barriers around each load group. (V2 and V3 are standalone
// kernels below, because scalar-base addressing needs a different load form in each.)
template <int S, int V>
__device__ __forceinline__ void body(const v8h * __restrict__ g, int lane, int steps, v8f * acc, uint32_t * t0o, uint32_t * t1o) {
    v8h a0[S], a1[S], b0[S], b1[S];
    uint32_t t0, t1;
    if constexpr (V < 2) {
        // fragment f of step s for this lane: 16 bytes at ((s % 24) * 4 + f) * 32 + lane (in v8h units)
        auto ld = [&](int s, int f) { return g[(((s % 24) * 4 + f) * 32) + lane]; };
#pragma unroll
        for (int j = 0; j < S - 1; ++j) {
            a0[j] = ld(j, 0); a1[j] = ld(j, 1); b0[j] = ld(j, 2); b1[j] = ld(j, 3);
        }
        v8f c00 = acc[0], c01 = acc[1], c10 = acc[2], c11 = acc[3];
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_LO)" : "=s"(t0) : : "memory");
        __builtin_amdgcn_sched_barrier(0);
        for (int it = 0; it < steps; it += S) {
#pragma unroll
            for (int j = 0; j < S; ++j) {
                const int nj = (j + S - 1) % S, ns = it + j + S - 1;
                if constexpr (V == 1) {
                    __builtin_amdgcn_sched_barrier(0);
                }
                a0[nj] = ld(ns, 0); a1[nj] = ld(ns, 1); b0[nj] = ld(ns, 2); b1[nj] = ld(ns, 3);
                if constexpr (V == 1) {
                    __builtin_amdgcn_sched_barrier(0);
                }
                c00 = WMMA(a0[j], b0[j], c00);
                c01 = WMMA(a0[j], b1[j], c01);
                c10 = WMMA(a1[j], b0[j], c10);
                c11 = WMMA(a1[j], b1[j], c11);
            }
        }
        __builtin_amdgcn_s_waitcnt(0);
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_LO)" : "=s"(t1) : "v"(c00[0]), "v"(c01[0]), "v"(c10[0]), "v"(c11[0]) : "memory");
        acc[0] = c00; acc[1] = c01; acc[2] = c10; acc[3] = c11;
    }
    *t0o = t0; *t1o = t1;
}

// Distinct kernel names per variant so the listing script can find each loop by symbol.
#define P13_KERNEL(name, V)                                                                                                    \
    template <int S>                                                                                                           \
    __global__ __launch_bounds__(128) void name(uint32_t * out, const v8h * g, const v8h * const * tab, int steps) {        \
        const int w = threadIdx.x / 32, lane = threadIdx.x % 32;                                                               \
        uint32_t hw;                                                                                                           \
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));                                                     \
        v8f acc[4] = {};                                                                                                       \
        uint32_t t0, t1;                                                                                                       \
        (void) tab;                                                                                                            \
        body<S, V>(g, lane, steps, acc, &t0, &t1);                                                                             \
        float sum = 0;                                                                                                         \
        for (int i = 0; i < 4; ++i)                                                                                            \
            for (int e = 0; e < 8; ++e) sum += acc[i][e];                                                                      \
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);                                                            \
        if (lane == 0) {                                                                                                       \
            uint32_t * p = out + ((size_t) blockIdx.x * 4 + w) * 4;                                                            \
            p[0] = (hw >> 9) & 1; p[1] = t0; p[2] = t1; p[3] = __float_as_uint(sum);                                          \
        }                                                                                                                      \
    }
P13_KERNEL(p13_v0, 0)
P13_KERNEL(p13_v1, 1)

// V2 is a standalone kernel (not the shared body): fragment f of step s is loaded through the uniform step
// base pointer tab[s % 24] (a 24-entry table of step bases in uniform memory) plus this lane's element
// offset, intending a scalar base plus a per-lane byte offset in the listing. Measured outcome: with the
// cycle-counter reads around the loop present, the compiler instead emits flat loads whose addresses are
// built with v_add_co per step (see the listing counts from scripts/mvfq/p13-run.sh), and V2 runs slow.
// Without the cycle-counter reads the same source does stay scalar (global_load with a scalar base), which
// suggests the timing reads block the scalarization. Arithmetic step bases (g + offset, a carried pointer,
// or a recomputed step pointer) likewise strength-reduce into a vector induction variable in this build.
template <int S>
__global__ __launch_bounds__(128) void p13_v2(uint32_t * out, const v8h * const * tab, int steps) {
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t hw;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));
    v8h a0[S], a1[S], b0[S], b1[S];
    auto ld = [&](int s, int f) {
        const v8h * step = tab[s % 24];
        return step[lane + f * 32];
    };
#pragma unroll
    for (int j = 0; j < S - 1; ++j) {
        a0[j] = ld(j, 0); a1[j] = ld(j, 1); b0[j] = ld(j, 2); b1[j] = ld(j, 3);
    }
    v8f c00 = {}, c01 = {}, c10 = {}, c11 = {};
    uint32_t t0, t1;
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_LO)" : "=s"(t0) : : "memory");
    __builtin_amdgcn_sched_barrier(0);
    for (int it = 0; it < steps; it += S) {
#pragma unroll
        for (int j = 0; j < S; ++j) {
            const int nj = (j + S - 1) % S, ns = it + j + S - 1;
            __builtin_amdgcn_sched_barrier(0);
            a0[nj] = ld(ns, 0); a1[nj] = ld(ns, 1); b0[nj] = ld(ns, 2); b1[nj] = ld(ns, 3);
            __builtin_amdgcn_sched_barrier(0);
            c00 = WMMA(a0[j], b0[j], c00);
            c01 = WMMA(a0[j], b1[j], c01);
            c10 = WMMA(a1[j], b0[j], c10);
            c11 = WMMA(a1[j], b1[j], c11);
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_LO)" : "=s"(t1) : "v"(c00[0]), "v"(c01[0]), "v"(c10[0]), "v"(c11[0]) : "memory");
    float sum = 0;
    for (int e = 0; e < 8; ++e) sum += c00[e] + c01[e] + c10[e] + c11[e];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
    if (lane == 0) {
        uint32_t * p = out + ((size_t) blockIdx.x * 4 + w) * 4;
        p[0] = (hw >> 9) & 1; p[1] = t0; p[2] = t1; p[3] = __float_as_uint(sum);
    }
}

// V3: V1's fences and rotation, but fragments come through a raw buffer descriptor (one range descriptor for
// the 48 KB table, built once at entry) with the per-lane byte offset as voffset and the step/fragment byte
// offset as a scalar operand, so the loop contains no vector address math.
template <int S>
__global__ __launch_bounds__(128) void p13_v3(uint32_t * out, const v8h * g, int steps) {
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t hw;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));
    const rsrc_t rsrc = __builtin_amdgcn_make_buffer_rsrc((int8_t *) g, (short) 0, (int) kTableBytes, kRsrcFlags);
    const uint32_t vo = 16u * (uint32_t) lane;
    v8h a0[S], a1[S], b0[S], b1[S];
    auto ld = [&](int s, int f) {
        const unsigned soff = (unsigned) ((s % 24) * 2048 + f * 512);
        const v4u raw = __builtin_amdgcn_raw_buffer_load_b128(rsrc, vo, soff, 0);
        return __builtin_bit_cast(v8h, raw);
    };
#pragma unroll
    for (int j = 0; j < S - 1; ++j) {
        a0[j] = ld(j, 0); a1[j] = ld(j, 1); b0[j] = ld(j, 2); b1[j] = ld(j, 3);
    }
    v8f c00 = {}, c01 = {}, c10 = {}, c11 = {};
    uint32_t t0, t1;
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_LO)" : "=s"(t0) : : "memory");
    __builtin_amdgcn_sched_barrier(0);
    for (int it = 0; it < steps; it += S) {
#pragma unroll
        for (int j = 0; j < S; ++j) {
            const int nj = (j + S - 1) % S, ns = it + j + S - 1;
            __builtin_amdgcn_sched_barrier(0);
            a0[nj] = ld(ns, 0); a1[nj] = ld(ns, 1); b0[nj] = ld(ns, 2); b1[nj] = ld(ns, 3);
            __builtin_amdgcn_sched_barrier(0);
            c00 = WMMA(a0[j], b0[j], c00);
            c01 = WMMA(a0[j], b1[j], c01);
            c10 = WMMA(a1[j], b0[j], c10);
            c11 = WMMA(a1[j], b1[j], c11);
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_LO)" : "=s"(t1) : "v"(c00[0]), "v"(c01[0]), "v"(c10[0]), "v"(c11[0]) : "memory");
    float sum = 0;
    for (int e = 0; e < 8; ++e) sum += c00[e] + c01[e] + c10[e] + c11[e];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
    if (lane == 0) {
        uint32_t * p = out + ((size_t) blockIdx.x * 4 + w) * 4;
        p[0] = (hw >> 9) & 1; p[1] = t0; p[2] = t1; p[3] = __float_as_uint(sum);
    }
}

// V4 ablation: V3's buffer-descriptor loads and rotation, but without the sched barriers around the load
// groups, so the numbers say whether buffer loads alone (without fences) are enough. Run at S=4 only.
template <int S>
__global__ __launch_bounds__(128) void p13_v4(uint32_t * out, const v8h * g, int steps) {
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t hw;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));
    const rsrc_t rsrc = __builtin_amdgcn_make_buffer_rsrc((int8_t *) g, (short) 0, (int) kTableBytes, kRsrcFlags);
    const uint32_t vo = 16u * (uint32_t) lane;
    v8h a0[S], a1[S], b0[S], b1[S];
    auto ld = [&](int s, int f) {
        const unsigned soff = (unsigned) ((s % 24) * 2048 + f * 512);
        const v4u raw = __builtin_amdgcn_raw_buffer_load_b128(rsrc, vo, soff, 0);
        return __builtin_bit_cast(v8h, raw);
    };
#pragma unroll
    for (int j = 0; j < S - 1; ++j) {
        a0[j] = ld(j, 0); a1[j] = ld(j, 1); b0[j] = ld(j, 2); b1[j] = ld(j, 3);
    }
    v8f c00 = {}, c01 = {}, c10 = {}, c11 = {};
    uint32_t t0, t1;
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_LO)" : "=s"(t0) : : "memory");
    __builtin_amdgcn_sched_barrier(0);
    for (int it = 0; it < steps; it += S) {
#pragma unroll
        for (int j = 0; j < S; ++j) {
            const int nj = (j + S - 1) % S, ns = it + j + S - 1;
            a0[nj] = ld(ns, 0); a1[nj] = ld(ns, 1); b0[nj] = ld(ns, 2); b1[nj] = ld(ns, 3);
            c00 = WMMA(a0[j], b0[j], c00);
            c01 = WMMA(a0[j], b1[j], c01);
            c10 = WMMA(a1[j], b0[j], c10);
            c11 = WMMA(a1[j], b1[j], c11);
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_LO)" : "=s"(t1) : "v"(c00[0]), "v"(c01[0]), "v"(c10[0]), "v"(c11[0]) : "memory");
    float sum = 0;
    for (int e = 0; e < 8; ++e) sum += c00[e] + c01[e] + c10[e] + c11[e];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
    if (lane == 0) {
        uint32_t * p = out + ((size_t) blockIdx.x * 4 + w) * 4;
        p[0] = (hw >> 9) & 1; p[1] = t0; p[2] = t1; p[3] = __float_as_uint(sum);
    }
}

// CU-mode placement check on the host, from the HW_ID1 SIMD bit each wave stored in its output word:
// a block's waves must alternate SIMD 0,1,0,1. Anything else means the waves are spread wider than one
// CU (the build was not compiled with -mcumode) and waves/block no longer means waves per SIMD.
static void warn_placement(const std::vector<uint32_t> & o, int grid, int nw) {
    for (int b = 0; b < grid; ++b) {
        uint32_t simd[4] = {};
        for (int w = 0; w < nw; ++w) simd[w] = o[(b * 4 + w) * 4];
        bool alt = true;
        for (int w = 0; w < nw; ++w) alt = alt && (simd[w] == (simd[0] ^ (uint32_t) (w & 1)));
        if (!alt) {
            std::fprintf(stderr,
                         "WARNING P13 PLACEMENT: block %d HW_ID1 SIMD bits %u%u%u%u do not alternate as CU mode requires; "
                         "waves/block is not waves per SIMD here (build without -mcumode?)\n",
                         b, simd[0], nw > 1 ? simd[1] : 0u, nw > 2 ? simd[2] : 0u, nw > 3 ? simd[3] : 0u);
            return;
        }
    }
}

template <int S, int V>
static void run(uint32_t * dout, const v8h * g, const v8h * const * tab, int steps, int nw, int grid, uint32_t refchk) {
    std::vector<double> v;
    uint32_t sumbits = 0;
    bool bad = false;
    for (int l = 0; l < 15; ++l) {
        CHECK(hipMemset(dout, 0, grid * 4 * 16));
        auto kern = [&] {
            if constexpr (V == 0) {
                hipLaunchKernelGGL((p13_v0<S>), dim3(grid), dim3(32 * nw), 0, 0, dout, g, tab, steps);
            } else if constexpr (V == 1) {
                hipLaunchKernelGGL((p13_v1<S>), dim3(grid), dim3(32 * nw), 0, 0, dout, g, tab, steps);
            } else if constexpr (V == 2) {
                hipLaunchKernelGGL((p13_v2<S>), dim3(grid), dim3(32 * nw), 0, 0, dout, tab, steps);
            } else if constexpr (V == 3) {
                hipLaunchKernelGGL((p13_v3<S>), dim3(grid), dim3(32 * nw), 0, 0, dout, g, steps);
            } else {
                hipLaunchKernelGGL((p13_v4<S>), dim3(grid), dim3(32 * nw), 0, 0, dout, g, steps);
            }
        };
        kern();
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        std::vector<uint32_t> o(grid * 16);
        CHECK(hipMemcpy(o.data(), dout, grid * 16 * 4, hipMemcpyDeviceToHost));
        if (l == 0) warn_placement(o, grid, nw);
        for (int b = 0; b < grid; ++b)
            for (int w = 0; w < nw; ++w) {
                const uint32_t * p = &o[(b * 4 + w) * 4];
                v.push_back((double) (uint32_t) (p[2] - p[1]) / (steps * 4.0));
                sumbits = p[3];
                if (p[3] != refchk) bad = true;
            }
    }
    std::sort(v.begin(), v.end());
    if (!bad) {
        std::printf("RESULT p13 V%d S %d waves/block %d: cycles/WMMA median %.2f (min %.2f p90 %.2f) checksum %08x\n", V, S, nw, v[v.size() / 2], v.front(), v[v.size() * 9 / 10], sumbits);
    } else {
        std::printf("RESULT p13 V%d S %d waves/block %d: cycles/WMMA median %.2f (min %.2f p90 %.2f) checksum %08x CHECKSUM MISMATCH (V0 %08x)\n", V, S, nw, v[v.size() / 2], v.front(), v[v.size() * 9 / 10], sumbits, refchk);
        std::fflush(stdout);
        std::exit(1);
    }
}

template <int S>
static void runall(uint32_t * dout, const v8h * g, const v8h * const * tab, int steps, int nw, int grid) {
    // V0 first: its checksum is the reference for the other variants of this build (same S and NW).
    uint32_t ref = 0;
    {
        // run V0 through the templated launcher, capturing its checksum via a one-off probe launch
        CHECK(hipMemset(dout, 0, grid * 4 * 16));
        hipLaunchKernelGGL((p13_v0<S>), dim3(grid), dim3(32 * nw), 0, 0, dout, g, tab, steps);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        std::vector<uint32_t> o(grid * 16);
        CHECK(hipMemcpy(o.data(), dout, grid * 16 * 4, hipMemcpyDeviceToHost));
        ref = o[3];
        for (int b = 0; b < grid; ++b)
            for (int w = 0; w < nw; ++w)
                if (o[(b * 4 + w) * 4 + 3] != ref) {
                    std::fprintf(stderr, "CHECKSUM MISMATCH in V0 reference launch: block %d wave %d checksum %08x, want %08x\n", b, w, o[(b * 4 + w) * 4 + 3], ref);
                    std::exit(1);
                }
    }
    run<S, 0>(dout, g, tab, steps, nw, grid, ref);
    run<S, 1>(dout, g, tab, steps, nw, grid, ref);
    run<S, 2>(dout, g, tab, steps, nw, grid, ref);
    run<S, 3>(dout, g, tab, steps, nw, grid, ref);
    if constexpr (S == 4) {
        run<S, 4>(dout, g, tab, steps, nw, grid, ref);
    }
}

int main(int argc, char ** argv) {
    const hipDeviceProp_t prop = require_arch();
    std::printf("device %s (%s)\n", prop.name, prop.gcnArchName);
    int steps = 480;
    if (argc > 1) steps = std::atoi(argv[1]);
    if (steps <= 0 || steps % 24 != 0) {
        std::fprintf(stderr, "p13_srcsched: steps must be > 0 and divisible by 24 (the fragment table length, covering S=4 and S=6); got %d\n", steps);
        return 1;
    }
    std::vector<_Float16> h(32 * 4 * 32 * 8);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (_Float16) (0.03125f * (1 + (i % 7)));
    v8h * g;
    uint32_t * dout;
    CHECK(hipMalloc(&g, h.size() * 2));
    CHECK(hipMemcpy(g, h.data(), h.size() * 2, hipMemcpyHostToDevice));
    // Step base pointers for V2: step s of the 48 KB table starts at g + s * 128 fragments.
    const v8h * htab[24];
    for (int i = 0; i < 24; ++i) htab[i] = g + i * 128;
    const v8h ** dtab;
    CHECK(hipMalloc(&dtab, sizeof(htab)));
    CHECK(hipMemcpy(dtab, htab, sizeof(htab), hipMemcpyHostToDevice));
    const int grid = prop.multiProcessorCount;
    CHECK(hipMalloc(&dout, grid * 64));
    for (int nw : {2, 4}) {
        runall<4>(dout, g, dtab, steps, nw, grid);
        runall<6>(dout, g, dtab, steps, nw, grid);
    }
    return 0;
}
