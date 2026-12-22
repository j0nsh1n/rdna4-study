// P12: HIP replica of a Net1-style pass, to test T = F + n(c + L/b) on one wave.
//
// One wave (one 32-lane block, grid 1) runs n fragments in a true dependence chain. Per fragment it loads two
// operands (A and B fragments, one global_load_b128 each lane) from global memory, runs two dependent FP16
// WMMAs (16x16x16, FP32 accumulate): c1 = A*B, c2 = prev_rounded*B + c1 (B reused, prev_rounded is the
// previous fragment's FP32 result rounded to FP16 and back, fed in as the A operand). The rounded result of
// the last fragment is the checksum output. Batch b issues the loads of b fragments together before their
// WMMAs; double-buffered variants also issue the loads of batch i+d before the WMMAs of batch i, into
// rotating register slots. Cold L2: each launch is a separate dispatch (L2 is emptied per launch) and cold
// variants read a fresh slot of a >64 MB buffer pool never read by a timed launch before; the warm control
// reuses slot 0. Timing: SHADER_CYCLES around the fragment loop in-kernel, plus HIP-event dispatch time.
// Variants: plain b=1,2,4,8 (mode 0); db b=2,4 d=1,2; db b=4 d=1 in expert mode 2 (mode set/restored in
// kernel, depctr_va_vdst(0) before each load batch, compiler wait_loadcnt kept for load-result reads);
// the same with s_prefetch_data for the batch after the load batch (inline asm form, as in mem_latency.hip,
// since the builtin spelling is not relied on); warm plain b=1. Heavy-compute variants (W=16 and W=32
// WMMAs per fragment, rounding between dependent WMMAs within a fragment): plain b=1,2,4 and db b=4
// d=1,2, which test whether a batch of compute long enough can hide L at all. Note the fitted c at
// W=16/32 includes the 0.25 rescale multiplies in the rounding chain and the rolled W-loop overhead,
// so c is comparable only within one W. Each fragment's rounded result is also folded into a per-lane
// hash accumulator written out beside cur, so early fragments stay observable in the checksum even
// though the chained value decays.
// Usage: p12_net1    (all variants, n=16 and 32, 30 timed launches each)
#include "../harness.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
#define WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((a), (b), (c))

struct Out {
    uint64_t t0, t1, rt0, rt1;
    uint16_t cur[32 * 8];
    uint32_t acc[32];
};

__device__ __forceinline__ uint64_t realtime_ticks() {
    uint64_t r;
    asm volatile("s_sendmsg_rtn_b64 %0, sendmsg(MSG_RTN_GET_REALTIME)\n\ts_wait_kmcnt 0" : "=s"(r) : : "memory");
    return r;
}

template <int N, int B, int DIST, int MODE2, int PREFETCH, int W>
__device__ __forceinline__ void body(const v8h * __restrict__ gA, const v8h * __restrict__ gB, int lane, Out * out) {
    constexpr int NB = N / B;
    constexpr int SLOTS = (DIST + 1) * B;
    v8h bufA[SLOTS], bufB[SLOTS];
    v8h cur;
    for (int e = 0; e < 8; ++e) cur[e] = (_Float16) 0.03125f;
    // Per-lane running hash over every fragment's rounded result: the rescaled chain decays, so an
    // early fragment can vanish from the final cur alone; folding each fragment here keeps it observable.
    uint32_t acc_hash = 2166136261u + (uint32_t) lane;
    if constexpr (MODE2) {
        asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2" ::: "memory");
    }
    auto load_batch = [&](int batch) {
        if constexpr (MODE2) {
            // Exact wait: a vector-memory load must not read a VGPR a VALU/WMMA still writes, and its
            // destination must not overwrite a register an in-flight WMMA still reads (matrix-vector-issue).
            asm volatile("s_wait_alu depctr_va_vdst(0)" ::: "memory");
        }
        const int slot0 = (DIST > 0 ? (batch % (DIST + 1)) : 0) * B;
#pragma unroll
        for (int j = 0; j < B; ++j) {
            bufA[slot0 + j] = gA[(batch * B + j) * 32 + lane];
            bufB[slot0 + j] = gB[(batch * B + j) * 32 + lane];
        }
    };
    auto prefetch_batch = [&](int batch) {
        if (batch >= NB) return;
#pragma unroll
        for (int j = 0; j < B; ++j) {
            const char * pa = (const char *) (gA + (batch * B + j) * 32);
            const char * pb = (const char *) (gB + (batch * B + j) * 32);
            for (int off = 0; off < 512; off += 128) {
                asm volatile("s_prefetch_data %0, 0x0, null, 0" ::"s"((uint64_t) (uintptr_t) (pa + off)) : "memory");
                asm volatile("s_prefetch_data %0, 0x0, null, 0" ::"s"((uint64_t) (uintptr_t) (pb + off)) : "memory");
            }
        }
    };
    auto compute_batch = [&](int batch) {
        const int slot0 = (DIST > 0 ? (batch % (DIST + 1)) : 0) * B;
#pragma unroll
        for (int j = 0; j < B; ++j) {
            const v8f zero = {};
            v8f c = WMMA(bufA[slot0 + j], bufB[slot0 + j], zero);
#pragma unroll 1
            for (int w = 1; w < W; ++w) {
                c = WMMA(cur, bufB[slot0 + j], c);
                v8h nxt;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const _Float16 h = (_Float16) c[e];
                    // Rescale by 1/4 so the chained value stays bounded at any W: unscaled, the
                    // accumulate-then-feed-back recurrence grows by (1+G) per dependent WMMA and
                    // saturates FP16 (the old W=16/32 results were all +inf).
                    nxt[e] = (_Float16) (0.25f * (float) h);
                }
                cur = nxt;
            }
            union {
                v8h v;
                uint32_t w[4];
            } cu;
            cu.v = cur;
            acc_hash = (acc_hash ^ cu.w[0]) * 16777619u;
            acc_hash = (acc_hash ^ cu.w[1]) * 16777619u;
            acc_hash = (acc_hash ^ cu.w[2]) * 16777619u;
            acc_hash = (acc_hash ^ cu.w[3]) * 16777619u;
        }
    };
    // Drain kernel-argument loads so none of their latency hides inside the window.
    asm volatile("s_wait_kmcnt 0" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    const uint64_t t0 = wave_cycles();
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (DIST == 0) {
#pragma unroll
        for (int batch = 0; batch < NB; ++batch) {
            load_batch(batch);
            __builtin_amdgcn_sched_barrier(0);
            compute_batch(batch);
            __builtin_amdgcn_sched_barrier(0);
        }
    } else {
#pragma unroll
        for (int p = 0; p < DIST; ++p) load_batch(p);
        if constexpr (PREFETCH) prefetch_batch(DIST);
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            if (i + DIST < NB) load_batch(i + DIST);
            if constexpr (PREFETCH) prefetch_batch(i + DIST + 1);
            __builtin_amdgcn_sched_barrier(0);
            compute_batch(i);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    // The window must end on the final result: read a lane of cur into a scalar the t1 read follows,
    // so the last WMMA and its rounding convert finish inside the window.
    union {
        v8h v;
        uint32_t w[4];
    } du;
    du.v = cur;
    uint32_t dep_sink = 0;
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(dep_sink) : "v"(du.w[0]));
    asm volatile("s_wait_alu depctr_va_sdst(0)" ::: "memory");
    const uint64_t t1 = wave_cycles();
    if constexpr (MODE2) {
        // Drain every in-flight VALU/WMMA and load before restoring mode 0, so no store or epilogue
        // VALU in mode 0 races a mode-2 issue (the epilogue store of cur follows the restore).
        asm volatile("s_wait_alu depctr_va_vdst(0)\ns_wait_alu depctr_va_sdst(0)\ns_wait_loadcnt 0\ns_nop 7\n"
                     "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 0" ::: "memory");
    }
    if (dep_sink == 0xdeadbeefu) out->cur[lane * 8] = (uint16_t) dep_sink;
    if (lane == 0) {
        out->t0 = t0;
        out->t1 = t1;
    }
    union {
        v8h v;
        uint16_t h[8];
    } u;
    u.v = cur;
    for (int e = 0; e < 8; ++e) out->cur[lane * 8 + e] = u.h[e];
    out->acc[lane] = acc_hash;
}

#define WRAP(name, N, B, D, M, P, W)                                                           \
    __global__ __launch_bounds__(32) void name(Out * out, const v8h * a, const v8h * b) {      \
        body<N, B, D, M, P, W>(a, b, threadIdx.x, out);                                        \
    }
WRAP(k_p_b1_n16, 16, 1, 0, 0, 0, 2)
WRAP(k_p_b2_n16, 16, 2, 0, 0, 0, 2)
WRAP(k_p_b4_n16, 16, 4, 0, 0, 0, 2)
WRAP(k_p_b8_n16, 16, 8, 0, 0, 0, 2)
WRAP(k_p_b1_n32, 32, 1, 0, 0, 0, 2)
WRAP(k_p_b2_n32, 32, 2, 0, 0, 0, 2)
WRAP(k_p_b4_n32, 32, 4, 0, 0, 0, 2)
WRAP(k_p_b8_n32, 32, 8, 0, 0, 0, 2)
WRAP(k_db_b2d1_n16, 16, 2, 1, 0, 0, 2)
WRAP(k_db_b2d2_n16, 16, 2, 2, 0, 0, 2)
WRAP(k_db_b4d1_n16, 16, 4, 1, 0, 0, 2)
WRAP(k_db_b4d2_n16, 16, 4, 2, 0, 0, 2)
WRAP(k_db_b2d1_n32, 32, 2, 1, 0, 0, 2)
WRAP(k_db_b2d2_n32, 32, 2, 2, 0, 0, 2)
WRAP(k_db_b4d1_n32, 32, 4, 1, 0, 0, 2)
WRAP(k_db_b4d2_n32, 32, 4, 2, 0, 0, 2)
WRAP(k_dbm2_b4d1_n16, 16, 4, 1, 1, 0, 2)
WRAP(k_dbm2_b4d1_n32, 32, 4, 1, 1, 0, 2)
WRAP(k_dbpf_b4d1_n16, 16, 4, 1, 0, 1, 2)
WRAP(k_dbpf_b4d1_n32, 32, 4, 1, 0, 1, 2)
WRAP(k_dbm2pf_b4d1_n16, 16, 4, 1, 1, 1, 2)
WRAP(k_dbm2pf_b4d1_n32, 32, 4, 1, 1, 1, 2)
WRAP(k_pw16_b1_n16, 16, 1, 0, 0, 0, 16)
WRAP(k_pw16_b2_n16, 16, 2, 0, 0, 0, 16)
WRAP(k_pw16_b4_n16, 16, 4, 0, 0, 0, 16)
WRAP(k_pw16_b1_n32, 32, 1, 0, 0, 0, 16)
WRAP(k_pw16_b2_n32, 32, 2, 0, 0, 0, 16)
WRAP(k_pw16_b4_n32, 32, 4, 0, 0, 0, 16)
WRAP(k_dbw16_b4d1_n16, 16, 4, 1, 0, 0, 16)
WRAP(k_dbw16_b4d2_n16, 16, 4, 2, 0, 0, 16)
WRAP(k_dbw16_b4d1_n32, 32, 4, 1, 0, 0, 16)
WRAP(k_dbw16_b4d2_n32, 32, 4, 2, 0, 0, 16)
WRAP(k_pw32_b1_n16, 16, 1, 0, 0, 0, 32)
WRAP(k_pw32_b2_n16, 16, 2, 0, 0, 0, 32)
WRAP(k_pw32_b4_n16, 16, 4, 0, 0, 0, 32)
WRAP(k_pw32_b1_n32, 32, 1, 0, 0, 0, 32)
WRAP(k_pw32_b2_n32, 32, 2, 0, 0, 0, 32)
WRAP(k_pw32_b4_n32, 32, 4, 0, 0, 0, 32)
WRAP(k_dbw32_b4d1_n16, 16, 4, 1, 0, 0, 32)
WRAP(k_dbw32_b4d2_n16, 16, 4, 2, 0, 0, 32)
WRAP(k_dbw32_b4d1_n32, 32, 4, 1, 0, 0, 32)
WRAP(k_dbw32_b4d2_n32, 32, 4, 2, 0, 0, 32)

// Sustained dependent-FMA load on every CU, to bring the shader clock up before a config.
__global__ __launch_bounds__(128) void k_burn(uint32_t * sink) {
    float x = (float) (threadIdx.x & 31) * 0.001f + 0.25f;
    for (int i = 0; i < 500000; ++i) {
        x = x * 1.0000001f + 0.125f;
    }
    if (x == 12345.0f) sink[0] = 1;
}

// Long dependent-FMA loop on one wave with cycle and REALTIME stamps: the stamp-read overhead is
// negligible over this span, so cycles/(REALTIME span) is the shader clock.
__global__ __launch_bounds__(32) void k_clock(Out * out) {
    float x = 0.25f + threadIdx.x * 0.001f;
    const uint64_t rt0 = realtime_ticks();
    const uint64_t t0 = wave_cycles();
    for (int i = 0; i < 2000000; ++i) {
        x = x * 1.0000001f + 0.125f;
    }
    const uint64_t t1 = wave_cycles();
    const uint64_t rt1 = realtime_ticks();
    if (threadIdx.x == 0) {
        out->t0 = t0;
        out->t1 = t1;
        out->rt0 = rt0;
        out->rt1 = rt1;
        out->cur[0] = (uint16_t) (x > 0 ? 1 : 0);
    }
}

// Plain streaming read used to push the pool out of the memory-side cache after filling it.
__global__ __launch_bounds__(256) void k_flush(const uint4 * __restrict__ buf, size_t n4, uint32_t * sink) {
    uint32_t acc = 0;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const uint4 v = buf[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 0xdeadbeefu) sink[0] = acc;
}

static uint64_t fnv_of(const Out & o) {
    uint64_t h = 1469598103934665603ULL;
    const unsigned char * p = (const unsigned char *) o.cur;
    for (size_t i = 0; i < sizeof(o.cur); ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    const unsigned char * q = (const unsigned char *) o.acc;
    for (size_t i = 0; i < sizeof(o.acc); ++i) {
        h ^= q[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct Pools {
    v8h * poolA, * poolB;
    Out * dout;
    uint32_t * sink;
    int cus;
    int next_slot;
};

template <auto K>
static void launch_one(Pools & P, int slot) {
    auto * a = P.poolA + (size_t) slot * (32 * 32);
    auto * b = P.poolB + (size_t) slot * (32 * 32);
    hipLaunchKernelGGL(K, dim3(1), dim3(32), 0, 0, P.dout, a, b);
    CHECK(hipGetLastError());
}

template <auto K16, auto K32>
static bool run_variant(Pools & P, const char * name, int n, int b, int d, int warm, uint64_t ref, bool is_ref) {
    constexpr int REPS = 30;
    std::vector<double> cyc;
    std::vector<double> us;
    uint64_t checksum = 0;
    bool mismatch = false;
    bool bad = false;
    hipEvent_t e0, e1;
    CHECK(hipEventCreate(&e0));
    CHECK(hipEventCreate(&e1));
    hipLaunchKernelGGL(k_burn, dim3(P.cus * 4), dim3(128), 0, 0, P.sink);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    for (int rep = -3; rep < REPS; ++rep) {
        const int slot = warm ? 0 : (rep < 0 ? 0 : P.next_slot++);
        CHECK(hipEventRecord(e0));
        if (n == 16)
            launch_one<K16>(P, slot);
        else
            launch_one<K32>(P, slot);
        CHECK(hipEventRecord(e1));
        CHECK(hipEventSynchronize(e1));
        float ms = 0;
        CHECK(hipEventElapsedTime(&ms, e0, e1));
        Out o;
        CHECK(hipMemcpy(&o, P.dout, sizeof(o), hipMemcpyDeviceToHost));
        if (rep >= 0) {
            for (size_t i = 0; i < sizeof(o.cur) / sizeof(o.cur[0]); ++i)
                if ((o.cur[i] & 0x7c00) == 0x7c00) bad = true;  // inf or NaN result word
            const uint64_t h = fnv_of(o);
            if (rep == 0)
                checksum = h;
            else if (h != checksum)
                mismatch = true;
            const double c = (double) (o.t1 - o.t0);
            cyc.push_back(c);
            us.push_back((double) ms * 1000.0);
        }
    }
    CHECK(hipEventDestroy(e0));
    CHECK(hipEventDestroy(e1));
    if (!is_ref && checksum != ref) mismatch = true;
    std::sort(cyc.begin(), cyc.end());
    std::sort(us.begin(), us.end());
    std::printf("RESULT p12 %s n %d b %d d %d: cycles median %.0f (min %.0f p90 %.0f) us median %.3f checksum %016llx%s%s\n",
                name, n, b, d, cyc[cyc.size() / 2], cyc.front(), cyc[cyc.size() * 9 / 10], us[us.size() / 2],
                (unsigned long long) checksum, mismatch ? " CHECKSUM MISMATCH" : "", bad ? " INF_OR_NAN" : "");
    std::fflush(stdout);
    if (std::strcmp(name, "dbmode2") == 0 || std::strcmp(name, "dbmode2prefetch") == 0)
        std::printf("NOTE p12 %s n %d: expert mode 2 at d=1 with va_vdst(0) before each load batch "
                    "cannot show a benefit over db; the drain waits serialize load issue\n",
                    name, n);
    (void) is_ref;
    return bad || mismatch;
}

static bool g_any_bad = false;

// refs[grp][ni] holds the reference checksum for W group grp (0=W2, 1=W16, 2=W32) and n index ni;
// the first config of a group (plain b=1) peeks one launch on slot 0 to learn it.
template <auto K16, auto K32>
static void run_both(Pools & P, const char * name, int b, int d, int warm, int grp, uint64_t refs[3][2], bool first) {
    const int ns[2] = {16, 32};
    for (int ni = 0; ni < 2; ++ni) {
        const int n = ns[ni];
        if (first) {
            if (n == 16)
                launch_one<K16>(P, 0);
            else
                launch_one<K32>(P, 0);
            CHECK(hipDeviceSynchronize());
            Out o;
            CHECK(hipMemcpy(&o, P.dout, sizeof(o), hipMemcpyDeviceToHost));
            refs[grp][ni] = fnv_of(o);
        }
        g_any_bad = run_variant<K16, K32>(P, name, n, b, d, warm, refs[grp][ni], first) || g_any_bad;
    }
}

int main() {
    const hipDeviceProp_t prop = require_arch();
    std::printf("device %s (%s)\n", prop.name, prop.gcnArchName);
    // One slot holds A and B for 32 fragments (16 KB each). The pool is larger than the 64 MB memory-side
    // cache so a slot first read by a timed launch is cold; every slot holds identical values.
    constexpr int SLOTS = 2100;
    constexpr int SLOT_V8H = 32 * 32;  // v8h fragments per slot (32 fragments x 32 lanes)
    std::vector<_Float16> ha(SLOT_V8H * 8), hb(SLOT_V8H * 8);
    for (int f = 0; f < 32; ++f)
        for (int l = 0; l < 32; ++l)
            for (int e = 0; e < 8; ++e) {
                // Signed, zero-centred inputs: all-positive inputs drive the chained value up without bound.
                ha[(f * 32 + l) * 8 + e] = (_Float16) (((f * 3 + l + e) % 5) - 2) * 0.015625f;
                hb[(f * 32 + l) * 8 + e] = (_Float16) (((f + l * 2 + e) % 5) - 2) * 0.015625f;
            }
    Pools P;
    CHECK(hipMalloc(&P.poolA, (size_t) SLOTS * SLOT_V8H * sizeof(v8h)));
    CHECK(hipMalloc(&P.poolB, (size_t) SLOTS * SLOT_V8H * sizeof(v8h)));
    CHECK(hipMalloc(&P.dout, sizeof(Out)));
    CHECK(hipMalloc(&P.sink, sizeof(uint32_t)));
    P.cus = prop.multiProcessorCount;
    CHECK(hipMemcpy(P.poolA, ha.data(), ha.size() * 2, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(P.poolB, hb.data(), hb.size() * 2, hipMemcpyHostToDevice));
    for (int s = 1; s < SLOTS; ++s) {
        CHECK(hipMemcpy(P.poolA + (size_t) s * SLOT_V8H, P.poolA, SLOT_V8H * sizeof(v8h), hipMemcpyDeviceToDevice));
        CHECK(hipMemcpy(P.poolB + (size_t) s * SLOT_V8H, P.poolB, SLOT_V8H * sizeof(v8h), hipMemcpyDeviceToDevice));
    }
    CHECK(hipDeviceSynchronize());
    P.next_slot = 1;
    // Push the pool out of the memory-side cache so every slot is cold when a timed launch reaches it.
    {
        uint4 * flush = nullptr;
        const size_t flush_n4 = (size_t) 96 * 1024 * 1024 / sizeof(uint4);
        CHECK(hipMalloc(&flush, flush_n4 * sizeof(uint4)));
        CHECK(hipMemset(flush, 0x5a, flush_n4 * sizeof(uint4)));
        hipLaunchKernelGGL(k_flush, dim3(1024), dim3(256), 0, 0, flush, flush_n4, P.sink);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        CHECK(hipFree(flush));
    }
    // Clock calibration: burn first so the long clock loop runs at load clock.
    double clock_mhz = 0;
    {
        hipLaunchKernelGGL(k_burn, dim3(P.cus * 4), dim3(128), 0, 0, P.sink);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        std::vector<double> mhz;
        for (int i = 0; i < 3; ++i) {
            hipLaunchKernelGGL(k_clock, dim3(1), dim3(32), 0, 0, P.dout);
            CHECK(hipGetLastError());
            CHECK(hipDeviceSynchronize());
            Out o;
            CHECK(hipMemcpy(&o, P.dout, sizeof(o), hipMemcpyDeviceToHost));
            const double rt_us = (double) (o.rt1 - o.rt0) * 0.01;
            if (rt_us > 0) mhz.push_back((double) (o.t1 - o.t0) / rt_us);
        }
        std::sort(mhz.begin(), mhz.end());
        if (!mhz.empty()) clock_mhz = mhz[mhz.size() / 2];
    }
    uint64_t refs[3][2] = {};
    run_both<k_p_b1_n16, k_p_b1_n32>(P, "plain", 1, 0, 0, 0, refs, true);
    run_both<k_p_b2_n16, k_p_b2_n32>(P, "plain", 2, 0, 0, 0, refs, false);
    run_both<k_p_b4_n16, k_p_b4_n32>(P, "plain", 4, 0, 0, 0, refs, false);
    run_both<k_p_b8_n16, k_p_b8_n32>(P, "plain", 8, 0, 0, 0, refs, false);
    run_both<k_db_b2d1_n16, k_db_b2d1_n32>(P, "db", 2, 1, 0, 0, refs, false);
    run_both<k_db_b2d2_n16, k_db_b2d2_n32>(P, "db", 2, 2, 0, 0, refs, false);
    run_both<k_db_b4d1_n16, k_db_b4d1_n32>(P, "db", 4, 1, 0, 0, refs, false);
    run_both<k_db_b4d2_n16, k_db_b4d2_n32>(P, "db", 4, 2, 0, 0, refs, false);
    run_both<k_dbm2_b4d1_n16, k_dbm2_b4d1_n32>(P, "dbmode2", 4, 1, 0, 0, refs, false);
    run_both<k_dbpf_b4d1_n16, k_dbpf_b4d1_n32>(P, "dbprefetch", 4, 1, 0, 0, refs, false);
    run_both<k_dbm2pf_b4d1_n16, k_dbm2pf_b4d1_n32>(P, "dbmode2prefetch", 4, 1, 0, 0, refs, false);
    run_both<k_p_b1_n16, k_p_b1_n32>(P, "warm", 1, 0, 1, 0, refs, false);
    run_both<k_pw16_b1_n16, k_pw16_b1_n32>(P, "plainw16", 1, 0, 0, 1, refs, true);
    run_both<k_pw16_b2_n16, k_pw16_b2_n32>(P, "plainw16", 2, 0, 0, 1, refs, false);
    run_both<k_pw16_b4_n16, k_pw16_b4_n32>(P, "plainw16", 4, 0, 0, 1, refs, false);
    run_both<k_dbw16_b4d1_n16, k_dbw16_b4d1_n32>(P, "dbw16", 4, 1, 0, 1, refs, false);
    run_both<k_dbw16_b4d2_n16, k_dbw16_b4d2_n32>(P, "dbw16", 4, 2, 0, 1, refs, false);
    run_both<k_pw32_b1_n16, k_pw32_b1_n32>(P, "plainw32", 1, 0, 0, 2, refs, true);
    run_both<k_pw32_b2_n16, k_pw32_b2_n32>(P, "plainw32", 2, 0, 0, 2, refs, false);
    run_both<k_pw32_b4_n16, k_pw32_b4_n32>(P, "plainw32", 4, 0, 0, 2, refs, false);
    run_both<k_dbw32_b4d1_n16, k_dbw32_b4d1_n32>(P, "dbw32", 4, 1, 0, 2, refs, false);
    run_both<k_dbw32_b4d2_n16, k_dbw32_b4d2_n32>(P, "dbw32", 4, 2, 0, 2, refs, false);
    std::printf("CLOCK p12 mhz %.1f samples 3\n", clock_mhz);
    return g_any_bad ? 1 : 0;
}
