// Why-no-coissue step 4: the in-order vector queue reading. coissue_pair showed that while a wave's WMMA chain runs on a
// SIMD, other waves' scalar, LDS and global-load work proceeds but every VALU-class instruction waits. Working reading: an
// in-order queue of about 8 entries in front of the vector pipe, shared by all waves of the SIMD. Three experiments:
//   E1 one wave: k chained FP16 WMMAs, then ONE independent instruction (v_fma_f32, s_add_co_u32, or ds_load_b32 with its
//      wait), then the SHADER_CYCLES counter. If the queue model holds, the FMA waits for all k WMMAs (about 16k cycles) and
//      the scalar and LDS ones do not. Variants also read the result back (v_readfirstlane + a scalar use) to time completion.
//   E2 one wave, chains of other matrix forms (iu8, iu4, bf16, sparse swmmac, plus FP16 and FP8 as references): cycles per
//      op by the slope between 1 and 4 loop iterations; the burst length and spacing come from a thread trace (--trace e2).
//   E3 fixed work per SIMD: 64 FP16 WMMAs plus 256 v_exp_f32 (or 1024 v_fma_f32), arranged as one wave interleaved, one wave
//      sequential, two waves in either age order or with s_setprio 3, and four waves. Reports total SIMD cycles.
//
// Placement as in coissue_pair: one 1024-thread group built with -mcumode sits on one CU, 16 waves on each SIMD; each wave takes
// a rank on its SIMD with an LDS atomic; ranks below nact run, the rest end. Rank 0 is INFERRED to be the older wave.
// Every timed region is one asm statement that runs its body twice (the first pass warms the instruction cache; the report is
// the second pass) and reads SHADER_CYCLES_LO of the wave's SIMD at the start and the end. E3 starts each pass with an
// s_barrier inside the asm so the waves of a SIMD begin together; the total is last end minus first start on that SIMD.
// A region ends only after a v_readfirstlane of the last result has been consumed, so it measures completion, not issue (except
// the E1 variants named "issue" below).
//
// Usage: coissue_more [--break] [--e1] [--e2] [--e3]     (default: all)
//        coissue_more --trace e1 <variant 0..5> <k>      (one launch, two groups per CU, for rocprofv3 --att)
//        coissue_more --trace e2 <form 0..5> <iterations>
//        coissue_more --trace e3 <arrangement index> [fma]
// Known answers judged (exit 1 if the VERDICT fails): a chain of k FP16 WMMAs read back takes 16.0 cycles per added WMMA
// (slope between k = 4 and k = 12); the E2 FP16 and FP8 references take 16.0 and 8.0 cycles per op; one wave of 64 WMMAs takes
// about 1024 cycles. --break expects 8.0 cycles per FP16 WMMA, so the verdict must FAIL. Everything else is reported, not judged.
#include "../harness.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#define R2(x) x x
#define R4(x) x x x x
#define R8(x) R4(x) R4(x)
#define R16(x) R4(R4(x))
#define MM_F16 "v_wmma_f32_16x16x16_f16 v[16:23], v[48:51], v[52:55], v[16:23]\n"
#define FMA8                                                                                                       \
    "v_fma_f32 v56, v56, v64, v65\nv_fma_f32 v57, v57, v64, v65\nv_fma_f32 v58, v58, v64, v65\n"                   \
    "v_fma_f32 v59, v59, v64, v65\nv_fma_f32 v60, v60, v64, v65\nv_fma_f32 v61, v61, v64, v65\n"                   \
    "v_fma_f32 v62, v62, v64, v65\nv_fma_f32 v63, v63, v64, v65\n"
#define EXP8                                                                                                       \
    "v_exp_f32 v56, v56\nv_exp_f32 v57, v57\nv_exp_f32 v58, v58\nv_exp_f32 v59, v59\n"                             \
    "v_exp_f32 v60, v60\nv_exp_f32 v61, v61\nv_exp_f32 v62, v62\nv_exp_f32 v63, v63\n"

// v16..v23 matrix accumulator; v48..v55 A and B (FP16 1.0 pairs); v56..v63 FP32 1.0 (also sparse B and index, set by INIT2);
// v64..v67 constants; s40..s47 scalar counters; s38/s39 drain scratch.
#define INITC                                                                                                      \
    "v_mov_b32 v16, 0\nv_mov_b32 v17, 0\nv_mov_b32 v18, 0\nv_mov_b32 v19, 0\n"                                     \
    "v_mov_b32 v20, 0\nv_mov_b32 v21, 0\nv_mov_b32 v22, 0\nv_mov_b32 v23, 0\n"                                     \
    "v_mov_b32 v48, 0x3c003c00\nv_mov_b32 v49, 0x3c003c00\nv_mov_b32 v50, 0x3c003c00\nv_mov_b32 v51, 0x3c003c00\n"  \
    "v_mov_b32 v52, 0x38003800\nv_mov_b32 v53, 0x38003800\nv_mov_b32 v54, 0x38003800\nv_mov_b32 v55, 0x38003800\n"  \
    "v_mov_b32 v56, 1.0\nv_mov_b32 v57, 1.0\nv_mov_b32 v58, 1.0\nv_mov_b32 v59, 1.0\n"                             \
    "v_mov_b32 v60, 1.0\nv_mov_b32 v61, 1.0\nv_mov_b32 v62, 1.0\nv_mov_b32 v63, 1.0\n"                             \
    "v_mov_b32 v64, 0.999\nv_mov_b32 v65, 0.001\nv_mov_b32 v66, 0.998\nv_mov_b32 v67, 0.002\n"                     \
    "s_mov_b32 s40, 0\n"
// sparse form: B is v52..v59 (8 registers) and the index is v60 (0x44444444 = a valid 2:4 pattern for every group)
#define INIT2                                                                                                      \
    "v_mov_b32 v56, 0x38003800\nv_mov_b32 v57, 0x38003800\nv_mov_b32 v58, 0x38003800\nv_mov_b32 v59, 0x38003800\n"  \
    "v_mov_b32 v60, 0x44444444\n"
#define GET0 "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES_LO)\n"
#define GET1 "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES_LO)\n"
#define DR_MM "v_readfirstlane_b32 s38, v16\ns_mov_b32 s39, s38\n"
#define DR_V "v_readfirstlane_b32 s38, v63\ns_mov_b32 s39, s38\n"
#define NEXT_PASS                                                                                                  \
    "s_add_co_i32 %[outer], %[outer], -1\ns_cmp_lg_u32 %[outer], 0\ns_cbranch_scc1 3b\n"
#define CLOB                                                                                                       \
    "scc", "vcc", "memory", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v48", "v49", "v50", "v51",     \
        "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v64", "v65", "v66",    \
        "v67", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37",   \
        "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "s38", "s39", "s40"

// ---- E1: no inner loop, so the region holds exactly the k WMMAs and the tail
#define E1ASM(WK, TAIL)                                                                                            \
    asm volatile(INITC "s_mov_b32 %[outer], 2\n3:\n" GET0 WK TAIL GET1 DR_MM DR_V NEXT_PASS                        \
                 : [t0] "=&s"(t0), [t1] "=&s"(t1), [outer] "=&s"(outer)                                            \
                 : [la] "v"(la)                                                                                    \
                 : CLOB)
#define W0 ""
#define W1 MM_F16
#define W2 R2(MM_F16)
#define W3 R2(MM_F16) MM_F16
#define W4 R4(MM_F16)
#define W5 R4(MM_F16) MM_F16
#define W6 R4(MM_F16) R2(MM_F16)
#define W7 R4(MM_F16) R2(MM_F16) MM_F16
#define W8 R8(MM_F16)
#define W9 R8(MM_F16) MM_F16
#define W10 R8(MM_F16) R2(MM_F16)
#define W11 R8(MM_F16) R2(MM_F16) MM_F16
#define W12 R8(MM_F16) R4(MM_F16)
#define E1CASE(n, TAIL)                                                                                            \
    case n:                                                                                                        \
        E1ASM(W##n, TAIL);                                                                                         \
        break;
#define KSW(TAIL)                                                                                                  \
    E1CASE(0, TAIL) E1CASE(1, TAIL) E1CASE(2, TAIL) E1CASE(3, TAIL) E1CASE(4, TAIL) E1CASE(5, TAIL) E1CASE(6, TAIL) \
    E1CASE(7, TAIL) E1CASE(8, TAIL) E1CASE(9, TAIL) E1CASE(10, TAIL) E1CASE(11, TAIL) E1CASE(12, TAIL)
#define T_W ""
#define T_WC DR_MM
#define T_WF "v_fma_f32 v63, v64, v65, v66\n"
#define T_WFC "v_fma_f32 v63, v64, v65, v66\n" DR_V
#define T_WS "s_add_co_u32 s40, s40, 1\n"
#define T_WL "ds_load_b32 v62, %[la]\ns_wait_dscnt 0\n"
static const char * const E1_NAME[6] = {"W   (k WMMA, issue)", "WC  (k WMMA, completion)", "WF  (+FMA, issue)",
                                        "WFC (+FMA, completion)", "WS  (+s_add_co_u32)", "WL  (+ds_load+wait)"};

// ---- E2: a 64-op body in a loop of n iterations
#define E2ASM(PRE, OP)                                                                                             \
    asm volatile(INITC PRE "s_mov_b32 %[outer], 2\n3:\n" GET0 "s_mov_b32 %[cnt], %[n]\n2:\n" R16(R4(OP))            \
                 "s_add_co_i32 %[cnt], %[cnt], -1\ns_cmp_lg_u32 %[cnt], 0\ns_cbranch_scc1 2b\n" DR_MM GET1 NEXT_PASS \
                 : [t0] "=&s"(t0), [t1] "=&s"(t1), [cnt] "=&s"(cnt), [outer] "=&s"(outer)                          \
                 : [n] "s"(n)                                                                                      \
                 : CLOB)
#define OP_IU8 "v_wmma_i32_16x16x16_iu8 v[16:23], v[48:49], v[52:53], v[16:23]\n"
#define OP_IU4 "v_wmma_i32_16x16x32_iu4 v[16:23], v[48:49], v[52:53], v[16:23]\n"
#define OP_BF16 "v_wmma_f32_16x16x16_bf16 v[16:23], v[48:51], v[52:55], v[16:23]\n"
#define OP_SPARSE "v_swmmac_f32_16x16x32_f16 v[16:23], v[48:51], v[52:59], v60\n"
#define OP_FP8 "v_wmma_f32_16x16x16_fp8_fp8 v[16:23], v[48:49], v[52:53], v[16:23]\n"
static const char * const E2_NAME[6] = {"iu8 16x16x16", "iu4 16x16x32", "bf16 16x16x16", "swmmac f16 16x16x32 (sparse)",
                                        "f16 16x16x16 (reference)", "fp8 16x16x16 (reference)"};
static const double E2_WANT[6] = {NAN, NAN, NAN, NAN, 16.0, 8.0};

// ---- E3: roles. Bodies keep their own scalar loop counter where needed; every pass starts at an s_barrier.
#define E3ASM(BODY, DR, PRE)                                                                                       \
    asm volatile(INITC PRE "s_mov_b32 %[outer], 2\n3:\ns_barrier_signal -1\ns_barrier_wait -1\n" GET0 BODY DR GET1  \
                     NEXT_PASS                                                                                     \
                 : [t0] "=&s"(t0), [t1] "=&s"(t1), [cnt] "=&s"(cnt), [outer] "=&s"(outer)                          \
                 :                                                                                                 \
                 : CLOB)
// control: four independent accumulators, so no WMMA waits for the previous one's result
#define MI4                                                                                                        \
    "v_wmma_f32_16x16x16_f16 v[16:23], v[48:51], v[52:55], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[48:51], v[52:55], v[24:31]\n" \
    "v_wmma_f32_16x16x16_f16 v[32:39], v[48:51], v[52:55], v[32:39]\nv_wmma_f32_16x16x16_f16 v[40:47], v[48:51], v[52:55], v[40:47]\n"
#define ZERO_ACC                                                                                                   \
    "v_mov_b32 v24, 0\nv_mov_b32 v25, 0\nv_mov_b32 v26, 0\nv_mov_b32 v27, 0\nv_mov_b32 v28, 0\nv_mov_b32 v29, 0\n"    \
    "v_mov_b32 v30, 0\nv_mov_b32 v31, 0\nv_mov_b32 v32, 0\nv_mov_b32 v33, 0\nv_mov_b32 v34, 0\nv_mov_b32 v35, 0\n"    \
    "v_mov_b32 v36, 0\nv_mov_b32 v37, 0\nv_mov_b32 v38, 0\nv_mov_b32 v39, 0\nv_mov_b32 v40, 0\nv_mov_b32 v41, 0\n"    \
    "v_mov_b32 v42, 0\nv_mov_b32 v43, 0\nv_mov_b32 v44, 0\nv_mov_b32 v45, 0\nv_mov_b32 v46, 0\nv_mov_b32 v47, 0\n"
#define MM64I R16(MI4)
#define MM64 R16(MM_F16) R16(MM_F16) R16(MM_F16) R16(MM_F16)
#define MM32 R16(MM_F16) R16(MM_F16)
#define LOOP8(BLOCK) "s_mov_b32 %[cnt], 8\n4:\n" BLOCK "s_add_co_i32 %[cnt], %[cnt], -1\ns_cmp_lg_u32 %[cnt], 0\ns_cbranch_scc1 4b\n"
#define DR_BOTH DR_MM DR_V
enum E3Role { MMA64, MMA32, VFULL, VHALF, INTER, SEQ, MMA64I, INTERI, SEQI, NE3ROLE };
static const char * const E3ROLE_NAME[NE3ROLE] = {"mm64", "mm32", "v-full", "v-half", "interleaved", "sequential", "mm64-indep", "interleaved-indep", "sequential-indep"};

typedef float v8f __attribute__((ext_vector_type(8)));

struct Slot {
    int simd, rank;
    bool on;
    int role;
    uint32_t la;
};

// Writes out per wave (8 words): HW_ID1, rank, running, role, t0, t1. Returns the placement.
__device__ __forceinline__ Slot place(uint32_t * out, uint32_t * lbuf, int nact, uint32_t r_simd0, uint32_t r_simd1, int nroles) {
    __shared__ int slots[2];
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (threadIdx.x < 2) {
        slots[threadIdx.x] = 0;
    }
    if (threadIdx.x < 256) {
        lbuf[threadIdx.x] = threadIdx.x;
    }
    __syncthreads();
    uint32_t hw;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));
    const int simd = (hw >> 9) & 1;
    int rank = 0;
    if (lane == 0) {
        rank = atomicAdd(&slots[simd], 1);
    }
    rank = __builtin_amdgcn_readfirstlane(rank);
    __syncthreads();
    const int role = (int) (((simd ? r_simd1 : r_simd0) >> (4 * rank)) & 15);
    const bool on = rank < nact && role < nroles;
    if (lane == 0) {
        out[w * 8 + 0] = hw;
        out[w * 8 + 1] = rank;
        out[w * 8 + 2] = on;
        out[w * 8 + 3] = role;
    }
    return {simd, rank, on, role, (uint32_t) (uintptr_t) &lbuf[lane]};
}

#define SINK                                                                                                       \
    if (lane == 0) {                                                                                               \
        out[w * 8 + 4] = t0;                                                                                       \
        out[w * 8 + 5] = t1;                                                                                       \
    }

extern "C" __global__ __launch_bounds__(1024) void e1_k(uint32_t * out, uint32_t var, uint32_t k_, uint32_t, uint32_t) {
    __shared__ uint32_t lbuf[256];
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const Slot s = place(out, lbuf, 1, 0, 0, 1);
    if (!s.on) {
        return;
    }
    const uint32_t la = s.la;
    const int k = __builtin_amdgcn_readfirstlane(k_);
    uint32_t t0, t1, outer;
    switch (var) {
        case 0: switch (k) { KSW(T_W) } break;
        case 1: switch (k) { KSW(T_WC) } break;
        case 2: switch (k) { KSW(T_WF) } break;
        case 3: switch (k) { KSW(T_WFC) } break;
        case 4: switch (k) { KSW(T_WS) } break;
        case 5: switch (k) { KSW(T_WL) } break;
    }
    SINK
}

extern "C" __global__ __launch_bounds__(1024) void e2_k(uint32_t * out, uint32_t form, uint32_t n_, uint32_t, uint32_t) {
    __shared__ uint32_t lbuf[256];
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const Slot s = place(out, lbuf, 1, 0, 0, 1);
    if (!s.on) {
        return;
    }
    const int n = __builtin_amdgcn_readfirstlane(n_);
    uint32_t t0, t1, cnt, outer;
    switch (form) {
        case 0: E2ASM("", OP_IU8); break;
        case 1: E2ASM("", OP_IU4); break;
        case 2: E2ASM("", OP_BF16); break;
        case 3: E2ASM(INIT2, OP_SPARSE); break;
        case 4: E2ASM("", MM_F16); break;
        case 5: E2ASM("", OP_FP8); break;
    }
    SINK
}

// roles: nibble per rank (same for both SIMDs); prio: bit per rank for s_setprio 3; kind 0 = v_exp_f32, 1 = v_fma_f32
extern "C" __global__ __launch_bounds__(1024) void e3_k(uint32_t * out, uint32_t roles, uint32_t prio, uint32_t nact, uint32_t kind) {
    __shared__ uint32_t lbuf[256];
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const Slot s = place(out, lbuf, (int) nact, roles, roles, NE3ROLE);
    if (!s.on) {
        return;
    }
    if ((prio >> s.rank) & 1) {
        asm volatile("s_setprio 3");
    }
    uint32_t t0, t1, cnt, outer;
    switch (s.role + NE3ROLE * (int) kind) {
        case MMA64: E3ASM(MM64, DR_MM, ""); break;
        case MMA32: E3ASM(MM32, DR_MM, ""); break;
        case VFULL: E3ASM(R16(EXP8) R16(EXP8), DR_V, ""); break;
        case VHALF: E3ASM(R16(EXP8), DR_V, ""); break;
        case INTER: E3ASM(LOOP8(R8(MM_F16) R4(EXP8)), DR_BOTH, ""); break;
        case SEQ: E3ASM(MM64 R16(EXP8) R16(EXP8), DR_BOTH, ""); break;
        case MMA64I: E3ASM(MM64I, DR_MM, ZERO_ACC); break;
        case INTERI: E3ASM(LOOP8(R2(MI4) R4(EXP8)), DR_BOTH, ZERO_ACC); break;
        case SEQI: E3ASM(MM64I R16(EXP8) R16(EXP8), DR_BOTH, ZERO_ACC); break;
        case MMA64 + NE3ROLE: E3ASM(MM64, DR_MM, ""); break;
        case MMA32 + NE3ROLE: E3ASM(MM32, DR_MM, ""); break;
        case VFULL + NE3ROLE: E3ASM(R16(FMA8) R16(FMA8) R16(FMA8) R16(FMA8) R16(FMA8) R16(FMA8) R16(FMA8) R16(FMA8), DR_V, ""); break;
        case VHALF + NE3ROLE: E3ASM(R16(FMA8) R16(FMA8) R16(FMA8) R16(FMA8), DR_V, ""); break;
        case INTER + NE3ROLE: E3ASM(LOOP8(R8(MM_F16) R16(FMA8)), DR_BOTH, ""); break;
        case SEQ + NE3ROLE: E3ASM(MM64 R16(FMA8) R16(FMA8) R16(FMA8) R16(FMA8) R16(FMA8) R16(FMA8) R16(FMA8) R16(FMA8), DR_BOTH, ""); break;
    }
    SINK
}

// ---------------------------------------------------------------------------------------------------------------------
struct Wave {
    int simd, rank, role;
    uint32_t t0, t1;
};

static uint32_t * dout;

static std::vector<Wave> launch(void (*kern)(uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t), uint32_t a, uint32_t b,
                                uint32_t c, uint32_t d, int groups = 1) {
    CHECK(hipMemset(dout, 0, 1024 * 4));
    hipLaunchKernelGGL(kern, dim3(groups), dim3(1024), 0, 0, dout, a, b, c, d);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    std::vector<uint32_t> o(1024);
    CHECK(hipMemcpy(o.data(), dout, 1024 * 4, hipMemcpyDeviceToHost));
    std::vector<Wave> ws;
    for (int w = 0; w < 32; ++w) {
        if (o[w * 8 + 2]) {
            ws.push_back({(int) ((o[w * 8] >> 9) & 1), (int) o[w * 8 + 1], (int) o[w * 8 + 3], o[w * 8 + 4], o[w * 8 + 5]});
        }
    }
    return ws;
}

static double med(std::vector<double> v) {
    if (v.empty()) {
        return NAN;
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static const int LAUNCHES = 15;

// median cycles over launches and SIMDs of one wave per SIMD (E1, E2)
static double one_wave(void (*kern)(uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t), uint32_t a, uint32_t b) {
    std::vector<double> v;
    for (int l = 0; l < LAUNCHES; ++l) {
        for (const Wave & w : launch(kern, a, b, 0, 0)) {
            v.push_back((double) (uint32_t) (w.t1 - w.t0));
        }
    }
    return med(v);
}

struct Arr {
    const char * name;
    int n;
    int role[4];
    uint32_t prio;
};

// total SIMD cycles: last end minus first start per SIMD, median over launches and SIMDs
static double total_cycles(const Arr & a, uint32_t kind, std::vector<double> * per_rank = nullptr) {
    uint32_t roles = 0;
    for (int i = 0; i < a.n; ++i) {
        roles |= (uint32_t) a.role[i] << (4 * i);
    }
    std::vector<double> tot;
    std::vector<std::vector<double>> pr(4);
    for (int l = 0; l < LAUNCHES; ++l) {
        const std::vector<Wave> ws = launch(e3_k, roles, a.prio, (uint32_t) a.n, kind);
        for (int s = 0; s < 2; ++s) {
            const Wave * first = nullptr;
            for (const Wave & w : ws) {
                if (w.simd == s && (!first || (int32_t) (w.t0 - first->t0) < 0)) {
                    first = &w;
                }
            }
            if (!first) {
                continue;
            }
            double end = 0;
            int cnt = 0;
            for (const Wave & w : ws) {
                if (w.simd == s) {
                    end = std::max(end, (double) (int32_t) (w.t1 - first->t0));
                    pr[w.rank].push_back((double) (uint32_t) (w.t1 - w.t0));
                    ++cnt;
                }
            }
            if (cnt == a.n) {
                tot.push_back(end);
            }
        }
    }
    if (per_rank) {
        for (int i = 0; i < a.n; ++i) {
            per_rank->push_back(med(pr[i]));
        }
    }
    return med(tot);
}

static const Arr ARRS[] = {
    {"a  one wave, blocks of 8 WMMA + 1/8 of the VALU work", 1, {INTER}, 0},
    {"b  one wave, all WMMA then all VALU", 1, {SEQ}, 0},
    {"c1 two waves: matrix older (rank 0), VALU younger", 2, {MMA64, VFULL}, 0},
    {"c2 two waves: VALU older, matrix younger with s_setprio 3", 2, {VFULL, MMA64}, 2},
    {"c3 two waves: matrix older with s_setprio 3, VALU younger", 2, {MMA64, VFULL}, 1},
    {"d  two waves: VALU older, matrix younger (no priority)", 2, {VFULL, MMA64}, 0},
    {"i1 CONTROL one wave, blocks, independent accumulators", 1, {INTERI}, 0},
    {"i2 CONTROL one wave, sequential, independent accumulators", 1, {SEQI}, 0},
    {"i3 CONTROL two waves, matrix (independent) older, VALU younger", 2, {MMA64I, VFULL}, 0},
    {"i4 CONTROL two waves, VALU older, matrix (independent) younger", 2, {VFULL, MMA64I}, 0},
    {"e1 four waves: M V M V (halves of each)", 4, {MMA32, VHALF, MMA32, VHALF}, 0},
    {"e2 four waves: M M V V", 4, {MMA32, MMA32, VHALF, VHALF}, 0},
    {"e3 four waves: V V M M", 4, {VHALF, VHALF, MMA32, MMA32}, 0},
    {"e4 four waves: M V M V, matrix waves s_setprio 3", 4, {MMA32, VHALF, MMA32, VHALF}, 5},
};
static const int NARR = (int) (sizeof ARRS / sizeof ARRS[0]);

int main(int argc, char ** argv) {
    bool brk = false, run1 = false, run2 = false, run3 = false, any = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        brk = brk || a == "--break";
        run1 = run1 || a == "--e1";
        run2 = run2 || a == "--e2";
        run3 = run3 || a == "--e3";
    }
    any = run1 || run2 || run3;
    if (!any) {
        run1 = run2 = run3 = true;
    }
    const hipDeviceProp_t prop = require_arch();
    std::printf("device %s (%s)%s\n", prop.name, prop.gcnArchName, brk ? ", BREAK" : "");
    CHECK(hipMalloc(&dout, 1024 * 4));
    for (int i = 1; i + 2 < argc; ++i) {
        if (std::string(argv[i]) == "--trace") {
            const std::string e = argv[i + 1];
            const uint32_t a = (uint32_t) std::atoi(argv[i + 2]);
            const uint32_t b = i + 3 < argc ? (uint32_t) std::atoi(argv[i + 3]) : 4;
            const int g = 2 * prop.multiProcessorCount;
            if (e == "e1") {
                launch(e1_k, a, b, 0, 0, g);
            } else if (e == "e2") {
                launch(e2_k, a, b, 0, 0, g);
            } else {
                const Arr & ar = ARRS[a];
                uint32_t roles = 0;
                for (int j = 0; j < ar.n; ++j) {
                    roles |= (uint32_t) ar.role[j] << (4 * j);
                }
                launch(e3_k, roles, ar.prio, (uint32_t) ar.n, i + 3 < argc ? 1u : 0u, g);
            }
            std::printf("RESULT trace %s %u %u done\n", e.c_str(), a, b);
            return 0;
        }
    }
    bool ok = true;
    std::string text;
    auto near = [](double v, double want, double tol) { return std::abs(v - want) < tol; };
    if (run1) {
        // table[var][k]
        static double t[6][13];
        for (int var = 0; var < 6; ++var) {
            for (int k = 0; k <= 12; ++k) {
                t[var][k] = one_wave(e1_k, (uint32_t) var, (uint32_t) k);
            }
        }
        std::printf("RESULT E1 cycles from the counter read before the k WMMAs to the one after the tail (median of %d launches x 2 SIMDs)\n",
                    LAUNCHES);
        std::printf("RESULT E1 %3s", "k");
        for (int var = 0; var < 6; ++var) {
            std::printf(" | %-24s", E1_NAME[var]);
        }
        std::printf("\n");
        for (int k = 0; k <= 12; ++k) {
            std::printf("RESULT E1 %3d", k);
            for (int var = 0; var < 6; ++var) {
                std::printf(" | %24.0f", t[var][k]);
            }
            std::printf("\n");
        }
        const double slope = (t[1][12] - t[1][4]) / 8.0;
        const double want = brk ? 8.0 : 16.0;
        const bool good = near(slope, want, 0.6);
        ok = ok && good;
        char buf[160];
        std::snprintf(buf, sizeof buf, "E1 WMMA chain slope %.2f cycles per WMMA (want %.1f)%s; ", slope, want, good ? "" : " NOT as expected");
        text += buf;
        for (int k : {4, 10}) {
            std::printf("RESULT E1 hypothesis k=%d: FMA completion minus chain completion %.0f (queue model: about 0); FMA issue minus WMMA issue %.0f; "
                        "s_add_co_u32 minus WMMA issue %.0f; ds_load+wait minus WMMA issue %.0f (queue model: about 0 for the last two)\n",
                        k, t[3][k] - t[1][k], t[2][k] - t[0][k], t[4][k] - t[0][k], t[5][k] - t[0][k]);
        }
    }
    if (run2) {
        double c1[6];
        for (int f = 0; f < 6; ++f) {
            const double a1 = one_wave(e2_k, (uint32_t) f, 1), a4 = one_wave(e2_k, (uint32_t) f, 4);
            c1[f] = (a4 - a1) / 192.0;
            std::printf("RESULT E2 %-30s region(64 ops) %.0f region(256 ops) %.0f cycles/op by slope %.3f\n", E2_NAME[f], a1, a4, c1[f]);
            if (!std::isnan(E2_WANT[f])) {
                const double w = brk && f == 4 ? 8.0 : E2_WANT[f];
                const bool good = near(c1[f], w, 0.1 * w);
                ok = ok && good;
                char buf[160];
                std::snprintf(buf, sizeof buf, "E2 %s %.2f (want %.1f)%s; ", f == 4 ? "f16" : "fp8", c1[f], w, good ? "" : " NOT as expected");
                text += buf;
            }
        }
    }
    if (run3) {
        for (uint32_t kind = 0; kind < 2; ++kind) {
            const char * vn = kind ? "1024 v_fma_f32" : "256 v_exp_f32";
            const Arr mm = {"alone matrix", 1, {MMA64}, 0}, vv = {"alone VALU", 1, {VFULL}, 0};
            const double am = total_cycles(mm, kind), av = total_cycles(vv, kind);
            std::printf("RESULT E3 [64 FP16 WMMA + %s per SIMD] alone: WMMA %.0f, VALU %.0f; ideal sum %.0f, ideal full overlap %.0f\n", vn, am, av,
                        am + av, std::max(am, av));
            if (kind == 0) {
                const bool good = near(am, 1024.0, 60.0);
                ok = ok && good;
                char buf[128];
                std::snprintf(buf, sizeof buf, "E3 64 WMMA alone %.0f (want 1024)%s; ", am, good ? "" : " NOT as expected");
                text += buf;
            }
            for (int i = 0; i < NARR; ++i) {
                if (kind == 1 && std::strstr(ARRS[i].name, "CONTROL")) {
                    continue;  // the independent-accumulator roles exist for the exp kind only
                }
                std::vector<double> pr;
                const double tc = total_cycles(ARRS[i], kind, &pr);
                std::string per;
                for (double x : pr) {
                    char b[32];
                    std::snprintf(b, sizeof b, " %.0f", x);
                    per += b;
                }
                std::printf("RESULT E3 [%s] %-62s total %6.0f  (vs sum %+5.0f, vs overlap %+5.0f)  per-wave regions:%s\n", vn, ARRS[i].name, tc,
                            tc - (am + av), tc - std::max(am, av), per.c_str());
            }
        }
    }
    std::printf("VERDICT coissue_more: %s %s%s\n", ok ? "PASS" : "FAIL", text.c_str(), brk ? " (broken on purpose)" : "");
    return ok ? 0 : 1;
}
