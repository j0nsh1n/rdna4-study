// Follow-up to coissue_more.hip (same placement, same timed-region style; see that file's header).
//   F1 why a same-wave ds_load_b32 waited for the whole WMMA chain: after k = 0, 4 or 10 chained FP16 WMMAs, one of
//      ds_load_b32, ds_store_b32, ds_load_addtid_b32 (no VGPR address), global_load_b32 (SGPR base + VGPR offset),
//      global_load_b32 (64-bit VGPR address), s_load_b32, buffer_load_b32, or an independent v_fma_f32 as the control,
//      then its wait, then the counter. The counter cannot show the issue time (s_getreg waits for the vector pipe,
//      see RESULTS.md), so the issue time of each tail instruction comes from the thread trace: --trace f1 <variant> <k>.
//   F2 attention-like split: 64 FP16 WMMAs + 256 v_exp_f32, matrix wave and exp wave on the same SIMD or on the two SIMDs of
//      one CU, plain (no data passed) or with a handoff: the matrix wave writes its 16x16 FP32 tile (8 registers per lane) to
//      LDS and bumps an LDS flag after every 8 WMMAs; the exp wave spins on the flag (s_sleep 1), reads the tile, adds it to
//      its data and does 32 exps. SHADER_CYCLES of the two SIMDs are not comparable, so both waves start at an s_barrier
//      inside the asm and the total is the longer of the two waves' own regions (barrier skew is a few cycles).
// Usage: coissue_more2 [--break] [--f1] [--f2];  coissue_more2 --trace f1 <variant 0..7> <k>;  coissue_more2 --trace f2 <config>
// Known answers judged (exit 1 on FAIL): one wave of 64 FP16 WMMAs alone takes 1056 +-60 cycles and 256 exps 1058 +-80
// (E3 alone numbers). --break expects the WMMA alone time to be 528, so the verdict must FAIL.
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
    "s_mov_b32 s40, 0\ns_mov_b32 s43, 0\ns_mov_b32 s42, 0\n"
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
        "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "s38", "s39", "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47"


// ---- F1
#define F1INIT                                                                                                     \
    "v_mov_b32 v72, 1.0\nv_mov_b32 v74, 0\ns_mov_b32 s44, %[glo]\ns_and_b32 s45, %[ghi], 0xffff\n"                 \
    "s_mov_b32 s46, 0x1000\ns_mov_b32 s47, 0x20000\n"
#define F1ASM(WK, TAIL)                                                                                            \
    asm volatile(INITC F1INIT "s_mov_b32 %[outer], 2\n3:\n" GET0 WK TAIL GET1 DR_MM NEXT_PASS                      \
                 : [t0] "=&s"(t0), [t1] "=&s"(t1), [outer] "=&s"(outer)                                            \
                 : [la] "v"(la), [pa] "v"(pa), [gp] "s"(gp), [glo] "s"(glo), [ghi] "s"(ghi)                        \
                 : CLOB)
#define W0 ""
#define W4 R4(MM_F16)
#define W10 R8(MM_F16) R2(MM_F16)
#define F1CASE(n, TAIL)                                                                                            \
    case n:                                                                                                        \
        F1ASM(W##n, TAIL);                                                                                         \
        break;
#define KSW3(TAIL) F1CASE(0, TAIL) F1CASE(4, TAIL) F1CASE(10, TAIL)
#define T_DSL "ds_load_b32 v70, %[la]\ns_wait_dscnt 0\n"
#define T_DSS "ds_store_b32 %[la], v72\ns_wait_dscnt 0\n"
#define T_DST "ds_load_addtid_b32 v70\ns_wait_dscnt 0\n"
#define T_GSA "global_load_b32 v70, v74, %[gp]\ns_wait_loadcnt 0\n"
#define T_GVA "global_load_b32 v70, %[pa], off\ns_wait_loadcnt 0\n"
#define T_SLD "s_load_b32 s41, %[gp], 0\ns_wait_kmcnt 0\n"
#define T_BUF "buffer_load_b32 v70, v74, s[44:47], null offen\ns_wait_loadcnt 0\n"
#define T_FMA "v_fma_f32 v63, v64, v65, v66\n"
static const char * const F1_NAME[8] = {"ds_load_b32", "ds_store_b32", "ds_load_addtid_b32", "global_load saddr+voff", "global_load 64-bit vaddr",
                                        "s_load_b32", "buffer_load_b32 offen", "v_fma_f32 (control)"};

// ---- F2 roles
#define F2ASM(BODY, DR)                                                                                            \
    asm volatile(INITC "s_mov_b32 %[outer], 2\n3:\ns_barrier_signal -1\ns_barrier_wait -1\n" GET0 BODY DR GET1      \
                     NEXT_PASS                                                                                     \
                 : [t0] "=&s"(t0), [t1] "=&s"(t1), [cnt] "=&s"(cnt), [outer] "=&s"(outer)                          \
                 : [la] "v"(la), [fa] "v"(fa)                                                                      \
                 : CLOB)
#define MM64 R16(MM_F16) R16(MM_F16) R16(MM_F16) R16(MM_F16)
#define LOOPN(N, BLOCK) "s_mov_b32 %[cnt], " N "\n4:\n" BLOCK "s_add_co_i32 %[cnt], %[cnt], -1\ns_cmp_lg_u32 %[cnt], 0\ns_cbranch_scc1 4b\n"
#define MX_TAIL                                                                                                    \
    "ds_store_b128 %[la], v[16:19]\nds_store_b128 %[la], v[20:23] offset:16\ns_wait_dscnt 0\n"           \
               "s_add_co_u32 s40, s40, 1\nv_mov_b32 v76, s40\nds_store_b32 %[fa], v76\ns_wait_dscnt 0\n"
#define MX_BLOCK R8(MM_F16) MX_TAIL
#define MX_BLOCK4 R16(MM_F16) MX_TAIL
#define EX_HEAD                                                                                                   \
    "s_add_co_u32 s43, s43, 1\n5:\nds_load_b32 v77, %[fa]\ns_wait_dscnt 0\nv_readfirstlane_b32 s41, v77\n"          \
    "s_cmp_ge_u32 s41, s43\ns_cbranch_scc1 6f\ns_sleep 1\ns_branch 5b\n6:\n"                                       \
    "ds_load_b128 v[68:71], %[la]\nds_load_b128 v[72:75], %[la] offset:16\ns_wait_dscnt 0\nv_add_f32 v56, v56, v68\n"
#define EX_BLOCK EX_HEAD R4(EXP8)
#define EX_BLOCK4 EX_HEAD R8(EXP8)
enum F2Role { MXP, EXP, MXH, EXH, MXH4, EXH4, NF2ROLE };
static const char * const F2ROLE_NAME[NF2ROLE] = {"matrix-plain", "exp-plain", "matrix-handoff", "exp-handoff", "matrix-handoff-16", "exp-handoff-16"};

struct Slot {
    int simd, rank;
    bool on;
    int role;
    uint32_t la;
};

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

extern "C" __global__ __launch_bounds__(1024) void f1_k(uint32_t * out, const uint32_t * gbuf, uint32_t var, uint32_t k_, uint32_t, uint32_t) {
    __shared__ uint32_t lbuf[256];
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const Slot s = place(out, lbuf, 1, 0, 0, 1);
    if (!s.on) {
        return;
    }
    const uint32_t la = s.la;
    const uint64_t pa = (uint64_t) (uintptr_t) gbuf + 4u * lane;
    const uint32_t glo = (uint32_t) (uintptr_t) gbuf, ghi = (uint32_t) ((uintptr_t) gbuf >> 32);
    const uint32_t * gp = gbuf;
    const int k = __builtin_amdgcn_readfirstlane(k_);
    uint32_t t0, t1, outer;
    switch (var) {
        case 0: switch (k) { KSW3(T_DSL) } break;
        case 1: switch (k) { KSW3(T_DSS) } break;
        case 2: switch (k) { KSW3(T_DST) } break;
        case 3: switch (k) { KSW3(T_GSA) } break;
        case 4: switch (k) { KSW3(T_GVA) } break;
        case 5: switch (k) { KSW3(T_SLD) } break;
        case 6: switch (k) { KSW3(T_BUF) } break;
        case 7: switch (k) { KSW3(T_FMA) } break;
    }
    SINK
}

// roles: nibble per rank for SIMD 0 and SIMD 1; cross = 1 puts every pair on one shared tile and flag (the waves are on
// different SIMDs); cross = 0 gives each SIMD its own
extern "C" __global__ __launch_bounds__(1024) void f2_k(uint32_t * out, const uint32_t * gbuf, uint32_t r0, uint32_t r1, uint32_t nact, uint32_t cross) {
    __shared__ uint32_t lbuf[256];
    __shared__ uint32_t tile[2 * 272];
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int i = threadIdx.x; i < 2 * 272; i += 1024) {
        tile[i] = 0;
    }
    const Slot s = place(out, lbuf, (int) nact, r0, r1, NF2ROLE);
    if (!s.on) {
        return;
    }
    const int base = cross ? 0 : s.simd * 272;
    const uint32_t la = (uint32_t) (uintptr_t) &tile[base + lane * 8];
    const uint32_t fa = (uint32_t) (uintptr_t) &tile[base + 256];
    uint32_t t0, t1, cnt, outer;
    switch (s.role) {
        case MXP: F2ASM(MM64, DR_MM); break;
        case EXP: F2ASM(R16(EXP8) R16(EXP8), DR_V); break;
        case MXH: F2ASM(LOOPN("8", MX_BLOCK), DR_MM); break;
        case MXH4: F2ASM(LOOPN("4", MX_BLOCK4), DR_MM); break;
        case EXH4: F2ASM(LOOPN("4", EX_BLOCK4), DR_V); break;
        case EXH: F2ASM(LOOPN("8", EX_BLOCK), DR_V); break;
    }
    SINK
}

struct Wave {
    int simd, rank, role;
    uint32_t t0, t1;
};
static uint32_t * dout;
static uint32_t * gbuf;

template <class K>
static std::vector<Wave> launch(K kern, uint32_t a, uint32_t b, uint32_t c, uint32_t d, int groups = 1, bool f2 = false) {
    CHECK(hipMemset(dout, 0, 1024 * 4));
    (void) f2;
    hipLaunchKernelGGL(kern, dim3(groups), dim3(1024), 0, 0, dout, gbuf, a, b, c, d);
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

struct Cfg {
    const char * name;
    uint32_t r0, r1, nact, cross;
    int waves;  // waves expected in total
};
static const Cfg CFGS[] = {
    {"alone: matrix wave only", MXP, MXP, 1, 0, 2},
    {"alone: exp wave only", EXP, EXP, 1, 0, 2},
    {"s1 same SIMD, plain, matrix older (E3 c1)", MXP | EXP << 4, MXP | EXP << 4, 2, 0, 4},
    {"s2 same SIMD, handoff, matrix older", MXH | EXH << 4, MXH | EXH << 4, 2, 0, 4},
    {"s3 same SIMD, handoff, exp older", EXH | MXH << 4, EXH | MXH << 4, 2, 0, 4},
    {"x1 cross SIMD, plain: matrix on SIMD 0, exp on SIMD 1", MXP, EXP, 1, 1, 2},
    {"x2 cross SIMD, handoff: matrix on SIMD 0, exp on SIMD 1", MXH, EXH, 1, 1, 2},
    {"x3 cross SIMD, handoff: exp on SIMD 0, matrix on SIMD 1", EXH, MXH, 1, 1, 2},
    {"s4 same SIMD, handoff every 16 WMMAs, matrix older", MXH4 | EXH4 << 4, MXH4 | EXH4 << 4, 2, 0, 4},
    {"x4 cross SIMD, handoff every 16 WMMAs (4 handoffs)", MXH4, EXH4, 1, 1, 2},
};
static const int NCFG = (int) (sizeof CFGS / sizeof CFGS[0]);

// total = the longest wave region of the launch (all waves leave the same barrier); for cross = 0 each SIMD's pair is one sample
static double f2_total(const Cfg & c, std::string * per) {
    std::vector<double> tot;
    std::vector<std::vector<double>> pr(4);
    for (int l = 0; l < LAUNCHES; ++l) {
        const std::vector<Wave> ws = launch(f2_k, c.r0, c.r1, c.nact, c.cross, 1, true);
        if ((int) ws.size() != c.waves) {
            continue;
        }
        for (int s = 0; s < (c.cross ? 1 : 2); ++s) {
            double mx = 0;
            for (const Wave & w : ws) {
                if (c.cross || w.simd == s) {
                    mx = std::max(mx, (double) (uint32_t) (w.t1 - w.t0));
                }
            }
            tot.push_back(mx);
        }
        for (const Wave & w : ws) {
            pr[(w.simd * 2 + w.rank) & 3].push_back((double) (uint32_t) (w.t1 - w.t0));
        }
    }
    if (per) {
        for (int i = 0; i < 4; ++i) {
            if (!pr[i].empty()) {
                char b[48];
                std::snprintf(b, sizeof b, " [simd%d rank%d] %.0f", i / 2, i % 2, med(pr[i]));
                *per += b;
            }
        }
    }
    return med(tot);
}

int main(int argc, char ** argv) {
    bool brk = false, r1 = false, r2 = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        brk = brk || a == "--break";
        r1 = r1 || a == "--f1";
        r2 = r2 || a == "--f2";
    }
    if (!r1 && !r2) {
        r1 = r2 = true;
    }
    const hipDeviceProp_t prop = require_arch();
    std::printf("device %s (%s)%s\n", prop.name, prop.gcnArchName, brk ? ", BREAK" : "");
    CHECK(hipMalloc(&dout, 1024 * 4));
    CHECK(hipMalloc(&gbuf, 4096));
    CHECK(hipMemset(gbuf, 0, 4096));
    for (int i = 1; i + 2 < argc; ++i) {
        if (std::string(argv[i]) == "--trace") {
            const std::string e = argv[i + 1];
            const uint32_t a = (uint32_t) std::atoi(argv[i + 2]);
            const uint32_t b = i + 3 < argc ? (uint32_t) std::atoi(argv[i + 3]) : 4;
            const int g = 2 * prop.multiProcessorCount;
            if (e == "f1") {
                launch(f1_k, a, b, 0, 0, g);
            } else {
                const Cfg & c = CFGS[a];
                launch(f2_k, c.r0, c.r1, c.nact, c.cross, g, true);
            }
            std::printf("RESULT trace %s %u %u done\n", e.c_str(), a, b);
            return 0;
        }
    }
    bool ok = true;
    std::string text;
    auto near = [](double v, double want, double tol) { return std::abs(v - want) < tol; };
    if (r1) {
        std::printf("RESULT F1 counter cycles (read before the k WMMAs to the read after the tail and its wait; the getreg waits for the vector pipe, so this is a completion time)\n");
        std::printf("RESULT F1 %-26s | %8s %8s %8s\n", "tail", "k=0", "k=4", "k=10");
        for (int v = 0; v < 8; ++v) {
            double r[3];
            int j = 0;
            for (int k : {0, 4, 10}) {
                std::vector<double> vals;
                for (int l = 0; l < LAUNCHES; ++l) {
                    for (const Wave & w : launch(f1_k, (uint32_t) v, (uint32_t) k, 0, 0)) {
                        vals.push_back((double) (uint32_t) (w.t1 - w.t0));
                    }
                }
                r[j++] = med(vals);
            }
            std::printf("RESULT F1 %-26s | %8.0f %8.0f %8.0f\n", F1_NAME[v], r[0], r[1], r[2]);
        }
    }
    if (r2) {
        double alone[2] = {0, 0};
        for (int i = 0; i < NCFG; ++i) {
            std::string per;
            const double t = f2_total(CFGS[i], &per);
            std::printf("RESULT F2 %-60s total %6.0f  regions:%s\n", CFGS[i].name, t, per.c_str());
            if (i < 2) {
                alone[i] = t;
            }
        }
        const double wm = brk ? 528.0 : 1056.0;
        const bool g1 = near(alone[0], wm, 0.06 * wm), g2 = near(alone[1], 1058.0, 80.0);
        ok = ok && g1 && g2;
        char buf[160];
        std::snprintf(buf, sizeof buf, "F2 alone matrix %.0f (want %.0f)%s; alone exp %.0f (want 1058)%s; ", alone[0], wm, g1 ? "" : " NOT as expected", alone[1],
                      g2 ? "" : " NOT as expected");
        text += buf;
    }
    std::printf("VERDICT coissue_more2: %s %s%s\n", ok ? "PASS" : "FAIL", text.c_str(), brk ? " (broken on purpose)" : "");
    return ok ? 0 : 1;
}
