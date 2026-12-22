// Coissue follow-up (N3, N5, N2, N4): why does an older transcendental stream leave queue slots that a younger FMA wave
// uses, but not a younger WMMA wave; does a burst-throttled matrix wave let FMAs in; what does s_setprio change; are the
// 17.09 and 30 cycle figures loop-control artifacts. Same placement and timing as coissue_pair.hip (one 1024-thread
// group built with -mcumode, two running waves per SIMD by rank, rank 0 = older; one asm statement per timed region,
// SHADER_CYCLES_LO). s_getreg SHADER_CYCLES waits for the wave's vector pipe to drain (build/coissue2/RESULTS.md), so
// the counters give completion times; issue times come from rocprofv3 thread traces (--one).
//
// Roles are 8 bits each in r_simd0 / r_simd1 (rank 0 in the low byte). "ops" below = timed units per loop iteration.
// Usage: coissue_trans [--break] [n3|n5|n2|n4 ...]       counters; no section name = all
//        coissue_trans --one <role rank 0> <role rank 1> [iterations [iterations of rank 1]]   one launch, two groups per CU, for a trace
// Loop roles pay a cold start of about 3,000 cycles in their first iteration (instruction fetch; --scan shows it), so
// regions are sized to about 64,000 cycles to keep it near 5 percent. The loop-free roles do not show it.
// Known answers judged (exit 1 on FAIL): FP16 WMMA alone 16.0, loop-free FMA alone 1.0 to 1.25 (1.009 in one build, 1.177 after roles were added: code placement changes its cold fetch), looped FMA below 1.4 (cold start), v_exp_f32 4.0; FP16 WMMA older
// + FMA younger share below 0.15; other-SIMD FMA share above 0.85. --break expects the same-SIMD share above 0.85, so
// the verdict must FAIL.
#include "../harness.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#define R4(x) x x x x
#define R8(x) R4(x) R4(x)
#define R16(x) R4(R4(x))
#define MM_F16 "v_wmma_f32_16x16x16_f16 v[16:23], v[48:51], v[52:55], v[16:23]\n"
#define FMA8                                                                                                       \
    "v_fma_f32 v56, v56, v64, v65\nv_fma_f32 v57, v57, v64, v65\nv_fma_f32 v58, v58, v64, v65\n"                   \
    "v_fma_f32 v59, v59, v64, v65\nv_fma_f32 v60, v60, v64, v65\nv_fma_f32 v61, v61, v64, v65\n"                   \
    "v_fma_f32 v62, v62, v64, v65\nv_fma_f32 v63, v63, v64, v65\n"
#define UN8(OP)                                                                                                    \
    OP " v56, v56\n" OP " v57, v57\n" OP " v58, v58\n" OP " v59, v59\n" OP " v60, v60\n" OP " v61, v61\n"          \
    OP " v62, v62\n" OP " v63, v63\n"
#define E_(r) "v_exp_f32 v" #r ", v" #r "\n"
#define F_(r) "v_fma_f32 v" #r ", v" #r ", v64, v65\n"
// 8 groups of 1 exp + 3 FMAs on 16 rotating FMA registers (an FMA register is reused 16 FMAs later)
#define MIX8                                                                                                       \
    E_(56) F_(68) F_(69) F_(70) E_(57) F_(71) F_(72) F_(73) E_(58) F_(74) F_(75) F_(76) E_(59) F_(77) F_(78) F_(79) \
    E_(60) F_(80) F_(81) F_(82) E_(61) F_(83) F_(68) F_(69) E_(62) F_(70) F_(71) F_(72) E_(63) F_(73) F_(74) F_(75)
// 2 groups of 4 independent FMAs, each followed by s_nop 3 (4 idle wave cycles): free slots without a transcendental
#define FMANOP8 F_(56) F_(57) F_(58) F_(59) "s_nop 3\n" F_(60) F_(61) F_(62) F_(63) "s_nop 3\n"
// 4 independent FMAs then s_nop K (K+1 idle wave cycles); two groups per use
#define FG(K) F_(56) F_(57) F_(58) F_(59) "s_nop " #K "\n" F_(60) F_(61) F_(62) F_(63) "s_nop " #K "\n"
// 8 v_exp_f32 each followed by s_nop K
#define EG(K) E_(56) "s_nop " #K "\n" E_(57) "s_nop " #K "\n" E_(58) "s_nop " #K "\n" E_(59) "s_nop " #K "\n" \
              E_(60) "s_nop " #K "\n" E_(61) "s_nop " #K "\n" E_(62) "s_nop " #K "\n" E_(63) "s_nop " #K "\n"
#define SALU8                                                                                                      \
    "s_add_co_u32 s40, s40, 1\ns_add_co_u32 s41, s41, 1\ns_add_co_u32 s42, s42, 1\ns_add_co_u32 s43, s43, 1\n"     \
    "s_add_co_u32 s44, s44, 1\ns_add_co_u32 s45, s45, 1\ns_add_co_u32 s46, s46, 1\ns_add_co_u32 s47, s47, 1\n"
#define WM1 MM_F16
#define WM2 WM1 WM1
#define WM4 WM2 WM2
#define WM7 WM4 WM2 WM1
#define WM8 WM4 WM4
#define WM9 WM8 WM1
#define TAIL_LDS "ds_load_b32 v68, %[la]\ns_wait_dscnt 0\n"
#define TAIL_NOP "s_nop 15\n"
#define BURST(WM, TAIL) R16(WM TAIL)

// N6: same-wave loads after WMMAs. Accumulator sets: chained v[16:23]; four independent v[16:23] v[24:31] v[32:39] v[40:47].
#define MI(A, B) "v_wmma_f32_16x16x16_f16 v[" #A ":" #B "], v[48:51], v[52:55], v[" #A ":" #B "]\n"
#define MX(A, B, P, Q, R, S) "v_wmma_f32_16x16x16_f16 v[" #A ":" #B "], v[" #P ":" #Q "], v[" #R ":" #S "], v[" #A ":" #B "]\n"
#define WI4 MI(16, 23) MI(24, 31) MI(32, 39) MI(40, 47)
#define WX4 MX(16, 23, 48, 51, 52, 55) MX(24, 31, 84, 87, 88, 91) MX(32, 39, 48, 51, 52, 55) MX(40, 47, 84, 87, 88, 91)
#define LD_DS "ds_load_b32 v68, %[la]\ns_wait_dscnt 0\n"
#define LD_GL "global_load_b32 v68, %[vo], %[gp]\ns_wait_loadcnt 0\n"
#define LD_DSF "ds_load_b32 v91, %[la]\ns_wait_dscnt 0\n"
#define LD_GLF "global_load_b32 v91, %[vo], %[gp]\ns_wait_loadcnt 0\n"
// vendor pattern: WMMA, load, WMMA, load ... on four independent accumulators, one wait at the end
#define VP_DS MI(16, 23) "ds_load_b32 v68, %[la]\n" MI(24, 31) "ds_load_b32 v69, %[la]\n" MI(32, 39) "ds_load_b32 v70, %[la]\n" \
              MI(40, 47) "ds_load_b32 v71, %[la]\n" MI(16, 23) "ds_load_b32 v72, %[la]\n" MI(24, 31) "ds_load_b32 v73, %[la]\n" \
              MI(32, 39) "ds_load_b32 v74, %[la]\n" MI(40, 47) "ds_load_b32 v75, %[la]\n" "s_wait_dscnt 0\n"
#define VP_GL MI(16, 23) "global_load_b32 v68, %[vo], %[gp]\n" MI(24, 31) "global_load_b32 v69, %[vo], %[gp]\n" \
              MI(32, 39) "global_load_b32 v70, %[vo], %[gp]\n" MI(40, 47) "global_load_b32 v71, %[vo], %[gp]\n" \
              MI(16, 23) "global_load_b32 v72, %[vo], %[gp]\n" MI(24, 31) "global_load_b32 v73, %[vo], %[gp]\n" \
              MI(32, 39) "global_load_b32 v74, %[vo], %[gp]\n" MI(40, 47) "global_load_b32 v75, %[vo], %[gp]\n" "s_wait_loadcnt 0\n"
// N6 register tests: vendor-style WMMA, load, WMMA, load on four accumulators, only the load's registers change
#define VPX(LD) MI(16, 23) LD MI(24, 31) LD MI(32, 39) LD MI(40, 47) LD MI(16, 23) LD MI(24, 31) LD MI(32, 39) LD MI(40, 47) LD "s_wait_dscnt 0\n"
// N7: hipBLASLt sets HW_REG_WAVE_SCHED_MODE to 2 ("expert scheduling") before its main loop and back to 0 after it
#define SM(V) "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), " #V "\n"
// N9: VALU-only rates and s_delay_alu under mode 0 and mode 2
#define FD1 "v_fma_f32 v56, v56, v64, v65\n"
#define FDD1 "s_delay_alu instid0(VALU_DEP_1)\nv_fma_f32 v56, v56, v64, v65\n"
#define DUAL4                                                                                                      \
    "v_dual_fmac_f32 v56, v64, v65 :: v_dual_fmac_f32 v57, v66, v67\n"                                             \
    "v_dual_fmac_f32 v58, v64, v65 :: v_dual_fmac_f32 v59, v66, v67\n"                                             \
    "v_dual_fmac_f32 v60, v64, v65 :: v_dual_fmac_f32 v61, v66, v67\n"                                             \
    "v_dual_fmac_f32 v62, v64, v65 :: v_dual_fmac_f32 v63, v66, v67\n"
#define INIT                                                                                                       \
    "v_mov_b32 v56, 1.0\nv_mov_b32 v57, 1.0\nv_mov_b32 v58, 1.0\nv_mov_b32 v59, 1.0\n"                             \
    "v_mov_b32 v60, 1.0\nv_mov_b32 v61, 1.0\nv_mov_b32 v62, 1.0\nv_mov_b32 v63, 1.0\n"                             \
    "v_mov_b32 v64, 0.999\nv_mov_b32 v65, 0.001\nv_mov_b32 v66, 0.998\nv_mov_b32 v67, 0.002\n"                     \
    "v_mov_b32 v68, 1.0\nv_mov_b32 v69, 1.0\nv_mov_b32 v70, 1.0\nv_mov_b32 v71, 1.0\n"                             \
    "v_mov_b32 v72, 1.0\nv_mov_b32 v73, 1.0\nv_mov_b32 v74, 1.0\nv_mov_b32 v75, 1.0\n"                             \
    "v_mov_b32 v76, 1.0\nv_mov_b32 v77, 1.0\nv_mov_b32 v78, 1.0\nv_mov_b32 v79, 1.0\n"                             \
    "v_mov_b32 v80, 1.0\nv_mov_b32 v81, 1.0\nv_mov_b32 v82, 1.0\nv_mov_b32 v83, 1.0\n"                             \
    "s_mov_b32 s40, 0\ns_mov_b32 s41, 0\ns_mov_b32 s42, 0\ns_mov_b32 s43, 0\n"                                     \
    "s_mov_b32 s44, 0\ns_mov_b32 s45, 0\ns_mov_b32 s46, 0\ns_mov_b32 s47, 0\n"
#define CLOBBERS                                                                                                   \
    "scc", "vcc", "memory", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v64", "v65", "v66", "v67",     \
        "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v80", "v81", "v82",    \
        "v83", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v84", "v85", "v86", "v87", "v88", "v89", "v90", "v91", "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "s50", "s51"
#define OPERANDS_IN "{v[48:51]}"(a), "{v[52:55]}"(b), [la] "v"(la), [vo] "v"(vo), [gp] "s"(gp), [gl] "s"(gl), [gh] "s"(gh)
#define TIMEDP(PRIO, BODY)                                                                                         \
    asm volatile(PRIO INIT "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES_LO)\n"                                  \
                      "s_mov_b32 %[cnt], %[n]\n"                                                                   \
                      "2:\n" BODY "s_add_co_i32 %[cnt], %[cnt], -1\n"                                              \
                      "s_cmp_lg_u32 %[cnt], 0\n"                                                                   \
                      "s_cbranch_scc1 2b\n"                                                                        \
                      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES_LO)\n"                                       \
                 : [t0] "=&s"(t0), [t1] "=&s"(t1), [cnt] "=&s"(cnt), "+{v[16:23]}"(d)                              \
                 : [n] "s"(n), OPERANDS_IN                                                                         \
                 : CLOBBERS)
#define TIMED(BODY) TIMEDP("", BODY)
// like TIMEDP, but a and b are in/out operands (for the roles whose load overwrites v48 / v52, inside a and b)
#define TIMEDW(PRIO, BODY)                                                                                         \
    asm volatile(PRIO INIT "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES_LO)\n"                                  \
                      "s_mov_b32 %[cnt], %[n]\n"                                                                   \
                      "2:\n" BODY "s_add_co_i32 %[cnt], %[cnt], -1\n"                                              \
                      "s_cmp_lg_u32 %[cnt], 0\n"                                                                   \
                      "s_cbranch_scc1 2b\n"                                                                        \
                      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES_LO)\n"                                       \
                 : [t0] "=&s"(t0), [t1] "=&s"(t1), [cnt] "=&s"(cnt), "+{v[16:23]}"(d), "+{v[48:51]}"(a), "+{v[52:55]}"(b) \
                 : [n] "s"(n), [la] "v"(la), [vo] "v"(vo), [gp] "s"(gp), [gl] "s"(gl), [gh] "s"(gh)                  \
                 : CLOBBERS)
// like TIMEDP, but the mode goes back to 0 before the compiled code reads t0/t1 (mode 2 leaves VALU-to-memory hazards to software)
#define TIMEDM(PRIO, BODY)                                                                                         \
    asm volatile(PRIO INIT "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES_LO)\n"                                  \
                      "s_mov_b32 %[cnt], %[n]\n"                                                                   \
                      "2:\n" BODY "s_add_co_i32 %[cnt], %[cnt], -1\n"                                              \
                      "s_cmp_lg_u32 %[cnt], 0\n"                                                                   \
                      "s_cbranch_scc1 2b\n"                                                                        \
                      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES_LO)\n" "s_nop 7\n" SM(0)                     \
                 : [t0] "=&s"(t0), [t1] "=&s"(t1), [cnt] "=&s"(cnt), "+{v[16:23]}"(d)                              \
                 : [n] "s"(n), OPERANDS_IN                                                                         \
                 : CLOBBERS)
// no scalar loop: the body is one straight run of instructions
#define TIMED_LF(BODY)                                                                                             \
    asm volatile(INIT "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES_LO)\n" BODY                                  \
                      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES_LO)\n"                                       \
                 : [t0] "=&s"(t0), [t1] "=&s"(t1), "+{v[16:23]}"(d)                                                \
                 : OPERANDS_IN                                                                                     \
                 : CLOBBERS)

enum Role {
    MMF16, FMA, EXP, RCP, SQRT, MIX, FMANOP, SALU, FMAP1, FMAP3,
    FN0, FN1, FN2, FN7, FN15, EN3, EN7,
    B1L, B2L, B4L, B7L, B8L, B9L, B1N, B2N, B4N, B7N, B8N, B9N,
    N6_C4D, N6_C8D, N6_C4G, N6_C8G, N6_I4D, N6_I8D, N6_I4G, N6_I8G, N6_X4D, N6_X8D, N6_X4G, N6_X8G, N6_VP_DS, N6_VP_GL, N6_E4D, N6_E8D, N6_E4G, N6_E8G,
    N6_D1, N6_D2, N6_D3, N6_D4, N6_D5, N6_D6, N6_D7, N6_D8,
    N6_FCH_FLAT, N6_FCH_GLV, N6_FCH_GLS, N6_FCH_BUF, N6_FCH_DS, N6_FIN_FLAT, N6_FIN_GLV, N6_FIN_GLS, N6_FIN_BUF, N6_FIN_DS,
    N7_CH_DS2, N7_IN_DS2, N7_CH_DS1, N7_IN_DS1, N7_VP_DS2, N7_CH_FLAT2, N7_CH_BUF2, N7_CH_GLV2, N7_IN_GLS2, N7_K8CH_DS2, N7_CHAIN2, N7_CHAIN0,
    N7_CH_DS0, N7_IN_DS0, N7_CH_DS2R,
    N9_FMA0, N9_FMA2, N9_FMADEP0, N9_FMADEP2, N9_FMADLY0, N9_FMADLY2, N9_DUAL0, N9_DUAL2, N9_EXP0, N9_EXP2,
    MMLF, FMALF, SALULF, NROLES
};
static const char * const ROLE_NAME[NROLES] = {
    "wmma_f16", "v_fma_f32", "v_exp_f32", "v_rcp_f32", "v_sqrt_f32", "exp+3fma", "4fma+nop3", "s_add_co_u32", "fma_prio1", "fma_prio3",
    "fma4+nop0", "fma4+nop1", "fma4+nop2", "fma4+nop7", "fma4+nop15", "exp+nop3", "exp+nop7",
    "b1_lds", "b2_lds", "b4_lds", "b7_lds", "b8_lds", "b9_lds", "b1_nop15", "b2_nop15", "b4_nop15", "b7_nop15", "b8_nop15", "b9_nop15",
    "n6_c4d", "n6_c8d", "n6_c4g", "n6_c8g", "n6_i4d", "n6_i8d", "n6_i4g", "n6_i8g", "n6_x4d", "n6_x8d", "n6_x4g", "n6_x8g", "n6_vp_ds", "n6_vp_gl", "n6_e4d", "n6_e8d", "n6_e4g", "n6_e8g",
    "n6_d1", "n6_d2", "n6_d3", "n6_d4", "n6_d5", "n6_d6", "n6_d7", "n6_d8",
    "n6f_ch_flat", "n6f_ch_glv", "n6f_ch_gls", "n6f_ch_buf", "n6f_ch_ds", "n6f_in_flat", "n6f_in_glv", "n6f_in_gls", "n6f_in_buf", "n6f_in_ds",
    "n7_ch_ds2", "n7_in_ds2", "n7_ch_ds1", "n7_in_ds1", "n7_vp_ds2", "n7_ch_flat2", "n7_ch_buf2", "n7_ch_glv2", "n7_in_gls2", "n7_k8ch_ds2", "n7_chain2", "n7_chain0",
    "n7_ch_ds0", "n7_in_ds0", "n7_ch_ds2r",
    "r_fma0", "r_fma2", "r_fmadep0", "r_fmadep2", "r_fmadly0", "r_fmadly2", "r_dual0", "r_dual2", "r_exp0", "r_exp2",
    "wmma_f16_lf", "v_fma_f32_lf", "s_add_co_u32_lf"};
// timed units per loop iteration (burst roles: one unit = k WMMAs + the tail)
static const int ROLE_OPS[NROLES] = {64, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 16, 16, 16, 16, 16, 16,
                                     16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 256, 256, 256, 256, 256, 256, 128, 128, 256, 256, 2048, 2048, 2048};
// WMMAs per unit, 0 when the unit is not a WMMA unit
static const int ROLE_WM[NROLES] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 7, 8, 9, 1, 2, 4, 7, 8, 9, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 4, 8, 8, 8, 4, 8, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 4, 8, 8, 8, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0};
static bool is_lf(int r) { return r >= MMLF; }

typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v4i __attribute__((ext_vector_type(4)));

// out per wave (8 words): HW_ID1, rank, running, role, t0, t1
extern "C" __global__ __launch_bounds__(1024) void pair_k(uint32_t * out, const uint32_t * gbuf, uint32_t r_simd0, uint32_t r_simd1,
                                                          int nact, const int * n_role) {
    __shared__ int slots[2];
    __shared__ uint32_t lbuf[256];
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
    const bool on = rank < nact;
    const int role = (int) (((simd ? r_simd1 : r_simd0) >> (8 * rank)) & 255);
    if (lane == 0) {
        out[w * 8 + 0] = hw;
        out[w * 8 + 1] = rank;
        out[w * 8 + 2] = on && role < NROLES;
        out[w * 8 + 3] = role;
    }
    if (!on || role >= NROLES) {
        return;
    }
    v8f d = {};
    v4i a = {0x3c003c00 + lane, 0x3c003c00, 0x3c003c00, 0x3c003c00}, b = {0x38003800, 0x38003800 - lane, 0x38003800, 0x38003800};
    const uint32_t la = (uint32_t) (uintptr_t) &lbuf[lane];
    const uint32_t vo = 4u * lane;
    const uint32_t * gp = gbuf;
    const uint32_t gl = (uint32_t) (uintptr_t) gbuf, gh = (uint32_t) ((uintptr_t) gbuf >> 32);
    const int n = __builtin_amdgcn_readfirstlane(n_role[role]);
    uint32_t t0, t1, cnt = 0;
    switch (role) {
        case MMF16: TIMED(R16(MM_F16) R16(MM_F16) R16(MM_F16) R16(MM_F16)); break;
        case FMA: TIMED(R16(FMA8) R16(FMA8)); break;
        case EXP: TIMED(R16(UN8("v_exp_f32")) R16(UN8("v_exp_f32"))); break;
        case RCP: TIMED(R16(UN8("v_rcp_f32")) R16(UN8("v_rcp_f32"))); break;
        case SQRT: TIMED(R16(UN8("v_sqrt_f32")) R16(UN8("v_sqrt_f32"))); break;
        case MIX: TIMED(R8(MIX8)); break;
        case FMANOP: TIMED(R16(FMANOP8) R16(FMANOP8)); break;
        case SALU: TIMED(R16(SALU8) R16(SALU8)); break;
        case FMAP1: TIMEDP("s_setprio 1\n", R16(FMA8) R16(FMA8)); break;
        case FMAP3: TIMEDP("s_setprio 3\n", R16(FMA8) R16(FMA8)); break;
        case FN0: TIMED(R16(FG(0)) R16(FG(0))); break;
        case FN1: TIMED(R16(FG(1)) R16(FG(1))); break;
        case FN2: TIMED(R16(FG(2)) R16(FG(2))); break;
        case FN7: TIMED(R16(FG(7)) R16(FG(7))); break;
        case FN15: TIMED(R16(FG(15)) R16(FG(15))); break;
        case EN3: TIMED(R16(EG(3)) R16(EG(3))); break;
        case EN7: TIMED(R16(EG(7)) R16(EG(7))); break;
        case B1L: TIMED(BURST(WM1, TAIL_LDS)); break;
        case B2L: TIMED(BURST(WM2, TAIL_LDS)); break;
        case B4L: TIMED(BURST(WM4, TAIL_LDS)); break;
        case B7L: TIMED(BURST(WM7, TAIL_LDS)); break;
        case B8L: TIMED(BURST(WM8, TAIL_LDS)); break;
        case B9L: TIMED(BURST(WM9, TAIL_LDS)); break;
        case B1N: TIMED(BURST(WM1, TAIL_NOP)); break;
        case B2N: TIMED(BURST(WM2, TAIL_NOP)); break;
        case B4N: TIMED(BURST(WM4, TAIL_NOP)); break;
        case B7N: TIMED(BURST(WM7, TAIL_NOP)); break;
        case B8N: TIMED(BURST(WM8, TAIL_NOP)); break;
        case B9N: TIMED(BURST(WM9, TAIL_NOP)); break;
        case N6_C4D: TIMED(R16(WM4 LD_DS)); break;
        case N6_C8D: TIMED(R16(WM8 LD_DS)); break;
        case N6_C4G: TIMED(R16(WM4 LD_GL)); break;
        case N6_C8G: TIMED(R16(WM8 LD_GL)); break;
        case N6_I4D: TIMED(R16(WI4 LD_DS)); break;
        case N6_I8D: TIMED(R16(WI4 WI4 LD_DS)); break;
        case N6_I4G: TIMED(R16(WI4 LD_GL)); break;
        case N6_I8G: TIMED(R16(WI4 WI4 LD_GL)); break;
        case N6_X4D: TIMED(R16(WX4 LD_DS)); break;
        case N6_X8D: TIMED(R16(WX4 WX4 LD_DS)); break;
        case N6_X4G: TIMED(R16(WX4 LD_GL)); break;
        case N6_X8G: TIMED(R16(WX4 WX4 LD_GL)); break;
        case N6_VP_DS: TIMED(R16(VP_DS )); break;
        case N6_VP_GL: TIMED(R16(VP_GL )); break;
        case N6_E4D: TIMED(R16(WM4 LD_DSF)); break;
        case N6_E8D: TIMED(R16(WM8 LD_DSF)); break;
        case N6_E4G: TIMED(R16(WM4 LD_GLF)); break;
        case N6_E8G: TIMED(R16(WM8 LD_GLF)); break;
        case N6_D1: TIMEDW("", R16(VPX("ds_load_b32 v48, %[la]\n"))); break;
        case N6_D2: TIMEDW("", R16(VPX("ds_load_b32 v52, %[la]\n"))); break;
        case N6_D3: TIMEDP("", R16(VPX("ds_load_b32 v24, %[la]\n"))); break;
        case N6_D4: TIMEDP("", R16(VPX("ds_load_b32 v16, %[la]\n"))); break;
        case N6_D5: TIMEDP("", R16(VPX("ds_load_b128 v[68:71], %[la]\n"))); break;
        case N6_D6: TIMEDP("v_mov_b32 v90, %[la]\n", R16(VPX("ds_load_b32 v68, v90\n"))); break;
        case N6_D7: TIMEDP("", R16(VPX("ds_load_b32 v68, %[la] offset:64\n"))); break;
        case N6_D8: TIMEDP("", R16(VPX("ds_load_b32 v91, %[la]\n"))); break;
        case N6_FCH_FLAT: TIMEDP("v_mov_b32 v88, %[gl]\nv_mov_b32 v89, %[gh]\n", R16(WM4 "flat_load_b64 v[68:69], v[88:89]\ns_wait_loadcnt 0\ns_wait_dscnt 0\n")); break;
        case N6_FCH_GLV: TIMEDP("v_mov_b32 v88, %[gl]\nv_mov_b32 v89, %[gh]\n", R16(WM4 "global_load_b64 v[68:69], v[88:89], off\ns_wait_loadcnt 0\n")); break;
        case N6_FCH_GLS: TIMEDP("", R16(WM4 "global_load_b64 v[68:69], %[vo], %[gp]\ns_wait_loadcnt 0\n")); break;
        case N6_FCH_BUF: TIMEDP("s_mov_b32 s48, %[gl]\ns_and_b32 s49, %[gh], 0xffff\ns_mov_b32 s50, 4096\ns_mov_b32 s51, 0x31016000\n", R16(WM4 "buffer_load_b64 v[68:69], %[vo], s[48:51], null offen\ns_wait_loadcnt 0\n")); break;
        case N6_FCH_DS: TIMEDP("", R16(WM4 "ds_load_b64 v[68:69], %[la]\ns_wait_dscnt 0\n")); break;
        case N6_FIN_FLAT: TIMEDP("v_mov_b32 v88, %[gl]\nv_mov_b32 v89, %[gh]\n", R16(WI4 "flat_load_b64 v[68:69], v[88:89]\ns_wait_loadcnt 0\ns_wait_dscnt 0\n")); break;
        case N6_FIN_GLV: TIMEDP("v_mov_b32 v88, %[gl]\nv_mov_b32 v89, %[gh]\n", R16(WI4 "global_load_b64 v[68:69], v[88:89], off\ns_wait_loadcnt 0\n")); break;
        case N6_FIN_GLS: TIMEDP("", R16(WI4 "global_load_b64 v[68:69], %[vo], %[gp]\ns_wait_loadcnt 0\n")); break;
        case N6_FIN_BUF: TIMEDP("s_mov_b32 s48, %[gl]\ns_and_b32 s49, %[gh], 0xffff\ns_mov_b32 s50, 4096\ns_mov_b32 s51, 0x31016000\n", R16(WI4 "buffer_load_b64 v[68:69], %[vo], s[48:51], null offen\ns_wait_loadcnt 0\n")); break;
        case N6_FIN_DS: TIMEDP("", R16(WI4 "ds_load_b64 v[68:69], %[la]\ns_wait_dscnt 0\n")); break;
        case N7_CH_DS2: TIMEDM(SM(2), R16(WM4 LD_DS)); break;
        case N7_IN_DS2: TIMEDM(SM(2), R16(WI4 LD_DS)); break;
        case N7_CH_DS1: TIMEDM(SM(1), R16(WM4 LD_DS)); break;
        case N7_IN_DS1: TIMEDM(SM(1), R16(WI4 LD_DS)); break;
        case N7_VP_DS2: TIMEDM(SM(2), R16(VP_DS)); break;
        case N7_CH_FLAT2: TIMEDM(SM(2) "v_mov_b32 v88, %[gl]\nv_mov_b32 v89, %[gh]\n", R16(WM4 "flat_load_b64 v[68:69], v[88:89]\ns_wait_loadcnt 0\ns_wait_dscnt 0\n")); break;
        case N7_CH_BUF2: TIMEDM(SM(2) "s_mov_b32 s48, %[gl]\ns_and_b32 s49, %[gh], 0xffff\ns_mov_b32 s50, 4096\ns_mov_b32 s51, 0x31016000\n", R16(WM4 "buffer_load_b64 v[68:69], %[vo], s[48:51], null offen\ns_wait_loadcnt 0\n")); break;
        case N7_CH_GLV2: TIMEDM(SM(2) "v_mov_b32 v88, %[gl]\nv_mov_b32 v89, %[gh]\n", R16(WM4 "global_load_b64 v[68:69], v[88:89], off\ns_wait_loadcnt 0\n")); break;
        case N7_IN_GLS2: TIMEDM(SM(2), R16(WI4 "global_load_b64 v[68:69], %[vo], %[gp]\ns_wait_loadcnt 0\n")); break;
        case N7_K8CH_DS2: TIMEDM(SM(2), R16(WM8 LD_DS)); break;
        case N7_CHAIN2: TIMEDM(SM(2), R16(WM8 "s_nop 0\n")); break;
        case N7_CHAIN0: TIMEDP("", R16(WM8 "s_nop 0\n")); break;
        case N7_CH_DS0: TIMEDP(SM(0), R16(WM4 LD_DS)); break;
        case N7_IN_DS0: TIMEDP(SM(0), R16(WI4 LD_DS)); break;
        case N7_CH_DS2R: TIMEDM(SM(2), R16(WM4 SM(0) LD_DS SM(2))); break;  // mode back to 0 only around the load
        case N9_FMA0: TIMEDM(SM(0), R16(FMA8) R16(FMA8)); break;
        case N9_FMA2: TIMEDM(SM(2), R16(FMA8) R16(FMA8)); break;
        case N9_FMADEP0: TIMEDM(SM(0), R16(R16(FD1))); break;
        case N9_FMADEP2: TIMEDM(SM(2), R16(R16(FD1))); break;
        case N9_FMADLY0: TIMEDM(SM(0), R16(R16(FDD1))); break;
        case N9_FMADLY2: TIMEDM(SM(2), R16(R16(FDD1))); break;
        case N9_DUAL0: TIMEDM(SM(0), R16(DUAL4) R16(DUAL4)); break;
        case N9_DUAL2: TIMEDM(SM(2), R16(DUAL4) R16(DUAL4)); break;
        case N9_EXP0: TIMEDM(SM(0), R16(UN8("v_exp_f32")) R16(UN8("v_exp_f32"))); break;
        case N9_EXP2: TIMEDM(SM(2), R16(UN8("v_exp_f32")) R16(UN8("v_exp_f32"))); break;
        case MMLF: TIMED_LF(R16(R16(R8(MM_F16)))); break;
        case FMALF: TIMED_LF(R16(R16(FMA8))); break;
        case SALULF: TIMED_LF(R16(R16(SALU8))); break;
    }
    if (lane == 0) {
        out[w * 8 + 4] = t0;
        out[w * 8 + 5] = t1;
    }
    float s = 0;
    for (int i = 0; i < 8; ++i) {
        s += d[i];
    }
    if (s == 1.2345f) {
        out[1023] = 1;
    }
}

struct Wave {
    int simd, rank, role;
    uint32_t t0, t1;
};

struct Ctx {
    uint32_t *dout, *gbuf;
    int * dn;
    int n[NROLES];
    double alone[NROLES];  // cycles per op alone
};

static std::vector<Wave> launch(Ctx & c, uint32_t r0, uint32_t r1, int nact, int groups = 1) {
    CHECK(hipMemset(c.dout, 0, 1024 * 4));
    CHECK(hipMemcpy(c.dn, c.n, sizeof c.n, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(pair_k, dim3(groups), dim3(1024), 0, 0, c.dout, c.gbuf, r0, r1, nact, c.dn);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    std::vector<uint32_t> o(1024);
    CHECK(hipMemcpy(o.data(), c.dout, 1024 * 4, hipMemcpyDeviceToHost));
    std::vector<Wave> ws;
    for (int w = 0; w < 32; ++w) {
        if (o[w * 8 + 2]) {
            ws.push_back({(int) ((o[w * 8] >> 9) & 1), (int) o[w * 8 + 1], (int) o[w * 8 + 3], o[w * 8 + 4], o[w * 8 + 5]});
        }
    }
    return ws;
}

static double med(std::vector<double> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return std::isnan(x); }), v.end());  // share_in() returns NaN for waves that do not overlap
    if (v.empty()) {
        return NAN;
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static double cpo(const Ctx & c, const Wave & w) {
    return (double) (uint32_t) (w.t1 - w.t0) / ((double) c.n[w.role] * ROLE_OPS[w.role]);
}

static double calibrate(Ctx & c, int role, int launches) {
    std::vector<double> v;
    for (int l = 0; l < launches; ++l) {
        for (const Wave & w : launch(c, (uint32_t) role, (uint32_t) role, 1)) {
            v.push_back(cpo(c, w));
        }
    }
    return med(v);
}

struct PairRes {
    double cpo0, cpo1, ovl, s1in0, s0in1;
    int pairs;
};

static double share_in(const Ctx & c, int role_x, double x0, double x1, double y0, double y1) {
    const double inter = std::max(0.0, std::min(x1, y1) - std::max(x0, y0));
    const double t_alone = c.alone[role_x] * c.n[role_x] * ROLE_OPS[role_x];
    const double outside = std::max(0.0, x1 - y1) + std::max(0.0, y0 - x0);
    return inter > 0 ? std::clamp((t_alone - outside) / inter, -1.0, 2.0) : NAN;
}

static PairRes run_pair(Ctx & c, int r0, int r1, int launches) {
    const uint32_t r = (uint32_t) (r0 | r1 << 8);
    std::vector<double> v0, v1, vov, vs10, vs01;
    int pairs = 0;
    for (int l = 0; l < launches; ++l) {
        const std::vector<Wave> ws = launch(c, r, r, 2);
        for (int s = 0; s < 2; ++s) {
            const Wave *w0 = nullptr, *w1 = nullptr;
            for (const Wave & w : ws) {
                if (w.simd == s) {
                    (w.rank == 0 ? w0 : w1) = &w;
                }
            }
            if (!w0 || !w1) {
                continue;
            }
            const double a0 = 0, a1 = (uint32_t) (w0->t1 - w0->t0);
            const double b0 = (double) (int32_t) (w1->t0 - w0->t0), b1 = (double) (int32_t) (w1->t1 - w0->t0);
            const double inter = std::max(0.0, std::min(a1, b1) - std::max(a0, b0));
            v0.push_back(cpo(c, *w0));
            v1.push_back(cpo(c, *w1));
            vov.push_back(inter / std::min(a1 - a0, b1 - b0));
            vs10.push_back(share_in(c, r1, b0, b1, a0, a1));
            vs01.push_back(share_in(c, r0, a0, a1, b0, b1));
            ++pairs;
        }
    }
    return {med(v0), med(v1), med(vov), med(vs10), med(vs01), pairs};
}

static PairRes run_split(Ctx & c, int mm, int oth, int launches) {
    std::vector<double> vm, vo;
    int pairs = 0;
    for (int l = 0; l < launches; ++l) {
        const std::vector<Wave> ws = launch(c, (uint32_t) mm, (uint32_t) oth, 1);
        const Wave *wm = nullptr, *wo = nullptr;
        for (const Wave & w : ws) {
            (w.simd == 0 ? wm : wo) = &w;
        }
        if (!wm || !wo) {
            continue;
        }
        vm.push_back(cpo(c, *wm));
        vo.push_back(cpo(c, *wo));
        ++pairs;
    }
    const double o = med(vo);
    return {med(vm), o, NAN, c.alone[oth] / o, NAN, pairs};
}

static void show(Ctx & c, const char * tag, int r0, int r1, int launches) {
    const PairRes p = run_pair(c, r0, r1, launches);
    // per-WMMA cost of a burst or matrix role, when it is one
    char w0[40] = "", w1[40] = "";
    if (ROLE_WM[r0]) {
        std::snprintf(w0, sizeof w0, " (%.2f/WMMA)", p.cpo0 / ROLE_WM[r0]);
    }
    if (ROLE_WM[r1]) {
        std::snprintf(w1, sizeof w1, " (%.2f/WMMA)", p.cpo1 / ROLE_WM[r1]);
    }
    std::printf("RESULT %s older %-14s cycles/op %8.3f%s (alone %.3f) | younger %-14s cycles/op %8.3f%s (alone %.3f) | pairs %2d | "
                "overlap %.2f | younger's share in older region %.2f | older's share in younger region %.2f\n",
                tag, ROLE_NAME[r0], p.cpo0, w0, c.alone[r0], ROLE_NAME[r1], p.cpo1, w1, c.alone[r1], p.pairs, p.ovl, p.s1in0, p.s0in1);
}

int main(int argc, char ** argv) {
    bool brk = false;
    std::vector<std::string> sec;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        brk = brk || s == "--break";
        if (s == "n3" || s == "n3b" || s == "n5" || s == "n2" || s == "n4") {
            sec.push_back(s);
        }
    }
    auto want = [&](const char * s) { return sec.empty() || std::find(sec.begin(), sec.end(), s) != sec.end(); };
    const hipDeviceProp_t prop = require_arch();
    std::printf("device %s (%s)%s\n", prop.name, prop.gcnArchName, brk ? ", BREAK" : "");
    Ctx c{};
    CHECK(hipMalloc(&c.dout, 1024 * 4));
    CHECK(hipMalloc(&c.gbuf, 4096));
    CHECK(hipMemset(c.gbuf, 0, 4096));
    CHECK(hipMalloc(&c.dn, sizeof c.n));
    for (int i = 1; i + 2 < argc; ++i) {
        if (std::string(argv[i]) == "--one") {
            auto find = [](const char * name) {
                for (int r = 0; r < NROLES; ++r) {
                    if (std::string(name) == ROLE_NAME[r]) {
                        return r;
                    }
                }
                std::fprintf(stderr, "unknown role %s\n", name);
                std::exit(2);
            };
            const int r0 = find(argv[i + 1]), r1 = find(argv[i + 2]);
            std::fill(c.n, c.n + NROLES, i + 3 < argc ? std::atoi(argv[i + 3]) : 4);
            if (i + 4 < argc) {
                c.n[r1] = std::atoi(argv[i + 4]);  // own iteration count for the younger wave
            }
            const std::vector<Wave> ws = launch(c, (uint32_t) (r0 | r1 << 8), (uint32_t) (r0 | r1 << 8), 2, 2 * prop.multiProcessorCount);
            std::printf("RESULT one %s + %s: %zu waves ran in group 0\n", ROLE_NAME[r0], ROLE_NAME[r1], ws.size());
            return 0;
        }
    }
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--scan") {  // cycles per op of one role alone against the iteration count
            const int r = std::atoi(argv[i + 1]);
            for (int n : {1, 2, 4, 8, 16, 32, 64, 128}) {
                std::fill(c.n, c.n + NROLES, n);
                std::printf("RESULT scan %-16s n %4d cycles/op %.3f\n", ROLE_NAME[r], n, calibrate(c, r, 15));
            }
            return 0;
        }
    }
    const int launches = 15;
    bool ok = true;
    std::string text;
    int sized[NROLES];
    // size every region to about 64,000 cycles; the first guess at n = 64 still contains the cold start, so it is refined once at the guessed size
    std::fill(c.n, c.n + NROLES, 64);
    for (int r = 0; r < NROLES; ++r) {
        if (is_lf(r)) {
            c.n[r] = 1;
            sized[r] = 1;
            continue;
        }
        const double first = calibrate(c, r, 3);
        c.n[r] = std::max(4, (int) std::lround(64000.0 / (first * ROLE_OPS[r])));
        const double second = calibrate(c, r, 3);
        sized[r] = std::max(4, (int) std::lround(64000.0 / (second * ROLE_OPS[r])));
    }
    std::copy(sized, sized + NROLES, c.n);
    for (int r = 0; r < NROLES; ++r) {
        c.alone[r] = calibrate(c, r, launches);
        std::printf("RESULT alone %-16s n %4d cycles/op %.3f region %.0f cycles%s\n", ROLE_NAME[r], c.n[r], c.alone[r],
                    c.alone[r] * c.n[r] * ROLE_OPS[r], ROLE_WM[r] ? (std::string(" (") + std::to_string(c.alone[r] / ROLE_WM[r]).substr(0, 6) + "/WMMA)").c_str() : "");
    }
    auto near = [](double v, double want, double tol) { return std::abs(v - want) < tol; };
    const bool cal = near(c.alone[MMF16], 16.0, 0.6) && near(c.alone[FMALF], 1.1, 0.15) && c.alone[FMA] < 1.4 && near(c.alone[EXP], 4.0, 0.3);
    ok = ok && cal;
    if (!cal) {
        text += "calibration off; ";
    }
    {   // known-answer control: FP16 WMMA older + FMA younger on one SIMD
        const PairRes p = run_pair(c, MMF16, FMA, launches);
        const bool good = brk ? p.s1in0 > 0.85 : p.s1in0 < 0.15;
        ok = ok && good && p.pairs >= launches;
        char buf[128];
        std::snprintf(buf, sizeof buf, "same SIMD FP16+FMA share %.2f%s; ", p.s1in0, good ? "" : " NOT as expected");
        text += buf;
        std::printf("RESULT control older wmma_f16 + younger v_fma_f32: matrix %.3f, fma share %.2f\n", p.cpo0, p.s1in0);
        const PairRes q = run_split(c, MMF16, FMA, launches);
        const bool g2 = q.s1in0 > 0.85 && q.pairs >= launches;
        ok = ok && g2;
        std::snprintf(buf, sizeof buf, "other-SIMD FMA share %.2f%s", q.s1in0, g2 ? "" : " NOT as expected");
        text += buf;
        std::printf("RESULT control split wmma_f16 SIMD 0 + v_fma_f32 SIMD 1: share %.2f\n", q.s1in0);
    }
    if (want("n3")) {
        const int pr[][2] = {{EXP, EXP}, {EXP, FMA}, {EXP, MMF16}, {RCP, MMF16}, {SQRT, MMF16}, {MIX, MMF16}, {FMANOP, MMF16},
                             {FMA, MMF16}, {MMF16, EXP}, {MIX, FMA}, {FMANOP, FMA}, {RCP, FMA}, {SQRT, FMA}};
        for (const auto & p : pr) {
            show(c, "n3", p[0], p[1], launches);
        }
    }
    if (want("n3b")) {  // how much idle time in the older stream lets a WMMA in
        for (int r : {FN0, FN1, FN2, FMANOP, FN7, FN15, EN3, EN7}) {
            show(c, "n3b", r, MMF16, launches);
        }
        show(c, "n3b", EN3, FMA, launches);
        show(c, "n3b", FN2, FMA, launches);
    }
    if (want("n5")) {
        for (int k = 0; k < 6; ++k) {
            show(c, "n5", B1L + k, FMA, launches);
        }
        for (int k = 0; k < 6; ++k) {
            show(c, "n5", B1N + k, FMA, launches);
        }
    }
    if (want("n2")) {
        show(c, "n2", MMF16, FMA, launches);
        show(c, "n2", MMF16, FMAP1, launches);
        show(c, "n2", MMF16, FMAP3, launches);
        show(c, "n2", MMF16, MMF16, launches);
        show(c, "n2", FMA, MMF16, launches);
        show(c, "n2", FMAP1, MMF16, launches);
    }
    if (want("n4")) {
        const int pr[][2] = {{MMLF, FMALF}, {FMALF, MMLF}, {MMLF, SALULF}, {SALULF, MMLF}};
        for (const auto & p : pr) {
            show(c, "n4", p[0], p[1], launches);
        }
        show(c, "n4loop", MMF16, FMA, launches);
        show(c, "n4loop", FMA, MMF16, launches);
        show(c, "n4loop", MMF16, SALU, launches);
        show(c, "n4loop", SALU, MMF16, launches);
    }
    std::printf("VERDICT coissue_trans: %s %s%s\n", ok ? "PASS" : "FAIL", text.c_str(), brk ? " (broken on purpose)" : "");
    return ok ? 0 : 1;
}
