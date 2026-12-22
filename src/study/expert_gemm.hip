// N10: what is -mllvm -amdgpu-expert-scheduling-mode worth for compiled WMMA loops? One block per CU of NW waves (CU mode, so
// NW = 2 means one wave per SIMD, NW = 4 two waves per SIMD). Each wave runs STEPS k-steps; a k-step is 4 independent FP16 WMMAs
// (2 A fragments x 2 B fragments into 4 accumulators) whose four fragments (global_load_b128 each, L2-resident data) are loaded
// S steps ahead into S rotating register sets. PLACE 0 issues the loads for step k+S-1 before the WMMAs of step k, PLACE 1 after.
// The wave reads SHADER_CYCLES_LO of its own SIMD around the loop; cycles per WMMA = region / (STEPS x 4); ideal 16.
// A checksum of the accumulators must be identical across variants (it is compared with the S=2 PLACE=1 result of the same build).
// Usage: expert_gemm [steps]      all variants;      expert_gemm --one S PLACE NW     one launch of one variant (for a thread trace)
#include "../harness.h"

#include <algorithm>
#include <cmath>
#include <vector>

typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));

#define WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((a), (b), (c))

template <int S, int PLACE>
__device__ __forceinline__ void body(const v8h * __restrict__ g, int lane, int steps, v8f * acc, uint32_t * t0o, uint32_t * t1o) {
    // fragment f of step s for this lane: 16 bytes at ((s % 24) * 4 + f) * 32 + lane (in v8h units); a 48 KB table (24 steps) in L2/L0
    auto ld = [&](int s, int f) { return g[(((s % 24) * 4 + f) * 32) + lane]; };
    v8h a0[S], a1[S], b0[S], b1[S];
#pragma unroll
    for (int j = 0; j < S - 1; ++j) {
        a0[j] = ld(j, 0); a1[j] = ld(j, 1); b0[j] = ld(j, 2); b1[j] = ld(j, 3);
    }
    v8f c00 = acc[0], c01 = acc[1], c10 = acc[2], c11 = acc[3];
    uint32_t t0, t1;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_LO)" : "=s"(t0) : : "memory");
    for (int it = 0; it < steps; it += S) {
#pragma unroll
        for (int j = 0; j < S; ++j) {
            const int nj = (j + S - 1) % S, ns = it + j + S - 1;
            if (PLACE == 0) {
                a0[nj] = ld(ns, 0); a1[nj] = ld(ns, 1); b0[nj] = ld(ns, 2); b1[nj] = ld(ns, 3);
            }
            if (PLACE == 2) {
                __builtin_amdgcn_sched_barrier(0);
            }
            c00 = WMMA(a0[j], b0[j], c00);
            c01 = WMMA(a0[j], b1[j], c01);
            c10 = WMMA(a1[j], b0[j], c10);
            c11 = WMMA(a1[j], b1[j], c11);
            if (PLACE == 1 || PLACE == 2) {
                if (PLACE == 2) {
                    __builtin_amdgcn_sched_barrier(0);
                }
                a0[nj] = ld(ns, 0); a1[nj] = ld(ns, 1); b0[nj] = ld(ns, 2); b1[nj] = ld(ns, 3);
                if (PLACE == 2) {
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
    }
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES_LO)" : "=s"(t1) : "v"(c00[0]), "v"(c11[0]) : "memory");
    acc[0] = c00; acc[1] = c01; acc[2] = c10; acc[3] = c11;
    *t0o = t0; *t1o = t1;
}

// out per wave (4 words): HW_ID1 simd bit, t0, t1, checksum bits
template <int S, int PLACE>
__global__ __launch_bounds__(128) void gk(uint32_t * out, const v8h * g, int steps) {
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t hw;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));
    v8f acc[4] = {};
    uint32_t t0, t1;
    body<S, PLACE>(g, lane, steps, acc, &t0, &t1);
    float sum = 0;
    for (int i = 0; i < 4; ++i)
        for (int e = 0; e < 8; ++e) sum += acc[i][e];
    // wave sum
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
    if (lane == 0) {
        uint32_t * p = out + ((size_t) blockIdx.x * 4 + w) * 4;
        p[0] = (hw >> 9) & 1; p[1] = t0; p[2] = t1; p[3] = __float_as_uint(sum);
    }
}

#define ASM_S2P0_PRO "s_mov_b32 s40, %[gl]\ns_mov_b32 s41, %[gh]\ns_mov_b32 s43, 0\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:0\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:512\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:1024\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:1536\n"
#define ASM_S2P0_LOOP "s_add_u32 s43, s43, 4096\ns_sub_u32 s44, s43, 49152\ns_cmp_ge_u32 s43, 49152\ns_cselect_b32 s43, s44, s43\ns_add_u32 s40, %[gl], s43\ns_addc_u32 s41, %[gh], 0\n"
#define ASM_S2P0_BODY "global_load_b128 v[48:51], %[vo], s[40:41] offset:2048\nglobal_load_b128 v[52:55], %[vo], s[40:41] offset:2560\nglobal_load_b128 v[56:59], %[vo], s[40:41] offset:3072\nglobal_load_b128 v[60:63], %[vo], s[40:41] offset:3584\ns_wait_loadcnt 4\nv_wmma_f32_16x16x16_f16 v[0:7], v[32:35], v[40:43], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[44:47], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[40:43], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[36:39], v[44:47], v[24:31]\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:4096\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:4608\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:5120\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:5632\ns_wait_loadcnt 4\nv_wmma_f32_16x16x16_f16 v[0:7], v[48:51], v[56:59], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[48:51], v[60:63], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[52:55], v[56:59], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[52:55], v[60:63], v[24:31]\n"
#define ASM_S2P1_PRO "s_mov_b32 s40, %[gl]\ns_mov_b32 s41, %[gh]\ns_mov_b32 s43, 0\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:0\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:512\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:1024\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:1536\n"
#define ASM_S2P1_LOOP "s_add_u32 s43, s43, 4096\ns_sub_u32 s44, s43, 49152\ns_cmp_ge_u32 s43, 49152\ns_cselect_b32 s43, s44, s43\ns_add_u32 s40, %[gl], s43\ns_addc_u32 s41, %[gh], 0\n"
#define ASM_S2P1_BODY "s_wait_loadcnt 0\nv_wmma_f32_16x16x16_f16 v[0:7], v[32:35], v[40:43], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[44:47], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[40:43], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[36:39], v[44:47], v[24:31]\nglobal_load_b128 v[48:51], %[vo], s[40:41] offset:2048\nglobal_load_b128 v[52:55], %[vo], s[40:41] offset:2560\nglobal_load_b128 v[56:59], %[vo], s[40:41] offset:3072\nglobal_load_b128 v[60:63], %[vo], s[40:41] offset:3584\ns_wait_loadcnt 0\nv_wmma_f32_16x16x16_f16 v[0:7], v[48:51], v[56:59], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[48:51], v[60:63], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[52:55], v[56:59], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[52:55], v[60:63], v[24:31]\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:4096\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:4608\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:5120\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:5632\n"
#define ASM_S3P0_PRO "s_mov_b32 s40, %[gl]\ns_mov_b32 s41, %[gh]\ns_mov_b32 s43, 0\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:0\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:512\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:1024\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:1536\nglobal_load_b128 v[48:51], %[vo], s[40:41] offset:2048\nglobal_load_b128 v[52:55], %[vo], s[40:41] offset:2560\nglobal_load_b128 v[56:59], %[vo], s[40:41] offset:3072\nglobal_load_b128 v[60:63], %[vo], s[40:41] offset:3584\n"
#define ASM_S3P0_LOOP "s_add_u32 s43, s43, 6144\ns_sub_u32 s44, s43, 49152\ns_cmp_ge_u32 s43, 49152\ns_cselect_b32 s43, s44, s43\ns_add_u32 s40, %[gl], s43\ns_addc_u32 s41, %[gh], 0\n"
#define ASM_S3P0_BODY "global_load_b128 v[64:67], %[vo], s[40:41] offset:4096\nglobal_load_b128 v[68:71], %[vo], s[40:41] offset:4608\nglobal_load_b128 v[72:75], %[vo], s[40:41] offset:5120\nglobal_load_b128 v[76:79], %[vo], s[40:41] offset:5632\ns_wait_loadcnt 8\nv_wmma_f32_16x16x16_f16 v[0:7], v[32:35], v[40:43], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[44:47], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[40:43], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[36:39], v[44:47], v[24:31]\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:6144\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:6656\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:7168\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:7680\ns_wait_loadcnt 8\nv_wmma_f32_16x16x16_f16 v[0:7], v[48:51], v[56:59], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[48:51], v[60:63], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[52:55], v[56:59], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[52:55], v[60:63], v[24:31]\nglobal_load_b128 v[48:51], %[vo], s[40:41] offset:8192\nglobal_load_b128 v[52:55], %[vo], s[40:41] offset:8704\nglobal_load_b128 v[56:59], %[vo], s[40:41] offset:9216\nglobal_load_b128 v[60:63], %[vo], s[40:41] offset:9728\ns_wait_loadcnt 8\nv_wmma_f32_16x16x16_f16 v[0:7], v[64:67], v[72:75], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[64:67], v[76:79], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[68:71], v[72:75], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[68:71], v[76:79], v[24:31]\n"
#define ASM_S3P1_PRO "s_mov_b32 s40, %[gl]\ns_mov_b32 s41, %[gh]\ns_mov_b32 s43, 0\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:0\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:512\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:1024\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:1536\nglobal_load_b128 v[48:51], %[vo], s[40:41] offset:2048\nglobal_load_b128 v[52:55], %[vo], s[40:41] offset:2560\nglobal_load_b128 v[56:59], %[vo], s[40:41] offset:3072\nglobal_load_b128 v[60:63], %[vo], s[40:41] offset:3584\n"
#define ASM_S3P1_LOOP "s_add_u32 s43, s43, 6144\ns_sub_u32 s44, s43, 49152\ns_cmp_ge_u32 s43, 49152\ns_cselect_b32 s43, s44, s43\ns_add_u32 s40, %[gl], s43\ns_addc_u32 s41, %[gh], 0\n"
#define ASM_S3P1_BODY "s_wait_loadcnt 4\nv_wmma_f32_16x16x16_f16 v[0:7], v[32:35], v[40:43], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[44:47], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[40:43], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[36:39], v[44:47], v[24:31]\nglobal_load_b128 v[64:67], %[vo], s[40:41] offset:4096\nglobal_load_b128 v[68:71], %[vo], s[40:41] offset:4608\nglobal_load_b128 v[72:75], %[vo], s[40:41] offset:5120\nglobal_load_b128 v[76:79], %[vo], s[40:41] offset:5632\ns_wait_loadcnt 4\nv_wmma_f32_16x16x16_f16 v[0:7], v[48:51], v[56:59], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[48:51], v[60:63], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[52:55], v[56:59], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[52:55], v[60:63], v[24:31]\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:6144\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:6656\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:7168\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:7680\ns_wait_loadcnt 4\nv_wmma_f32_16x16x16_f16 v[0:7], v[64:67], v[72:75], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[64:67], v[76:79], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[68:71], v[72:75], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[68:71], v[76:79], v[24:31]\nglobal_load_b128 v[48:51], %[vo], s[40:41] offset:8192\nglobal_load_b128 v[52:55], %[vo], s[40:41] offset:8704\nglobal_load_b128 v[56:59], %[vo], s[40:41] offset:9216\nglobal_load_b128 v[60:63], %[vo], s[40:41] offset:9728\n"
#define ASM_S4P0_PRO "s_mov_b32 s40, %[gl]\ns_mov_b32 s41, %[gh]\ns_mov_b32 s43, 0\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:0\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:512\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:1024\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:1536\nglobal_load_b128 v[48:51], %[vo], s[40:41] offset:2048\nglobal_load_b128 v[52:55], %[vo], s[40:41] offset:2560\nglobal_load_b128 v[56:59], %[vo], s[40:41] offset:3072\nglobal_load_b128 v[60:63], %[vo], s[40:41] offset:3584\nglobal_load_b128 v[64:67], %[vo], s[40:41] offset:4096\nglobal_load_b128 v[68:71], %[vo], s[40:41] offset:4608\nglobal_load_b128 v[72:75], %[vo], s[40:41] offset:5120\nglobal_load_b128 v[76:79], %[vo], s[40:41] offset:5632\n"
#define ASM_S4P0_LOOP "s_add_u32 s43, s43, 8192\ns_sub_u32 s44, s43, 49152\ns_cmp_ge_u32 s43, 49152\ns_cselect_b32 s43, s44, s43\ns_add_u32 s40, %[gl], s43\ns_addc_u32 s41, %[gh], 0\n"
#define ASM_S4P0_BODY "global_load_b128 v[80:83], %[vo], s[40:41] offset:6144\nglobal_load_b128 v[84:87], %[vo], s[40:41] offset:6656\nglobal_load_b128 v[88:91], %[vo], s[40:41] offset:7168\nglobal_load_b128 v[92:95], %[vo], s[40:41] offset:7680\ns_wait_loadcnt 12\nv_wmma_f32_16x16x16_f16 v[0:7], v[32:35], v[40:43], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[44:47], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[40:43], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[36:39], v[44:47], v[24:31]\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:8192\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:8704\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:9216\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:9728\ns_wait_loadcnt 12\nv_wmma_f32_16x16x16_f16 v[0:7], v[48:51], v[56:59], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[48:51], v[60:63], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[52:55], v[56:59], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[52:55], v[60:63], v[24:31]\nglobal_load_b128 v[48:51], %[vo], s[40:41] offset:10240\nglobal_load_b128 v[52:55], %[vo], s[40:41] offset:10752\nglobal_load_b128 v[56:59], %[vo], s[40:41] offset:11264\nglobal_load_b128 v[60:63], %[vo], s[40:41] offset:11776\ns_wait_loadcnt 12\nv_wmma_f32_16x16x16_f16 v[0:7], v[64:67], v[72:75], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[64:67], v[76:79], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[68:71], v[72:75], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[68:71], v[76:79], v[24:31]\nglobal_load_b128 v[64:67], %[vo], s[40:41] offset:12288\nglobal_load_b128 v[68:71], %[vo], s[40:41] offset:12800\nglobal_load_b128 v[72:75], %[vo], s[40:41] offset:13312\nglobal_load_b128 v[76:79], %[vo], s[40:41] offset:13824\ns_wait_loadcnt 12\nv_wmma_f32_16x16x16_f16 v[0:7], v[80:83], v[88:91], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[80:83], v[92:95], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[84:87], v[88:91], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[84:87], v[92:95], v[24:31]\n"
#define ASM_S4P1_PRO "s_mov_b32 s40, %[gl]\ns_mov_b32 s41, %[gh]\ns_mov_b32 s43, 0\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:0\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:512\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:1024\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:1536\nglobal_load_b128 v[48:51], %[vo], s[40:41] offset:2048\nglobal_load_b128 v[52:55], %[vo], s[40:41] offset:2560\nglobal_load_b128 v[56:59], %[vo], s[40:41] offset:3072\nglobal_load_b128 v[60:63], %[vo], s[40:41] offset:3584\nglobal_load_b128 v[64:67], %[vo], s[40:41] offset:4096\nglobal_load_b128 v[68:71], %[vo], s[40:41] offset:4608\nglobal_load_b128 v[72:75], %[vo], s[40:41] offset:5120\nglobal_load_b128 v[76:79], %[vo], s[40:41] offset:5632\n"
#define ASM_S4P1_LOOP "s_add_u32 s43, s43, 8192\ns_sub_u32 s44, s43, 49152\ns_cmp_ge_u32 s43, 49152\ns_cselect_b32 s43, s44, s43\ns_add_u32 s40, %[gl], s43\ns_addc_u32 s41, %[gh], 0\n"
#define ASM_S4P1_BODY "s_wait_loadcnt 8\nv_wmma_f32_16x16x16_f16 v[0:7], v[32:35], v[40:43], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[44:47], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[40:43], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[36:39], v[44:47], v[24:31]\nglobal_load_b128 v[80:83], %[vo], s[40:41] offset:6144\nglobal_load_b128 v[84:87], %[vo], s[40:41] offset:6656\nglobal_load_b128 v[88:91], %[vo], s[40:41] offset:7168\nglobal_load_b128 v[92:95], %[vo], s[40:41] offset:7680\ns_wait_loadcnt 8\nv_wmma_f32_16x16x16_f16 v[0:7], v[48:51], v[56:59], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[48:51], v[60:63], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[52:55], v[56:59], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[52:55], v[60:63], v[24:31]\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:8192\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:8704\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:9216\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:9728\ns_wait_loadcnt 8\nv_wmma_f32_16x16x16_f16 v[0:7], v[64:67], v[72:75], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[64:67], v[76:79], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[68:71], v[72:75], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[68:71], v[76:79], v[24:31]\nglobal_load_b128 v[48:51], %[vo], s[40:41] offset:10240\nglobal_load_b128 v[52:55], %[vo], s[40:41] offset:10752\nglobal_load_b128 v[56:59], %[vo], s[40:41] offset:11264\nglobal_load_b128 v[60:63], %[vo], s[40:41] offset:11776\ns_wait_loadcnt 8\nv_wmma_f32_16x16x16_f16 v[0:7], v[80:83], v[88:91], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[80:83], v[92:95], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[84:87], v[88:91], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[84:87], v[92:95], v[24:31]\nglobal_load_b128 v[64:67], %[vo], s[40:41] offset:12288\nglobal_load_b128 v[68:71], %[vo], s[40:41] offset:12800\nglobal_load_b128 v[72:75], %[vo], s[40:41] offset:13312\nglobal_load_b128 v[76:79], %[vo], s[40:41] offset:13824\n"
#define ASM_S3P0W_BODY "s_wait_alu depctr_va_vdst(0)\nglobal_load_b128 v[64:67], %[vo], s[40:41] offset:4096\nglobal_load_b128 v[68:71], %[vo], s[40:41] offset:4608\nglobal_load_b128 v[72:75], %[vo], s[40:41] offset:5120\nglobal_load_b128 v[76:79], %[vo], s[40:41] offset:5632\ns_wait_loadcnt 8\nv_wmma_f32_16x16x16_f16 v[0:7], v[32:35], v[40:43], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[44:47], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[40:43], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[36:39], v[44:47], v[24:31]\ns_wait_alu depctr_va_vdst(0)\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:6144\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:6656\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:7168\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:7680\ns_wait_loadcnt 8\nv_wmma_f32_16x16x16_f16 v[0:7], v[48:51], v[56:59], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[48:51], v[60:63], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[52:55], v[56:59], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[52:55], v[60:63], v[24:31]\ns_wait_alu depctr_va_vdst(0)\nglobal_load_b128 v[48:51], %[vo], s[40:41] offset:8192\nglobal_load_b128 v[52:55], %[vo], s[40:41] offset:8704\nglobal_load_b128 v[56:59], %[vo], s[40:41] offset:9216\nglobal_load_b128 v[60:63], %[vo], s[40:41] offset:9728\ns_wait_loadcnt 8\nv_wmma_f32_16x16x16_f16 v[0:7], v[64:67], v[72:75], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[64:67], v[76:79], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[68:71], v[72:75], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[68:71], v[76:79], v[24:31]\n"
#define ASM_S4P0W_BODY "s_wait_alu depctr_va_vdst(0)\nglobal_load_b128 v[80:83], %[vo], s[40:41] offset:6144\nglobal_load_b128 v[84:87], %[vo], s[40:41] offset:6656\nglobal_load_b128 v[88:91], %[vo], s[40:41] offset:7168\nglobal_load_b128 v[92:95], %[vo], s[40:41] offset:7680\ns_wait_loadcnt 12\nv_wmma_f32_16x16x16_f16 v[0:7], v[32:35], v[40:43], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[44:47], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[36:39], v[40:43], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[36:39], v[44:47], v[24:31]\ns_wait_alu depctr_va_vdst(0)\nglobal_load_b128 v[32:35], %[vo], s[40:41] offset:8192\nglobal_load_b128 v[36:39], %[vo], s[40:41] offset:8704\nglobal_load_b128 v[40:43], %[vo], s[40:41] offset:9216\nglobal_load_b128 v[44:47], %[vo], s[40:41] offset:9728\ns_wait_loadcnt 12\nv_wmma_f32_16x16x16_f16 v[0:7], v[48:51], v[56:59], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[48:51], v[60:63], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[52:55], v[56:59], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[52:55], v[60:63], v[24:31]\ns_wait_alu depctr_va_vdst(0)\nglobal_load_b128 v[48:51], %[vo], s[40:41] offset:10240\nglobal_load_b128 v[52:55], %[vo], s[40:41] offset:10752\nglobal_load_b128 v[56:59], %[vo], s[40:41] offset:11264\nglobal_load_b128 v[60:63], %[vo], s[40:41] offset:11776\ns_wait_loadcnt 12\nv_wmma_f32_16x16x16_f16 v[0:7], v[64:67], v[72:75], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[64:67], v[76:79], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[68:71], v[72:75], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[68:71], v[76:79], v[24:31]\ns_wait_alu depctr_va_vdst(0)\nglobal_load_b128 v[64:67], %[vo], s[40:41] offset:12288\nglobal_load_b128 v[68:71], %[vo], s[40:41] offset:12800\nglobal_load_b128 v[72:75], %[vo], s[40:41] offset:13312\nglobal_load_b128 v[76:79], %[vo], s[40:41] offset:13824\ns_wait_loadcnt 12\nv_wmma_f32_16x16x16_f16 v[0:7], v[80:83], v[88:91], v[0:7]\nv_wmma_f32_16x16x16_f16 v[8:15], v[80:83], v[92:95], v[8:15]\nv_wmma_f32_16x16x16_f16 v[16:23], v[84:87], v[88:91], v[16:23]\nv_wmma_f32_16x16x16_f16 v[24:31], v[84:87], v[92:95], v[24:31]\n"

#define ASMCL "memory", "scc", "s40", "s41", "s42", "s43", "s44", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", \
              "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v64", "v65", "v66", "v67", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v80", "v81", "v82", "v83", "v84", "v85", "v86", "v87", "v88", "v89", "v90", "v91", "v92", "v93", "v94", "v95"
#define SM2A "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2\n"
#define SM0A "s_nop 7\ns_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 0\n"
// hand-scheduled loop: iteration count n; the loop advances the table window at its start, so the counter s43 starts one step behind
#define ASMRUN(MODE2, PRO, LOOP, BODY)                                                                             \
    do {                                                                                                           \
        if constexpr (MODE2) {                                                                                     \
            asm volatile(SM2A PRO "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES_LO)\n" "s_mov_b32 s42, %[n]\n" "s_mov_b32 s43, 0\n3:\n" LOOP BODY \
                         "s_add_co_i32 s42, s42, -1\ns_cmp_lg_u32 s42, 0\ns_cbranch_scc1 3b\ns_wait_loadcnt 0\n"       \
                         "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES_LO)\n" SM0A                                 \
                         : [t0] "=&s"(t0), [t1] "=&s"(t1), "+{v[0:7]}"(c00), "+{v[8:15]}"(c01), "+{v[16:23]}"(c10), "+{v[24:31]}"(c11) \
                         : [n] "s"(n), [gl] "s"(gl), [gh] "s"(gh), [vo] "v"(vo) : ASMCL);                              \
        } else {                                                                                                   \
            asm volatile(PRO "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES_LO)\n" "s_mov_b32 s42, %[n]\n" "s_mov_b32 s43, 0\n3:\n" LOOP BODY \
                         "s_add_co_i32 s42, s42, -1\ns_cmp_lg_u32 s42, 0\ns_cbranch_scc1 3b\ns_wait_loadcnt 0\n"       \
                         "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES_LO)\n"                                      \
                         : [t0] "=&s"(t0), [t1] "=&s"(t1), "+{v[0:7]}"(c00), "+{v[8:15]}"(c01), "+{v[16:23]}"(c10), "+{v[24:31]}"(c11) \
                         : [n] "s"(n), [gl] "s"(gl), [gh] "s"(gh), [vo] "v"(vo) : ASMCL);                              \
        }                                                                                                          \
    } while (0)

template <int S, int PLACE, int MODE2, int WAIT = 0>
__global__ __launch_bounds__(128) void ak(uint32_t * out, const v8h * g, int steps) {
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t hw;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));
    v8f c00 = {}, c01 = {}, c10 = {}, c11 = {};
    const uint32_t vo = 16u * lane, gl = (uint32_t) (uintptr_t) g, gh = (uint32_t) ((uintptr_t) g >> 32);
    const int n = steps / S;
    uint32_t t0, t1;
    if constexpr (S == 2 && PLACE == 0) { ASMRUN(MODE2, ASM_S2P0_PRO, ASM_S2P0_LOOP, ASM_S2P0_BODY); }
    if constexpr (S == 2 && PLACE == 1) { ASMRUN(MODE2, ASM_S2P1_PRO, ASM_S2P1_LOOP, ASM_S2P1_BODY); }
    if constexpr (S == 3 && PLACE == 0 && WAIT) { ASMRUN(MODE2, ASM_S3P0_PRO, ASM_S3P0_LOOP, ASM_S3P0W_BODY); }
    if constexpr (S == 4 && PLACE == 0 && WAIT) { ASMRUN(MODE2, ASM_S4P0_PRO, ASM_S4P0_LOOP, ASM_S4P0W_BODY); }
    if constexpr (S == 3 && PLACE == 0 && !WAIT) { ASMRUN(MODE2, ASM_S3P0_PRO, ASM_S3P0_LOOP, ASM_S3P0_BODY); }
    if constexpr (S == 3 && PLACE == 1) { ASMRUN(MODE2, ASM_S3P1_PRO, ASM_S3P1_LOOP, ASM_S3P1_BODY); }
    if constexpr (S == 4 && PLACE == 0 && !WAIT) { ASMRUN(MODE2, ASM_S4P0_PRO, ASM_S4P0_LOOP, ASM_S4P0_BODY); }
    if constexpr (S == 4 && PLACE == 1) { ASMRUN(MODE2, ASM_S4P1_PRO, ASM_S4P1_LOOP, ASM_S4P1_BODY); }
    float sum = 0;
    for (int e = 0; e < 8; ++e) sum += c00[e] + c01[e] + c10[e] + c11[e];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
    if (lane == 0) {
        uint32_t * p = out + ((size_t) blockIdx.x * 4 + w) * 4;
        p[0] = (hw >> 9) & 1; p[1] = t0; p[2] = t1; p[3] = __float_as_uint(sum);
    }
}

template <int S, int PLACE, int MODE2, int WAIT = 0>
static void runa(uint32_t * dout, const v8h * g, int steps, int nw, int grid) {
    std::vector<double> v;
    uint32_t sumbits = 0;
    for (int l = 0; l < 15; ++l) {
        CHECK(hipMemset(dout, 0, grid * 4 * 16));
        hipLaunchKernelGGL((ak<S, PLACE, MODE2, WAIT>), dim3(grid), dim3(32 * nw), 0, 0, dout, g, steps);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        std::vector<uint32_t> o(grid * 16);
        CHECK(hipMemcpy(o.data(), dout, grid * 16 * 4, hipMemcpyDeviceToHost));
        for (int b = 0; b < grid; ++b)
            for (int w = 0; w < nw; ++w) {
                const uint32_t * p = &o[(b * 4 + w) * 4];
                v.push_back((double) (uint32_t) (p[2] - p[1]) / (steps * 4.0));
                sumbits = p[3];
            }
    }
    std::sort(v.begin(), v.end());
    std::printf("RESULT expert_gemm ASM%s S %d place %s mode %d waves/block %d: cycles/WMMA median %.2f (min %.2f p90 %.2f) checksum %08x\n", WAIT ? "+vdst0" : "", S, PLACE ? "late " : "early", MODE2 ? 2 : 0, nw, v[v.size() / 2], v.front(), v[v.size() * 9 / 10], sumbits);
}

template <int S, int PLACE>
static void run(uint32_t * dout, const v8h * g, int steps, int nw, int grid, bool print, double * cpw = nullptr, uint32_t * chk = nullptr) {
    std::vector<double> v;
    uint32_t sumbits = 0;
    for (int l = 0; l < 15; ++l) {
        CHECK(hipMemset(dout, 0, grid * 4 * 16));
        hipLaunchKernelGGL((gk<S, PLACE>), dim3(grid), dim3(32 * nw), 0, 0, dout, g, steps);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        std::vector<uint32_t> o(grid * 16);
        CHECK(hipMemcpy(o.data(), dout, grid * 16 * 4, hipMemcpyDeviceToHost));
        for (int b = 0; b < grid; ++b)
            for (int w = 0; w < nw; ++w) {
                const uint32_t * p = &o[(b * 4 + w) * 4];
                v.push_back((double) (uint32_t) (p[2] - p[1]) / (steps * 4.0));
                sumbits = p[3];
            }
    }
    std::sort(v.begin(), v.end());
    if (cpw) *cpw = v[v.size() / 2];
    if (chk) *chk = sumbits;
    if (print) std::printf("RESULT expert_gemm S %d place %s waves/block %d: cycles/WMMA median %.2f (min %.2f p90 %.2f) checksum %08x\n", S, PLACE ? "late " : "early", nw, v[v.size() / 2], v.front(), v[v.size() * 9 / 10], sumbits);
}

template <int S, int PLACE>
static void one(uint32_t * dout, const v8h * g, int steps, int nw, int grid) {
    CHECK(hipMemset(dout, 0, grid * 4 * 16));
    hipLaunchKernelGGL((gk<S, PLACE>), dim3(grid), dim3(32 * nw), 0, 0, dout, g, steps);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    std::printf("RESULT one S %d place %d launched\n", S, PLACE);
}

int main(int argc, char ** argv) {
    const hipDeviceProp_t prop = require_arch();
    std::printf("device %s (%s)\n", prop.name, prop.gcnArchName);
    int steps = 480;  // divisible by 2, 3, 4
    std::vector<_Float16> h(32 * 4 * 32 * 8);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (_Float16) (0.03125f * (1 + (i % 7)));
    v8h * g;
    uint32_t * dout;
    CHECK(hipMalloc(&g, h.size() * 2));
    CHECK(hipMemcpy(g, h.data(), h.size() * 2, hipMemcpyHostToDevice));
    const int grid = prop.multiProcessorCount;  // one block per CU
    CHECK(hipMalloc(&dout, grid * 64));
    for (int i = 1; i + 3 < argc; ++i) {
        if (std::string(argv[i]) == "--one") {
            const int S = std::atoi(argv[i + 1]), P = std::atoi(argv[i + 2]), nw = std::atoi(argv[i + 3]);
            const int gr = 2 * prop.multiProcessorCount;
            CHECK(hipFree(dout)); CHECK(hipMalloc(&dout, gr * 64));
            if (S == 2) (P ? one<2, 1> : one<2, 0>)(dout, g, 96, nw, gr);
            if (S == 3) (P ? one<3, 1> : one<3, 0>)(dout, g, 96, nw, gr);
            if (S == 4) (P ? one<4, 1> : one<4, 0>)(dout, g, 96, nw, gr);
            return 0;
        }
    }
    if (argc > 1) steps = std::atoi(argv[1]);
    for (int nw : {2, 4}) {
        run<2, 0>(dout, g, steps, nw, grid, true); run<2, 1>(dout, g, steps, nw, grid, true);
        run<3, 0>(dout, g, steps, nw, grid, true); run<3, 1>(dout, g, steps, nw, grid, true);
        run<4, 0>(dout, g, steps, nw, grid, true); run<4, 1>(dout, g, steps, nw, grid, true);
        run<2, 2>(dout, g, steps, nw, grid, true); run<3, 2>(dout, g, steps, nw, grid, true); run<4, 2>(dout, g, steps, nw, grid, true);
        runa<2, 0, 0>(dout, g, steps, nw, grid); runa<2, 0, 1>(dout, g, steps, nw, grid); runa<2, 1, 0>(dout, g, steps, nw, grid); runa<2, 1, 1>(dout, g, steps, nw, grid);
        runa<3, 0, 0>(dout, g, steps, nw, grid); runa<3, 0, 1>(dout, g, steps, nw, grid); runa<3, 1, 0>(dout, g, steps, nw, grid); runa<3, 1, 1>(dout, g, steps, nw, grid);
        runa<3, 0, 1, 1>(dout, g, steps, nw, grid); runa<4, 0, 1, 1>(dout, g, steps, nw, grid);
        runa<4, 0, 0>(dout, g, steps, nw, grid); runa<4, 0, 1>(dout, g, steps, nw, grid); runa<4, 1, 0>(dout, g, steps, nw, grid); runa<4, 1, 1>(dout, g, steps, nw, grid);
    }
    return 0;
}
