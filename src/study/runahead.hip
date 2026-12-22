// N16: issue-queue model. nw waves per SIMD (block of 2*nw waves; waves w and w+2 share a SIMD, see simd_map.hip) each run a loop-free
// chain of 192 independent-accumulator WMMAs (8 accumulators round-robin, so no dependency limits issue), after a barrier so all start together.
// Kinds: f16 (16 cycles), fp8 (8 cycles), f16mov / fp8mov (each WMMA followed by an independent v_mov_b32).
// Usage: runahead <nw 1..4> <f16|fp8|f16mov|fp8mov>
// Meant for rocprofv3 --att (issue times); the program itself only prints the placement (waves per SIMD of block 1).
#include "../harness.h"
#include <string>
#define F16(A) "v_wmma_f32_16x16x16_f16 " A ", v[0:3], v[4:7], " A "\n"
#define FP8(A) "v_wmma_f32_16x16x16_fp8_fp8 " A ", v[0:1], v[4:5], " A "\n"
#define MOV "v_mov_b32 v80, v81\n"
#define NOM ""
#define R8(W, M) W("v[16:23]") M W("v[24:31]") M W("v[32:39]") M W("v[40:47]") M W("v[48:55]") M W("v[56:63]") M W("v[64:71]") M W("v[72:79]") M
#define R24(W, M) R8(W, M) R8(W, M) R8(W, M)
#define CLOB "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","v32","v33","v34","v35","v36","v37","v38","v39","v40","v41","v42","v43","v44","v45","v46","v47","v48","v49","v50","v51","v52","v53","v54","v55","v56","v57","v58","v59","v60","v61","v62","v63","v64","v65","v66","v67","v68","v69","v70","v71","v72","v73","v74","v75","v76","v77","v78","v79","v80","v81"
#define ZERO "v_mov_b32 v0, 0\nv_mov_b32 v1, 0\nv_mov_b32 v2, 0\nv_mov_b32 v3, 0\nv_mov_b32 v4, 0\nv_mov_b32 v5, 0\nv_mov_b32 v6, 0\nv_mov_b32 v7, 0\nv_mov_b32 v81, 0\n"
#define KERNEL(NAME, W, M)                                                                                   \
    __global__ __launch_bounds__(256) void NAME(uint32_t * out) {                                            \
        uint32_t hw;                                                                                         \
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));                                    \
        if ((threadIdx.x & 31) == 0) out[blockIdx.x * 16 + threadIdx.x / 32] = hw;                           \
        __syncthreads();                                                                                    \
        asm volatile(R24(W, M) R24(W, M) R24(W, M) R24(W, M) R24(W, M) R24(W, M) R24(W, M) R24(W, M) ::: CLOB); \
    }
KERNEL(k_f16, F16, NOM)
KERNEL(k_fp8, FP8, NOM)
KERNEL(k_f16mov, F16, MOV)
KERNEL(k_fp8mov, FP8, MOV)
int main(int argc, char ** argv) {
    const hipDeviceProp_t prop = require_arch();
    const int nw = argc > 1 ? std::atoi(argv[1]) : 1;
    const std::string kind = argc > 2 ? argv[2] : "f16";
    uint32_t * d;
    const int grid = prop.multiProcessorCount;
    CHECK(hipMalloc(&d, grid * 64));
    CHECK(hipMemset(d, 0, grid * 64));
    void (*kf)(uint32_t *) = kind == "f16" ? k_f16 : kind == "fp8" ? k_fp8 : kind == "f16mov" ? k_f16mov : k_fp8mov;
    hipLaunchKernelGGL(kf, dim3(grid), dim3(64 * nw), 0, 0, d);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    std::vector<uint32_t> h(grid * 16);
    CHECK(hipMemcpy(h.data(), d, grid * 64, hipMemcpyDeviceToHost));
    int c[2] = {0, 0};
    for (int w = 0; w < 2 * nw; ++w) c[(h[1 * 16 + w] >> 9) & 1]++;
    std::printf("RESULT runahead %s nw %d: block 1 waves per SIMD (bit9 0,1): %d,%d; 192 WMMAs per wave\n", kind.c_str(), nw, c[0], c[1]);
    return 0;
}
