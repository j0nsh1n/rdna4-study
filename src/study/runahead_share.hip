// N16 part 2: does the burst of ~8 WMMA issues belong to the wave (H1) or to the SIMD (H2)?
// Block of 2*nw waves; waves 0 and 1 are the oldest on SIMD 0 and SIMD 1 (placement: simd_map.hip). Those oldest waves issue only K0 independent-accumulator
// WMMAs and end; every younger wave issues 96. If the limit is per wave, the younger wave's first burst is 8 whatever K0 is; if one queue of 8 is shared,
// the younger wave's first burst is 8 - K0 (older wave's WMMAs still queued) and the total outstanding stays 8.
// Usage: runahead_share <nw 2..4> <f16|fp8> <K0 in 0,2,4,6,8,12>   (for rocprofv3 --att; the program prints the wave-to-SIMD placement)
#include "../harness.h"
#include <string>
#define F16(A) "v_wmma_f32_16x16x16_f16 " A ", v[0:3], v[4:7], " A "\n"
#define FP8(A) "v_wmma_f32_16x16x16_fp8_fp8 " A ", v[0:1], v[4:5], " A "\n"
#define A0 "v[16:23]"
#define A1 "v[24:31]"
#define A2 "v[32:39]"
#define A3 "v[40:47]"
#define A4 "v[48:55]"
#define A5 "v[56:63]"
#define A6 "v[64:71]"
#define A7 "v[72:79]"
#define S2(W) W(A0) W(A1)
#define S4(W) S2(W) W(A2) W(A3)
#define S6(W) S4(W) W(A4) W(A5)
#define S8(W) S6(W) W(A6) W(A7)
#define S12(W) S8(W) S4(W)
#define S96(W) S8(W) S8(W) S8(W) S8(W) S8(W) S8(W) S8(W) S8(W) S8(W) S8(W) S8(W) S8(W)
#define CLOB "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","v32","v33","v34","v35","v36","v37","v38","v39","v40","v41","v42","v43","v44","v45","v46","v47","v48","v49","v50","v51","v52","v53","v54","v55","v56","v57","v58","v59","v60","v61","v62","v63","v64","v65","v66","v67","v68","v69","v70","v71","v72","v73","v74","v75","v76","v77","v78","v79"
#define KERNEL(NAME, W)                                                                                            \
    __global__ __launch_bounds__(256) void NAME(uint32_t * out, int k0) {                                          \
        const int w = threadIdx.x / 32;                                                                            \
        uint32_t hw;                                                                                               \
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));                                          \
        if ((threadIdx.x & 31) == 0) out[blockIdx.x * 16 + w] = hw;                                                \
        __syncthreads();                                                                                           \
        if (w >= 2) {                                                                                              \
            asm volatile(S96(W) ::: CLOB);                                                                         \
        } else if (k0 == 2) { asm volatile(S2(W) ::: CLOB); }                                                      \
        else if (k0 == 4) { asm volatile(S4(W) ::: CLOB); }                                                        \
        else if (k0 == 6) { asm volatile(S6(W) ::: CLOB); }                                                        \
        else if (k0 == 8) { asm volatile(S8(W) ::: CLOB); }                                                        \
        else if (k0 == 12) { asm volatile(S12(W) ::: CLOB); }                                                      \
    }
KERNEL(k_f16, F16)
KERNEL(k_fp8, FP8)
int main(int argc, char ** argv) {
    const hipDeviceProp_t prop = require_arch();
    const int nw = argc > 1 ? std::atoi(argv[1]) : 2;
    const std::string kind = argc > 2 ? argv[2] : "f16";
    const int k0 = argc > 3 ? std::atoi(argv[3]) : 4;
    uint32_t * d;
    const int grid = prop.multiProcessorCount;
    CHECK(hipMalloc(&d, grid * 64));
    CHECK(hipMemset(d, 0, grid * 64));
    hipLaunchKernelGGL(kind == "f16" ? k_f16 : k_fp8, dim3(grid), dim3(64 * nw), 0, 0, d, k0);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    std::vector<uint32_t> h(grid * 16);
    CHECK(hipMemcpy(h.data(), d, grid * 64, hipMemcpyDeviceToHost));
    std::string p;
    for (int w = 0; w < 2 * nw; ++w) p += (char) ('0' + ((h[16 + w] >> 9) & 1));
    std::printf("RESULT runahead_share %s nw %d K0 %d: block 1 SIMD bit per wave 0..%d: %s\n", kind.c_str(), nw, k0, 2 * nw - 1, p.c_str());
    return 0;
}
