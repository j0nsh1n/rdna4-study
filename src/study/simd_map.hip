// N13: which SIMD does each wave of a block land on? Prints, per block size (waves), the distribution of (simd id) over the waves of each block.
// HW_ID1 bits are decoded two ways: simd = bits [9:8] (gfx12 layout) and bit 9 only (what the N10-N12 probes recorded).
#include "../harness.h"
#include <map>
#include <vector>
__global__ __launch_bounds__(512) void k(uint32_t * out) {
    uint32_t hw; asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(hw));
    if ((threadIdx.x & 31) == 0) out[blockIdx.x * 16 + threadIdx.x / 32] = hw;
    // keep the wave alive long enough that all waves of the block are resident together
    for (int i = 0; i < 2000; ++i) asm volatile("s_nop 15");
}
int main() {
    const hipDeviceProp_t prop = require_arch();
    std::printf("device %s CUs %d\n", prop.name, prop.multiProcessorCount);
    uint32_t * d; const int grid = prop.multiProcessorCount; CHECK(hipMalloc(&d, grid * 64));
    for (int nw : {1, 2, 4, 8}) {
        CHECK(hipMemset(d, 0, grid * 64));
        hipLaunchKernelGGL(k, dim3(grid), dim3(32 * nw), 0, 0, d);
        CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
        std::vector<uint32_t> h(grid * 16); CHECK(hipMemcpy(h.data(), d, grid * 64, hipMemcpyDeviceToHost));
        std::map<std::string, int> hist, hist1;
        for (int b = 0; b < grid; ++b) {
            int c[4] = {0, 0, 0, 0}, c1[2] = {0, 0};
            for (int w = 0; w < nw; ++w) { c[(h[b * 16 + w] >> 8) & 3]++; c1[(h[b * 16 + w] >> 9) & 1]++; }
            char s[64], s1[64]; std::snprintf(s, 64, "simd[9:8] counts %d,%d,%d,%d", c[0], c[1], c[2], c[3]); std::snprintf(s1, 64, "bit9 counts %d,%d", c1[0], c1[1]);
            hist[s]++; hist1[s1]++;
        }
        if (nw == 4 || nw == 8) { std::map<std::string, int> pat; for (int b = 0; b < grid; ++b) { std::string t; for (int w = 0; w < nw; ++w) t += (char) ('0' + ((h[b * 16 + w] >> 9) & 1)); pat[t]++; } for (auto & kv : pat) std::printf("   per-wave bit9 pattern (wave 0..%d): %s  blocks %d\n", nw - 1, kv.first.c_str(), kv.second); }
        std::printf("waves/block %d:\n", nw);
        for (auto & kv : hist) std::printf("   %-34s blocks %d\n", kv.first.c_str(), kv.second);
        for (auto & kv : hist1) std::printf("   %-34s blocks %d\n", kv.first.c_str(), kv.second);
    }
    return 0;
}
