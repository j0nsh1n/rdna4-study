
int main(int argc, char ** argv) {
    const hipDeviceProp_t prop = require_arch();
    std::printf("device %s (%s)\n", prop.name, prop.gcnArchName);
    int steps = argc > 1 && argv[1][0] != '-' ? std::atoi(argv[1]) : 480;
    const bool one = argc > 4 && std::string(argv[1]) == "--one";
    std::vector<_Float16> h(64 * 4 * 32 * 8);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (_Float16) (0.03125f * (1 + (i % 7)));
    v8h * g; uint32_t * dout;
    CHECK(hipMalloc(&g, h.size() * 2)); CHECK(hipMemcpy(g, h.data(), h.size() * 2, hipMemcpyHostToDevice));
    const int grid = prop.multiProcessorCount;
    CHECK(hipMalloc(&dout, grid * 64));
    if (one) {  // --one VARIANT_INDEX MODE NW : one short launch for a thread trace
        const int v = std::atoi(argv[2]), mode = std::atoi(argv[3]), nw = std::atoi(argv[4]);
        CHECK(hipFree(dout)); CHECK(hipMalloc(&dout, 2 * grid * 64));
        VARS[v].launch(mode, dim3(2 * grid), dim3(32 * nw), dout, g, 96);
        CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
        std::printf("one %s mode %d nw %d\n", VARS[v].name, mode, nw);
        return 0;
    }
    std::printf("variant  (S sets, PD blocks ahead, E=loads before the block's WMMAs, L=after, guard 0 none 1 exact va_vdst per fragment 2 va_vdst(0))\n");
    for (int nw : {2, 4}) {
        for (int v = 0; v < NVARS; ++v) {
            double med[3] = {0, 0, 0}; int wrong[3] = {0, 0, 0}, tot[3] = {0, 0, 0}, simd_bad = 0; uint32_t ref = 0;
            for (int mode : {0, 2}) {
                std::vector<double> t;
                for (int l = 0; l < 15; ++l) {
                    CHECK(hipMemset(dout, 0, grid * 64));
                    VARS[v].launch(mode, dim3(grid), dim3(32 * nw), dout, g, steps);
                    CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
                    std::vector<uint32_t> o(grid * 16);
                    CHECK(hipMemcpy(o.data(), dout, grid * 64, hipMemcpyDeviceToHost));
                    for (int b = 0; b < grid; ++b) for (int w = 0; w < nw; ++w) {
                        const uint32_t * p = &o[(b * 4 + w) * 4];
                        if (l > 0) t.push_back((double) (uint32_t) (p[2] - p[1]) / (steps * 4.0));  // launch 0 is a warm-up for timing only (checksums use every launch)
                        if (mode == 0 && l == 0 && b == 0 && w == 0) ref = p[3];
                        ++tot[mode]; wrong[mode] += (p[3] != ref);
                        if (w < 2 && mode == 0 && l == 1) { /* waves alternate SIMDs: wave w and w+2 share one (src/study/simd_map.hip) */ }
                    }
                }
                std::sort(t.begin(), t.end()); med[mode] = t[t.size() / 2];
            }
            std::printf("RESULT gemm2 %-14s waves/block %d (%d wave(s)/SIMD, ideal %d cycles/WMMA per wave): mode0 %6.2f  mode2 %6.2f   waves with wrong checksum: mode0 %d/%d  mode2 %d/%d %s\n", VARS[v].name, nw, nw / 2, 8 * nw, med[0], med[2], wrong[0], tot[0], wrong[2], tot[2], (wrong[0] || wrong[2]) ? "  <-- WRONG" : "");
            std::fflush(stdout);
        }
    }
    return 0;
}
