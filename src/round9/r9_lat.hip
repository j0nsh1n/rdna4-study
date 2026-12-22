// Round 9, item E: single-wave dependent-load latency at chosen buffer sizes, each labelled with the memory clock
// (gpu_metrics current_uclk, sysfs read only) read right before and right after it.
//
// Usage: r9_lat lat  <KiB[,KiB...]> [trials=5] [walk=random] [min_ms=0]
//                                                 steady points: random walk over the whole buffer, a warming pass of
//                                                 min(nodes, 524288) steps first, as mem_latency.hip's `chase`; sizes of
//                                                 64 MiB and above also get the "fresh" point (4096-step warm-up).
//                                                 walk: random, page (increasing order, next = node + 1) or both (item E2).
//                                                 min_ms: repeat the trials of one point until at least that long (a first
//                                                 trial is thrown away to time one); every RESULT line carries t0_ns and
//                                                 t1_ns (CLOCK_MONOTONIC, the window of the timed trials, for labelling a
//                                                 point by the sampler's memory-clock readings during it)
//        r9_lat cold <KiB[,KiB...]>              one trial per size straight after its chain is built, short warm-up
//                                                 (min(nodes, 262144); 4096 from 128 MiB up), for processes started on an idle
//                                                 card: uclk_process_start is the reading before the first allocation
//        r9_lat gap  <KiB> <gap_ms[,gap_ms...]> [reps=5] [timed=8192] [break]
//                                                 A1-p2's idle gap, in one process; see gap_mode below. RESULT lines
//                                                 add kind (ref or gap), seq, gap_ms, rep, warm, timed, warm_pointer,
//                                                 uclk_gap_start, copy_done_ns (gap start) and deadline_ns.
// The chase kernel, the chain builder and the pointer check are mem_latency.hip's, included as they are (its main is
// renamed). RESULT lines use the keys of the analysis (scripts/round9/analyse_hier.py).
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <time.h>
#define main r9_mem_latency_main
#include "../study/mem_latency.hip"
#undef main

static int uclk_now() {
    const char * d = std::getenv("DRM_DEVICE");
    if (!d) return -1;
    FILE * f = std::fopen((std::string(d) + "/gpu_metrics").c_str(), "rb");
    if (!f) return -1;
    unsigned char b[64];
    const size_t n = std::fread(b, 1, sizeof b, f);
    std::fclose(f);
    return n >= 60 ? (int) (b[58] | (b[59] << 8)) : -1;
}

static long long mono_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long) t.tv_sec * 1000000000LL + t.tv_nsec;
}

static std::vector<double> parse_list(const char * s) {
    std::vector<double> v;
    for (const char * p = s; *p;) {
        v.push_back(std::atof(p));
        const char * q = std::strchr(p, ',');
        if (!q) break;
        p = q + 1;
    }
    return v;
}

static void sleep_until_ns(long long when) {
    for (long long now = mono_ns(); now < when; now = mono_ns()) {
        const long long d = when - now;
        timespec ts{(time_t) (d / 1000000000LL), (long) (d % 1000000000LL)};
        nanosleep(&ts, nullptr);
    }
}

// Strict number parsing for gap mode: the whole text must be a finite number inside [lo, hi].
static bool num_in(const char * s, double lo, double hi, double * out) {
    // No leading space, no hex: plain decimal text only.
    if (!s || !*s || std::isspace((unsigned char) s[0]) || std::strpbrk(s, "xX")) return false;
    char * end = nullptr;
    errno = 0;
    const double v = std::strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v) || v < lo || v > hi) return false;
    if (lo >= 0 && std::signbit(v)) return false;  // -0 passes v < lo

    *out = v;
    return true;
}

// A comma-separated list of numbers in [lo, hi], with no empty element.
static bool list_in(const char * s, double lo, double hi, std::vector<double> * out) {
    std::string t(s ? s : "");
    if (t.empty()) return false;
    size_t a = 0;
    for (;;) {
        const size_t b = t.find(',', a);
        double v;
        if (!num_in(t.substr(a, b == std::string::npos ? std::string::npos : b - a).c_str(), lo, hi, &v)) return false;
        out->push_back(v);
        if (b == std::string::npos) return true;
        a = b + 1;
    }
}

static bool int_in(const char * s, double lo, double hi, double * out) {
    return num_in(s, lo, hi, out) && *out == std::floor(*out);
}

// A1-p2: the chase after an in-process idle gap. Per gap and rep: a warm-up kernel walks `warm` steps of the random
// chain; after its copy-back and a device sync the gap starts (copy_done_ns), with nothing queued on the GPU; at the
// deadline the timed kernel walks `timed` steps from where the warm-up stopped. Each rep continues the chain where the
// previous one stopped, so successive reps read new lines until the chain wraps. Clock reads in the gap, only for gaps
// of 20 ms and more: one right after copy_done (uclk_gap_start) and one 10 ms before the deadline (uclk_before); else
// both are -1. No sysfs read sits between the deadline and the launch. For an ABBA order, list the gaps in that order
// with reps 1 (seq numbers the rows). `ref` rows (the first and last
// rows) walk warm-up and timed steps in one launch: the same-launch figure. The warm figure the gaps are compared
// with is gap 0, which crosses a launch boundary like every gap row (L2 does not survive it). With `break` as the
// last argument the timed kernels are k_chase_broken (independent loads from one node), whose pointer must read WRONG.
static int gap_mode(int argc, char ** argv) {
    const bool brk = argc >= 4 && std::string(argv[argc - 1]) == "break";
    const int n = brk ? argc - 1 : argc;
    double kib = 0, reps_d = 5, timed_d = 8192;
    std::vector<double> gaps;
    const bool ok_args = n >= 4 && n <= 6 && int_in(argv[2], 1, 4194304, &kib) && list_in(argv[3], 0, 60000, &gaps) &&
                         (n < 5 || int_in(argv[4], 1, 1000, &reps_d)) &&
                         (n < 6 || int_in(argv[5], 16, 4194304, &timed_d)) && ((uint32_t) timed_d) % 16 == 0;
    if (!ok_args) {
        // chase() walks in blocks of 16 steps, so the pointer check needs a multiple of 16.
        std::fprintf(stderr, "usage: r9_lat gap <KiB 3..4194304> <gap_ms 0..60000[,...]> [reps 1..1000] "
                             "[timed 16..4194304, a multiple of 16] [break]\n");
        return 2;
    }
    const int reps = (int) reps_d;
    const uint32_t timed = (uint32_t) timed_d;
    const size_t bytes = (size_t) (kib * 1024);
    const size_t nodes = bytes / 128;
    if (nodes <= 16) {
        // chase() walks in blocks of 16 steps: a chain of 16 nodes or fewer returns to its start after every block.
        std::fprintf(stderr, "gap: the chain needs more than 16 nodes (KiB >= 3)\n");
        return 2;
    }
    if (nodes == 32) {
        // Walk lengths are multiples of 16, so modulo 32 they are 0 or 16: warm and timed must both be 16, and then
        // warm + timed is 0. No length can be checked.
        std::fprintf(stderr, "gap: 4 KiB (32 nodes) is refused: no walk length lets the pointer check fail\n");
        return 2;
    }
    uint32_t warm = (uint32_t) std::min<size_t>((nodes + 15) / 16 * 16, 262144);
    if (kib >= 131072) warm = 4096;
    // A walk whose length is a multiple of the chain ends where it started, so a walk of zero steps would pass. That
    // holds for the warm-up (warm), the timed walk (timed) and the ref rows (warm + timed in one launch).
    if (timed % nodes == 0) {
        std::fprintf(stderr, "gap: timed (%u) is a multiple of the chain length (%zu nodes); the pointer check could "
                             "not fail\n",
                     timed, nodes);
        return 2;
    }
    for (int i = 0; warm % nodes == 0 || ((uint64_t) warm + timed) % nodes == 0; ++i) {
        if (i > 2) {
            std::fprintf(stderr, "gap: no warm-up length near %u makes warm and warm + timed both miss a multiple of "
                                 "the chain (%zu nodes); pick another timed\n",
                         warm, nodes);
            return 2;
        }
        warm += 16;
    }
    // The arguments are checked before the GPU (or its sysfs files) is touched.
    const int uc_start = uclk_now();
    const hipDeviceProp_t prop = require_arch();
    std::printf("device %s (%s), r9_lat gap uclk_process_start %d warm %u timed %u%s\n", prop.name, prop.gcnArchName,
                uc_start, warm, timed, brk ? " BREAK (k_chase_broken)" : "");
    Ctx c;
    c.bytes = bytes;
    CHECK(hipMalloc(&c.buf, c.bytes));
    CHECK(hipMalloc(&c.out, 64));
    mem::clocks("r9_lat-start");
    std::vector<uint32_t> order;
    const uint64_t start = mem::build_chase(c.buf, nodes, 128, true, 7, &order);
    const auto at = [&](uint64_t step) { return (uint64_t) c.buf + (uint64_t) order[step % nodes] * 128; };
    if (at(0) != start) {
        std::fprintf(stderr, "gap: the chain's start node is not order[0]; the expected pointers would be wrong\n");
        return 1;
    }
    mem::cool_down();
    uint64_t pos = 0;  // steps walked so far along the chain
    int seq = 0;
    // One launch; returns the final pointer and the per-step figures.
    // `clear` = zero the result slot first; the timed launch after a gap skips it (the slot is cleared before the gap),
    // so the chase is the first GPU work after the gap.
    const auto launch = [&](bool broken, uint64_t from, uint32_t w, uint32_t t, uint64_t * o, bool clear) {
        if (clear) CHECK(hipMemset(c.out, 0, 64));
        if (broken) {
            hipLaunchKernelGGL(k_chase_broken, dim3(1), dim3(32), 0, 0, from, w, t, c.out);
        } else {
            hipLaunchKernelGGL(k_chase, dim3(1), dim3(32), 0, 0, from, w, t, c.out);
        }
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(o, c.out, 4 * sizeof(uint64_t), hipMemcpyDeviceToHost));
    };
    const auto ref_row = [&]() {
        uint64_t o[4];
        const int u0 = uclk_now();
        const long long t0 = mono_ns();
        launch(brk, at(pos), warm, timed, o, true);
        const long long t1 = mono_ns();
        const int u1 = uclk_now();
        const bool ok = o[2] == at(pos + warm + timed);
        pos += warm + timed;
        std::printf("RESULT r9_lat mode=gap kind=ref seq=%d walk=random KiB=%.0f gap_ms=-1 rep=0 warm=%u timed=%u "
                    "cycles=%.1f ns=%.2f pointer=%s warm_pointer=na uclk_gap_start=-1 uclk_before=%d uclk_after=%d "
                    "uclk_process_start=%d trials=1 copy_done_ns=-1 deadline_ns=-1 t0_ns=%lld t1_ns=%lld\n",
                    seq++, kib, warm, timed, (double) o[0] / timed, (double) o[1] * 10.0 / timed, ok ? "ok" : "WRONG",
                    u0, u1, uc_start, t0, t1);
        std::fflush(stdout);
        c.fail |= !ok;
    };
    ref_row();
    bool stop = false;
    for (double g : gaps) {
        for (int r = 0; r < reps && !stop; ++r) {
            uint64_t o[4];
            launch(false, at(pos), warm, 0u, o, true);
            CHECK(hipMemset(c.out, 0, 64));
            CHECK(hipDeviceSynchronize());
            const long long copy_done = mono_ns();
            const bool warm_ok = o[2] == at(pos + warm);
            pos += warm;
            if (!warm_ok) {
                // A wrong pointer is not chased further: it could point anywhere.
                std::printf("RESULT r9_lat mode=gap kind=gap seq=%d walk=random KiB=%.0f gap_ms=%.3f rep=%d warm=%u "
                            "timed=%u cycles=nan ns=nan pointer=WRONG warm_pointer=WRONG uclk_gap_start=-1 "
                            "uclk_before=-1 uclk_after=-1 uclk_process_start=%d trials=1 copy_done_ns=%lld "
                            "deadline_ns=-1 t0_ns=-1 t1_ns=-1\n",
                            seq++, kib, g, r, warm, timed, uc_start, copy_done);
                std::fflush(stdout);
                c.fail = true;
                stop = true;  // a wrong warm-up means the chain or the card is not as built: end the run
                break;
            }
            const long long deadline = copy_done + (long long) (g * 1e6);
            // Short gaps get no sysfs reads at all (a read takes 0.1 to 1 ms or more); their clock comes from the
            // sampler.
            int ug = -1, u0 = -1;
            if (g >= 20) {
                ug = uclk_now();
                sleep_until_ns(deadline - 10000000LL);
                u0 = uclk_now();
            }
            sleep_until_ns(deadline);
            const long long t0 = mono_ns();
            launch(brk, at(pos), 0u, timed, o, false);
            const long long t1 = mono_ns();
            const int u1 = uclk_now();
            const bool ok = o[2] == at(pos + timed);
            pos += timed;
            std::printf("RESULT r9_lat mode=gap kind=gap seq=%d walk=random KiB=%.0f gap_ms=%.3f rep=%d warm=%u "
                        "timed=%u cycles=%.1f ns=%.2f pointer=%s warm_pointer=ok uclk_gap_start=%d uclk_before=%d "
                        "uclk_after=%d uclk_process_start=%d trials=1 copy_done_ns=%lld deadline_ns=%lld t0_ns=%lld "
                        "t1_ns=%lld\n",
                        seq++, kib, g, r, warm, timed, (double) o[0] / timed, (double) o[1] * 10.0 / timed,
                        ok ? "ok" : "WRONG", ug, u0, u1, uc_start, copy_done, deadline, t0, t1);
            std::fflush(stdout);
            c.fail |= !ok;
        }
    }
    if (!stop) ref_row();
    mem::clocks("r9_lat-end");
    mem::report_hottest();
    return c.fail ? 1 : 0;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: r9_lat lat|cold <KiB,...> [trials] | r9_lat gap <KiB> <gap_ms,...> [reps] [timed] [break]\n");
        return 2;
    }
    if (std::string(argv[1]) == "gap") return gap_mode(argc, argv);
    const int uc_start = uclk_now();
    const hipDeviceProp_t prop = require_arch();
    const std::string mode = argv[1];
    const std::vector<double> sizes = parse_list(argv[2]);
    const int trials = argc > 3 ? std::atoi(argv[3]) : 5;
    const std::string walks = argc > 4 ? argv[4] : "random";
    const double min_ms = argc > 5 ? std::atof(argv[5]) : 0.0;
    if (walks != "random" && walks != "page" && walks != "both") {
        std::fprintf(stderr, "walk must be random, page or both\n");
        return 2;
    }
    if (mode != "lat" && mode != "cold") {
        std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    }
    std::printf("device %s (%s), r9_lat %s uclk_process_start %d\n", prop.name, prop.gcnArchName, mode.c_str(), uc_start);
    Ctx c;
    double maxkib = 0;
    for (double k : sizes) maxkib = std::max(maxkib, k);
    c.bytes = (size_t) (maxkib * 1024);
    CHECK(hipMalloc(&c.buf, c.bytes));
    CHECK(hipMalloc(&c.out, 64));
    CHECK(hipMalloc(&c.sink, 512 * 256 * 4));
    mem::clocks("r9_lat-start");
    const uint32_t timed = 8192;
    for (double kib : sizes) {
        const size_t nodes = (size_t) (kib * 1024) / 128;
        for (int wi = 0; wi < 2; ++wi) {
            const bool page = wi == 1;
            if ((walks == "random" && page) || (walks == "page" && !page)) {
                continue;
            }
            std::vector<uint32_t> order;
            const uint64_t start = mem::build_chase(c.buf, nodes, 128, !page, 7, &order);
            uint32_t warm = (uint32_t) std::min<size_t>((nodes + 15) / 16 * 16, mode == "cold" ? 262144 : 524288);
            if (mode == "cold" && kib >= 131072) warm = 4096;
            mem::cool_down();
            for (int pass = 0; pass < (mode == "lat" && kib >= 65536 && !page ? 2 : 1); ++pass) {
                const uint32_t w = pass ? 4096 : warm;
                const uint64_t expect = (uint64_t) c.buf + (uint64_t) order[(w + timed) % nodes] * 128;
                int n_trials = mode == "cold" ? 1 : trials;
                if (min_ms > 0 && mode == "lat") {
                    const long long a0 = mono_ns();
                    run_chase(c, start, expect, w, timed, 1);  // thrown away: times one trial
                    const double one_ms = (mono_ns() - a0) * 1e-6;
                    n_trials = std::max(trials, (int) std::min(400.0, std::ceil(min_ms / std::max(one_ms, 1e-3))));
                }
                const int u0 = uclk_now();
                const long long t0 = mono_ns();
                const Lat l = run_chase(c, start, expect, w, timed, n_trials);
                const long long t1 = mono_ns();
                const int u1 = uclk_now();
                std::printf("RESULT r9_lat mode=%s walk=%s KiB=%.0f cycles=%.1f ns=%.2f pointer=%s uclk_before=%d uclk_after=%d "
                            "uclk_process_start=%d trials=%d t0_ns=%lld t1_ns=%lld\n", mode.c_str(),
                            page ? "page" : (pass ? "random_fresh" : "random"), kib, l.cyc, l.ns, l.ok ? "ok" : "WRONG", u0, u1,
                            uc_start, n_trials, t0, t1);
                std::fflush(stdout);
                c.fail |= !l.ok;
            }
        }
    }
    mem::clocks("r9_lat-end");
    mem::report_hottest();
    return c.fail ? 1 : 0;
}
