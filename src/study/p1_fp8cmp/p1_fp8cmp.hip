// Exact-output harness for the llama.cpp FP8 WMMA kernel (route b3): builds the kernel from a given
// fp8.cu (extract.py writes fp8_kernel.h), runs fixed inputs for every 3B/8B Llama shape and N in
// {9,64,128,512,1536,77,513,1537} over three kept-apart input sets, and writes raw dst buffers plus a
// sha256 manifest so two folders can be compared byte for byte with scripts/mvfq/p1-compare.sh.
//
// Usage: p1_fp8cmp --out DIR [--filter SUBSTR ...] [--nanflip]
//   --filter keeps only cases whose file name contains SUBSTR (repeatable; e.g. a shape "4096x4096").
//   --nanflip flips only the sign bit of the nan set's quiet-NaN scale (0x7FC00000 ->
//   0xFFC00000) on the nan-nan files; every other scale and input is unchanged. (Weight/
//   activation NaN signs are canonicalised away by the FP16 conversion on this path, so
//   the scale is the NaN input whose sign reaches dst.) Same flip via p1-build.sh --nanflip.
// Output per case: OUTDIR/<set>-<M>x<K>-N<n>.bin (nan sets carry -pos/-neg for scale +1/-1), and
// OUTDIR/manifest.txt. The dst buffer carries CANARY_EXTRA extra floats past N*M (more than the
// largest M row), re-filled with a canary pattern before every launch; the activations buffer is
// exactly the rows the kernel may address (N rounded up to BN, the rest filled with a distinctive
// value) plus a canary guard. Any changed canary byte prints CANARY/YCANARY BROKEN.
#include "../../harness.h"
#include <fp8_kernel.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef P1_NANFLIP
#define P1_NANFLIP 0
#endif

namespace {

// Larger than the largest M row (14336), so a wrong store to row N hits canary bytes.
constexpr size_t CANARY_EXTRA = 16384;
// Floats past the last row the kernel may address in y; any write there is a bug.
constexpr size_t Y_GUARD = 16384;
constexpr uint32_t CANARY_BASE = 0xA5A50000u;
constexpr uint64_t SEED = 0x6D76000100112233ull;

struct Shape {
    int m, k;
};
constexpr Shape SHAPES[] = {
    {4096, 4096}, {1024, 4096}, {14336, 4096}, {4096, 14336},  // 8B
    {3072, 3072}, {1024, 3072}, {8192, 3072}, {3072, 8192},    // 3B
};
constexpr int NS[] = {9, 64, 128, 512, 1536, 77, 513, 1537};

enum class Set { Finite, Nan, AllBytes };

struct SetInfo {
    Set set;
    const char * tag;
};
constexpr SetInfo SETS[] = {
    {Set::Finite, "finite"},
    {Set::Nan, "nan"},
    {Set::AllBytes, "allbytes"},
};

// SplitMix64: integer-only, so host generation is identical on every run and build.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return (uint32_t) (next() % n); }
};

uint64_t seed_for(const char * tag, int m, int k, int n = 0) {
    uint64_t h = SEED;
    for (const char * p = tag; *p; ++p) {
        h ^= (uint64_t) (unsigned char) *p + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    }
    h ^= (uint64_t) (uint32_t) m * 0x100000001B3ull;
    h ^= (uint64_t) (uint32_t) k * 0xC2B2AE3D27D4EB4Full;
    h ^= (uint64_t) (uint32_t) n * 0x165667B19E3779F9ull;
    Rng r(h);
    return r.next();
}

float float_of(uint32_t bits) {
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}
uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
}
uint32_t canary_bits(size_t i) { return CANARY_BASE + (uint32_t) i; }

// All 254 non-NaN E4M3FN bytes (0x00..0x7E, 0x80..0xFE): both zeros and all 14 subnormals included.
std::array<uint8_t, 254> shuffled_finite_bytes(uint64_t seed) {
    std::array<uint8_t, 254> v{};
    for (int i = 0; i < 127; ++i) {
        v[i] = (uint8_t) i;
        v[127 + i] = (uint8_t) (0x80 + i);
    }
    Rng rng(seed);
    for (int i = 253; i > 0; --i) {
        const int j = (int) rng.below((uint32_t) (i + 1));
        std::swap(v[i], v[j]);
    }
    return v;
}

void fill_weights(Set set, const char * tag, int m, int k, std::vector<uint8_t> & w) {
    w.assign((size_t) m * (size_t) k, 0);
    const auto cyc = shuffled_finite_bytes(seed_for(tag, m, k));
    size_t idx = 0;
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = cyc[idx];
        if (++idx == cyc.size()) {
            idx = 0;
        }
    }
    if (set == Set::Finite) {
        // Rows 20/21 are all -0.0/+0.0 weights: against the signed-zero activation
        // rows in fill_finite_activations their dot products are exactly signed
        // zeros, so a widening that drops the 0x80 sign shows in dst.
        for (int j = 0; j < k; ++j) {
            w[(size_t) 20 * (size_t) k + (size_t) j] = 0x80;
            w[(size_t) 21 * (size_t) k + (size_t) j] = 0x00;
        }
    }
    if (set == Set::AllBytes) {
        // Row 0 cycles through all 254 finite bytes only, so its finite bytes stay
        // observable in dst; row 1 cycles all 256 bytes, NaN bytes in their own row.
        for (int j = 0; j < k; ++j) {
            const int r = j % 254;
            w[(size_t) j] = (uint8_t) (r < 127 ? r : 0x80 + (r - 127));
            w[(size_t) k + (size_t) j] = (uint8_t) (j & 0xFF);
        }
    }
    if (set == Set::Nan) {
        // Known NaN-byte positions: both NaN codes, at k=0/1 against zero activations
        // (row 0/1 activations are zeroed there) and later in their rows.
        const int at[][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 100}, {3, 101}, {4, 200}, {5, 201}, {10, 1000}, {11, 1001}};
        const uint8_t vals[] = {0x7F, 0xFF, 0xFF, 0x7F, 0x7F, 0xFF, 0x7F, 0xFF, 0xFF, 0x7F};
        for (size_t i = 0; i < sizeof(at) / sizeof(at[0]); ++i) {
            w[(size_t) at[i][0] * (size_t) k + (size_t) at[i][1]] = vals[i];
        }
    }
}

// Finite activations: normal, FP16-subnormal-range, large near the FP16 max, and cancelling
// values (category 85-94 negates the previous element in the row). Above-FP16-range values are
// kept to three positions in row 0 only: at any density they convert to FP16 inf and would poison
// almost every dot product, hiding accumulation-order differences in the rest of the row.
// Row 4 is all +0.0 and row 5 all -0.0 (against the all-0x80/all-0x00 weight rows 20/21 in
// fill_weights: exact signed-zero dot products). Row 6 stays small-magnitude throughout, so a
// 1-ulp widen change shows in dst above the rounding of any large terms.
void fill_finite_activations(const char * tag, int m, int k, int n, std::vector<float> & y) {
    (void) m;
    y.assign((size_t) n * (size_t) k, 0.0f);
    Rng rng(seed_for(tag, m, k, n));
    for (int row = 0; row < n; ++row) {
        float prev = 0.0f;
        for (int j = 0; j < k; ++j) {
            const uint64_t r = rng.next();
            const unsigned cat = (unsigned) (r % 100);
            const float sign = (r >> 8) & 1 ? -1.0f : 1.0f;
            const uint32_t mag = (uint32_t) ((r >> 16) % 1000003u);
            float v;
            if (row == 4) {
                v = 0.0f;
            } else if (row == 5) {
                v = float_of(0x80000000u);
            } else if (row == 6) {
                v = sign * float(1u + mag % 1000u) * 1.0e-5f;
            } else if (cat < 55) {
                v = sign * float((int) ((r >> 16) % 20001u) - 10000) * 0.0002f;
            } else if (cat < 70) {
                v = sign * float(1u + mag % 60000u) * 1.0e-9f;
            } else if (cat < 85) {
                v = sign * float(1000u + mag % 59000u);
            } else if (cat < 95) {
                v = j == 0 ? sign * 1.25f : -prev;
            } else {
                v = sign * float(1u + mag % 2000u) * 0.001f;
            }
            y[(size_t) row * (size_t) k + (size_t) j] = v;
            prev = v;
        }
    }
    if (n > 0 && k > 2560) {
        y[(size_t) 512] = 100000.0f;
        y[(size_t) 1536] = -100000.0f;
        y[(size_t) 2560] = 100000.0f;
    }
    if (n > 1 && k > 102) {
        // Smallest and largest FP32 subnormals, and negative zero.
        y[(size_t) k + 100] = float_of(0x00000001u);
        y[(size_t) k + 101] = float_of(0x007FFFFFu);
        y[(size_t) k + 102] = float_of(0x80000000u);
    }
}

void fill_nan_activations(int m, int k, int n, std::vector<float> & y) {
    y.assign((size_t) n * (size_t) k, 0.0f);
    Rng rng(seed_for("nanact", m, k, n));
    for (size_t i = 0; i < y.size(); ++i) {
        y[i] = float((int) rng.below(20001u) - 10000) * 0.0002f;
    }
    const size_t row = (size_t) k;
    if (n > 0) {
        y[0] = 0.0f;  // times the 0x7F weight at (0,0)
        y[1] = 0.0f;  // times the 0xFF weight at (0,1)
        y[10] = float_of(0x7FC00000u);   // quiet NaN
        y[11] = float_of(0x7F800001u);   // signalling NaN
    }
    if (n > 1) {
        y[row + 20] = float_of(0xFFC00000u);  // negative quiet NaN
        y[row + 21] = float_of(0xFF800001u);  // negative signalling NaN
    }
    if (n > 2) {
        y[2 * row] = float_of(0x7FC00000u);  // quiet NaN at (2,0)
    }
    if (n > 3) {
        // Row 3 has no NaN activations and zeros at k=0,1: dst[3][0..1] are NaN
        // solely from the NaN weights at (0,0) and (0,1) times zero.
        y[3 * row] = 0.0f;
        y[3 * row + 1] = 0.0f;
    }
}

// Minimal SHA-256 (FIPS 180-4) for the manifest; no external dependency.
struct Sha256 {
    uint32_t h[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                     0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
    uint64_t len = 0;
    uint8_t buf[64] = {};
    size_t buffered = 0;

    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void block(const uint8_t * p) {
        static const uint32_t K[64] = {
            0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
            0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
            0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
            0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
            0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
            0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
            0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
            0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 |
                   (uint32_t) p[4 * i + 2] << 8 | (uint32_t) p[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + K[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * p, size_t n) {
        len += n;
        while (n) {
            const size_t take = std::min(n, sizeof(buf) - buffered);
            std::memcpy(buf + buffered, p, take);
            buffered += take;
            p += take;
            n -= take;
            if (buffered == sizeof(buf)) {
                block(buf);
                buffered = 0;
            }
        }
    }

    std::array<uint8_t, 32> finish() {
        const uint64_t bits = len * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buffered != 56) {
            update(&zero, 1);
        }
        uint8_t lb[8];
        for (int i = 0; i < 8; ++i) {
            lb[i] = (uint8_t) (bits >> (56 - 8 * i));
        }
        // Bypass len accounting: feed the length block directly.
        for (int i = 0; i < 8; ++i) {
            buf[buffered++] = lb[i];
        }
        block(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[4 * i] = (uint8_t) (h[i] >> 24);
            out[4 * i + 1] = (uint8_t) (h[i] >> 16);
            out[4 * i + 2] = (uint8_t) (h[i] >> 8);
            out[4 * i + 3] = (uint8_t) h[i];
        }
        return out;
    }
};

std::string hex_digest(const std::array<uint8_t, 32> & d) {
    static const char hex[] = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (uint8_t b : d) {
        s += hex[b >> 4];
        s += hex[b & 0xF];
    }
    return s;
}

struct ScaleCase {
    const char * suffix;
    uint32_t bits;
    bool nan_scale;
};

// Finite runs at scale 1 and 0.3; nan at +1, -1 and a positive quiet NaN (the nan-nan
// files). --nanflip flips only that NaN scale's sign bit.
std::vector<ScaleCase> scale_cases(Set set) {
    if (set == Set::Nan) {
        return {{"pos-", bits_of(1.0f), false}, {"neg-", bits_of(-1.0f), false}, {"nan-", 0x7FC00000u, true}};
    }
    if (set == Set::Finite) {
        return {{"", bits_of(1.0f), false}, {"s03-", bits_of(0.3f), false}};
    }
    return {{"", bits_of(1.0f), false}};
}

std::string case_name(Set set, const char * tag, const char * suffix, int m, int k, int n) {
    char buf[128];
    if (set == Set::Nan) {
        std::snprintf(buf, sizeof buf, "nan-%s%dx%d-N%d", suffix, m, k, n);
    } else {
        std::snprintf(buf, sizeof buf, "%s-%s%dx%d-N%d", tag, suffix, m, k, n);
    }
    return buf;
}

bool selected(const std::string & name, const std::vector<std::string> & filters) {
    if (filters.empty()) {
        return true;
    }
    for (const auto & f : filters) {
        if (name.find(f) != std::string::npos) {
            return true;
        }
    }
    return false;
}

void usage(const char * prog) {
    std::printf("usage: %s --out DIR [--filter SUBSTR ...] [--nanflip]\n", prog);
}

}  // namespace

int main(int argc, char ** argv) {
    std::string outdir;
    std::vector<std::string> filters;
    bool nanflip = P1_NANFLIP != 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) {
            outdir = argv[++i];
        } else if (a == "--filter" && i + 1 < argc) {
            filters.push_back(argv[++i]);
        } else if (a == "--nanflip") {
            nanflip = true;
        } else if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return 0;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (outdir.empty()) {
        usage(argv[0]);
        return 2;
    }
    {
        std::error_code ec;
        std::filesystem::create_directories(outdir, ec);
        if (ec) {
            std::fprintf(stderr, "cannot create %s: %s\n", outdir.c_str(), ec.message().c_str());
            return 1;
        }
        // Refuse a non-empty output folder: stale files from an earlier run
        // would silently pollute the byte compare.
        for (const auto & entry : std::filesystem::directory_iterator(outdir, ec)) {
            (void) entry;
            std::fprintf(stderr, "refusing non-empty --out folder %s (choose a fresh folder)\n", outdir.c_str());
            return 1;
        }
        if (ec) {
            std::fprintf(stderr, "cannot list %s: %s\n", outdir.c_str(), ec.message().c_str());
            return 1;
        }
    }
    require_arch();
    CHECK(hipSetDevice(0));

    const auto t_start = std::chrono::steady_clock::now();

    size_t max_w = 0, max_dst = 0;
    int max_n = 0;
    for (const auto & s : SHAPES) {
        max_w = std::max(max_w, (size_t) s.m * (size_t) s.k);
        for (int n : NS) {
            max_n = std::max(max_n, n);
            max_dst = std::max(max_dst, (size_t) n * (size_t) s.m);
        }
    }
    uint8_t * d_w = nullptr;
    float * d_dst = nullptr;
    float * d_scale = nullptr;
    CHECK(hipMalloc(&d_w, max_w));
    CHECK(hipMalloc(&d_dst, (max_dst + CANARY_EXTRA) * sizeof(float)));
    CHECK(hipMalloc(&d_scale, sizeof(float)));
    std::vector<uint8_t> h_w;
    std::vector<float> h_y, h_dst, h_yguard(Y_GUARD);
    h_w.reserve(max_w);
    h_dst.reserve(max_dst + CANARY_EXTRA);

    using namespace fp8_wmma;
    const dim3 block(NT);

    size_t files = 0, canary_ok = 0, canary_broken = 0, ycanary_ok = 0, ycanary_broken = 0;
    std::string manifest;

    for (const auto & shape : SHAPES) {
        const int M = shape.m, K = shape.k;
        // y holds exactly the rows the kernel may address for this shape, plus the guard.
        const size_t rounded_max = (size_t) ((max_n + BN - 1) / BN) * (size_t) BN;
        float * d_y = nullptr;
        CHECK(hipMalloc(&d_y, (rounded_max * (size_t) K + Y_GUARD) * sizeof(float)));
        for (const auto & sinfo : SETS) {
            const Set set = sinfo.set;
            const auto cases = scale_cases(set);
            const auto want = [&](int n, const ScaleCase & sc) {
                return selected(case_name(set, sinfo.tag, sc.suffix, M, K, n), filters);
            };
            bool any_set = false;
            for (int n : NS) {
                for (const auto & sc : cases) {
                    if (want(n, sc)) {
                        any_set = true;
                    }
                }
            }
            if (!any_set) {
                continue;
            }
            fill_weights(set, sinfo.tag, M, K, h_w);
            CHECK(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));

            for (int n : NS) {
                bool any_n = false;
                for (const auto & sc : cases) {
                    if (want(n, sc)) {
                        any_n = true;
                    }
                }
                if (!any_n) {
                    continue;
                }
                if (set == Set::Nan) {
                    fill_nan_activations(M, K, n, h_y);
                } else {
                    fill_finite_activations(sinfo.tag, M, K, n, h_y);
                }
                // Rows past N up to the BN rounding are never stored by a correct
                // kernel; fill them distinctively so any wrong use stands out in
                // dst, and put the canary guard right after the addressed rows.
                const size_t rounded_n = (size_t) ((n + BN - 1) / BN) * (size_t) BN;
                const size_t y_used = rounded_n * (size_t) K;
                h_y.resize(y_used + Y_GUARD);
                for (size_t i = (size_t) n * (size_t) K; i < y_used; ++i) {
                    h_y[i] = 1.0e30f;
                }
                for (size_t i = y_used; i < h_y.size(); ++i) {
                    h_y[i] = float_of(canary_bits(i));
                }
                CHECK(hipMemcpy(d_y, h_y.data(), h_y.size() * sizeof(float), hipMemcpyHostToDevice));

                const size_t nm = (size_t) n * (size_t) M;
                for (const auto & sc : cases) {
                    if (!want(n, sc)) {
                        continue;
                    }
                    const std::string name = case_name(set, sinfo.tag, sc.suffix, M, K, n);
                    const std::string file = name + ".bin";
                    // Fresh canaries for every launch, every scale variant alike.
                    h_dst.assign(nm + CANARY_EXTRA, 0.0f);
                    for (size_t i = 0; i < h_dst.size(); ++i) {
                        h_dst[i] = float_of(canary_bits(i));
                    }
                    CHECK(hipMemcpy(d_dst, h_dst.data(), h_dst.size() * sizeof(float), hipMemcpyHostToDevice));
                    // --nanflip flips only the nan-nan scale's sign bit.
                    uint32_t scale_bits = sc.bits;
                    if (nanflip && sc.nan_scale) {
                        scale_bits ^= 0x80000000u;
                    }
                    const float scale_value = float_of(scale_bits);
                    CHECK(hipMemcpy(d_scale, &scale_value, sizeof(float), hipMemcpyHostToDevice));
                    const dim3 grid((unsigned) (M / BM), (unsigned) ((n + BN - 1) / BN));
                    mul_mat_fp8_wmma<true><<<grid, block>>>(d_w, d_y, d_dst, d_scale, M, n, K);
                    CHECK(hipGetLastError());
                    CHECK(hipDeviceSynchronize());
                    CHECK(hipMemcpy(h_dst.data(), d_dst, h_dst.size() * sizeof(float), hipMemcpyDeviceToHost));

                    bool broken = false;
                    for (size_t i = nm; i < h_dst.size(); ++i) {
                        if (bits_of(h_dst[i]) != canary_bits(i)) {
                            broken = true;
                            break;
                        }
                    }
                    CHECK(hipMemcpy(h_yguard.data(), d_y + y_used, Y_GUARD * sizeof(float), hipMemcpyDeviceToHost));
                    bool ybroken = false;
                    for (size_t i = 0; i < Y_GUARD; ++i) {
                        if (bits_of(h_yguard[i]) != canary_bits(y_used + i)) {
                            ybroken = true;
                            break;
                        }
                    }
                    {
                        std::ofstream out(std::filesystem::path(outdir) / file, std::ios::binary | std::ios::trunc);
                        if (!out) {
                            std::fprintf(stderr, "cannot write %s\n", file.c_str());
                            return 1;
                        }
                        out.write(reinterpret_cast<const char *>(h_dst.data()), (std::streamsize) (nm * sizeof(float)));
                        out.flush();
                        if (!out) {
                            std::fprintf(stderr, "write failed for %s\n", file.c_str());
                            return 1;
                        }
                    }
                    Sha256 sha;
                    sha.update(reinterpret_cast<const uint8_t *>(h_dst.data()), nm * sizeof(float));
                    const std::string hex = hex_digest(sha.finish());
                    manifest += hex + "  " + file + "\n";
                    ++files;
                    if (broken) {
                        ++canary_broken;
                        std::printf("CANARY BROKEN %s\n", file.c_str());
                    } else {
                        ++canary_ok;
                        std::printf("CANARY ok %s\n", file.c_str());
                    }
                    if (ybroken) {
                        ++ycanary_broken;
                        std::printf("YCANARY BROKEN %s\n", file.c_str());
                    } else {
                        ++ycanary_ok;
                        std::printf("YCANARY ok %s\n", file.c_str());
                    }
                    std::printf("RESULT %s bytes=%zu sha256=%s\n", file.c_str(), nm * sizeof(float), hex.c_str());
                    std::fflush(stdout);
                }
            }
        }
        CHECK(hipFree(d_y));
    }

    {
        std::ofstream man(std::filesystem::path(outdir) / "manifest.txt", std::ios::trunc);
        if (!man) {
            std::fprintf(stderr, "cannot write manifest.txt\n");
            return 1;
        }
        man << manifest;
        man.flush();
        if (!man) {
            std::fprintf(stderr, "write failed for manifest.txt\n");
            return 1;
        }
    }
    CHECK(hipFree(d_w));
    CHECK(hipFree(d_dst));
    CHECK(hipFree(d_scale));

    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("RESULT DONE files=%zu canary_ok=%zu canary_broken=%zu ycanary_ok=%zu ycanary_broken=%zu wall_s=%.3f\n",
                files, canary_ok, canary_broken, ycanary_ok, ycanary_broken, wall);
    if (files == 0) {
        std::fprintf(stderr, "no cases matched the filters\n");
        return 2;
    }
    return (canary_broken || ycanary_broken) ? 1 : 0;
}
