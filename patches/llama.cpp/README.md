# llama.cpp FP8 patches for RDNA 4 (gfx1201)

Base: llama.cpp 6d3568e31 plus the study's RDNA 3 FP8 diff, [0000-base-fp8-rdna3.diff](0000-base-fp8-rdna3.diff)
(sha256 8c937bae...). Apply that diff first with `git apply` and commit it, then apply 0001 to 0010 in order with
`git am`. The experimental RDNA 4 kernels of patches 0001 to 0010 run only when `GGML_HIP_FP8_ROUTE` or
`GGML_HIP_BF16_VEC16` selects them.

Other parts of the series act without a switch. The base diff lets the converter accept one more FP8 storage
format and adds the RDNA 3 study's scaled FP8 multiply to HIP builds. Patch 0002 finds and links hipBLASLt at
build time when it is installed. In the study's results, "unmodified" and "route off" mean the same patched
binary (`6d3568e31+study-fp8`) with neither variable set. They do not mean upstream llama.cpp, and they do not
mean a build with only the base diff.

| Patches | Route | Status |
|---|---|---|
| 0001-0003 | `b0`: FP8 x FP8 GEMM through hipBLASLt, dynamic per-tensor activation scale | Tests pass, but perplexity gave NaN in 3 of 5 runs and drifts between runs. Do not use; parked. |
| 0004-0006 | `b`: FP8 weights x F16 activations, WMMA tile ported to gfx12 | Tests pass, Neon review PASS; 3B KL vs F32 ref 0.003693 (route off 0.003687), perplexity 10.508854 (off 10.511639). |
| 0007 | `GGML_HIP_BF16_VEC16=1`: BF16 decode (mat-vec) loads 16 bytes at a time on RDNA 4 | Tests pass with the switch off and on (planted bug shows the path runs); 3B BF16 quality at `-ub 1` within the bar (dppl 0.00023, KL equal); default kernels byte-identical; Neon review PASS. |
| 0008 | `b3`: route b with an LDS-only fence and `s_barrier` instead of `__syncthreads()` in the K loop | Measured on an earlier tree with the same kernel: 8B full logits bit-identical to route b at `-ub 512` and 1536, prompts 1.4-2.1 % faster. Builds on 0006. Card checks of this build not run yet. |
| 0009 | P4: FP8 weights widened to FP16 with the packed round-toward-zero convert, and scalar-base global loads in the K loop (the RDNA 4 kernel that routes b and b3 share; measured with b3) | 8B prompts at the chat server's `-fa on -ub 1536`: pp512 +1.65 %, pp2048 +3.46 %; at `-ub 512` pp512 +1.67 %, pp2048 +1.59 % (12 starts per arm, spread under 1 %); outputs byte-identical to b3 on 384 exact-output cases including NaN bytes; loop 213 -> 182 instructions, 16 fewer converts, no vector address adds (two scalar base adds instead). The three rerun shapes were measured on 0009+0010. Builds on 0008. |
| 0010 | Launcher refuses empty FP8 weights and checks the 32-bit offset bound without overflow (review finding on 0009) | Kernel ISA unchanged from 0009 (1477 instructions); `test-fp8-known-answer` passes; `test-backend-ops -o MUL_MAT -p f8_e4m3` 95/95 with route b3. The empty-tensor case itself was not run. |

Build HIP code with `CCACHE_DISABLE=1`: ccache served a stale device kernel after a device-only edit.
