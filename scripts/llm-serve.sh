#!/usr/bin/env bash
# On-demand local LLM server: ondemand-proxy in front of llama-server.
# OpenAI-compatible API at http://127.0.0.1:11435/v1 (Ollama keeps 11434). The model is loaded on the first connection,
# unloaded after 10 idle minutes, and stopped while a Wine/Proton/gamescope or other .exe process runs
# or a study GPU benchmark holds the shared GPU lock. Requests from web pages of other origins get 403.
#
# Extra arguments are proxy options and override the ones below, e.g.: llm-serve.sh --idle-secs 20
# Environment: LLM_CHAT (qwen4, the default, or llama), LLM_MODEL (a .gguf file for the llama route; setting it alone
# picks that route; -ub and speculation below were measured on the default Llama file only),
# HIP_VISIBLE_DEVICES (default 0, the RX 9070 XT; without it llama-server could also put layers on the integrated GPU),
# LLM_BLOCK_LOCK (default: the study GPU lock), LLM_QWEN4_MODEL and LLM_QWEN4_SHARD2 (the two shards of the
# Qwen4 model file; required for the qwen4 route).
set -euo pipefail

R4=$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/.." && pwd)
# shellcheck source=/dev/null
[[ -r $R4/local.env ]] && . "$R4/local.env"   # machine settings, git-ignored; see local.env.example
PROXY=$R4/build/ai-speed/target-proxy/release/ondemand-proxy
ROCM_LIB=$HOME/.local/opt/rocm-10.2.0/lib
BLOCK_LOCK=${LLM_BLOCK_LOCK:-${STUDY_GPU_LOCK:-$R4/runs/gpu.lock}}
[[ $BLOCK_LOCK == /* ]] || BLOCK_LOCK=$R4/$BLOCK_LOCK   # a relative path is taken from the checkout, as in the runners
: "${XDG_RUNTIME_DIR:?XDG_RUNTIME_DIR is not set}"

if [[ -n ${LLM_MODEL:-} ]]; then CHAT=${LLM_CHAT:-llama}; else CHAT=${LLM_CHAT:-qwen4}; fi
case $CHAT in
    qwen4)
        # Qwen4-35B-A3B IQ2_S (owner, 2026-12-15: the default chat model, thinking off; 65k asked, 53k if 65k leaves
        # under 0.5 GB of video memory). Stock llama.cpp 62e9a6c56; --ple loads the second shard. 12-15 test with the
        # desktop at 2.5-3.1 GB: -c 65536 left 0.17 GB, -c 53248 left 0.47 GB and finds a code word 47,751 tokens
        # deep. -np 1 gives one chat the whole context. MTP drafting (1.7x replies) needs about 0.7 GB more: no room.
        SERVER=$R4/build/ai-speed/llama-qwen4-102/bin/llama-server
        MODEL=${LLM_QWEN4_MODEL:?set LLM_QWEN4_MODEL to the first shard of a Qwen4-35B-A3B IQ2_S .gguf}
        SHARD2=${LLM_QWEN4_SHARD2:?set LLM_QWEN4_SHARD2 to the second shard}
        ALIAS=qwen4-35b-a3b-iq2s
        ROUTE=()
        ARGS=(--ple "$SHARD2" -c 53248 -np 1 --reasoning off --no-webui)
        NEED=("$SHARD2")
        ;;
    llama)
        SERVER=$R4/build/ai-speed/llama-work-b3-102/bin/llama-server
        MODEL=${LLM_MODEL:-${RDNA3_DIR:-$HOME/Projects/rdna3-fp8}/models/llama31-8b-fp8-outq8.gguf}
        ALIAS=$(basename -- "$MODEL" .gguf)
        ROUTE=(GGML_HIP_FP8_ROUTE=b3)
        ARGS=(-c 8192 -ub 1536 --spec-type ngram-simple)
        NEED=()
        ;;
    *) echo "llm-serve: LLM_CHAT must be qwen4 or llama, not '$CHAT'" >&2; exit 1 ;;
esac

for f in "$PROXY" "$SERVER" "$MODEL" "${NEED[@]}"; do
    [[ -r $f ]] || { echo "llm-serve: missing $f" >&2; exit 1; }
done

# llama-server must not be in --block-names: the scan also sees the proxy's own backend.
# --allow-names: another local project's shader build runs dxc.exe, dxil_asm.exe and dxv.exe, native CPU-only Linux tools. They alone
# do not stop the model. Wine and every other .exe still do (owner, 2026-12-09).
# The rest of this note is about the llama route.
# GGML_HIP_FP8_ROUTE=b3 by owner rule (2026-12-09). b3 is route b with LDS-only barriers in the K loop and exists only
# in the llama-work-b3-102 build. On the 8B its full logits equal route b's bit for bit in a check at -ub 1536.
# It reads prompts as fast as b at 2048 tokens and 1.5-2.0 % faster at 512 and 4096, about one SD of run noise (round 6,
# 2026-12-09). Route b (owner choice 2026-12-07) reads prompts about 10-15 ms faster than the unmodified route and stays
# within the owner's 1.5e-5 KL bar of it (2026-12-08). Never "b0" (NaN).
# -ub 1536 follows the owner's batch-size rule of 2026-12-09. A batch size may raise KL at most 2e-5 above the 512
# batch's, against a 6-chunk CPU F32 reference at -c 4096, and the launcher uses the fastest size that passes. With
# route b3, 768 and 1536 measure +1.8e-5, and 1024 and 2048 measure +2.4e-5. Against 512, 1536 reads 2048-token
# prompts 13.5 % faster, 4096-token prompts 7.5 % faster and 512-token prompts at the same speed. It reads 2048-token
# prompts 4.8 % faster than 768 (round 7, 2026-12-09).
# --spec-type ngram-simple drafts tokens from text already in the conversation. On 5 test prompts the replies equal
# plain decoding. Replies are 1.7-9.7x faster when they repeat earlier text and 0.99-1.00x on new text (round 4,
# 2026-12-08; round 5 speedups agree within 1.2 %).
exec "$PROXY" \
    --listen 127.0.0.1:11435 \
    --backend 127.0.0.1:11436 \
    --idle-secs 600 \
    --block-names wine,wine64,wine64-preloader,wineserver,gamescope,proton \
    --block-suffix .exe \
    --allow-names dxc.exe,dxv.exe,dxil_asm.exe \
    --pid-file "$XDG_RUNTIME_DIR/llm-ondemand.pid" \
    --block-lock "$BLOCK_LOCK" \
    "$@" \
    -- env "${ROUTE[@]}" "LD_LIBRARY_PATH=$ROCM_LIB" "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}" \
    "$SERVER" -m "$MODEL" --alias "$ALIAS" --host 127.0.0.1 --port 11436 \
    --cors-origins localhost --no-cors-credentials \
    -ngl 99 -fa on "${ARGS[@]}"
