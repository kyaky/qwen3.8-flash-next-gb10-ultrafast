#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The OD-4 promoted fp8 serving script (DECISIONS.md D-022).
# Derived from recipe/config/v19a-w5/serve.sh with EXACTLY two functional
# edits, recorded in the promotion record (runs/2026-10-17-qsa-fp8-kv/
# od4/config-diff.md) before the promotion:
#   1. line-level: --kv-cache-dtype auto -> --kv-cache-dtype fp8. This is
#      the B3 treatment line (the step-2 scored form, the D-021 campaign
#      form); the image fp8kv-promo-20261024 carries the matching fp8
#      read path and the #59528 null-block backport.
#   2. line-level: --no-async-scheduling added to the engine argv. This
#      is the D-021 pin-hygiene check-6 one-line mitigation: the pinned
#      engine auto-resolves async_scheduling to TRUE for this exact
#      config, so absence of the flag means the AsyncScheduler is active
#      and the #53919 race class is present by default; the promoted
#      line closes it explicitly (the stage-1b gate boots already ran
#      this flag on this stack).
# Every other line is the v19a-w5 promoted script's own.
set -euo pipefail

NAME="${NAME:-qwen38-flash}"
IMAGE="${IMAGE:-qwen38-flash-dgx}"
MODEL_DIR="${MODEL_DIR:-/models/Qwen3.8-Flash-Next-W4A16-AutoRound-hybrid-mtpdense-g32}"
TABLE_DIR="${TABLE_DIR:-/models/ple-table-fp8}"
PORT="${PORT:-18300}"
CTX="${CTX:-262144}"
SEQS="${SEQS:-8}"
# Local release safety defaults mirror the promoted env even when this script
# is inspected or called directly. launch.sh still supplies the exact env.
GPU_MEM="${GPU_MEM:-0.01}"
MTP="${MTP:-3}"
PREWARM="${PREWARM:-1}"
TOOL_PARSER="${TOOL_PARSER:-qwen3_coder}"
EXTRA="${EXTRA:-}"
KV_BYTES="${KV_BYTES:-16g}"
EXTRA="--kv-cache-memory-bytes $KV_BYTES $EXTRA"

SPLIT='["vllm::unified_attention_with_output","vllm::unified_mla_attention_with_output","vllm::mamba_mixer2","vllm::mamba_mixer","vllm::short_conv","vllm::qwen3_8_flash_next_ple_short_conv","vllm::qwen3_8_flash_next_qsa_with_output","vllm::linear_attention","vllm::qwen_gdn_attention_core","vllm::qwen_gdn_attention_core_fused_norm_packed","vllm::sparse_attn_indexer","vllm::ple_mmap_lookup"]'
CC="${CC:--cc.cudagraph_mode=PIECEWISE -cc.splitting_ops=$SPLIT}"

AT_ARG=--no-enable-flashinfer-autotune
[ "${FLASHINFER_AUTOTUNE:-0}" = 1 ] && AT_ARG=

SPEC=()
if [ "$MTP" != 0 ]; then
  SPEC_JSON="{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP}}"
  if [ -n "${SPEC_EXTRA:-}" ]; then
    if ! command -v jq >/dev/null 2>&1; then
      echo "serve.sh: SPEC_EXTRA is set but jq is not installed" >&2
      exit 2
    fi
    if ! SPEC_JSON="$(jq -c -n --argjson a "$SPEC_JSON" --argjson b "$SPEC_EXTRA" '$a + $b')"; then
      echo "serve.sh: SPEC_EXTRA is not a valid JSON object: $SPEC_EXTRA" >&2
      exit 2
    fi
  fi
  SPEC=(--speculative-config "$SPEC_JSON")
fi

PC_ARG=--no-enable-prefix-caching
[ "${PREFIX_CACHE:-1}" = 1 ] && PC_ARG=--enable-prefix-caching

PIN_PROMPT="${PIN_PROMPT:-}"
PIN_ARG=()
if [ -n "$PIN_PROMPT" ] && [ "${PREFIX_CACHE:-0}" = 1 ]; then
  PIN_ARG=(--never-evict-kv-cache-prompt-includes "$PIN_PROMPT"
           --never-evict-kv-cache-max-fraction "${PIN_MAX_FRACTION:-0.25}")
fi

PLE_FAST_PATH="${PLE_FAST_PATH:-1}"
PLE_FAST_MAX_ROWS="${PLE_FAST_MAX_ROWS:-262144}"
MTP_DRAFT_VOCAB="${MTP_DRAFT_VOCAB:-${HOME}/.cache/qwen38-v16b/draft-vocab-ids-K65536.txt}"
DRAFTER_EXPERTS_FP8="${DRAFTER_EXPERTS_FP8:-1}"

PLE_ARGS=()
if [ -n "${PLE_FAST_ROWS:-}" ]; then PLE_ARGS+=(-e "VLLM_PLE_MMAP_FAST_ROWS=$PLE_FAST_ROWS"); fi
if [ -n "${PLE_CHUNK:-}" ];     then PLE_ARGS+=(-e "VLLM_PLE_MMAP_CHUNK=$PLE_CHUNK");         fi
if [ -n "${PLE_STATS_SEC:-}" ]; then PLE_ARGS+=(-e "VLLM_PLE_MMAP_STATS_SEC=$PLE_STATS_SEC"); fi
if [ -n "${PLE_FAST_PATH:-}" ]; then PLE_ARGS+=(-e "VLLM_PLE_MMAP_FAST_PATH=$PLE_FAST_PATH"); fi
if [ -n "${PLE_FAST_MAX_ROWS:-}" ]; then PLE_ARGS+=(-e "VLLM_PLE_MMAP_FAST_MAX_ROWS=$PLE_FAST_MAX_ROWS"); fi

DV_ARGS=()
if [ -n "${MTP_DRAFT_VOCAB:-}" ]; then
  [ -r "$MTP_DRAFT_VOCAB" ] || [ "${1:-}" = --print ] || { echo "serve.sh: MTP_DRAFT_VOCAB not readable: $MTP_DRAFT_VOCAB" >&2; exit 66; }
  DV_ARGS+=(-v "$MTP_DRAFT_VOCAB:/draft-vocab/ids.txt:ro" -e "VLLM_MTP_DRAFT_VOCAB=/draft-vocab/ids.txt")
fi
if [ -n "${DRAFTER_EXPERTS_FP8:-}" ]; then
  DV_ARGS+=(-e "VLLM_DRAFTER_EXPERTS_FP8=$DRAFTER_EXPERTS_FP8")
fi
if [ -n "${DRAFTER_EXPERTS_FP8_PREFIX:-}" ]; then
  DV_ARGS+=(-e "VLLM_DRAFTER_EXPERTS_FP8_PREFIX=$DRAFTER_EXPERTS_FP8_PREFIX")
fi

CACHE_ARGS=()
if [ -n "${CACHE_MOUNT:-}" ]; then
  mkdir -p "$CACHE_MOUNT" 2>/dev/null || true
  CACHE_ARGS+=(-v "$CACHE_MOUNT:/root/.cache")
fi

AW_ARGS=()
if [ -n "${ADAPTIVE_WIDTH_MODE:-}" ]; then
  AW_ARGS+=(-e "VLLM_ADAPTIVE_WIDTH_MODE=$ADAPTIVE_WIDTH_MODE")
  [ -n "${ADAPTIVE_WIDTH_CONFIG:-}" ] && AW_ARGS+=(-e "VLLM_ADAPTIVE_WIDTH_CONFIG=$ADAPTIVE_WIDTH_CONFIG")
  [ -n "${ADAPTIVE_WIDTH_FORCE:-}" ] && AW_ARGS+=(-e "VLLM_ADAPTIVE_WIDTH_FORCE=$ADAPTIVE_WIDTH_FORCE")
fi
# ---- gate-stage1b additions (inserted by scripts/gate-stage1b; idempotent) ----
AWCFG_ARGS=()
if [ -n "${ADAPTIVE_WIDTH_CONFIG_FILE:-}" ]; then
  AWCFG_ARGS+=(-v "${ADAPTIVE_WIDTH_CONFIG_FILE}:/aw-gate-config.json:ro")
  AWCFG_ARGS+=(-e "VLLM_ADAPTIVE_WIDTH_CONFIG=/aw-gate-config.json")
fi
SPECDBG_ARGS=()
if [ -n "${SPECDBG_EVIDENCE:-}" ]; then
  SPECDBG_ARGS+=(-e "VLLM_SPECDBG_EVIDENCE=${SPECDBG_EVIDENCE}")
fi
# ---- end gate-stage1b additions ----

# D-011 moe-align stable-sort shim passthrough (AW_ARGS-style: the config env
# carries the unprefixed knob, this block maps it to the engine's env var).
# The shim ships on image iter7d; without the passthrough the P4 byte-identity
# gate would measure the unshimmed align kernel and fail D1/D2/D3 as before.
DS_ARGS=()
if [ -n "${MOE_ALIGN_STABLESORT:-}" ]; then
  DS_ARGS+=(-e "VLLM_MOE_ALIGN_STABLESORT=$MOE_ALIGN_STABLESORT")
fi

# R-029 autotune boot-lottery pin (AW_ARGS-style knob -> engine env var).
# The closure matched controls set TRITON_FORCE_FIRST_CONFIG='1' on BOTH
# arms: force-first-config removes the benchmarked-selection lottery AND
# makes the selections observable in the AWFP-POLICY record (ffc pick
# cache); unset leaves the production benchmarked-autotune behavior.
if [ -n "${TRITON_FORCE_FIRST_CONFIG:-}" ]; then
  DS_ARGS+=(-e "VLLM_TRITON_FORCE_FIRST_CONFIG=$TRITON_FORCE_FIRST_CONFIG")
fi

# D-012 residual-flip suppressor knob (the det-deep session's decisive
# lever): CUBLAS_WORKSPACE_CONFIG=:16:8 coincided with zero completion
# flips across 130 probes on both torch-switch states, while the default
# workspace flips at its documented background rate (the workspace-
# dependent cuBLAS algorithm class on the big lm_head GEMM). The closure
# matched controls set CUBLAS_WS=':16:8' on BOTH arms to confirm the
# suppressor under the gate protocol; unset = the default workspace.
if [ -n "${CUBLAS_WS:-}" ]; then
  DS_ARGS+=(-e "CUBLAS_WORKSPACE_CONFIG=$CUBLAS_WS")
fi

LOADER_ARGS=()
if [ -n "${LOAD_CLONE:-}" ]; then LOADER_ARGS+=(-e "VLLM_LOAD_CLONE=$LOAD_CLONE"); fi
if [ -n "${MOE_NAME_INDEX:-}" ]; then LOADER_ARGS+=(-e "VLLM_MOE_NAME_INDEX=$MOE_NAME_INDEX"); fi
if [ -n "${EMBED_CHUNK:-}" ]; then LOADER_ARGS+=(-e "VLLM_LOAD_EMBED_CHUNK=$EMBED_CHUNK"); fi

QSADET_ARGS=()
if [ -n "${QSA_DET:-}" ]; then QSADET_ARGS+=(-e "VLLM_QSA_DET_TOPK=$QSA_DET"); fi
if [ -n "${QSA_DET_LIB:-}" ]; then QSADET_ARGS+=(-e "VLLM_QSA_DET_LIB=$QSA_DET_LIB"); fi

LOW_LATENCY_GEMM="${LOW_LATENCY_GEMM:-1}"
LLG_PDL="${LLG_PDL:-0}"
VERIFY_TOPK_TRITON="${VERIFY_TOPK_TRITON:-1}"
KEEP_DRAFT_BLOCKS="${KEEP_DRAFT_BLOCKS:-1}"

IT6_ARGS=()
if [ -n "${LOW_LATENCY_GEMM:-}" ];   then IT6_ARGS+=(-e "QWEN38NEXT_LOW_LATENCY_GEMM=$LOW_LATENCY_GEMM"); fi
if [ -n "${LLG_PDL:-}" ];            then IT6_ARGS+=(-e "QWEN38NEXT_LLG_PDL=$LLG_PDL"); fi
if [ -n "${VERIFY_TOPK_TRITON:-}" ]; then IT6_ARGS+=(-e "VLLM_VERIFY_TOPK_TRITON=$VERIFY_TOPK_TRITON"); fi
if [ -n "${KEEP_DRAFT_BLOCKS:-}" ];  then IT6_ARGS+=(-e "VLLM_KEEP_DRAFT_BLOCKS=$KEEP_DRAFT_BLOCKS"); fi

# The four flag strings below intentionally expand into separate argv words;
# the promoted env supplies fixed, whitespace-separated flags.
# shellcheck disable=SC2206
DRIVER_LIB_DIR=$(dirname "$(ldconfig -p | grep -m1 'libcuda\.so\.1' | awk '{print $NF}')")
PODMAN_RUN=(podman run -d --name "$NAME" \
  --device /dev/nvidia0 --device /dev/nvidiactl --device /dev/nvidia-uvm \
  -v "$DRIVER_LIB_DIR/libcuda.so.1:$DRIVER_LIB_DIR/libcuda.so.1:ro" \
  -v "$DRIVER_LIB_DIR/libnvidia-ml.so.1:$DRIVER_LIB_DIR/libnvidia-ml.so.1:ro" \
  -v "$DRIVER_LIB_DIR/libnvidia-ptxjitcompiler.so.1:$DRIVER_LIB_DIR/libnvidia-ptxjitcompiler.so.1:ro" \
  -v "$DRIVER_LIB_DIR/libnvidia-nvvm.so.4:$DRIVER_LIB_DIR/libnvidia-nvvm.so.4:ro" \
  -v "$DRIVER_LIB_DIR/libnvidia-allocator.so.1:$DRIVER_LIB_DIR/libnvidia-allocator.so.1:ro" \
  -v "$DRIVER_LIB_DIR/libnvidia-cfg.so.1:$DRIVER_LIB_DIR/libnvidia-cfg.so.1:ro" \
  --userns=keep-id -v "$HOME/gb10-podman-root:/root" --ipc=host -p "${PORT}:8000" \
  -e HOME=/root -e "TRITON_LIBCUDA_PATH=$DRIVER_LIB_DIR" \
  -v "$MODEL_DIR:/model:ro" -v "$TABLE_DIR:/ple-table:ro" \
  -e VLLM_PLE_MMAP=1 -e VLLM_PLE_MMAP_WORKERS="${WORKERS:-32}" -e VLLM_PLE_MMAP_PREWARM="$PREWARM" -e VLLM_PLE_MMAP_PREFETCH="${PLE_PREFETCH:-0}" \
  -e VLLM_PLE_MMAP_MADV_RANDOM="${PLE_MADV_RANDOM:-0}" \
  "${PLE_ARGS[@]}" \
  "${DV_ARGS[@]}" \
  "${IT6_ARGS[@]}" \
  -e VLLM_HIT_DEBUG="${HIT_DEBUG:-0}" \
  -e VLLM_STEP_PROFILE="${STEP_PROFILE:-0}" \
  "${QSADET_ARGS[@]}" \
  "${LOADER_ARGS[@]}" \
  "${CACHE_ARGS[@]}" \
  "${AW_ARGS[@]}" \
  "${AWCFG_ARGS[@]}" \
  "${SPECDBG_ARGS[@]}" \
  "${DS_ARGS[@]}" \
  -e VLLM_PLE_MMAP_DIR=/ple-table \
  -e VLLM_MARLIN_USE_ATOMIC_ADD="${MARLIN_ATOMIC_ADD:-1}" \
  -e VLLM_FP8_HYBRID="${FP8_HYBRID:-1}" \
  -e VLLM_USE_DEEP_GEMM=0 \
  -e VLLM_USE_FLASHINFER_SAMPLER=1 \
  -e CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-0}" \
  "$IMAGE" \
  /model --served-model-name "${SERVED_NAME:-qwen3.8-flash-next}" \
    --host 0.0.0.0 --port 8000 --load-format "${LOAD_FORMAT:-fastsafetensors}" \
    --max-model-len "$CTX" --max-num-seqs "$SEQS" --gpu-memory-utilization "$GPU_MEM" \
    $PC_ARG --enable-chunked-prefill --max-num-batched-tokens 8192 \
    $CC \
    $AT_ARG \
    --kv-cache-dtype fp8 \
    --no-async-scheduling \
    $EXTRA \
    --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" --reasoning-parser qwen3 \
    "${PIN_ARG[@]}" "${SPEC[@]}")

[ $# -le 1 ] || { echo "serve.sh: too many arguments" >&2; exit 64; }
case "${1:-}" in
  --print) printf '%q\n' "${PODMAN_RUN[@]}"; exit 0 ;;
  "") ;;
  *) echo "serve.sh: unknown argument '$1'" >&2; exit 64 ;;
esac

podman rm -f "$NAME" >/dev/null 2>&1 || true
"${PODMAN_RUN[@]}"

echo ">> $NAME starting on :$PORT (ctx $CTX, mtp=$MTP, seqs=$SEQS, gpu_mem=$GPU_MEM)"
echo ">> follow with: podman logs -f $NAME"
