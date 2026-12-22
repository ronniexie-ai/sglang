#!/bin/bash
# Serve GLM-5.3 with the C84 optimizations on one 8x H20-3e node (TP8 / DCP8).
#
# Usage:
#   bash examples/runtime/glm5_3/launch_c84.sh
#   MODEL_PATH=/path/to/GLM-5.3 DRAFT_MODEL_PATH=/path/to/GLM-5.3-DFlash2 \
#       bash examples/runtime/glm5_3/launch_c84.sh
#
# Keep the switches that are set to 0: the prefill path checks the exact
# combination and refuses to run when one is missing.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/mnt/nvme0/models/GLM-5.3}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-/mnt/nvme0/models/GLM-5.3-DFlash2}"

# Tuned MoE configs shipped in the C84 image. Elsewhere, leave the variable
# unset so the configs in this repository are used.
if [ -d /root/moe_tuned_cfg/configs ]; then
  export SGLANG_MOE_CONFIG_DIR=/root/moe_tuned_cfg
fi

export SGLANG_ENABLE_DSA_Q8_FP8_RETILE_PREFILL=1
export SGLANG_ENABLE_DCP_Q_MULTIMEM=1
export SGLANG_ENABLE_DSA_Q8_FP16_HEAD8_PREFILL=1
export SGLANG_ENABLE_DSA_Q8_FP16_PREFILL=1
export SGLANG_EXPERIMENTAL_DSA_Q8_FP16_PREFILL_DIAG=0
export SGLANG_Q8_FACTORED_DIAGNOSTIC=0
export SGLANG_EXPERIMENTAL_DCP_LOCALIZE_FUSED=1
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=1
export SGLANG_DCP_DSA_EXTEND_KV_GATHER_V2=1
export SGLANG_DCP_DSA_EXTEND_KV_GATHER=1
export SGLANG_EXPERIMENTAL_DCP_Q8_TOKEN_SHARD=0
export SGLANG_DCP_Q8_TOKEN_SHARD_VALIDATE=0
export SGLANG_EXPERIMENTAL_DCP_INDEXER_ROW_SHARD=1
export SGLANG_DCP_INDEXER_ROW_SHARD_VALIDATE=0
export SGLANG_ENABLE_DCP_DECODE_COMPACTION=1
export SGLANG_DCP_DECODE_COMPACTION_SHADOW=0
export SGLANG_C31_DFLASH_DP=0
export SGLANG_INDEXER_PRUNE_CAPTURE=0
export SGLANG_INDEXER_PRUNE_DIAGNOSTIC=0
export SGLANG_C32_PROFILE_STAGE_NAME_FIX=0
export SGLANG_PROFILE_V2=0
export SGLANG_C36_PREFILL_SHADOW=0
export SGLANG_C46_INDEXER_ONLY_WITH_C22=1
export SGLANG_DCP_INDEXER_ROW_SHARD_MIN_TOKENS=2048
export SGLANG_ENABLE_FAST_INPUT_LOGPROBS=1

exec sglang serve \
  --model-path "$MODEL_PATH" \
  --trust-remote-code \
  --tp 8 \
  --served-model-name GLM-5.3 \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --kv-cache-dtype fp8_e4m3 \
  --dsa-prefill-backend flashmla_sparse_q8 \
  --dsa-decode-backend flashmla_kv \
  --context-length 262144 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "$DRAFT_MODEL_PATH" \
  --speculative-draft-attention-backend fa4 \
  --speculative-draft-window-size 2048 \
  --dcp-size 8 \
  --no-dcp-replicate-q-proj \
  --enable-hierarchical-cache \
  --hicache-size 48 \
  --hicache-io-backend kernel \
  --hicache-mem-layout page_first \
  --hicache-write-policy write_back \
  --mem-fraction-static 0.83 \
  --chunked-prefill-size 16384 \
  --max-prefill-tokens 32768 \
  --max-running-requests 13 \
  --schedule-policy lpm \
  --cuda-graph-max-bs-decode 32 \
  --enable-metrics \
  --flashinfer-allreduce-fusion-backend mnnvl \
  --prefill-decode-interval 6 \
  --host 0.0.0.0 \
  --random-seed 801243451 \
  --port 30000
