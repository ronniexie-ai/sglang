#!/bin/bash
# Serve DeepSeek-V4.1-Flash Decode worker on one 8x H200 node
# (TP8 + DP8 + DP Attention/LM Head + DSPARK + Mooncake PD Disaggregation).
#
# Usage:
#   bash examples/runtime/deepseek_v4_1/launch_decode_h200.sh
#   MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017 \
#     NCCL_SOCKET_IFNAME=eth0 \
#     IB_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_7,mlx5_8,mlx5_9,mlx5_10,mlx5_11 \
#     bash examples/runtime/deepseek_v4_1/launch_decode_h200.sh
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/data/models/DeepSeek-V4.1-Flash-1017}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8089}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"
IB_DEVICES="${IB_DEVICES:-mlx5_0,mlx5_1,mlx5_2,mlx5_7,mlx5_8,mlx5_9,mlx5_10,mlx5_11}"

# --- RDMA / NCCL ---
export NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-$IB_DEVICES}"
export NCCL_IB_PCI_RELAXED_ORDERING="${NCCL_IB_PCI_RELAXED_ORDERING:-1}"
if [ -n "${NCCL_SOCKET_IFNAME:-}" ]; then
  export NCCL_SOCKET_IFNAME
fi

# --- Semantic & Memory Layout ---
export SGLANG_DEFAULT_THINKING=1
export SGLANG_EMBEDDING_POOL_SIZE_MB=0
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
export SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS=1
export SGLANG_SHARED_EXPERT_TP1=1
export SGLANG_DP_SHARED_EXPERT_LOCAL=1
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=900
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=900
export SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE=1
export SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT=30
export SGLANG_TIMEOUT_KEEP_ALIVE=120
export SGLANG_RUST_BUILD_MODE=never

# --- Kernel & H200 Decode Optimizations ---
export SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB=32768
export SGLANG_HUMMING_INPUT_QUANT_CONFIG='{"dtype": "float8e4m3"}'
export SGLANG_DSPARK_FUSED_ACCEPT_TAIL=1
export SGLANG_OPT_DEEPSEEK_RECIPE_FAST_ENCODE=1
export SGLANG_OPT_DSV41_DSPARK_DP8_STATIC_EPILOGUE=1
export SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1
export SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1
export SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1
export SGLANG_OPT_DSV41_SM90=1
export SGLANG_OPT_DSV41_TARGET_VERIFY_METADATA_GLUE=1
export SGLANG_OPT_DSV4_SM90_INDEXER_SLIM=1
export SGLANG_OPT_FP8_WO_A_GEMM=1
export SGLANG_OPT_H200_D1_CUDA_BOUNDARY_FUSION=1
export SGLANG_OPT_H200_D1_DECODE_RADIX_CACHE=1
export SGLANG_OPT_H200_D1_DP8_FP8_AG=1
export SGLANG_OPT_H200_D1_DP8_FP8_AG_MIN_ROWS=128
export SGLANG_OPT_H200_D1_DP8_LOCAL_ROUTER=1
export SGLANG_OPT_H200_D1_DP8_LOCAL_ROUTER_MIN_ROWS=0
export SGLANG_OPT_H200_D1_DP8_PAD_MASK=1
export SGLANG_OPT_H200_D1_FUSED_RMSNORM_BLOCK32_QUANT=1
export SGLANG_OPT_H200_D1_HYBRID_TP8_SHARED=1
export SGLANG_OPT_H200_D1_INDEXER_CAND_LUT=k128
export SGLANG_OPT_H200_D1_INDEXER_FP8_LUT=k128
export SGLANG_OPT_H200_D1_INDEXER_GROUPED_0SPILL=1
export SGLANG_OPT_H200_D1_INDEXER_V2=1
export SGLANG_OPT_H200_D1_MOE_SCATTER_RS=1
export SGLANG_OPT_H200_D1_SHARED_OVERLAP_HUMMING=1
export SGLANG_OPT_H200_D1_WOA_ROPE_QUANT_COALESCED_ALL_M=1
export SGLANG_OPT_H200_D1_WOA_S3_SMALL_M=1
export SGLANG_OPT_H200_DECODE_SCORE_BUDGET_MB=4096
export SGLANG_OPT_H200_FLASHMLA_SCHED_OVERHEADS=5
export SGLANG_OPT_H200_FLASHMLA_SPARSE_SCHED=1
export SGLANG_OPT_H200_INDEXER_GROUPED_GRID_CTAS=1920
export SGLANG_OPT_H200_MOE_SCATTER_CUDA_V4=1
export SGLANG_OPT_H200_PADDED_METADATA_GLUE=1
export SGLANG_OPT_H200_WO_A_CLIFF_PROFILE=h200_silicon_opt
export SGLANG_OPT_H200_WO_A_SWAPAB=1
export SGLANG_OPT_H200_WO_A_SWAPAB_MAX_M=456
export SGLANG_W26_SHM_ALLREDUCE_FLAGS=0

exec python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name DeepSeek-V4.1-Flash \
  --trust-remote-code \
  --host "$HOST" \
  --port "$PORT" \
  --tp-size 8 \
  --dp-size 8 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --moe-runner-backend humming \
  --swa-full-tokens-ratio 0.05 \
  --speculative-algorithm DSPARK \
  --speculative-dspark-block-size 5 \
  --mem-fraction-static 0.85 \
  --max-running-requests 512 \
  --cuda-graph-max-bs-decode 64 \
  --cuda-graph-bs-decode 1 2 3 4 5 6 7 8 10 12 14 16 18 20 22 24 26 28 30 32 34 36 38 40 42 44 46 48 50 52 54 56 58 60 62 64 \
  --chunked-prefill-size 16384 \
  --tokenizer-backend fastokens \
  --tokenizer-worker-num 8 \
  --load-balance-method total_tokens \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
  --disaggregation-ib-device "$IB_DEVICES" \
  --disaggregation-decode-extra-slots 64 \
  --disaggregation-decode-enable-radix-cache \
  --no-enable-decoder-swa-bounded-replay \
  --language-model-only \
  --watchdog-timeout 1800 \
  --enable-cache-report \
  --enable-metrics \
  --reasoning-parser auto \
  --tool-call-parser auto
