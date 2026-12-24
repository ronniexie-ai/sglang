# DeepSeek-V4.1-Flash 3P1D Serving on 8x H200

Production serving configuration and launch scripts for **DeepSeek-V4.1-Flash** running in a **3P1D** (3 Prefill nodes + 1 Decode node) disaggregated topology on 8x NVIDIA H200 nodes.

## 1. Software & Hardware Baseline

| Component | Version / Spec |
|---|---|
| Upstream Base Commit | `5884e4fec6c0f4453940605896154f5fba4badd9` (`2026-10-26`) |
| Base Docker Image | `lmsysorg/sglang:nightly-dev-20261027-5884e4fe` |
| GPU (per node) | 8x NVIDIA H200 (143,771 MiB/GPU, SM 9.0) |
| CPU (per node) | 2x Intel Xeon Platinum 8558 (192 threads, 2.0 TiB RAM) |
| OS / Kernel | Ubuntu 24.04 (`6.8.0-71-generic`) |
| NVIDIA Driver / Host CUDA | Driver `595.91.07`, CUDA `13.2` (Container CUDA `13.0.3`) |
| NCCL / FlashInfer | NCCL `2.28.3-1`, FlashInfer `0.7.2+cu130` |
| RDMA Interconnect | 8x Mellanox RoCE (`mlx5_0,mlx5_1,mlx5_2,mlx5_7,mlx5_8,mlx5_9,mlx5_10,mlx5_11`) |
| Docker Engine | `29.9.3` |

## 2. Topology & Roles

| Role | Replicas | Parallelism | API Port | Bootstrap Port | Script |
|---|---|---|---|---|---|
| Prefill | 3 nodes | TP8 + Interleave Prefill CP + CP Decode Attn TP | `8088` | `8998` | `launch_prefill_h200.sh` |
| Decode | 1 node | TP8 + DP8 + DP Attention + DP LM Head | `8089` | `8998` | `launch_decode_h200.sh` |
| Router | 1 | PD Router (Mooncake backend) | `8000` | — | — |

## 3. Key Semantic / Contract Switches

| Environment Variable | Prefill | Decode | Notes |
|---|---|---|---|
| `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE` | `1` | `1` | Host-side Engram table (~189 GiB FP8 across two tables; requires high host RAM) |
| `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT` | `per_rank` | `per_rank` | Per-rank host table layout |
| `SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS` | `1` | `1` | Peer shard reads for Engram table |
| `SGLANG_SHARED_EXPERT_TP1` | `1` | `1` | Shared expert placement |
| `SGLANG_DP_SHARED_EXPERT_LOCAL` | — | `1` | Localize shared experts under DP attention |
| `SGLANG_SWA_SUBCHUNK_CHECKPOINT_TOKENS` | `16384` | — | SWA subchunk checkpoint granularity |
| `SGLANG_W26_SHM_ALLREDUCE_FLAGS` | `1` | `0` | SHM all-reduce flag path enabled on prefill only |
| `SGLANG_W25_FAKE_BOOTSTRAP_FASTPATH` | `1` | — | Prefill bootstrap fast-path |
| `SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE` | — | `1` (timeout `30s`) | Deferred KV release on decode |
| `SGLANG_OPT_DSV41_SM90` / `SGLANG_OPT_FP8_WO_A_GEMM` | `1` / `1` | `1` / `1` | SM90 DSV4.1 and FP8 W_o/A GEMM kernels |
| `SGLANG_HUMMING_INPUT_QUANT_CONFIG` | `{"dtype": "float8e4m3"}` | `{"dtype": "float8e4m3"}` | Humming MoE input quantization |

## 4. Optional HiCache on Prefill

To enable hierarchical KV cache on Prefill workers (observed in latest production deployments), run with `ENABLE_HICACHE=1`:

```bash
ENABLE_HICACHE=1 MODEL_PATH=/data/models/DeepSeek-V4.1-Flash-1017 \
  bash examples/runtime/deepseek_v4_1/launch_prefill_h200.sh
```

This appends:

```text
--enable-hierarchical-cache --hicache-size 100 --hicache-io-backend direct --hicache-mem-layout page_first_direct --hicache-write-policy write_back
```
