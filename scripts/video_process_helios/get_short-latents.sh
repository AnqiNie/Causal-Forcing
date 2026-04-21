#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}/../.."

if [[ -z "${DEBUG+x}" ]]; then
  export DEBUG=0
fi


# ============================================================================
# Distributed environment (auto-detected from PyTorchJob or defaults)
# ============================================================================
get_num_gpus() {
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        # 统计逗号分隔数量
        IFS=',' read -ra DEVICES <<< "$CUDA_VISIBLE_DEVICES"
        echo "${#DEVICES[@]}"
    elif command -v nvidia-smi &> /dev/null; then
        nvidia-smi --query-gpu=name --format=csv,noheader | wc -l
    else
        echo 1
    fi
}

NUM_GPUS=$(get_num_gpus)
MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-29500}"
WORLD_SIZE="${WORLD_SIZE:-1}"
RANK="${RANK:-0}"
NUM_PROCESSES=$((WORLD_SIZE * NUM_GPUS))


# ============================================================================
# NCCL / EFA tuning (multi-node only — avoid polluting single-node env)
# ============================================================================
if [ "${WORLD_SIZE}" -gt 1 ]; then
    export NCCL_IB_GID_INDEX=3
    export NCCL_IB_SL=3
    export NCCL_P2P_DISABLE=0
    export NCCL_IB_DISABLE=0
    export NCCL_LL_THRESHOLD=16384
    export NCCL_IB_CUDA_SUPPORT=1
    export NCCL_CHECK_DISABLE=1
    export NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6
    export NCCL_COLLNET_ENABLE=0
    export SHARP_COLL_ENABLE_SAT=0
    export NCCL_NET_GDR_LEVEL=2
    export NCCL_IB_QPS_PER_CONNECTION=4
    export NCCL_IB_TC=160
    export NCCL_PXN_DISABLE=1
    export NCCL_SOCKET_IFNAME=eth0
    export UCX_NET_DEVICES=eth0
    export NCCL_SHM_DISABLE=1
    # AWS EFA
    export FI_PROVIDER=efa
    export OFI_NCCL_PROTOCOL=RDMA
    export FI_EFA_USE_DEVICE_RDMA=1
    export NCCL_TUNER_PLUGIN=/opt/amazon/efa/lib/libnccl-ofi-tuner.so
fi
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS=8  # nb_cpu_threads / nproc_per_node


# ============================================================================
# Extra settings
# ============================================================================
export OMNISTORE_LOAD_STRICT_MODE=0
export OMNISTORE_LOGGING_LEVEL=ERROR

export TOKENIZERS_PARALLELISM=false
export TORCH_LOGS="+dynamo,recompiles,graph_breaks"
export TORCHDYNAMO_VERBOSE=1
export TORCH_NCCL_ENABLE_MONITORING=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.9"


# ============================================================================
# Logging
# ============================================================================
echo ""
echo "============== Logging ==============="
echo "  START TIME:      $(date)"
echo "  PROJECT_DIR:     ${PROJECT_DIR}"
echo "  MASTER_ADDR:     ${MASTER_ADDR}"
echo "  MASTER_PORT:     ${MASTER_PORT}"
echo "  WORLD_SIZE:      ${WORLD_SIZE} node(s)"
echo "  RANK:            ${RANK}"
echo "  NUM_GPUS:        ${NUM_GPUS} per node"
echo "  NUM_PROCESSES:   ${NUM_PROCESSES} total"
echo "  CUDA_HOME:       ${CUDA_HOME:-(unset)}"
echo "  NVCC:            $(nvcc --version 2>&1 | tail -1 || echo "nvcc not found")"
echo "  LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:-(unset)}"
echo "  DEBUG:           ${DEBUG}"
echo "======================================"
echo ""


# ============================================================================
# Commands
# ============================================================================
UV_RUN="uv run"

if [ "${DEBUG}" -eq 1 ]; then
    echo "DEBUG mode: torchrun without rdzv."
    TORCH_RUN="torchrun --standalone --nproc_per_node=${NUM_GPUS}"
else
    TORCH_RUN="torchrun --nnodes=${WORLD_SIZE} --nproc_per_node=${NUM_GPUS} --node_rank ${RANK} --rdzv_backend=c10d --rdzv-endpoint=${MASTER_ADDR}:${MASTER_PORT} --rdzv_id=9863 --rdzv-conf=timeout=36000"
fi


# ============================================================================
# Main
# ============================================================================
$UV_RUN $TORCH_RUN \
    scripts/video_process_helios/get_short-latents.py \
    --pretrained_model_name_or_path Wan2.1-T2V-1.3B \
    --dataset_name pku_osp_v4

    # --dataset_name example
    # --dataset_name pku_osp_v4
