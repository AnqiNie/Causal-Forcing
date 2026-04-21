#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

if [[ -z "${DEBUG+x}" ]]; then
  export DEBUG=0
fi


# ============================================================================
# CUDA Compiler and libraries
# ============================================================================
# Automatically detect CUDA_HOME from common installation paths.
if [[ -d /usr/local/cuda ]]; then
  export CUDA_HOME=/usr/local/cuda
elif [[ -d /usr/local/cuda-13.0 ]]; then
  export CUDA_HOME=/usr/local/cuda-13.0
else
  for d in /usr/local/cuda-*; do
    [[ -d "$d" ]] && export CUDA_HOME="$d" && break
  done
fi

if [[ -n "${CUDA_HOME}" ]]; then
  export PATH="${CUDA_HOME}/bin${PATH:+:${PATH}}"
else
  echo "WARNING: no CUDA toolkit found under /usr/local/cuda*"
fi

# Clean LD_LIBRARY_PATH: remove system CUDA libs that conflict with
# PyTorch's bundled cuBLAS.  Keep only EFA paths needed by NCCL.
_clean_ldpath=""
IFS=: read -ra _segs <<< "${LD_LIBRARY_PATH:-}"
for _seg in "${_segs[@]}"; do
  case "$_seg" in
    */cuda*|*/nvidia*) ;;
    *) _clean_ldpath="${_clean_ldpath:+${_clean_ldpath}:}${_seg}" ;;
  esac
done
export LD_LIBRARY_PATH="${_clean_ldpath}"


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
    # AWS EFA
    export FI_PROVIDER=efa
    export OFI_NCCL_PROTOCOL=RDMA
    export FI_EFA_USE_DEVICE_RDMA=1
    export NCCL_TUNER_PLUGIN=/opt/amazon/efa/lib/libnccl-ofi-tuner.so
fi
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS=8  # nb_cpu_threads / nproc_per_node


# ============================================================================
# Conda environment
# ============================================================================
if ! command -v conda &> /dev/null; then
    echo "[INFO] conda not found, sourcing conda.sh..."
    if [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
        source "/opt/conda/etc/profile.d/conda.sh"
    elif [ -f "/efs/yukunhuang/miniconda3/etc/profile.d/conda.sh" ]; then
        source "/efs/yukunhuang/miniconda3/etc/profile.d/conda.sh"
    else
        echo "[ERROR] conda.sh not found"
        exit 1
    fi
fi
conda config --add envs_dirs /efs/yukunhuang/conda_envs
CONDA_ENV="pfp"
CONDA_RUN="conda run --no-capture-output -n ${CONDA_ENV}"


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
echo "  CONDA_ENV:       ${CONDA_ENV}"
echo "  CUDA_HOME:       ${CUDA_HOME:-(unset)}"
echo "  NVCC:            $(nvcc --version 2>&1 | tail -1 || echo "nvcc not found")"
echo "  LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:-(unset)}"
echo "  DEBUG:           ${DEBUG}"
echo "======================================"
echo ""


# ============================================================================
# Main
# ============================================================================
# bash run.sh config_1 train test
# bash run.sh config_1

config="$1"
shift
args=("$@")

if [ -z "$config" ]; then
  echo "No config specified, exiting."
  exit 1
else
  method="${config%%-*}"
  setting="${config#*-}"
  echo "Config: ${config} (method: ${method}, setting: ${setting})"
fi

if [ ${#args[@]} -eq 0 ]; then
  echo "No stages specified, exiting."
  exit 1
else
  echo "Stage: ${args[*]}"
fi

contains() {
    local elem="$1"
    shift
    for arg in "$@"; do
        if [[ "$arg" == "$elem" ]]; then
            return 0
        fi
    done
    return 1
}

expdir="outputs/${method}/${setting}"
config_path="configs/${config}.yaml"

TORCH_RUN="torchrun --nnodes=${WORLD_SIZE} --nproc_per_node=${NUM_GPUS} --node_rank ${RANK} --rdzv_backend=c10d --rdzv-endpoint=${MASTER_ADDR}:${MASTER_PORT} --rdzv_id=${config} --rdzv-conf=timeout=36000"
TORCH_RUN_ALONE="torchrun --standalone --nproc_per_node=${NUM_GPUS}"


###################################### Training ######################################
CMD="train.py --config_path ${config_path} --expdir ${expdir}"

if contains "train" "${args[@]}"; then
  if [ "${DEBUG}" -eq 1 ]; then
    echo "DEBUG mode: Running without torchrun and wandb."
    $CONDA_RUN $TORCH_RUN_ALONE $CMD-debug --disable-wandb
  else
    $CONDA_RUN $TORCH_RUN $CMD
  fi
fi


###################################### Inference ######################################
CMD="inference.py --config_path ${config_path}"


latest_ckpt_dir=$(ls -d ${expdir}/checkpoints/checkpoint_model_* 2>/dev/null | sort -V | tail -n1)
if [ -n "${latest_ckpt_dir}" ]; then
  latest_ckpt_path="${latest_ckpt_dir}/model.pt"
  latest_ckpt_name=$(basename "$latest_ckpt_dir")
  echo "Latest checkpoint found: ${latest_ckpt_path}"
  CMD="${CMD} --checkpoint_path ${latest_ckpt_path}"
else
  latest_ckpt_path=""
  latest_ckpt_name="checkpoint_model_init"
  echo "No checkpoint found in ${expdir}/checkpoints/, running inference without checkpoint."
fi


inference_dir="${expdir}/inference/${latest_ckpt_name}"
prompt_path="data/prompts/demos_small.txt"


if contains "test" "${args[@]}"; then
  num_output_seconds=5
  WANDB_MODE=offline $CONDA_RUN $TORCH_RUN_ALONE $CMD \
    --output_folder "${inference_dir}/inference" \
    --data_path ${prompt_path} \
    --num_output_seconds ${num_output_seconds}
fi


if contains "test_long" "${args[@]}"; then
  num_output_frames=42  # for wan2.1
  sink_size=0
  WANDB_MODE=offline $CONDA_RUN $TORCH_RUN_ALONE $CMD \
    --output_folder "${inference_dir}/inference_long-wo_evict" \
    --data_path ${prompt_path} \
    --num_output_frames ${num_output_frames} \
    model_kwargs.use_infinite_rope=False \
    model_kwargs.local_attn_size=${num_output_frames} \
    model_kwargs.sink_size=${sink_size}
fi


if contains "test_long-sink=0" "${args[@]}"; then
  num_output_frames=42
  local_attn_size=21  # for wan2.1
  sink_size=0
  WANDB_MODE=offline $CONDA_RUN $TORCH_RUN_ALONE $CMD \
    --output_folder "${inference_dir}/inference_long-sink_size=${sink_size}" \
    --data_path ${prompt_path} \
    --num_output_frames ${num_output_frames} \
    model_kwargs.local_attn_size=${local_attn_size} \
    model_kwargs.sink_size=${sink_size}
fi


if contains "test_long-sink=1" "${args[@]}"; then
  num_output_frames=42
  local_attn_size=21  # for wan2.1
  sink_size=1
  WANDB_MODE=offline $CONDA_RUN $TORCH_RUN_ALONE $CMD \
    --output_folder "${inference_dir}/inference_long-sink_size=${sink_size}" \
    --data_path ${prompt_path} \
    --num_output_frames ${num_output_frames} \
    model_kwargs.use_infinite_rope=False \
    model_kwargs.local_attn_size=${local_attn_size} \
    model_kwargs.sink_size=${sink_size}
fi


if contains "test_long_20s" "${args[@]}"; then
  num_output_frames=84  # for wan2.1
  sink_size=0
  WANDB_MODE=offline $CONDA_RUN $TORCH_RUN_ALONE $CMD \
    --output_folder "${inference_dir}/inference_long_20s-wo_evict" \
    --data_path ${prompt_path} \
    --num_output_frames ${num_output_frames} \
    model_kwargs.use_infinite_rope=False \
    model_kwargs.local_attn_size=${num_output_frames} \
    model_kwargs.sink_size=${sink_size}
fi


if contains "test_long_20s-sink=0" "${args[@]}"; then
  num_output_frames=84  # for wan2.1
  sink_size=0
  WANDB_MODE=offline $CONDA_RUN $TORCH_RUN_ALONE $CMD \
    --output_folder "${inference_dir}/inference_long_20s-sink_size=${sink_size}" \
    --data_path ${prompt_path} \
    --num_output_frames ${num_output_frames} \
    model_kwargs.use_infinite_rope=False \
    model_kwargs.local_attn_size=21 \
    model_kwargs.sink_size=${sink_size}
fi
