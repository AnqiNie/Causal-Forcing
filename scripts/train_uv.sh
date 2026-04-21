#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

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
    # AWS EFA
    export FI_PROVIDER=efa
    export OFI_NCCL_PROTOCOL=RDMA
    export FI_EFA_USE_DEVICE_RDMA=1
    export NCCL_TUNER_PLUGIN=/opt/amazon/efa/lib/libnccl-ofi-tuner.so
fi
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS=8  # nb_cpu_threads / nproc_per_node


# ============================================================================
# UV environment
# ============================================================================
UV_RUN="uv run"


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
    $UV_RUN $TORCH_RUN_ALONE $CMD-debug --disable-wandb
  else
    $UV_RUN $TORCH_RUN $CMD
  fi
fi


###################################### Inference ######################################
prompt_path="demo"
test_sample_limit=32

for arg in "$@"; do
  case "$arg" in
    --data=*)
      prompt_path="${arg#*=}"
      ;;
    --ckpt=*)
      ckpt_name="${arg#*=}"
      ;;
    --bs=*)
      batch_size="${arg#*=}"
      ;;
  esac
done

if [ -n "${batch_size:-}" ]; then
  expdir="${expdir}/batch_size=${batch_size}"
fi

if [ -n "${ckpt_name:-}" ]; then
  latest_ckpt_path="${expdir}/checkpoints/${ckpt_name}/model.pt"
  latest_ckpt_name=${ckpt_name}
  if [ -f "${latest_ckpt_path}" ]; then
    echo "Using specified checkpoint: ${latest_ckpt_path}"
  else
    echo "Specified checkpoint ${latest_ckpt_path} not found, exiting."
    exit 1
  fi
else
  echo "No checkpoint specified, searching for the latest checkpoint in ${expdir}/checkpoints/..."
  latest_ckpt_dir=$(ls -d ${expdir}/checkpoints/checkpoint_model_* 2>/dev/null | sort -V | tail -n1)
  if [ -n "${latest_ckpt_dir}" ]; then
    latest_ckpt_path="${latest_ckpt_dir}/model.pt"
    latest_ckpt_name=$(basename "$latest_ckpt_dir")
    echo "Latest checkpoint found: ${latest_ckpt_path}"
  else
    latest_ckpt_path=""
    latest_ckpt_name="checkpoint_model_init"
    echo "No checkpoint found in ${expdir}/checkpoints/, running inference without checkpoint."
  fi
fi

CMD=(
  inference.py
  --config_path "$config_path"
  --checkpoint_path "$latest_ckpt_path"
  --data_path "$prompt_path"
  --test_sample_limit "$test_sample_limit"
)

echo "Inference command: ${CMD[@]}"

inference_data="${prompt_path##*/}"
inference_data="${inference_data%.*}"
inference_dir="${expdir}/inference/${latest_ckpt_name}-${inference_data}"

# for wan2.1
if contains "10s" "${args[@]}"; then
  duration="10s"
  num_output_frames=42
elif contains "15s" "${args[@]}"; then
  duration="15s"
  num_output_frames=63
elif contains "20s" "${args[@]}"; then
  duration="20s"
  num_output_frames=84
elif contains "30s" "${args[@]}"; then
  duration="30s"
  num_output_frames=126
else
  duration="5s"
  num_output_frames=21
fi

if contains "test" "${args[@]}"; then
  WANDB_MODE=offline $UV_RUN $TORCH_RUN_ALONE ${CMD[@]} \
    --output_folder "${inference_dir}/test_${duration}-wo_evict" \
    --num_output_frames ${num_output_frames} \
    model_kwargs.use_infinite_rope=False \
    model_kwargs.local_attn_size=${num_output_frames} \
    model_kwargs.sink_size=0
fi

if contains "test-sink=0" "${args[@]}"; then
  local_attn_size=21  # for wan2.1
  sink_size=0
  WANDB_MODE=offline $UV_RUN $TORCH_RUN_ALONE ${CMD[@]} \
    --output_folder "${inference_dir}/test_${duration}-sink=${sink_size}" \
    --num_output_frames ${num_output_frames} \
    model_kwargs.local_attn_size=${local_attn_size} \
    model_kwargs.sink_size=${sink_size}
fi

if contains "test-sink=1" "${args[@]}"; then
  local_attn_size=21  # for wan2.1
  sink_size=1
  WANDB_MODE=offline $UV_RUN $TORCH_RUN_ALONE ${CMD[@]} \
    --output_folder "${inference_dir}/test_${duration}-sink=${sink_size}" \
    --num_output_frames ${num_output_frames} \
    model_kwargs.local_attn_size=${local_attn_size} \
    model_kwargs.sink_size=${sink_size}
fi
