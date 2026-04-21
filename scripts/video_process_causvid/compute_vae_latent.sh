#!/bin/bash

###################################### Init ######################################
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Current directory: ${SCRIPT_DIR}"

###################################### Conda ######################################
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
CONDA_RUN="conda run --no-capture-output -n pfp"


######################################################################################
input_dir="/efs/yukunhuang/dataset/OpenVid-1M/video-HD-processed/Wan22-5s/video"
output_dir="/efs/yukunhuang/dataset/OpenVid-1M/video-HD-processed/Wan22-5s/latent"
info_path="/efs/public_datasets/OpenVid-1M/data/train/OpenVidHD.csv"

$CONDA_RUN torchrun --nproc_per_node 8 \
  compute_vae_latent.py \
  --input_video_folder $input_dir \
  --output_latent_folder $output_dir \
  --info_path $info_path

