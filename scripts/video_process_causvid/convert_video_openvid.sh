#!/bin/bash

# ============================================================================
# Init
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

FILENAME="$(basename "${BASH_SOURCE[0]%.*}")"

echo "Current directory: ${SCRIPT_DIR}"

# ============================================================================
# Conda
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
CONDA_RUN="conda run --no-capture-output -n pfp"


# ============================================================================
# Mixkit
# ============================================================================
input_dir="/efs/yukunhuang/dataset/StockVideo/all_mixkit/Party"
output_dir="/efs/yukunhuang/dataset/StockVideo/processed/all_mixkit/Party"

configs=(
  "832 480 -1 -1"  # Wan2.1
#   "1280 704 -1 -1"  # Wan2.2
#   "832 480 16 81"  # Wan2.1
#   "1280 704 24 121"  # Wan2.2
)

for cfg in "${configs[@]}"; do
  read width height fps nframe <<< "$cfg"

  config="${width}x${height}"
  if [ "$fps" -gt 0 ] && [ "$nframe" -gt 0 ]; then
    config="${config}_f${nframe}_fps${fps}"
  fi

  $CONDA_RUN python convert_video.py \
    --input_dir "$input_dir" \
    --output_dir "${output_dir}/video-${config}" \
    --width "$width" \
    --height "$height" \
    --nframe "$nframe" \
    --fps "$fps" \
    --log-file $FILENAME-${config}.log \
    --nworker 1
done



# ============================================================================
# OpenVid-1M
# ============================================================================
# input_dir="/efs/public_datasets/OpenVid-1M/video-HD"

# convert the video to 480x832x81 (Wan2.1)
# output_dir="/efs/yukunhuang/dataset/OpenVid-1M/video-HD-processed/Wan21/"
# $CONDA_RUN python convert_video.py --input_dir $input_dir --output_dir $output_dir --width 832 --height 480 --fps 16 --nframe 81

# convert the video to 704x1280x121 (Wan2.2)
# output_dir="/efs/yukunhuang/dataset/OpenVid-1M/video-HD-processed/Wan22/"
# $CONDA_RUN python convert_video.py --input_dir $input_dir --output_dir $output_dir --width 1280 --height 704 --fps 24 --nframe 121

