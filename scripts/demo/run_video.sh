#!/usr/bin/env bash
# End-to-end demo: mp4 video -> CasDiffMVS dense point cloud.
#
# Usage: scripts/demo/run_video.sh VIDEO.mp4 [FRAME_STRIDE] [GPU]
# Example:
#   scripts/demo/run_video.sh data/spatialvid-test/videos/00038d69-1c4e-5c83-add0-39969afa6f59.mp4 10 0
#
# Requires three conda envs (see the notes at the bottom of this file):
#   sfm      - colmap (conda-forge)
#   diffmvs  - repo requirements.txt (torch 2.0.0, numpy<2)
set -e

VIDEO=$1
STRIDE=${2:-10}
GPU=${3:-0}
NAME=$(basename "$VIDEO" .mp4)
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SCENE=$REPO/outputs/$NAME

CONDA_SH=$(conda info --base)/etc/profile.d/conda.sh
source "$CONDA_SH"

echo "### scene: $SCENE"

# ---------------------------------------------------------------- frames ----
mkdir -p "$SCENE/images"
ffmpeg -hide_banner -loglevel error -y -i "$VIDEO" \
    -vf "select='not(mod(n\,$STRIDE))'" -vsync 0 -q:v 2 "$SCENE/images/frame_%04d.jpg"
echo "### extracted $(ls "$SCENE/images" | wc -l) frames (stride $STRIDE)"

# ------------------------------------------------------------------- sfm ----
conda activate sfm
bash "$REPO/scripts/demo/run_sfm.sh" "$SCENE"

# -------------------------------------------------- colmap -> mvs format ----
conda activate diffmvs
cd "$REPO"
python colmap_input.py --input_folder="$SCENE/undistorted" --output_folder="$SCENE/mvs"

# ----------------------------------------------------------------- dense ----
CUDA_VISIBLE_DEVICES=$GPU bash "$REPO/scripts/demo/run_dense.sh" "$SCENE"

# ------------------------------------------------------------------- viz ----
python "$REPO/scripts/demo/visualize.py" "$SCENE"

echo "### done -> $SCENE/dense/pc.ply"
