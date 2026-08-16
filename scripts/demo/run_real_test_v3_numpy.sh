#!/usr/bin/env bash
# Run the latest CasDiffMVS checkpoint on prepared real-test-v3 NumPy-camera cases.
set -euo pipefail

RUN_ROOT=${1:-/home/guangzhaohe_google_com/projects/md_agent/md_agent_data/outputs/diffmvs-real-test-v3-casdiffmvs-blendmvg}
GPU=${2:-0}
CASE=${3:?Usage: run_real_test_v3_numpy.sh [RUN_ROOT] [GPU] CASE}
PYTHON=/home/guangzhaohe_google_com/miniconda3/envs/diffmvs/bin/python

export CUDA_VISIBLE_DEVICES=$GPU

$PYTHON test.py --dataset=general --batch_size=1 --num_view=10 \
    --method=casdiffmvs --save_depth \
    --testpath="$RUN_ROOT/inputs/$CASE" --numdepth_initial=96 --numdepth=384 \
    --loadckpt=./checkpoints/casdiffmvs_blendmvg.ckpt \
    --outdir="$RUN_ROOT/results/$CASE" \
    --scale 0.0 0.125 0.025 --sampling_timesteps 0 1 1 --ddim_eta 0 1 1 \
    --stage_iters 1 3 3 --cost_dim_stage 4 4 4 --CostNum 0 4 4 \
    --hidden_dim 0 32 20 --context_dim 32 32 16 --unet_dim 0 16 8 \
    --min_radius 0.125 --max_radius 8 \
    --geo_pixel_thres 0.125 --geo_depth_thres 0.01 --geo_mask_thres 2 \
    --photo_thres 0.3 0.5 0.5
