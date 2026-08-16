#!/usr/bin/env bash
# Dense reconstruction with CasDiffMVS on a scene prepared by run_sfm.sh + colmap_input.py.
#
# Usage: run_dense.sh SCENE_DIR
#   SCENE_DIR/mvs/{images,cams,pair.txt} must exist.
# Results (depth maps, confidences, fused point cloud) go to SCENE_DIR/dense.
set -e

SCENE=$1
MVS_DIR=$SCENE/mvs
CKPT_FILE=./checkpoints/casdiffmvs_blendmvg.ckpt   # BlendedMVG-finetuned model (best benchmark scores)
OUT_DIR=$SCENE/dense
mkdir -p $OUT_DIR

python test.py --dataset=general --batch_size=1 --num_view=10 --method=casdiffmvs --save_depth \
    --testpath=$MVS_DIR  --numdepth_initial=96 --numdepth=384 \
    --loadckpt=$CKPT_FILE --outdir=$OUT_DIR \
    --scale 0.0 0.125 0.025 --sampling_timesteps 0 1 1 --ddim_eta 0 1 1 \
    --stage_iters 1 3 3 --cost_dim_stage 4 4 4 --CostNum 0 4 4 \
    --hidden_dim 0 32 20 --context_dim 32 32 16 --unet_dim 0 16 8 \
    --min_radius 0.125 --max_radius 8 \
    --geo_pixel_thres 0.125 --geo_depth_thres 0.01 --geo_mask_thres 2 \
    --photo_thres 0.3 0.5 0.5
