#!/usr/bin/env bash
# Sparse reconstruction (SfM) for a video-derived image folder using COLMAP
# (incremental mapper), followed by undistortion into a PINHOLE model.
#
# Note: the conda-forge `glomap` build cannot read the COLMAP 4.0.4 database
# schema ("No registered database factory succeeded"), so we use COLMAP's own
# incremental mapper, which is the more accurate option for a 60-image set anyway.
#
# Usage: run_sfm.sh SCENE_DIR
#   SCENE_DIR/images/*.jpg must exist.
# Produces SCENE_DIR/undistorted/{images,sparse} in COLMAP binary format,
# which is the input expected by colmap_input.py.
set -e

SCENE=$1
DB=$SCENE/database.db
NPROC=$(nproc)

rm -rf $SCENE/sparse $SCENE/undistorted

if [ ! -f $DB ]; then
    echo "=== [1/4] feature extraction (SIFT, affine shape + domain-size pooling) ==="
    colmap feature_extractor \
        --database_path $DB \
        --image_path $SCENE/images \
        --ImageReader.single_camera 1 \
        --ImageReader.camera_model SIMPLE_RADIAL \
        --SiftExtraction.max_num_features 16384 \
        --SiftExtraction.estimate_affine_shape 1 \
        --SiftExtraction.domain_size_pooling 1 \
        --FeatureExtraction.use_gpu 0 \
        --FeatureExtraction.num_threads $NPROC

    echo "=== [2/4] exhaustive matching (guided) ==="
    colmap exhaustive_matcher \
        --database_path $DB \
        --FeatureMatching.guided_matching 1 \
        --FeatureMatching.use_gpu 1
else
    echo "=== [1-2/4] reusing existing database $DB ==="
fi

echo "=== [3/4] COLMAP incremental mapper ==="
mkdir -p $SCENE/sparse
colmap mapper \
    --database_path $DB \
    --image_path $SCENE/images \
    --output_path $SCENE/sparse \
    --Mapper.ba_refine_principal_point 1 \
    --Mapper.num_threads $NPROC

echo "=== [4/4] undistortion -> PINHOLE model ==="
colmap image_undistorter \
    --image_path $SCENE/images \
    --input_path $SCENE/sparse/0 \
    --output_path $SCENE/undistorted \
    --output_type COLMAP \
    --max_image_size 2000

colmap model_analyzer --path $SCENE/undistorted/sparse
echo "=== done ==="
