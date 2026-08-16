#!/usr/bin/env python3
"""Prepare DiffMVS input from RGB, intrinsics, and OpenCV c2w NumPy arrays.

No estimated or ground-truth depth is read. The required depth-search range is
derived only from the scale of the supplied camera trajectory.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def write_camera(path: Path, world_to_camera: np.ndarray, intrinsic: np.ndarray,
                 depth_min: float, depth_max: float) -> None:
    with path.open("w") as handle:
        handle.write("extrinsic\n")
        np.savetxt(handle, world_to_camera, fmt="%.9g")
        handle.write("\nintrinsic\n")
        np.savetxt(handle, intrinsic, fmt="%.9g")
        # MVSDataset reads the first value as min and the last value as max.
        handle.write(f"\n{depth_min:.9g} {depth_max:.9g}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cvd-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-source-views", type=int, default=9)
    args = parser.parse_args()

    # Deliberately restrict reads to these three inputs. In particular, do not
    # discover or load any depth arrays from cvd_output.
    images = np.load(args.cvd_output / "images.npy", mmap_mode="r")
    intrinsics = np.load(args.cvd_output / "intrinsics.npy", mmap_mode="r")
    camera_to_world = np.load(
        args.cvd_output / "extrinsics_opencv_c2w.npy", mmap_mode="r"
    )

    count = len(images)
    if intrinsics.shape != (count, 3, 3):
        raise ValueError(f"Unexpected intrinsics shape: {intrinsics.shape}")
    if camera_to_world.shape != (count, 4, 4):
        raise ValueError(f"Unexpected extrinsics shape: {camera_to_world.shape}")
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"Unexpected images shape: {images.shape}")

    centers = np.asarray(camera_to_world[:, :3, 3], dtype=np.float64)
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    positive_steps = steps[steps > np.finfo(np.float32).eps]
    if not len(positive_steps):
        raise ValueError("Camera trajectory has no nonzero baseline")
    median_step = float(np.median(positive_steps))
    trajectory_extent = float(np.linalg.norm(np.ptp(centers, axis=0)))

    # Camera geometry fixes scale but not scene bounds. These deliberately broad
    # bounds cover 0.5 adjacent-camera baselines through at least twice the full
    # trajectory extent, using no scene depth information.
    depth_min = max(0.5 * median_step, trajectory_extent / 1000.0, 1e-3)
    depth_max = max(100.0 * median_step, 2.0 * trajectory_extent)

    image_dir = args.output / "images"
    camera_dir = args.output / "cams"
    image_dir.mkdir(parents=True, exist_ok=True)
    camera_dir.mkdir(parents=True, exist_ok=True)

    for index in range(count):
        frame = np.asarray(images[index])
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        Image.fromarray(frame, mode="RGB").save(
            image_dir / f"{index:08d}.jpg", quality=95
        )
        write_camera(
            camera_dir / f"{index:08d}_cam.txt",
            np.linalg.inv(np.asarray(camera_to_world[index], dtype=np.float64)),
            np.asarray(intrinsics[index], dtype=np.float64),
            depth_min,
            depth_max,
        )

    source_count = min(args.num_source_views, count - 1)
    with (args.output / "pair.txt").open("w") as handle:
        handle.write(f"{count}\n")
        for reference in range(count):
            candidates = sorted(
                (index for index in range(count) if index != reference),
                key=lambda index: (abs(index - reference), index),
            )[:source_count]
            handle.write(f"{reference}\n")
            pairs = " ".join(
                f"{source} {1.0 / abs(source - reference):.6f}"
                for source in candidates
            )
            handle.write(f"{len(candidates)} {pairs}\n")

    metadata = {
        "source": str(args.cvd_output),
        "inputs_read": [
            "images.npy",
            "intrinsics.npy",
            "extrinsics_opencv_c2w.npy",
        ],
        "depth_inputs_used": False,
        "frame_count": count,
        "image_shape": list(images.shape[1:]),
        "num_source_views": source_count,
        "median_adjacent_camera_baseline": median_step,
        "camera_trajectory_extent": trajectory_extent,
        "depth_min_camera_only": depth_min,
        "depth_max_camera_only": depth_max,
    }
    (args.output / "preparation.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
