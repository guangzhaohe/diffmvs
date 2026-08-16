#!/usr/bin/env python3
"""Export one CasDiffMVS result in md_agent_data's .viz.npz format."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


MD_AGENT_DATA = Path("/home/guangzhaohe_google_com/projects/md_agent/md_agent_data")
sys.path.insert(0, str(MD_AGENT_DATA / "scripts"))
from viz_bundle import load_bundle, save_bundle  # noqa: E402


def read_pfm(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        header = handle.readline().decode("ascii").rstrip()
        if header not in {"Pf", "PF"}:
            raise ValueError(f"Not a PFM file: {path}")
        color = header == "PF"
        width, height = map(int, handle.readline().decode("ascii").split())
        scale = float(handle.readline())
        dtype = "<f4" if scale < 0 else ">f4"
        channels = 3 if color else 1
        array = np.fromfile(handle, dtype=dtype, count=width * height * channels)
    shape = (height, width, channels) if color else (height, width)
    return np.flipud(array.reshape(shape)).astype(np.float32, copy=False)


def backproject(
    depth: np.ndarray,
    mask: np.ndarray,
    image: np.ndarray,
    intrinsic: np.ndarray,
    camera_to_world: np.ndarray,
) -> np.ndarray:
    y, x = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    z = depth[y, x]
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    camera_points = np.column_stack([
        (x.astype(np.float32) - cx) / fx * z,
        (y.astype(np.float32) - cy) / fy * z,
        z,
        np.ones_like(z),
    ])
    world_points = (camera_to_world @ camera_points.T).T[:, :3]
    colors = image[y, x].astype(np.float32)
    return np.concatenate([world_points.astype(np.float32), colors], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--source-cvd", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=8.0)
    args = parser.parse_args()

    # Only RGB and camera arrays are loaded from the source CVD directory. All
    # geometry below comes from CasDiffMVS depth and mask outputs.
    images = np.load(args.source_cvd / "images.npy", mmap_mode="r")
    intrinsics = np.load(args.source_cvd / "intrinsics.npy", mmap_mode="r")
    camera_to_world = np.load(
        args.source_cvd / "extrinsics_opencv_c2w.npy", mmap_mode="r"
    )
    count = len(images)

    clouds = []
    for index in range(count):
        depth = read_pfm(args.result_dir / "depth_est" / f"{index:08d}.pfm")
        mask = np.asarray(
            Image.open(args.result_dir / "mask" / f"{index:08d}_final.png")
        ) > 0
        if depth.shape != images[index].shape[:2] or mask.shape != depth.shape:
            raise ValueError(
                f"Frame {index}: image/depth/mask shape mismatch "
                f"{images[index].shape}, {depth.shape}, {mask.shape}"
            )
        clouds.append(
            backproject(
                depth,
                mask,
                np.asarray(images[index]),
                np.asarray(intrinsics[index], dtype=np.float32),
                np.asarray(camera_to_world[index], dtype=np.float32),
            )
        )

    save_bundle(
        args.output,
        images=images,
        points=clouds,
        c2w=camera_to_world,
        intrinsics=intrinsics,
        title=f"{args.case} - CasDiffMVS BlendedMVG (real-test-v3)",
        fps=args.fps,
        up="y-down",
    )

    loaded = load_bundle(args.output)
    total_points = sum(len(points) for points in loaded["points"])
    summary = {
        "path": str(args.output),
        "frames": len(loaded["images"]),
        "points": total_points,
        "size_bytes": args.output.stat().st_size,
        "meta": loaded["meta"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
