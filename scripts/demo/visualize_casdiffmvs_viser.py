#!/usr/bin/env python3
"""Interactive Viser viewer for fused CasDiffMVS case point clouds."""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

import numpy as np
import viser


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--max-points", type=int, default=600_000)
    parser.add_argument("--point-size", type=float, default=0.01)
    return parser.parse_args()


def read_ply(path: Path, max_points: int) -> tuple[np.ndarray, np.ndarray, int]:
    with path.open("rb") as handle:
        count = None
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"Missing PLY header terminator in {path}")
            text = line.decode("ascii").strip()
            if text.startswith("element vertex "):
                count = int(text.split()[-1])
            if text == "end_header":
                break
        if count is None:
            raise ValueError(f"Missing vertex count in {path}")
        dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ])
        vertices = np.fromfile(handle, dtype=dtype, count=count)

    if count > max_points:
        selection = np.random.default_rng(0).choice(count, max_points, replace=False)
        vertices = vertices[selection]
    points = np.column_stack([vertices[axis] for axis in "xyz"]).astype(np.float32)
    colors = np.column_stack([vertices[channel] for channel in ("red", "green", "blue")])
    return points, colors, count


def read_camera_centers(input_root: Path) -> np.ndarray:
    centers = []
    for path in sorted((input_root / "cams").glob("*_cam.txt")):
        lines = path.read_text().splitlines()
        world_to_camera = np.fromstring(
            " ".join(lines[1:5]), dtype=np.float64, sep=" "
        ).reshape(4, 4)
        centers.append(np.linalg.inv(world_to_camera)[:3, 3])
    return np.asarray(centers, dtype=np.float32)


def main() -> None:
    args = parse_args()
    case_dirs = sorted(path for path in args.results_root.iterdir() if (path / "pc.ply").is_file())
    if not case_dirs:
        raise SystemExit(f"No case point clouds under {args.results_root}")

    server = viser.ViserServer(host=args.host, port=args.port)
    server.scene.world_axes.visible = True
    case_ids = [path.name for path in case_dirs]
    case_by_id = {path.name: path for path in case_dirs}
    input_base = args.results_root.parent / "inputs"

    with server.gui.add_folder("CasDiffMVS result"):
        case_dropdown = server.gui.add_dropdown("Case", case_ids, initial_value=case_ids[0])
        point_size = server.gui.add_slider(
            "Point size", 0.001, 0.1, 0.001, initial_value=args.point_size
        )
        show_trajectory = server.gui.add_checkbox("Camera trajectory", initial_value=True)
        status = server.gui.add_markdown("")

    cloud_handle = None
    trajectory_handle = None
    generation = 0
    lock = threading.Lock()

    def load_case(case_id: str) -> None:
        nonlocal cloud_handle, trajectory_handle, generation
        with lock:
            generation += 1
            current_generation = generation
        status.content = f"Loading **{case_id}**…"

        def worker() -> None:
            nonlocal cloud_handle, trajectory_handle
            case_dir = case_by_id[case_id]
            points, colors, total = read_ply(case_dir / "pc.ply", args.max_points)
            centers = read_camera_centers(input_base / case_id)
            with lock:
                if current_generation != generation:
                    return
                with server.atomic():
                    if cloud_handle is not None:
                        cloud_handle.remove()
                    if trajectory_handle is not None:
                        trajectory_handle.remove()
                    cloud_handle = server.scene.add_point_cloud(
                        "/casdiffmvs/points",
                        points=points,
                        colors=colors,
                        point_size=float(point_size.value),
                        point_shape="circle",
                    )
                    trajectory_handle = server.scene.add_spline_catmull_rom(
                        "/casdiffmvs/camera_trajectory",
                        points=centers,
                        line_width=3.0,
                        color=(255, 190, 30),
                        visible=bool(show_trajectory.value),
                    )
                status.content = (
                    f"**{case_id}** — showing {len(points):,} / {total:,} fused points, "
                    f"{len(centers)} cameras"
                )

        threading.Thread(target=worker, daemon=True).start()

    @case_dropdown.on_update
    def _(_) -> None:
        load_case(str(case_dropdown.value))

    @point_size.on_update
    def _(_) -> None:
        if cloud_handle is not None:
            cloud_handle.point_size = float(point_size.value)

    @show_trajectory.on_update
    def _(_) -> None:
        if trajectory_handle is not None:
            trajectory_handle.visible = bool(show_trajectory.value)

    load_case(case_ids[0])
    print(f"Serving {len(case_ids)} CasDiffMVS cases on http://localhost:{args.port}")
    while True:
        threading.Event().wait(3600)


if __name__ == "__main__":
    main()
