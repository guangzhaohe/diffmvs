"""Pack a demo run into assets for a self-contained web viewer.

Usage: python scripts/demo/pack_web.py SCENE_DIR OUT_JSON [NUM_POINTS]

Writes a JSON file holding
  * gzip+base64 int16 delta-encoded point positions (Morton ordered)
  * gzip+base64 uint8 point colours
  * camera centres / look directions
  * base64 JPEG plates for a few RGB + depth pairs
"""
import base64
import gzip
import json
import os
import sys

import cv2
import numpy as np
from plyfile import PlyData

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from datasets.data_io import read_pfm


def morton_order(q):
    """Sort index by Morton (Z-order) code of 10-bit quantised coordinates."""
    g = np.floor((q - q.min(0)) / np.maximum(q.ptp(0), 1) * 1023.0).astype(np.uint64)

    def spread(v):
        v = (v | (v << 16)) & np.uint64(0x030000FF)
        v = (v | (v << 8)) & np.uint64(0x0300F00F)
        v = (v | (v << 4)) & np.uint64(0x030C30C3)
        v = (v | (v << 2)) & np.uint64(0x09249249)
        return v

    code = spread(g[:, 0]) | (spread(g[:, 1]) << np.uint64(1)) | (spread(g[:, 2]) << np.uint64(2))
    return np.argsort(code, kind="stable")


def b64gzip(arr):
    return base64.b64encode(gzip.compress(arr.tobytes(), 9)).decode("ascii")


def read_cam(path):
    lines = [l.rstrip() for l in open(path)]
    extrinsic = np.fromstring(" ".join(lines[1:5]), dtype=np.float64, sep=" ").reshape(4, 4)
    intrinsic = np.fromstring(" ".join(lines[7:10]), dtype=np.float64, sep=" ").reshape(3, 3)
    return intrinsic, extrinsic


def jpeg_b64(img, width=880, quality=74):
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def turbo(depth, mask):
    valid = depth[mask]
    lo, hi = np.percentile(valid, 2), np.percentile(valid, 98)
    norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
    vis = cv2.applyColorMap((255 * (1 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[~mask] = 0
    return vis


def main(scene, out_path, num_points=420000):
    dense = os.path.join(scene, "dense")
    rng = np.random.default_rng(0)

    ply = PlyData.read(os.path.join(dense, "pc.ply"))["vertex"]
    xyz = np.stack([ply["x"], ply["y"], ply["z"]], 1).astype(np.float64)
    rgb = np.stack([ply["red"], ply["green"], ply["blue"]], 1).astype(np.uint8)
    total = len(xyz)

    # drop far outliers so the 16-bit quantisation grid is spent on the actual scene
    lo, hi = np.percentile(xyz, 0.2, axis=0), np.percentile(xyz, 99.8, axis=0)
    keep = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    xyz, rgb = xyz[keep], rgb[keep]

    if len(xyz) > num_points:
        sel = rng.choice(len(xyz), num_points, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]

    centre = 0.5 * (xyz.min(0) + xyz.max(0))
    extent = float(np.max(xyz.max(0) - xyz.min(0)))
    xyz_n = (xyz - centre) / extent  # roughly [-0.5, 0.5]

    order = morton_order(xyz_n)
    xyz_n, rgb = xyz_n[order], rgb[order]

    q = np.clip(np.round(xyz_n * 65000.0), -32768, 32767).astype(np.int16)
    delta = np.empty_like(q)
    delta[0] = q[0]
    delta[1:] = (q[1:].astype(np.int32) - q[:-1].astype(np.int32)).astype(np.int16)

    # Cameras, expressed in the same normalised frame as the points.
    # colmap_input.py renumbers views by the order of images.bin, i.e. COLMAP's
    # registration order, so recover the capture order from the frame filenames --
    # otherwise the camera track zig-zags instead of following the walk.
    from colmap_input import read_images_binary

    model_images = read_images_binary(os.path.join(scene, "undistorted", "sparse", "images.bin"))
    order_by_time = sorted(range(len(model_images)), key=lambda i: model_images[i].name)

    cam_files = sorted(os.listdir(os.path.join(dense, "cams")))
    centres, forwards, ups = [], [], []
    for idx in order_by_time:
        f = cam_files[idx]
        _, E = read_cam(os.path.join(dense, "cams", f))
        R, t = E[:3, :3], E[:3, 3]
        c = -R.T @ t
        centres.append((c - centre) / extent)
        forwards.append(R.T @ np.array([0.0, 0.0, 1.0]))
        ups.append(R.T @ np.array([0.0, -1.0, 0.0]))

    views = sorted(int(f[:8]) for f in os.listdir(os.path.join(dense, "depth_est")))
    plates = []
    for vid in views[:: max(len(views) // 3, 1)][:3]:
        depth = read_pfm(os.path.join(dense, "depth_est", "%08d.pfm" % vid))[0]
        img = cv2.imread(os.path.join(dense, "images", "%08d.jpg" % vid))
        mask = np.isfinite(depth) & (depth > 0)
        plates.append({
            "view": vid,
            "rgb": jpeg_b64(img),
            "depth": jpeg_b64(turbo(depth, mask)),
            "near": float(np.percentile(depth[mask], 2)),
            "far": float(np.percentile(depth[mask], 98)),
        })

    data = {
        "count": int(len(q)),
        "total": int(total),
        "scale": 1.0 / 65000.0,
        "positions": b64gzip(delta),
        "colors": b64gzip(rgb),
        "cameras": [[round(float(v), 5) for v in c] for c in centres],
        "forwards": [[round(float(v), 5) for v in f] for f in forwards],
        "up": [round(float(v), 5) for v in np.mean(ups, axis=0) / np.linalg.norm(np.mean(ups, axis=0))],
        "plates": plates,
    }

    with open(out_path, "w") as f:
        json.dump(data, f)
    print("points kept   :", len(q), "of", total)
    print("positions b64 : %.2f MB" % (len(data["positions"]) / 1e6))
    print("colors    b64 : %.2f MB" % (len(data["colors"]) / 1e6))
    print("plates    b64 : %.2f MB" % (sum(len(p["rgb"]) + len(p["depth"]) for p in plates) / 1e6))
    print("json          : %.2f MB" % (os.path.getsize(out_path) / 1e6))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 420000)
