"""Quick sanity visualisations for a CasDiffMVS demo run.

Usage: python scripts/demo/visualize.py SCENE_DIR
Writes SCENE_DIR/viz/{depth_*.jpg, conf_*.jpg, pc_view_*.jpg}.
"""
import os
import sys

import cv2
import numpy as np
from plyfile import PlyData

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from datasets.data_io import read_pfm


def colorize(depth, mask, lo=2, hi=98):
    valid = depth[mask]
    vmin, vmax = np.percentile(valid, lo), np.percentile(valid, hi)
    norm = np.clip((depth - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    vis = cv2.applyColorMap((255 * (1 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[~mask] = 0
    return vis


def read_cam(path):
    lines = [l.rstrip() for l in open(path)]
    extrinsic = np.fromstring(' '.join(lines[1:5]), dtype=np.float32, sep=' ').reshape(4, 4)
    intrinsic = np.fromstring(' '.join(lines[7:10]), dtype=np.float32, sep=' ').reshape(3, 3)
    return intrinsic, extrinsic


def render_points(xyz, rgb, intrinsic, extrinsic, h, w, point_size=2):
    """Splat a coloured point cloud into a virtual pinhole camera."""
    cam = (extrinsic[:3, :3] @ xyz.T + extrinsic[:3, 3:4]).T
    front = cam[:, 2] > 1e-3
    cam, col = cam[front], rgb[front]
    uv = (intrinsic @ cam.T).T
    z = uv[:, 2]
    u = np.round(uv[:, 0] / z).astype(np.int64)
    v = np.round(uv[:, 1] / z).astype(np.int64)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z, col = u[inside], v[inside], z[inside], col[inside]

    order = np.argsort(-z)  # painter's algorithm: far points first
    u, v, col = u[order], v[order], col[order]
    canvas = np.zeros((h, w, 3), np.uint8)
    for du in range(point_size):
        for dv in range(point_size):
            uu = np.clip(u + du, 0, w - 1)
            vv = np.clip(v + dv, 0, h - 1)
            canvas[vv, uu] = col
    return canvas


def main(scene):
    dense = os.path.join(scene, 'dense')
    viz = os.path.join(scene, 'viz')
    os.makedirs(viz, exist_ok=True)

    views = sorted(int(f[:8]) for f in os.listdir(os.path.join(dense, 'depth_est')))
    for vid in views[:: max(len(views) // 4, 1)][:4]:
        depth = read_pfm(os.path.join(dense, 'depth_est', '%08d.pfm' % vid))[0]
        conf = read_pfm(os.path.join(dense, 'conf2', '%08d.pfm' % vid))[0]
        img = cv2.imread(os.path.join(dense, 'images', '%08d.jpg' % vid))
        mask = np.isfinite(depth) & (depth > 0)
        cv2.imwrite(os.path.join(viz, 'depth_%08d.jpg' % vid),
                    np.concatenate([img, colorize(depth, mask)], axis=0))
        cv2.imwrite(os.path.join(viz, 'conf_%08d.jpg' % vid),
                    cv2.applyColorMap((255 * np.clip(conf, 0, 1)).astype(np.uint8), cv2.COLORMAP_VIRIDIS))
        print('wrote depth/conf visualisation for view', vid)

    ply = PlyData.read(os.path.join(dense, 'pc.ply'))['vertex']
    xyz = np.stack([ply['x'], ply['y'], ply['z']], 1).astype(np.float64)
    rgb = np.stack([ply['blue'], ply['green'], ply['red']], 1).astype(np.uint8)  # BGR for cv2
    print('point cloud:', len(xyz), 'points')

    ref = views[0]
    intrinsic, extrinsic = read_cam(os.path.join(dense, 'cams', '%08d_cam.txt' % ref))
    h, w = cv2.imread(os.path.join(dense, 'images', '%08d.jpg' % ref)).shape[:2]

    # reference view plus a few orbits around the scene centre, to show the 3D structure
    centre = np.median(xyz, axis=0)
    for name, yaw, pitch in [('ref', 0, 0), ('yaw-25', -25, 0), ('yaw+25', 25, 0), ('top', 0, -35)]:
        cy, sy = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        cp, sp = np.cos(np.deg2rad(pitch)), np.sin(np.deg2rad(pitch))
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        R = Rx @ Ry
        # rotate the world about the scene centre, then look with the reference camera
        E = np.eye(4)
        E[:3, :3] = R
        E[:3, 3] = centre - R @ centre
        canvas = render_points(xyz, rgb, intrinsic, extrinsic @ E, h, w)
        cv2.imwrite(os.path.join(viz, 'pc_view_%s.jpg' % name), canvas)
        print('wrote point cloud render', name)


if __name__ == '__main__':
    main(sys.argv[1])
