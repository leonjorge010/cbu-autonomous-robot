"""Bundle the floor layout and a recorded run into one JSON for build_scene.py.

    python3 src/cash_sim/tools/blender/prepare_scene.py \
        src/cash_sim/worlds/cbu_floor2_layout.yaml runs/video/elevator1_to_226.json \
        runs/video/scene.json

Blender's Python has no PyYAML, so the layout is converted here. Also done here
(numpy is easier than bpy for it): each door is placed where a ray from its
corridor point along its yaw meets the wall, and a chase-camera path that
trails the robot along the route it has already driven, so the camera stays
inside the corridor around corners.
"""
import json
from pathlib import Path
import sys

import numpy as np
import yaml

CAMERA_BACK = 2.6      # m behind the robot, measured along its driven path
CAMERA_HEIGHT = 2.1    # m
CAMERA_MAX_HEIGHT = 2.7  # below the 2.9 m ceiling
TARGET_AHEAD = 1.2     # m ahead of the robot the camera looks at
SMOOTH_STEPS = 15      # moving-average window for camera and target (1.5 s)
NO_DOOR = ('learning_zone', 'stair')  # open areas, not doors


def polygon_edges(free_space):
    """(N, 2, 2) wall segments of the outer boundary and every hole."""
    edges = []
    for loop in [free_space['outer']] + free_space.get('holes', []):
        p = np.asarray(loop, dtype=float)
        edges.append(np.stack([p, np.roll(p, -1, axis=0)], axis=1))
    return np.concatenate(edges)


def ray_hit(edges, origin, yaw, max_range=6.0):
    """Nearest wall hit along yaw from origin: (point, unit tangent of that wall)."""
    d = np.array([np.cos(yaw), np.sin(yaw)])
    a, b = edges[:, 0], edges[:, 1]
    e = b - a
    denom = d[0] * e[:, 1] - d[1] * e[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        w = a - origin
        t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / denom
        s = (w[:, 0] * d[1] - w[:, 1] * d[0]) / denom
    ok = (np.abs(denom) > 1e-9) & (t > 0) & (t < max_range) & (s >= 0) & (s <= 1)
    if not ok.any():
        return None, None
    i = np.flatnonzero(ok)[np.argmin(t[ok])]
    tangent = e[i] / np.linalg.norm(e[i])
    return origin + t[i] * d, tangent


def door_label(name):
    if name.startswith('tegr_'):
        return name[5:].upper()
    return {'restroom_men': 'MEN', 'restroom_women': 'WOMEN'}.get(name, '')


def place_doors(layout, edges):
    doors = []
    for name, (x, y, yaw) in layout['doors'].items():
        if name.startswith(NO_DOOR):
            continue
        hit, tangent = ray_hit(edges, np.array([x, y], dtype=float), yaw)
        if hit is None:
            print(f'warning: no wall found for door {name}', file=sys.stderr)
            continue
        doors.append({
            'name': name, 'label': door_label(name),
            'kind': 'elevator' if name.startswith('elevator') else 'door',
            'center': hit.round(4).tolist(),
            # The panel's face points back toward the corridor point.
            'facing': float(np.arctan2(y - hit[1], x - hit[0])),
            'tangent': tangent.round(5).tolist()})
    return doors


def smooth(points, window):
    """Moving average along axis 0, edges padded with the end values."""
    pad = window // 2
    padded = np.concatenate([np.repeat(points[:1], pad, 0), points,
                             np.repeat(points[-1:], pad, 0)])
    kernel = np.ones(window) / window
    return np.stack([np.convolve(padded[:, k], kernel, mode='valid')
                     for k in range(points.shape[1])], axis=1)[:len(points)]


def start_camera(edges, pose):
    """Camera spot behind the start pose: the direction within +-60 deg of straight back
    with the most room (the start is often right against a wall), up to CAMERA_BACK."""
    best = None
    for off in np.radians(np.arange(-60, 61, 10)):
        yaw = pose[2] + np.pi + off
        hit, _ = ray_hit(edges, pose[:2], yaw, max_range=CAMERA_BACK + 0.4)
        room = CAMERA_BACK if hit is None else np.hypot(*(hit - pose[:2])) - 0.4
        room = min(max(room, 0.0), CAMERA_BACK)
        if best is None or room > best[0] + 0.05:
            best = (room, pose[:2] + room * np.array([np.cos(yaw), np.sin(yaw)]))
    return best[1]


def ceiling_lights(free_space, edges, spacing=3.0, clearance=0.7):
    """Grid points inside the corridor polygon at least clearance from every wall."""
    from matplotlib.path import Path as MplPath
    outer = MplPath(free_space['outer'])
    holes = [MplPath(h) for h in free_space.get('holes', [])]
    pts = np.array(free_space['outer'])
    xs = np.arange(pts[:, 0].min() + spacing / 2, pts[:, 0].max(), spacing)
    ys = np.arange(pts[:, 1].min() + spacing / 2, pts[:, 1].max(), spacing)
    grid = np.array([(x, y) for x in xs for y in ys])
    inside = outer.contains_points(grid)
    for h in holes:
        inside &= ~h.contains_points(grid)
    a, b = edges[:, 0], edges[:, 1]
    keep = []
    for p in grid[inside]:
        ab = b - a
        t = np.clip(np.einsum('ij,ij->i', p - a, ab) / np.einsum('ij,ij->i', ab, ab), 0, 1)
        d = np.min(np.hypot(*(a + t[:, None] * ab - p).T))
        if d >= clearance:
            keep.append(p)
    return np.round(keep, 3).tolist()


def chase_camera(poses, edges):
    """Camera and look-at points per step, trailing along the driven path."""
    xy = poses[:, :2]
    start_cam = start_camera(edges, poses[0])
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])  # driven distance at each step
    cam = np.empty_like(xy)
    for i in range(len(xy)):
        back = s[i] - CAMERA_BACK
        if back <= 0:
            # Slide from the start spot onto the path as the robot pulls away (no jump).
            cam[i] = start_cam + (xy[0] - start_cam) * (s[i] / CAMERA_BACK)
        else:
            cam[i] = np.array([np.interp(back, s, xy[:, 0]), np.interp(back, s, xy[:, 1])])
    heading = np.stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])], axis=1)
    target = xy + TARGET_AHEAD * heading
    cam, target = smooth(cam, SMOOTH_STEPS), smooth(target, SMOOTH_STEPS)
    # Rise while the camera is still close to the robot at the start, so it looks down on it.
    gap = np.hypot(*(cam - xy).T)
    height = np.minimum(CAMERA_HEIGHT + np.clip(CAMERA_BACK - gap, 0, None) * 0.6, CAMERA_MAX_HEIGHT)
    return (np.column_stack([cam, height]).round(4).tolist(),
            np.column_stack([target, np.full(len(target), 0.6)]).round(4).tolist())


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    layout = yaml.safe_load(Path(sys.argv[1]).read_text())
    run = json.loads(Path(sys.argv[2]).read_text())
    edges = polygon_edges(layout['free_space'])
    poses = np.array([f['robot'] for f in run['frames']])
    camera, target = chase_camera(poses, edges)
    scene = {
        'free_space': layout['free_space'],
        'keepout': layout.get('keepout', {}),
        'doors': place_doors(layout, edges),
        'run': run,
        'camera': camera, 'camera_target': target,
        'lights': ceiling_lights(layout['free_space'], edges),
    }
    Path(sys.argv[3]).write_text(json.dumps(scene))
    print(f'wrote {sys.argv[3]}: {len(scene["doors"])} doors, {len(poses)} steps')


if __name__ == '__main__':
    main()
