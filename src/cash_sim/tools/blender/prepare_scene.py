"""Bundle the floor layout and a recorded run into one JSON for build_scene.py.

    python3 src/cash_sim/tools/blender/prepare_scene.py \
        src/cash_sim/worlds/cbu_floor2_layout.yaml runs/video/elevator1_to_226.json \
        runs/video/scene.json [FURNITURE.yaml]

Blender's Python has no PyYAML, so the layout is converted here. Also done here
(numpy is easier than bpy for it): each door is placed where a ray from its
corridor point along its yaw meets the wall, and a chase-camera path that
trails the robot along the route it has already driven, so the camera stays
inside the corridor around corners. Furniture (FURNITURE.yaml, default furniture.yaml
next to this script) is placed against its walls and checked against the recorded run;
furniture_check.png next to the output shows where everything went. The traced walls have
small jogs (photo tracing); the wall behind each door, elevator and fountain is straightened
so nothing cuts through them (render only: the sim's map is unchanged).
"""
import json
from pathlib import Path
import sys

import numpy as np
import yaml

CAMERA_BACK = 2.6      # m behind the robot, measured along its driven path
CAMERA_HEIGHT = 2.1    # m
CAMERA_MAX_HEIGHT = 2.7  # below the LED strips (2.95 m) and ducts
TARGET_AHEAD = 1.8     # m ahead of the robot the camera looks at
TARGET_HEIGHT = 0.6    # m; low enough to keep the robot in frame, high enough to see the ceiling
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


# Render-only door positions (corridor point, yaw toward the wall) where the layout's goal
# point doesn't say which wall the door is in: the restroom doors face each other across
# the indent between them, with the drinking fountains on its back wall (photo
# restroom_facing-restroom_men_and_restroom_women).
RENDER_DOOR_POSES = {'restroom_men': (25.6, 14.1, np.pi), 'restroom_women': (27.6, 14.1, 0.0)}
FLATTEN_HALF_WIDTH = {'door': 0.65, 'elevator': 0.95, 'fountain': 0.7}
FLATTEN_DEPTH = 0.45  # only straighten jogs shallower than this (not real openings)


def place_doors(layout, edges):
    doors = []
    for name, (x, y, yaw) in layout['doors'].items():
        x, y, yaw = RENDER_DOOR_POSES.get(name, (x, y, yaw))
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


# Footprints (width along the wall or the item's front, depth out from the wall or front to
# back), meters. Used for placement and for the clearance check against the recorded run.
FURNITURE_SIZE = {
    'display_case': (1.1, 0.06), 'bench_niche': (2.0, 0.5), 'fountain': (1.2, 0.45),
    'mosaic_counter': (None, 0.8), 'accent_panel': (2.0, 0.05), 'lime_column': (0.4, 0.4),
    'couch': (2.0, 0.85), 'armchair': (0.85, 0.85), 'bin_black': (0.45, 0.4),
    'bin_blue': (0.45, 0.4), 'table': (2.0, 2.0)}
ROBOT_RADIUS = 0.33        # half the footprint diagonal
PEDESTRIAN_RADIUS = 0.25
# The sim has no furniture, so pedestrians walk through it (along the walls, mostly).
# Up to NUDGE_MAX m, the render eases them around it instead of dropping the item,
# ramped in and out over NUDGE_RAMP steps so nobody jumps sideways.
NUDGE_MAX = 0.6
NUDGE_RAMP = 10


def footprint(center, facing, width, depth):
    """Corners of a width x depth rectangle centered at center, front facing `facing`."""
    f = np.array([np.cos(facing), np.sin(facing)])
    t = np.array([-f[1], f[0]])
    c = np.asarray(center, dtype=float)
    return np.array([c + sx * t * width / 2 + sy * f * depth / 2
                     for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def distance_to_rect(points, corners):
    """Distance from each point to the rectangle (0 inside)."""
    c = corners.mean(axis=0)
    u = corners[1] - corners[0]
    v = corners[3] - corners[0]
    hu, hv = np.linalg.norm(u) / 2, np.linalg.norm(v) / 2
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    d = points - c
    du = np.maximum(np.abs(d @ u) - hu, 0)
    dv = np.maximum(np.abs(d @ v) - hv, 0)
    return np.hypot(du, dv)


def rects_overlap(a, b):
    """Whether two convex polygons (corner arrays) overlap (separating axis test)."""
    for poly in (a, b):
        edges = np.roll(poly, -1, axis=0) - poly
        for e in edges:
            axis = np.array([-e[1], e[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() <= pb.min() + 1e-9 or pb.max() <= pa.min() + 1e-9:
                return False
    return True


def push_out(points, corners, facing, clearance):
    """Offsets moving each point to `clearance` from the rectangle (zero if already clear).

    Away from the nearest point of the rectangle; from inside it, out its front.
    """
    c = corners.mean(axis=0)
    u = corners[1] - corners[0]
    v = corners[3] - corners[0]
    hu, hv = np.linalg.norm(u) / 2, np.linalg.norm(v) / 2
    u, v = u / hu / 2, v / hv / 2
    d = points - c
    a, b = d @ u, d @ v
    nearest = c + np.clip(a, -hu, hu)[:, None] * u + np.clip(b, -hv, hv)[:, None] * v
    away = points - nearest
    dist = np.hypot(*away.T)
    front = np.array([np.cos(facing), np.sin(facing)])
    inside = dist < 1e-9
    # From inside: out the front, past the front face.
    depth_in = hv - b  # v points from the back (wall) to the front
    out = np.zeros_like(points)
    out[inside] = (depth_in[inside] + clearance)[:, None] * front
    short = ~inside & (dist < clearance)
    out[short] = away[short] / dist[short, None] * (clearance - dist[short])[:, None]
    return out


def nudge_pedestrians(run, items):
    """Render-only: move recorded pedestrians out of furniture, eased in time (in place)."""
    peds = np.array([f['pedestrians'] for f in run['frames']], dtype=float)  # (T, n, 2)
    if peds.size == 0:
        return
    T, n, _ = peds.shape
    need = np.zeros_like(peds)
    for it in items:
        corners = footprint(it['center'], it['facing'], it['width'], it['depth'])
        off = push_out(peds.reshape(-1, 2), corners, it['facing'],
                       PEDESTRIAN_RADIUS + 0.03).reshape(T, n, 2)
        bigger = np.hypot(*off.transpose(2, 0, 1)) > np.hypot(*need.transpose(2, 0, 1))
        need[bigger] = off[bigger]
    size = np.hypot(*need.transpose(2, 0, 1))
    need[size > NUDGE_MAX] = 0.0  # too deep to fake: leave it to the drop check
    eased = need.copy()
    for k in range(1, NUDGE_RAMP + 1):
        w = 1.0 - k / (NUDGE_RAMP + 1)
        for shifted in (np.roll(need, k, axis=0), np.roll(need, -k, axis=0)):
            cand = shifted * w
            bigger = np.hypot(*cand.transpose(2, 0, 1)) > np.hypot(*eased.transpose(2, 0, 1))
            eased[bigger] = cand[bigger]
    moved = np.hypot(*eased.transpose(2, 0, 1)).max(axis=0)
    for i in np.flatnonzero(moved > 0):
        print(f'note: pedestrian {i} eased up to {moved[i]:.2f} m around furniture '
              f'(render only)', file=sys.stderr)
    for k, f in enumerate(run['frames']):
        f['pedestrians'] = np.round(peds[k] + eased[k], 4).tolist()


def place_furniture(spec, layout, edges, run):
    """Resolve furniture.yaml into centers/facings, drop items in the recorded run's way."""
    items = []
    for item in spec.get('wall', []):
        x, y, yaw = item['wall']
        hit, _ = ray_hit(edges, np.array([x, y], dtype=float), yaw)
        if hit is None:
            print(f"warning: no wall for {item['kind']} at {item['wall']}", file=sys.stderr)
            continue
        facing = float(yaw + np.pi)  # front faces back into the corridor
        width, depth = FURNITURE_SIZE[item['kind']]
        width = item.get('width', width)
        center = hit + depth / 2 * np.array([np.cos(facing), np.sin(facing)])
        items.append({'kind': item['kind'], 'center': center.tolist(), 'facing': facing,
                      'width': width, 'depth': depth, 'wall': hit.tolist(),
                      'note': item.get('note', '')})
    for item in spec.get('at', []):
        x, y, yaw = item['at']
        width, depth = FURNITURE_SIZE[item['kind']]
        items.append({'kind': item['kind'], 'center': [x, y], 'facing': float(yaw),
                      'width': width, 'depth': depth, 'note': item.get('note', '')})
    tables = spec.get('learning_zone_tables')
    if tables:
        pitch, margin = tables['pitch'], tables['margin']
        for name, (a, b, c, d) in layout.get('keepout', {}).items():
            if not name.startswith('learning_zone'):
                continue
            for x in np.arange(a + margin, c - margin + 1e-6, pitch):
                for y in np.arange(b + margin, d - margin + 1e-6, pitch):
                    items.append({'kind': 'table', 'center': [float(x), float(y)],
                                  'facing': 0.0, 'width': 2.0, 'depth': 2.0, 'note': name})

    # Tables only where the whole footprint is open floor (not in a wall or the LZ3 block).
    from matplotlib.path import Path as MplPath
    fs = layout['free_space']
    outer = MplPath(fs['outer'])
    holes = [MplPath(h) for h in fs.get('holes', [])]

    def on_floor(corners):
        pts = np.vstack([corners, corners.mean(axis=0)])
        return outer.contains_points(pts).all() and not any(
            h.contains_points(pts).any() or h.intersects_path(MplPath(corners), filled=True)
            for h in holes)
    items = [it for it in items if it['kind'] != 'table' or on_floor(
        footprint(it['center'], it['facing'], it['width'], it['depth']))]

    # Tables (with their chairs) give way to every other item; other overlaps are reported.
    fixed = [it for it in items if it['kind'] != 'table']
    rects = [footprint(it['center'], it['facing'], it['width'], it['depth']) for it in fixed]
    for i, it in enumerate(fixed):
        for j in range(i):
            if rects_overlap(rects[i], rects[j]):
                print(f"warning: {it['kind']} ({it['note']}) overlaps {fixed[j]['kind']} "
                      f"({fixed[j]['note']})", file=sys.stderr)
    items = fixed + [it for it in items if it['kind'] == 'table' and not any(
        rects_overlap(footprint(it['center'], it['facing'], it['width'], it['depth']), r)
        for r in rects)]

    robot = np.array([f['robot'][:2] for f in run['frames']])
    nudge_pedestrians(run, [it for it in items if it['kind'] != 'table'])
    peds = np.array([p for f in run['frames'] for p in f['pedestrians']]).reshape(-1, 2)
    kept = []
    for it in items:
        corners = footprint(it['center'], it['facing'], it['width'], it['depth'])
        d_robot = distance_to_rect(robot, corners).min()
        d_ped = distance_to_rect(peds, corners).min() if len(peds) else np.inf
        if d_robot < ROBOT_RADIUS or d_ped < PEDESTRIAN_RADIUS:
            print(f"warning: dropped {it['kind']} ({it['note']}): the run's robot came within "
                  f'{d_robot:.2f} m, a pedestrian within {d_ped:.2f} m', file=sys.stderr)
            continue
        it['corners'] = corners.round(4).tolist()
        kept.append(it)
    return kept


def flatten_wall(loops, point, n, half_width, depth=FLATTEN_DEPTH):
    """Straighten the wall around point (on the wall, n toward the corridor) over
    +-half_width: the polygon's vertices there are replaced by a straight face at the
    depth of the wall either side. Edits loops in place; returns how far the face moved
    toward the corridor, or None if the wall there has a real opening (left as is)."""
    point, n = np.asarray(point, dtype=float), np.asarray(n, dtype=float)
    t = np.array([-n[1], n[0]])
    best = None
    for li, loop in enumerate(loops):
        p = np.asarray(loop, dtype=float)
        ab = np.roll(p, -1, axis=0) - p
        s = np.clip(((point - p) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
        dist = np.hypot(*(p + s[:, None] * ab - point).T)
        i = int(dist.argmin())
        if best is None or dist[i] < best[0]:
            best = (dist[i], li, i)
    _, li, i = best
    p = np.asarray(loops[li], dtype=float)
    p = np.roll(p, len(p) // 2 - i, axis=0)  # nearest edge mid-list: no wrap-around
    i = len(p) // 2
    along, out = (p - point) @ t, (p - point) @ n
    inside = (np.abs(along) < half_width) & (np.abs(out) < depth)
    if not (inside[i] or inside[i + 1]):
        return 0.0  # one straight edge spans the zone already
    a = i if inside[i] else i + 1
    b = i + 1 if inside[i + 1] else i
    while inside[a - 1]:
        a -= 1
    while inside[b + 1]:
        b += 1

    def crossing(k, j):  # k inside the zone, j outside
        if abs(along[j]) < half_width:
            return None  # the wall turns away deeper than a jog: an opening
        f = (np.sign(along[j]) * half_width - along[k]) / (along[j] - along[k])
        return p[k] + f * (p[j] - p[k])
    c0, c1 = crossing(a, a - 1), crossing(b, b + 1)
    if c0 is None or c1 is None:
        return None
    d = max((c0 - point) @ n, (c1 - point) @ n)

    def face(c):
        return point + t * ((c - point) @ t) + n * d
    new = [np.round(v, 4) for v in list(p[:a]) + [c0, face(c0), face(c1), c1] + list(p[b + 1:])]
    loops[li][:] = [v.tolist() for k, v in enumerate(new)  # no zero-length edges
                    if np.hypot(*(v - new[k - 1])) > 1e-3]
    return float(d)


def flatten_walls(layout, doors, furniture):
    """flatten_wall behind every door, elevator and fountain; moves them onto the new face."""
    fs = layout['free_space']
    loops = [fs['outer']] + fs.get('holes', [])
    for d in doors:
        n = np.array([np.cos(d['facing']), np.sin(d['facing'])])
        moved = flatten_wall(loops, d['center'], n, FLATTEN_HALF_WIDTH[d['kind']])
        if moved is None:
            print(f"warning: wall behind {d['name']} not straightened", file=sys.stderr)
        elif moved:
            d['center'] = (np.array(d['center']) + n * moved).round(4).tolist()
    for it in furniture:
        if it['kind'] not in FLATTEN_HALF_WIDTH:
            continue
        n = np.array([np.cos(it['facing']), np.sin(it['facing'])])
        moved = flatten_wall(loops, it['wall'], n, FLATTEN_HALF_WIDTH[it['kind']])
        if moved:
            for key in ('center', 'wall'):
                it[key] = (np.array(it[key]) + n * moved).tolist()
            it['corners'] = (np.array(it['corners']) + n * moved).round(4).tolist()


def furniture_check(path, layout, doors, furniture, run):
    """Top view of the layout with every furniture item labeled, to check placements."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fs = layout['free_space']
    fig, ax = plt.subplots(figsize=(13, 15))
    for loop in [fs['outer']] + fs.get('holes', []):
        p = np.array(loop + [loop[0]])
        ax.plot(p[:, 0], p[:, 1], 'k-', lw=0.7)
    for d in doors:
        ax.annotate(d['label'] or d['name'], d['center'], fontsize=6, color='0.4')
    robot = np.array([f['robot'][:2] for f in run['frames']])
    ax.plot(robot[:, 0], robot[:, 1], color='tab:blue', lw=0.8, alpha=0.6)
    colors = {'display_case': 'tab:orange', 'couch': 'navy', 'armchair': 'navy',
              'bin_black': 'k', 'bin_blue': 'tab:blue', 'table': '0.6'}
    for it in furniture:
        c = np.array(it['corners'] + it['corners'][:1])
        ax.fill(c[:, 0], c[:, 1], color=colors.get(it['kind'], 'tab:green'), alpha=0.7)
        if it['kind'] != 'table':
            ax.annotate(it['kind'], it['center'], fontsize=6, color='tab:red',
                        xytext=(3, 3), textcoords='offset points')
    ax.set_aspect('equal')
    ax.grid(True, lw=0.3)
    fig.savefig(path, dpi=80, bbox_inches='tight')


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
    # While the camera is still close behind (the start), look nearer so the robot is in shot.
    near = np.clip(np.hypot(*(cam - xy).T) / CAMERA_BACK, 0.3, 1.0)
    target = xy + (TARGET_AHEAD * near)[:, None] * heading
    cam, target = smooth(cam, SMOOTH_STEPS), smooth(target, SMOOTH_STEPS)
    # Rise while the camera is still close to the robot at the start, so it looks down on it.
    gap = np.hypot(*(cam - xy).T)
    height = np.minimum(CAMERA_HEIGHT + np.clip(CAMERA_BACK - gap, 0, None) * 0.6, CAMERA_MAX_HEIGHT)
    return (np.column_stack([cam, height]).round(4).tolist(),
            np.column_stack([target, np.full(len(target), TARGET_HEIGHT)]).round(4).tolist())


def main():
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    layout = yaml.safe_load(Path(sys.argv[1]).read_text())
    run = json.loads(Path(sys.argv[2]).read_text())
    out = Path(sys.argv[3])
    furniture_yaml = Path(sys.argv[4]) if len(sys.argv) == 5 else \
        Path(__file__).with_name('furniture.yaml')
    edges = polygon_edges(layout['free_space'])
    poses = np.array([f['robot'] for f in run['frames']])
    camera, target = chase_camera(poses, edges)
    doors = place_doors(layout, edges)
    furniture = place_furniture(yaml.safe_load(furniture_yaml.read_text()), layout, edges, run)
    flatten_walls(layout, doors, furniture)  # last: edits the polygon the others ray-cast
    scene = {
        'free_space': layout['free_space'],
        'keepout': layout.get('keepout', {}),
        'doors': doors,
        'furniture': furniture,
        'run': run,
        'camera': camera, 'camera_target': target,
        'lights': ceiling_lights(layout['free_space'], edges),
    }
    out.write_text(json.dumps(scene))
    furniture_check(out.with_name('furniture_check.png'), layout, doors, furniture, run)
    print(f'wrote {out}: {len(doors)} doors, {len(furniture)} furniture items, '
          f'{len(poses)} steps')


if __name__ == '__main__':
    main()
