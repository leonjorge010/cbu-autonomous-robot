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
CAMERA_PED_CLEARANCE = 1.5  # m between the chase camera and anyone (1.0: they filled the frame)
# A pedestrian overtaking the robot from behind: the camera climbs to CAMERA_MAX_HEIGHT and
# looks down nearer the robot, so the pass and the robot's sidestep are both in view; it
# goes back only once they are fully out of the way.
OVERTAKE_FROM = 5.0      # m behind the robot: start
OVERTAKE_LATERAL = 1.8   # m from the robot's line: they are in its way
OVERTAKE_CLEAR = 3.5     # m ahead of the robot (or off its line): out of the way
OVERTAKE_HOLD = 10       # steps held after that
OVERTAKE_TARGET_PULL = 0.6   # look-at point this much nearer the robot
OVERTAKE_TARGET_HEIGHT = 0.3
CAMERA_DODGE_TRIGGER = 1.0  # m: dodge only for someone this close (standing by at 1.3 is fine)
CAMERA_DODGE_HEIGHT = 2.6  # m: rises while dodging so people pass below the view
CAMERA_WALL_CLEARANCE = 0.35
CAMERA_HOLD_STEPS = 8    # dodge this long before and after someone is close
CAMERA_EASE_STEPS = 15   # and ease in and out over this long
CAMERA_DODGE_BACKS = (2.6, 3.2, 3.8, 4.4, 2.0, 1.6, 1.3)  # m behind the robot
CAMERA_DODGE_SIDES = tuple(np.arange(-2.5, 2.51, 0.25).round(2))  # m, + = left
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
BEAM_RANGE = 10.0          # build_scene's BEAM_MAX: the policy sees ranges clipped to 10 m
PERSON_BEAM_RADIUS = 0.14  # the rendered legs at LiDAR height (~0.23 m), not the sim's 0.25 disc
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


def ease(need, ramp=NUDGE_RAMP):
    """(T, n, 2) offsets ramped in and out over ramp steps, never below what each step needs."""
    eased = need.copy()
    for k in range(1, ramp + 1):
        w = 1.0 - k / (ramp + 1)
        later = np.concatenate([np.repeat(need[:1], k, 0), need[:-k]])
        earlier = np.concatenate([need[k:], np.repeat(need[-1:], k, 0)])
        for shifted in (later, earlier):  # not np.roll: that wraps the end onto the start
            cand = shifted * w
            bigger = np.hypot(*cand.transpose(2, 0, 1)) > np.hypot(*eased.transpose(2, 0, 1))
            eased[bigger] = cand[bigger]
    return eased


def nudge_pedestrians(run, items, quiet=False):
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
    eased = ease(need)
    moved = np.hypot(*eased.transpose(2, 0, 1)).max(axis=0)
    for i in np.flatnonzero(moved > 0) if not quiet else []:
        print(f'note: pedestrian {i} eased up to {moved[i]:.2f} m around furniture '
              f'(render only)', file=sys.stderr)
    for k, f in enumerate(run['frames']):
        f['pedestrians'] = np.round(peds[k] + eased[k], 4).tolist()


# Render-only tidying of recorded pedestrians (tidy_pedestrians). In the sim they are
# 0.25 m discs; the 3D people are wider at the arms and longer at the feet.
WALL_CLEARANCE = 0.42  # m from a wall to a person's center
PACE_NEAR = 7.0        # m: within this of the robot, keep the recorded walk exactly
PACE_MATCH = 0.12      # m: a pacing cycle must come back this close to where it started
PACE_SPAN = 6.0        # m: turning around sooner than this is pacing; longer is a walk
PACE_SHORT = 2.5       # m: pacing shorter than this is held even near the robot ...
PACE_NEAR_SHORT = 2.5  # m: ... unless it is this close (seed 107: 1.9 m in the lobby)
TURN_LAG = 3           # steps after a turnaround to hold, so they stand facing away
PERSON_GAP = 0.6       # m between two people's centers (sim discs ignore each other)
OFFSET_RATE = 0.03     # m per step (0.1 s) a render-only offset may change


def turnarounds(track):
    """Steps where a pedestrian reverses (the walk 0.8 s before and after point apart)."""
    out = []
    for k in range(8, len(track) - 8):
        u, w = track[k] - track[k - 8], track[k + 8] - track[k]
        if np.hypot(*u) > 0.2 and np.hypot(*w) > 0.2 and u @ w < 0:
            if out and k - out[-1] <= 8:
                # Same turn: keep the step where they are slowest.
                speed = lambda j: np.hypot(*(track[j + 1] - track[j - 1]))  # noqa: E731
                if speed(k) < speed(out[-1]):
                    out[-1] = k
                continue
            out.append(k)
    return out


def hold_pacing(peds, robot):
    """Pedestrians bounce between keep-out edges in the sim and pace a few meters for
    minutes. Far from the robot, replace each full back-and-forth shorter than PACE_SPAN
    with standing still: a cycle starts and ends at the same turnaround, so nobody jumps.
    People walking a whole hall and back keep walking. Returns (pedestrian, first, end)
    step ranges to hold at the first step."""
    T, n, _ = peds.shape
    holds = []
    for i in range(n):
        gap = np.hypot(*(peds[:, i] - robot).T)
        turns = [k + TURN_LAG for k in turnarounds(peds[:, i]) if k + TURN_LAG < T]
        span = [np.hypot(*(peds[b, i] - peds[a, i])) for a, b in zip(turns, turns[1:])]
        held = 0
        j = 0
        while j + 2 < len(turns):
            a, b = turns[j], turns[j + 2]
            longest = max(span[j], span[j + 1])
            near = PACE_NEAR_SHORT if longest < PACE_SHORT else PACE_NEAR
            if (np.hypot(*(peds[a, i] - peds[b, i])) < PACE_MATCH
                    and longest < PACE_SPAN and gap[a:b + 1].min() > near):
                holds.append((i, a, b))
                held += b - a
                j += 2
            else:
                j += 1
        # After the last full cycle: stand for the rest of the run if the robot stays away.
        if (len(turns) >= 2 and span[-1] < PACE_SPAN and gap[turns[-1]:].min()
                > (PACE_NEAR_SHORT if span[-1] < PACE_SHORT else PACE_NEAR)):
            holds.append((i, turns[-1], T))
            held += T - turns[-1]
        if held:
            print(f'note: pedestrian {i} stands instead of pacing for {held * 0.1:.0f} s '
                  f'(render only)', file=sys.stderr)
    return holds


def wall_offsets(points, edges, clearance):
    """Per-point offset that moves it to at least clearance from every wall segment."""
    out = np.zeros_like(points)
    a, b = edges[:, 0], edges[:, 1]
    ab = b - a
    for _ in range(3):  # corners: a push off one wall can bring it near the other
        p = points + out
        t = np.clip(np.einsum('kij,ij->ki', p[:, None] - a[None], ab)
                    / np.einsum('ij,ij->i', ab, ab), 0, 1)
        near = a[None] + t[..., None] * ab[None]          # (P, E, 2)
        diff = p[:, None] - near
        dist = np.hypot(diff[..., 0], diff[..., 1])
        k = np.argmin(dist, axis=1)
        d = dist[np.arange(len(p)), k]
        short = (d < clearance) & (d > 1e-6)
        if not short.any():
            break
        away = diff[np.arange(len(p)), k] / np.maximum(d, 1e-6)[:, None]
        out[short] += away[short] * (clearance - d[short])[:, None]
    return out


def separation_offsets(peds, gap):
    """(T, n, 2) offsets moving every pair closer than gap apart sideways, half each.

    Per stretch where they are too close, the push is across their walk (the sum of
    their velocities, or the difference when they meet head-on) with one fixed side
    for the whole stretch, eased in and out: two people side by side or passing each
    other, never one body, and nobody flips sides mid-pass.
    """
    T, n, _ = peds.shape
    out = np.zeros_like(peds)
    vel = np.gradient(peds, axis=0)
    for a in range(n):
        for b in range(a + 1, n):
            d = peds[:, a] - peds[:, b]
            close = np.hypot(*d.T) < gap
            k = 0
            while k < T:
                if not close[k]:
                    k += 1
                    continue
                end = k
                while end < T and close[end]:
                    end += 1
                va, vb = vel[k:end, a].mean(axis=0), vel[k:end, b].mean(axis=0)
                walk = va + vb if np.hypot(*(va + vb)) >= np.hypot(*(va - vb)) else va - vb
                if np.hypot(*walk) < 1e-6:
                    walk = np.array([1.0, 0.0])
                walk = walk / np.hypot(*walk)
                side = np.array([-walk[1], walk[0]])
                sign = 1.0 if (d[k:end] @ side).mean() >= 0 else -1.0
                along = d[k:end] @ walk
                across = (d[k:end] @ side) * sign
                need = np.maximum(np.sqrt(np.maximum(gap ** 2 - along ** 2, 0)) - across, 0)
                push = np.zeros((T, 1, 2))
                push[k:end, 0] = (need / 2)[:, None] * side * sign
                push = ease(push)[:, 0]
                out[:, a] += push
                out[:, b] -= push
                k = end
    return out


def rate_limit(off, per_step):
    """Limit how fast a (T, n, 2) offset changes: forward then backward, so no jumps."""
    out = off.copy()
    for order in (range(1, len(out)), range(len(out) - 2, -1, -1)):
        for k in order:
            prev = out[k - 1] if order.step == 1 else out[k + 1]
            d = out[k] - prev
            size = np.hypot(*d.T)
            over = size > per_step
            out[k, over] = prev[over] + d[over] * (per_step / size[over])[:, None]
    return out


def tidy_pedestrians(run, edges, recorded):
    """Render-only: no pacing far from the robot, nobody inside a wall or another person,
    and no jumps: every render-only offset from the recorded walk (recorded, (T, n, 2),
    furniture nudges included) changes by at most OFFSET_RATE per step. In place."""
    peds = np.array([f['pedestrians'] for f in run['frames']], dtype=float)
    if peds.size == 0:
        return
    robot = np.array([f['robot'][:2] for f in run['frames']])
    T, n, _ = peds.shape

    def off_walls(p):
        return p + ease(wall_offsets(p.reshape(-1, 2), edges,
                                     WALL_CLEARANCE).reshape(T, n, 2))
    holds = hold_pacing(np.array(recorded, dtype=float), robot)
    for i, a, b in holds:
        peds[a:b, i] = peds[a, i]
    peds = off_walls(peds)
    peds = peds + separation_offsets(peds, PERSON_GAP)
    peds = off_walls(peds)  # side by side next to a wall: the wall wins
    held_base = np.array(recorded, dtype=float)
    for i, a, b in holds:  # pacing holds are meant to be big: not rate limited
        held_base[a:b, i] = held_base[a, i]
    peds = held_base + rate_limit(peds - held_base, OFFSET_RATE)
    moved = np.hypot(*(peds - held_base).transpose(2, 0, 1)).max(axis=0)
    for i in np.flatnonzero(moved > 0.01):
        print(f'note: pedestrian {i} kept off walls, furniture and others, up to '
              f'{moved[i]:.2f} m (render only)', file=sys.stderr)
    gaps = np.hypot(*(peds - robot[:, None]).transpose(2, 0, 1))
    print(f'closest pedestrian to the robot after tidying: {gaps.min():.2f} m', file=sys.stderr)
    for k, f in enumerate(run['frames']):
        f['pedestrians'] = np.round(peds[k], 4).tolist()


def rect_edges(corners):
    c = np.asarray(corners, dtype=float)
    return np.stack([c, np.roll(c, -1, axis=0)], axis=1)


def table_legs(item):
    """(centers, radii) of what a table and its chairs put at LiDAR height: the stem and
    four chair legs (build_scene.build_furniture's layout)."""
    c, f = np.asarray(item['center'], dtype=float), item['facing']
    u, v = np.array([np.cos(f), np.sin(f)]), np.array([-np.sin(f), np.cos(f)])
    centers, radii = [c], [0.04]
    for j in range(4):
        a = j * np.pi / 2 + 0.3
        centers.append(c + 0.8 * np.cos(a) * u + 0.8 * np.sin(a) * v)
        radii.append(0.03)
    return centers, radii


def cast(origin, dirs, edges, discs, radii, max_range):
    """Distance along each unit dir from origin to the first edge or disc, else max_range."""
    best = np.full(len(dirs), max_range)
    if len(edges):
        a, e = edges[:, 0] - origin, edges[:, 1] - edges[:, 0]  # (E, 2)
        dx, dy = dirs[:, :1], dirs[:, 1:]  # (B, 1)
        denom = dx * e[:, 1] - dy * e[:, 0]  # (B, E)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / denom
            s = (a[:, 0] * dy - a[:, 1] * dx) / denom
        t = np.where((np.abs(denom) > 1e-12) & (t > 0) & (s >= 0) & (s <= 1), t, np.inf)
        best = np.minimum(best, t.min(axis=1))
    if len(discs):
        w = np.asarray(discs, dtype=float) - origin  # (D, 2)
        proj = dirs @ w.T  # (B, D)
        miss2 = (w ** 2).sum(axis=1) - proj ** 2
        half = np.sqrt(np.maximum(np.asarray(radii) ** 2 - miss2, 0))
        t = np.where((miss2 < np.asarray(radii) ** 2) & (proj - half > 0), proj - half, np.inf)
        best = np.minimum(best, t.min(axis=1))
    return best


def recast_beams(run, walls, furniture):
    """Render-only: recompute every frame's LiDAR ranges against what the video shows
    (straightened walls, furniture, people where tidying put them), so no beam passes
    through a bin or a person. The sim's ranges saw only the map and its own people. In place."""
    edges, fixed, fixed_r = [walls], [], []
    for it in furniture:
        if it['kind'] == 'table':
            c, r = table_legs(it)
            fixed += c
            fixed_r += r
        else:
            edges.append(rect_edges(it['corners']))
    edges = np.concatenate(edges)
    angles = np.asarray(run['beam_angles'], dtype=float)
    lidar_x = run['robot']['lidar_x']
    changed = []
    for f in run['frames']:
        x, y, yaw = f['robot']
        origin = np.array([x + lidar_x * np.cos(yaw), y + lidar_x * np.sin(yaw)])
        dirs = np.column_stack([np.cos(yaw + angles), np.sin(yaw + angles)])
        discs = fixed + [tuple(p) for p in f['pedestrians']]
        radii = fixed_r + [PERSON_BEAM_RADIUS] * len(f['pedestrians'])
        new = cast(origin, dirs, edges, discs, radii, BEAM_RANGE)
        old = np.minimum(np.asarray(f['ranges'], dtype=float), BEAM_RANGE)
        changed.append(np.abs(new - old))
        f['ranges'] = np.round(new, 4).tolist()
    changed = np.array(changed)
    print(f'LiDAR beams recast against the rendered scene: median change '
          f'{np.median(changed):.3f} m, {np.mean(changed > 0.2) * 100:.1f}% of beams moved '
          f'> 0.2 m', file=sys.stderr)


def drop_pedestrians(run, drop):
    for f in run['frames']:
        f['pedestrians'] = [p for i, p in enumerate(f['pedestrians']) if i not in drop]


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
    # Decide drops on a nudged copy, then nudge for real around only the items kept:
    # nudging around an item that is dropped anyway made people jump (2026-12-07).
    trial = {'frames': [{'pedestrians': f['pedestrians']} for f in run['frames']]}
    nudge_pedestrians(trial, [it for it in items if it['kind'] != 'table'], quiet=True)
    peds = np.array([p for f in trial['frames'] for p in f['pedestrians']]).reshape(-1, 2)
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
    nudge_pedestrians(run, [it for it in kept if it['kind'] != 'table'])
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


def ped_clearance(cam, peds):
    return np.hypot(*(peds - cam[:, None]).transpose(2, 0, 1)).min(axis=1)


def runs_of(mask, merge):
    """[(a, b)] inclusive index runs where mask is set, merging gaps shorter than merge."""
    idx = np.flatnonzero(mask)
    out = []
    for k in idx:
        if out and k - out[-1][1] <= merge:
            out[-1][1] = k
        else:
            out.append([k, k])
    return [tuple(r) for r in out]


def dodge_people(cam, xy, edges, peds):
    """Where someone would walk through the trailing camera, move it aside for that
    stretch: out to one side and/or further back (one fixed offset in the robot's
    frame, eased in and out over CAMERA_EASE_STEPS), so the person passes beside the
    camera and stays in frame with the robot. Pulling in toward the robot is the last
    resort (narrow halls), because it hides the crowd the robot is weaving through."""
    T = len(xy)
    u = xy - cam
    u /= np.maximum(np.hypot(*u.T), 1e-6)[:, None]
    n = np.column_stack([-u[:, 1], u[:, 0]])
    out = cam.copy()
    lift = np.zeros(T)
    hold, ease_n = CAMERA_HOLD_STEPS, CAMERA_EASE_STEPS
    for a, b in runs_of(ped_clearance(cam, peds) < CAMERA_DODGE_TRIGGER, 2 * hold + ease_n):
        lo, hi = max(a - hold, 0), min(b + hold, T - 1)
        ks = np.arange(lo, hi + 1)
        best = None
        spots = []
        for back in CAMERA_DODGE_BACKS:
            for side in CAMERA_DODGE_SIDES:
                c = xy[ks] - back * u[ks] + side * n[ks]
                if (min(wall_distance(edges, q) for q in c) < CAMERA_WALL_CLEARANCE
                        or any(blocked(edges, q, r) for q, r in zip(c, xy[ks]))):
                    continue
                cost = abs(side) + 0.8 * max(back - CAMERA_BACK, 0) \
                    + 4.0 * max(CAMERA_BACK - back, 0)
                spots.append((cost, back, side, ped_clearance(c, peds[ks]).min()))
        for need in (CAMERA_PED_CLEARANCE, 1.25, 1.0):  # as much room as there is
            ok = [sp for sp in spots if sp[3] >= need]
            if ok:
                best = min(ok)
                break
        here = ped_clearance(cam[ks], peds[ks]).min()
        if best is None and spots and max(sp[3] for sp in spots) > here + 0.1:
            best = max(spots, key=lambda sp: (sp[3], -sp[0]))  # narrow hall: most room
        if best is None:
            print(f'warning: chase camera: no clear spot around steps {a}-{b}', file=sys.stderr)
            continue
        _, back, side, room = best
        k0, k1 = max(lo - ease_n, 0), min(hi + ease_n, T - 1)
        ks = np.arange(k0, k1 + 1)
        w = np.clip(np.minimum(ks - (lo - ease_n), (hi + ease_n) - ks) / ease_n, 0, 1)
        w = 0.5 - 0.5 * np.cos(np.pi * w)  # smooth start and stop
        alt = xy[ks] - back * u[ks] + side * n[ks]
        out[ks] = (1 - w)[:, None] * cam[ks] + w[:, None] * alt
        lift[ks] = np.maximum(lift[ks], w)
        print(f'chase camera steps {"left" if side > 0 else "right" if side < 0 else "back"} '
              f'{abs(side):.1f} m, {back:.1f} m behind the robot, steps {lo}-{hi}, people >= '
              f'{room:.2f} m away '
              f'(someone would walk through it around {a}-{b})', file=sys.stderr)
    gaps = ped_clearance(out, peds)
    print(f'closest anyone comes to the chase camera: {gaps.min():.2f} m (step '
          f'{gaps.argmin()})', file=sys.stderr)
    return out, lift


def overtakes(poses, peds):
    """[(start, end, i)]: pedestrian i overtakes the robot from behind. start: they are
    OVERTAKE_FROM m behind it (along its heading, within OVERTAKE_LATERAL of its line);
    end: OVERTAKE_CLEAR m ahead of it, or off to the side by OVERTAKE_LATERAL, and stays
    that way (fully out of the way)."""
    xy, h = poses[:, :2], np.column_stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])])
    n = np.column_stack([-h[:, 1], h[:, 0]])
    found = []
    for i in range(peds.shape[1]):
        rel = peds[:, i] - xy
        along, side = (rel * h).sum(axis=1), (rel * n).sum(axis=1)
        near_line = np.abs(side) < OVERTAKE_LATERAL
        behind = near_line & (along < -0.5) & (along > -OVERTAKE_FROM)
        k = 0
        while k < len(xy):
            if not behind[k]:
                k += 1
                continue
            # follow this person until they are past (ahead, beside the line) or gone
            j = k
            while j < len(xy) and near_line[j] and along[j] < 0.6:
                j += 1
            if j < len(xy) and near_line[j] and along[j] >= 0.6:  # passed the robot
                start = k
                while start > 0 and near_line[start - 1] and along[start - 1] > -OVERTAKE_FROM:
                    start -= 1
                end = j
                while end < len(xy) - 1 and near_line[end] and along[end] < OVERTAKE_CLEAR:
                    end += 1
                found.append((start, end, i))
                k = end + 1
            else:
                k = j + 1
    return sorted(found)


def chase_camera(poses, edges, peds=None):
    """Camera and look-at points per step, trailing along the driven path. With peds
    ((T, n, 2)), the camera steps aside (dodge_people) wherever someone would
    otherwise walk through it."""
    xy = poses[:, :2]
    start_cam = start_camera(edges, poses[0])
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])  # driven distance at each step

    def place(backs):
        cam = np.empty_like(xy)
        for i in range(len(xy)):
            back = s[i] - backs[i]
            if s[i] <= CAMERA_BACK:
                # Slide from the start spot onto the path as the robot pulls away (no jump).
                cam[i] = start_cam + (xy[0] - start_cam) * (s[i] / CAMERA_BACK)
            else:
                back = max(back, 0.0)
                cam[i] = np.array([np.interp(back, s, xy[:, 0]),
                                   np.interp(back, s, xy[:, 1])])
        return cam
    cam = place(np.full(len(xy), CAMERA_BACK))
    lift = np.zeros(len(xy))
    if peds is not None and np.size(peds):
        cam, lift = dodge_people(cam, xy, edges, np.asarray(peds, dtype=float))
    tilt = np.zeros(len(xy))
    if peds is not None and np.size(peds):
        ease_n = CAMERA_EASE_STEPS
        for a, b, i in overtakes(poses, np.asarray(peds, dtype=float)):
            print(f'overtake: pedestrian {i} passes the robot, steps {a}-{b}: camera up '
                  f'and looking down', file=sys.stderr)
            ks = np.arange(max(a - ease_n, 0), min(b + OVERTAKE_HOLD + ease_n, len(xy) - 1) + 1)
            w = np.clip(np.minimum(ks - (a - ease_n), (b + OVERTAKE_HOLD + ease_n) - ks)
                        / ease_n, 0, 1)
            tilt[ks] = np.maximum(tilt[ks], 0.5 - 0.5 * np.cos(np.pi * w))
    heading = np.stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])], axis=1)
    # While the camera is still close behind (the start), look nearer so the robot is in shot.
    near = np.clip(np.hypot(*(cam - xy).T) / CAMERA_BACK, 0.3, 1.0)
    target = xy + (TARGET_AHEAD * near * (1 - OVERTAKE_TARGET_PULL * tilt))[:, None] * heading
    cam, target = smooth(cam, SMOOTH_STEPS), smooth(target, SMOOTH_STEPS)
    # Rise while the camera is still close to the robot at the start, so it looks down on it.
    gap = np.hypot(*(cam - xy).T)
    height = np.minimum(CAMERA_HEIGHT + np.clip(CAMERA_BACK - gap, 0, None) * 0.6, CAMERA_MAX_HEIGHT)
    lift = smooth(lift[:, None], SMOOTH_STEPS)[:, 0]
    height = np.maximum(height, CAMERA_HEIGHT + (CAMERA_DODGE_HEIGHT - CAMERA_HEIGHT) * lift)
    tilt = smooth(tilt[:, None], SMOOTH_STEPS)[:, 0]
    height = np.maximum(height, CAMERA_HEIGHT + (CAMERA_MAX_HEIGHT - CAMERA_HEIGHT) * tilt)
    target_z = TARGET_HEIGHT + (OVERTAKE_TARGET_HEIGHT - TARGET_HEIGHT) * tilt
    return (np.column_stack([cam, height]).round(4).tolist(),
            np.column_stack([target, target_z]).round(4).tolist())


# Cut-away shots (plan_shots): a fixed camera ahead of the robot looking back at it,
# so the person it steps aside for (from ahead or behind) is in frame with it.
SHOT_HEIGHT = 2.0        # m; 2.3 looked straight down on the robot at the end of a shot
SHOT_TARGET_HEIGHT = 0.7
SHOT_ROBOT_RANGE = (3.2, 10.0)  # m from the camera to the robot during the shot
SHOT_PED_CLEARANCE = 0.6        # m: nobody walks through the camera
SHOT_WALL_CLEARANCE = 0.35


def blocked(edges, p, q):
    """Whether segment p-q crosses any wall segment."""
    a, b = edges[:, 0], edges[:, 1]
    d, e = q - p, b - a
    denom = d[0] * e[:, 1] - d[1] * e[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        w = a - p
        t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / denom
        s = (w[:, 0] * d[1] - w[:, 1] * d[0]) / denom
    return bool(np.any((np.abs(denom) > 1e-9) & (t > 0) & (t < 1) & (s >= 0) & (s <= 1)))


def wall_distance(edges, p):
    a, b = edges[:, 0], edges[:, 1]
    ab = b - a
    t = np.clip(np.einsum('ij,ij->i', p - a, ab) / np.einsum('ij,ij->i', ab, ab), 0, 1)
    return float(np.min(np.hypot(*(a + t[:, None] * ab - p).T)))


def plan_shots(run, edges, windows):
    """One fixed camera per (first, last) step window, placed on the robot's route ahead
    of where the window ends, looking back at the robot (target smoothed over 1.5 s)."""
    xy = np.array([f['robot'][:2] for f in run['frames']])
    peds = np.array([f['pedestrians'] for f in run['frames']], dtype=float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    target = smooth(xy, SMOOTH_STEPS)
    shots = []
    for k0, k1 in windows:
        best = None
        for ahead in np.arange(1.0, 6.01, 0.25):
            at = s[k1] + ahead
            if at > s[-1]:
                break
            base = np.array([np.interp(at, s, xy[:, 0]), np.interp(at, s, xy[:, 1])])
            nxt = np.array([np.interp(at + 0.5, s, xy[:, 0]), np.interp(at + 0.5, s, xy[:, 1])])
            along = (nxt - base) / max(np.hypot(*(nxt - base)), 1e-6)
            side = np.array([-along[1], along[0]])
            for lateral in np.arange(-1.0, 1.01, 0.25):
                cam = base + lateral * side
                if wall_distance(edges, cam) < SHOT_WALL_CLEARANCE:
                    continue
                dist = np.hypot(*(xy[k0:k1 + 1] - cam).T)
                if dist.min() < SHOT_ROBOT_RANGE[0] or dist.max() > SHOT_ROBOT_RANGE[1]:
                    continue
                ped_gap = np.hypot(*(peds[k0:k1 + 1] - cam).transpose(2, 0, 1)).min()
                if ped_gap < SHOT_PED_CLEARANCE:
                    continue
                if any(blocked(edges, cam, xy[k]) for k in range(k0, k1 + 1, 5)):
                    continue
                # Close at the end but not on top of it, some angle, people well clear.
                score = (-abs(dist.min() - 3.6) + 0.3 * min(abs(lateral), 0.6)
                         + 0.5 * min(ped_gap, 1.5))
                if best is None or score > best[0]:
                    best = (score, cam, dist.min(), dist.max(), ped_gap)
        if best is None:
            print(f'warning: no camera spot for shot {k0}-{k1}', file=sys.stderr)
            continue
        _, cam, near, far, ped_gap = best
        print(f'shot {k0}-{k1}: camera at ({cam[0]:.2f}, {cam[1]:.2f}), robot {near:.1f}-'
              f'{far:.1f} m away, people >= {ped_gap:.2f} m', file=sys.stderr)
        shots.append({
            'start': int(k0), 'end': int(k1),
            'camera': [round(float(cam[0]), 4), round(float(cam[1]), 4), SHOT_HEIGHT],
            'target': np.column_stack([target[k0:k1 + 1],
                                       np.full(k1 + 1 - k0, SHOT_TARGET_HEIGHT)])
            .round(4).tolist(),
        })
    return shots


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('layout')
    parser.add_argument('run')
    parser.add_argument('out')
    parser.add_argument('furniture', nargs='?',
                        default=str(Path(__file__).with_name('furniture.yaml')))
    parser.add_argument('--shots', default='', metavar='K0:K1,...',
                        help='cut to a camera ahead of the robot, looking back, for these '
                             'step ranges (step = sim time / 0.1 s)')
    parser.add_argument('--drop-pedestrians', default='', metavar='I,J',
                        help='leave these pedestrians (indices in the run) out of the video')
    args = parser.parse_args()
    layout = yaml.safe_load(Path(args.layout).read_text())
    run = json.loads(Path(args.run).read_text())
    out = Path(args.out)
    drop = {int(i) for i in args.drop_pedestrians.split(',') if i}
    if drop:
        drop_pedestrians(run, drop)
        print(f'left out pedestrians {sorted(drop)} (render only)', file=sys.stderr)
    edges = polygon_edges(layout['free_space'])
    poses = np.array([f['robot'] for f in run['frames']])
    recorded = [f['pedestrians'] for f in run['frames']]
    doors = place_doors(layout, edges)
    furniture = place_furniture(yaml.safe_load(Path(args.furniture).read_text()), layout,
                                edges, run)
    flatten_walls(layout, doors, furniture)  # last: edits the polygon the others ray-cast
    walls = polygon_edges(layout['free_space'])  # as built, after flattening
    tidy_pedestrians(run, walls, recorded)
    recast_beams(run, walls, furniture)
    camera, target = chase_camera(poses, edges,
                                  np.array([f['pedestrians'] for f in run['frames']]))
    windows = [tuple(int(v) for v in w.split(':')) for w in args.shots.split(',') if w]
    scene = {
        'free_space': layout['free_space'],
        'keepout': layout.get('keepout', {}),
        'doors': doors,
        'furniture': furniture,
        'run': run,
        'camera': camera, 'camera_target': target,
        'shots': plan_shots(run, walls, windows),
        'lights': ceiling_lights(layout['free_space'], edges),
    }
    out.write_text(json.dumps(scene))
    furniture_check(out.with_name('furniture_check.png'), layout, doors, furniture, run)
    print(f'wrote {out}: {len(doors)} doors, {len(furniture)} furniture items, '
          f'{len(poses)} steps, {len(scene["shots"])} cut-away shots')

if __name__ == '__main__':
    main()
