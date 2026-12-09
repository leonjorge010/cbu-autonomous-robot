"""Record many escort runs and rank them for the video, so a person can pick one.

    PYTHONPATH=~/ros2_ws_tracks/src/cash_rl python3 src/cash_rl/tools/pick_runs.py \
        --seeds 60 --pedestrians 6 --out runs/video/candidates/p6 --previews 8

Records seeds 0..N-1 of the export_trajectory.py setup (policy + rule decision
layer with wait and body check) and scores each successful run on what the video
is meant to show: the robot stepping aside for a *walking* person.

An avoidance is a stretch where the decision layer moved the lane at least
--min-lane m off center (or waited); it counts when the pedestrian it was for
(the closest one during the stretch) was walking (median > 0.3 m/s over 3 s
either side of its closest approach) and that approach was 0.4-1.6 m; one
pass per person (merge). A sidestep scores 1, waiting alone 0.5. Runs lose
points for seconds where two pedestrians overlap (they ignore each other in
the sim; in 3D that is one body with two heads) within 12 m of the robot.

Writes every successful run as seed_NNN.json, a ranked table (ranking.txt), and
top-down preview videos (preview_seed_NNN.mp4: whole floor on the left, a
following close-up on the right, at 2x speed) of the best --previews runs.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_trajectory import (  # noqa: E402
    DecisionLayer, HallwayRaycastEnv, LAYOUT, door_points, make_policy, run, use_map,
    write_run)
from cash_rl.decision import PASS_SEPARATION, PedestrianLaneDecider  # noqa: E402

DT = 0.1
OVERLAP_GAP = 0.45   # two 0.25 m discs closer than this read as one body
OVERLAP_RANGE = 12.0


def score(frames, min_lane):
    """Avoidance events and overlap seconds of one recorded run."""
    robot = np.array([f['robot'] for f in frames])
    peds = np.array([f['pedestrians'] for f in frames])          # (T, n, 2)
    lane = np.array([f.get('lane', 0.0) for f in frames])
    wait = np.array([f['wait'] for f in frames])
    vel = np.gradient(peds, DT, axis=0)
    speed = np.hypot(vel[..., 0], vel[..., 1])
    gaps = np.hypot(*(peds - robot[:, None, :2]).transpose(2, 0, 1))  # (T, n)

    active = (np.abs(lane) >= min_lane) | wait
    events, k = [], 0
    while k < len(frames):
        if not active[k]:
            k += 1
            continue
        end = k
        while end < len(frames) and active[end]:
            end += 1
        lo, hi = max(k - 10, 0), min(end + 10, len(frames))
        span = gaps[lo:hi]
        t, i = np.unravel_index(np.argmin(span), span.shape)
        t += lo
        # Walking speed over 3 s either side: yielders slow to 30% near the robot.
        near = slice(max(t - 30, 0), min(t + 30, len(frames)))
        walk = float(np.median(speed[near, i]))
        heading = np.array([np.cos(robot[t, 2]), np.sin(robot[t, 2])])
        along = np.mean(vel[near, i], axis=0) @ heading
        kind = ('standing' if walk < 0.3 else 'oncoming' if along < -0.2
                else 'overtaken' if along > 0.2 else 'crossing')
        events.append({
            'time': round(k * DT, 1), 'length': round((end - k) * DT, 1),
            'pedestrian': int(i), 'gap': float(gaps[t, i]), 'speed': walk,
            'lane': float(lane[k:end][np.argmax(np.abs(lane[k:end]))]),
            'stepped': bool(np.any(np.abs(lane[k:end]) >= min_lane)),
            'waited': bool(wait[k:end].any()), 'kind': kind,
            'showcase': bool(walk >= 0.3 and 0.4 <= gaps[t, i] <= 1.6),
        })
        k = end
    events = merge(events)

    n = peds.shape[1]
    overlap = 0
    for a in range(n):
        for b in range(a + 1, n):
            close = np.hypot(*(peds[:, a] - peds[:, b]).T) < OVERLAP_GAP
            near = np.minimum(gaps[:, a], gaps[:, b]) < OVERLAP_RANGE
            overlap += int(np.sum(close & near))
    return events, overlap * DT, float(gaps.min())


def merge(events, within=5.0):
    """One encounter per pedestrian per pass: join that person's stretches <= within s apart.

    The lane flickers across --min-lane while the robot passes, which split one
    pass into many stretches.
    """
    merged = []
    for e in events:
        prev = next((m for m in reversed(merged) if m['pedestrian'] == e['pedestrian']), None)
        if prev and e['time'] - (prev['time'] + prev['length']) <= within:
            prev['length'] = round(e['time'] + e['length'] - prev['time'], 1)
            prev['waited'] |= e['waited']
            prev['stepped'] |= e['stepped']
            prev['showcase'] |= e['showcase']
            if abs(e['lane']) > abs(prev['lane']):
                prev['lane'] = e['lane']
            if e['gap'] < prev['gap']:
                prev.update(gap=e['gap'], speed=e['speed'], kind=e['kind'])
            continue
        merged.append(dict(e))
    return merged


def preview(path, frames, title, m):
    """Top-down preview video: floor overview + following close-up, 2x speed."""
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import EllipseCollection
    from matplotlib.patches import Polygon

    extent = [m.origin[0], m.origin[0] + m.width * m.resolution,
              m.origin[1], m.origin[1] + m.height * m.resolution]
    robot = np.array([f['robot'] for f in frames])
    peds = np.array([f['pedestrians'] for f in frames])
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.8, 7.2), dpi=100,
                                   gridspec_kw={'width_ratios': [1.1, 1]})
    fig.suptitle(title, fontsize=11)
    discs, bodies, trails = [], [], []
    for ax in (ax0, ax1):
        ax.imshow(m.pixels, cmap='gray', origin='lower', vmin=0, vmax=255, extent=extent)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        trails.append(ax.plot([], [], color='tab:blue', lw=1.2)[0])
        bodies.append(ax.add_patch(Polygon(np.zeros((4, 2)), closed=True, fc='tab:blue',
                                           ec='navy')))
        discs.append(ax.add_collection(EllipseCollection(
            0.5, 0.5, 0.0, units='xy', offsets=np.zeros((0, 2)),
            offset_transform=ax.transData, facecolors='tab:purple', edgecolors='indigo')))
    ax0.plot(robot[:, 0], robot[:, 1], color='tab:blue', lw=0.6, alpha=0.3)
    ax0.set_xlim(extent[0], extent[1])
    ax0.set_ylim(extent[2], extent[3])
    clock = ax1.text(0.02, 0.97, '', transform=ax1.transAxes, va='top', fontsize=10,
                     bbox={'fc': 'white', 'alpha': 0.8})
    sub, = ax1.plot([], [], 'x', color='darkorange', ms=9, mew=2)
    fig.tight_layout()
    w, h = fig.canvas.get_width_height()
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (w, h))
    corners = np.array([[0.25, 0.2], [0.25, -0.2], [-0.25, -0.2], [-0.25, 0.2]])
    for k in range(0, len(frames), 2):
        x, y, yaw = robot[k]
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        for ax, body, disc, trail in zip((ax0, ax1), bodies, discs, trails):
            body.set_xy(corners @ rot.T + (x, y))
            disc.set_offsets(peds[k])
            trail.set_data(robot[:k + 1, 0], robot[:k + 1, 1])
        ax1.set_xlim(x - 5, x + 5)
        ax1.set_ylim(y - 5, y + 5)
        sub.set_data([frames[k]['subgoal'][0]], [frames[k]['subgoal'][1]])
        lane = frames[k].get('lane', 0.0)
        clock.set_text(f't = {k * DT:5.1f} s   lane {lane:+.1f} m'
                       + ('   WAIT' if frames[k]['wait'] else ''))
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        out.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    out.release()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--policy', default='runs/tegr_ppo_la15_s0/final_model.zip')
    parser.add_argument('--start', default='elevator_1')
    parser.add_argument('--goal', default='tegr_226')
    parser.add_argument('--pedestrians', type=int, default=6)
    parser.add_argument('--yield-prob', type=float, default=0.5)
    parser.add_argument('--cross-prob', type=float, default=0.34)
    parser.add_argument('--encounter-prob', type=float, default=1.0)
    parser.add_argument('--first-seed', type=int, default=0)
    parser.add_argument('--seeds', type=int, default=60)
    parser.add_argument('--min-lane', type=float, default=0.4)
    parser.add_argument('--previews', type=int, default=8)
    parser.add_argument('--separation', type=float, default=PASS_SEPARATION,
                        help='decision layer: lane distance (m) from a passed person\'s line')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    use_map('cbu_floor2')
    doors = door_points(LAYOUT)
    env = HallwayRaycastEnv(n_pedestrians=args.pedestrians, yield_prob=args.yield_prob,
                            cross_prob=args.cross_prob, encounter_prob=args.encounter_prob,
                            subgoal_lookahead=1.5)
    layer = DecisionLayer(env, PedestrianLaneDecider(args.separation), wait=True,
                          body_check=True)
    policy = make_policy(args.policy)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        frames, outcome, _ = run(env, layer, policy, doors[args.start], doors[args.goal],
                                 seed)
        if outcome != 'success':
            print(f'seed {seed}: {outcome}', flush=True)
            continue
        events, overlap, closest = score(frames, args.min_lane)
        show = [e for e in events if e['showcase']]
        rows.append({'seed': seed, 'time': len(frames) * 0.1, 'events': events,
                     'show': show, 'overlap': overlap, 'closest': closest,
                     'rank': sum(1.0 if e['stepped'] else 0.5 for e in show)
                     - 0.5 * overlap})
        write_run(out / f'seed_{seed:03d}.json', args, seed, outcome, frames)
        print(f'seed {seed}: success, {len(show)} walking-person avoidances, '
              f'overlap {overlap:.1f} s', flush=True)

    rows.sort(key=lambda r: -r['rank'])
    lines = [f'{args.start} -> {args.goal}, {args.pedestrians} pedestrians, '
             f'{len(rows)}/{args.seeds} seeds succeeded', '',
             'seed  time  avoid  overlap  closest  avoidances (t, kind, gap, lane)']
    for r in rows:
        detail = '; '.join(f"{e['time']:.0f}s {e['kind']} {e['gap']:.1f}m "
                           f"{'step ' + format(e['lane'], '+.1f') if e['stepped'] else ''}"
                           f"{' wait' if e['waited'] else ''}"
                           for e in r['show'])
        lines.append(f"{r['seed']:4d}  {r['time']:4.0f}s  {len(r['show']):5d}  "
                     f"{r['overlap']:6.1f}s  {r['closest']:6.2f}m  {detail}")
    (out / 'ranking.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    import json
    for r in rows[:args.previews]:
        frames = json.loads((out / f"seed_{r['seed']:03d}.json").read_text())['frames']
        title = (f"seed {r['seed']}: {len(r['show'])} avoidances of walking people, "
                 f"{r['time']:.0f} s, pedestrian overlap {r['overlap']:.1f} s")
        preview(out / f"preview_seed_{r['seed']:03d}.mp4", frames, title, env.map)
        print(f"preview seed {r['seed']}", flush=True)


if __name__ == '__main__':
    main()
