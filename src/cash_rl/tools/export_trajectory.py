"""Record a policy's escort run in the 2D env as JSON, for the Blender video.

    PYTHONPATH=~/ros2_ws_tracks/src/cash_rl python3 src/cash_rl/tools/export_trajectory.py \
        --policy runs/tegr_ppo_la15_s0/final_model.zip --start elevator_1 --goal tegr_226 \
        --pedestrians 6 --tries 50 --out runs/video/elevator1_to_226.json

Runs HallwayRaycastEnv with the rule-based decision layer (lane + wait + body
check, as in the 3-seed baseline) from one door of the layout to another, and
writes the robot pose, pedestrian positions, goal, subgoal and the 36 observed
LiDAR ranges at every 0.1 s step. With --tries N it tries seeds seed..seed+N-1
and keeps the first that reaches the goal with at least --min-encounters
pedestrians passing within --encounter-gap m (a video with nobody near the
robot shows nothing). Every tried seed is printed, so the pick is not hidden.
Frames are a real closed-loop rollout; Blender only replays them.
"""
import argparse
import json
from pathlib import Path

from cash_rl import spec
from cash_rl.decision import DecisionLayer
from cash_rl.occupancy_map import use_map
from cash_rl.raycast_env import HallwayRaycastEnv
from cash_rl.scripted import downhill
import numpy as np
import yaml

LAYOUT = Path(__file__).resolve().parents[2] / 'cash_sim/worlds/cbu_floor2_layout.yaml'


def door_points(layout_path):
    """{name: (x, y)} corridor points in front of each door of the layout."""
    doors = yaml.safe_load(Path(layout_path).read_text())['doors']
    return {name: (float(x), float(y)) for name, (x, y, _) in doors.items()}


def make_policy(name):
    """Policy callable env -> action: 'downhill' or a train.py model zip."""
    if name == 'downhill':
        return downhill
    from cash_rl.train import load_model
    model = load_model(name)
    return lambda env: model.predict(env.observation(), deterministic=True)[0]


def run(env, layer, policy, spawn, goal, seed):
    """One episode; returns (frames, outcome, n_encounters_by_gap)."""
    # Face along the route: reset once to read it, then again with that heading (same seed,
    # so the same pedestrians up to the encounter placement, which follows the route).
    layer.reset(seed=seed, options={'spawn': (*spawn, 0.0), 'goal': goal})
    route = env.route(max_length=1.0)
    yaw = float(np.arctan2(*(route[-1] - route[0])[::-1]))
    layer.reset(seed=seed, options={'spawn': (*spawn, yaw), 'goal': goal})
    frames, closest = [], np.full(env.n_pedestrians, np.inf)

    def snapshot():
        frames.append({
            'robot': [round(float(v), 4) for v in env.pose],
            'pedestrians': np.round(env.pedestrians, 4).tolist(),
            'subgoal': np.round(env.subgoal, 4).tolist(),
            'ranges': np.round(env._ranges, 3).tolist(),
            'wait': bool(getattr(layer, '_waiting', False)),
            'lane': round(float(env.lane_offset), 3),
        })

    snapshot()
    while True:
        _, _, terminated, truncated, info = layer.step(policy(env))
        if len(env.pedestrians):
            gaps = np.hypot(*(env.pedestrians - env.pose[:2]).T)
            closest = np.minimum(closest, gaps)
        snapshot()
        if terminated or truncated:
            outcome = ('success' if info['is_success']
                       else 'pedestrian_collision' if info.get('hit_pedestrian')
                       else 'collision' if info['collided'] else 'timeout')
            return frames, outcome, closest


def write_run(path, args, seed, outcome, frames):
    """Write one recorded episode as the JSON prepare_scene.py reads."""
    doors = door_points(LAYOUT)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        'policy': args.policy, 'map': 'cbu_floor2', 'layout': str(LAYOUT),
        'start': args.start, 'goal_name': args.goal, 'goal': list(doors[args.goal]),
        'seed': seed, 'outcome': outcome, 'dt': spec.CONTROL_PERIOD,
        'settings': {k: getattr(args, k) for k in (
            'pedestrians', 'yield_prob', 'cross_prob', 'encounter_prob')},
        'decision_layer': 'rule + wait + body check',
        'separation': getattr(args, 'separation', 0.8),
        'robot': {'length': 0.50, 'width': 0.40, 'base_height': 0.15, 'wheel_radius': 0.08,
                  'lidar_x': spec.LIDAR_X},
        'pedestrian_radius': 0.25,
        'beam_angles': np.round(spec.OBS_BEAM_ANGLES, 5).tolist(),
        'frames': frames,
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--policy', default='runs/tegr_ppo_la15_s0/final_model.zip')
    parser.add_argument('--start', default='elevator_1', help='door name in the layout')
    parser.add_argument('--goal', default='tegr_226', help='door name in the layout')
    parser.add_argument('--pedestrians', type=int, default=6)
    parser.add_argument('--yield-prob', type=float, default=0.5)
    parser.add_argument('--cross-prob', type=float, default=0.34)
    parser.add_argument('--encounter-prob', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--tries', type=int, default=1)
    parser.add_argument('--min-encounters', type=int, default=2)
    parser.add_argument('--encounter-gap', type=float, default=1.5)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    use_map('cbu_floor2')
    doors = door_points(LAYOUT)
    for name in (args.start, args.goal):
        if name not in doors:
            parser.error(f'unknown door {name!r}; one of: {", ".join(sorted(doors))}')
    env = HallwayRaycastEnv(n_pedestrians=args.pedestrians, yield_prob=args.yield_prob,
                            cross_prob=args.cross_prob, encounter_prob=args.encounter_prob,
                            subgoal_lookahead=1.5)
    layer = DecisionLayer(env, wait=True, body_check=True)
    policy = make_policy(args.policy)

    for seed in range(args.seed, args.seed + args.tries):
        frames, outcome, closest = run(env, layer, policy, doors[args.start],
                                       doors[args.goal], seed)
        encounters = int(np.sum(closest < args.encounter_gap))
        print(f'seed {seed}: {outcome}, {len(frames) - 1} steps, {encounters} pedestrians '
              f'within {args.encounter_gap} m (closest {closest.min():.2f} m)')
        if outcome == 'success' and encounters >= args.min_encounters:
            break
    else:
        print('no seed met the criteria; writing the last one')

    write_run(args.out, args, seed, outcome, frames)
    print(f'wrote {args.out} ({len(frames)} frames, {len(frames) * spec.CONTROL_PERIOD:.0f} s)')


if __name__ == '__main__':
    main()
