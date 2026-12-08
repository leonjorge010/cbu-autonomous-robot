"""Record the same trips with the motion policy alone and with the full decision layer.

    PYTHONPATH=src/cash_rl python3 src/cash_rl/tools/compare_runs.py tegr_202 tegr_203b 0 30 \
        runs/video/compare.json [--policy runs/tegr_ppo_la15_s0/final_model.zip]

One non-yielding pedestrian placed to meet the robot, seeds FIRST..LAST-1. Both runs of a
seed start identically; prints both outcomes per seed. compare_clip.py draws them.
"""
import argparse, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_trajectory import run, door_points, LAYOUT, make_policy
from cash_rl.occupancy_map import use_map
from cash_rl.raycast_env import HallwayRaycastEnv
from cash_rl.decision import DecisionLayer
use_map('cbu_floor2')
doors = door_points(LAYOUT)
ap = argparse.ArgumentParser()
for a in ('start', 'goal'):
    ap.add_argument(a)
ap.add_argument('first', type=int); ap.add_argument('last', type=int); ap.add_argument('out')
ap.add_argument('--policy', default='runs/tegr_ppo_la15_s0/final_model.zip')
args = ap.parse_args()
start, goal = args.start, args.goal
policy = make_policy(args.policy)
def mk():
    return HallwayRaycastEnv(n_pedestrians=1, yield_prob=0.0, cross_prob=0.0, encounter_prob=1.0, subgoal_lookahead=1.5)
eb, ef = mk(), mk()
lf = DecisionLayer(ef, wait=True, body_check=True)
res = {}
for seed in range(args.first, args.last):
    fb, ob, cb = run(eb, eb, policy, doors[start], doors[goal], seed)
    ff, of, cf = run(ef, lf, policy, doors[start], doors[goal], seed)
    same = np.allclose(fb[0]['pedestrians'], ff[0]['pedestrians'])
    print(seed, 'base', ob, len(fb), 'final', of, len(ff), 'closest', round(float(cf.min()), 2), 'same start', same, flush=True)
    res[seed] = {'base': [ob, fb], 'final': [of, ff]}
json.dump(res, open(args.out, 'w'))
