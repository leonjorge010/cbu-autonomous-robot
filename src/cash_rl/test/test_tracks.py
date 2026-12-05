"""Scan-vs-map tracks stand in for the simulator's pedestrian positions."""
from cash_rl.decision import DecisionLayer
from cash_rl.raycast_env import HallwayRaycastEnv
from cash_rl.scripted import downhill
from cash_rl.tracks import carry_sides, ScanDecisionLayer, ScanTracker, TRACK_STOPPED_SPEED
import numpy as np


def _place(env, pedestrian):
    env.reset(seed=0, options={'spawn': (8.0, 0.0, 0.0), 'goal': (22.0, 0.0)})
    env.unwrapped.pedestrians = np.array([pedestrian], dtype=np.float64)
    env.unwrapped._pedestrian_velocities = np.array([[-0.7, 0.0]])


def test_a_dense_scan_locates_a_pedestrian_and_its_velocity():
    env = HallwayRaycastEnv(n_pedestrians=1, range_noise=False, subgoal_lookahead=1.5)
    _place(env, [12.0, 0.4])
    tracker = ScanTracker()
    positions, _ = tracker.update(env.unwrapped)
    assert len(positions) == 1
    assert np.hypot(*(positions[0] - env.unwrapped.pedestrians[0])) < 0.45
    env.unwrapped.pedestrians[:] = [[12.0 - 0.07, 0.4]]
    _, velocities = tracker.update(env.unwrapped)
    assert abs(velocities[0, 0] - (-0.7)) < 0.25


def test_map_only_raycast_does_not_stop_on_a_pedestrian():
    env = HallwayRaycastEnv(n_pedestrians=1, range_noise=False)
    _place(env, [10.0, 0.0])
    from cash_rl import spec
    forward = int(np.argmin(np.abs(spec.OBS_BEAM_ANGLES)))
    with_person = env.unwrapped.raycast()
    walls = env.unwrapped.raycast(include_pedestrians=False)
    # The beam aimed at the person stops on them; the map-only cast reaches the wall.
    assert with_person[forward] < 3.0
    assert walls[forward] > with_person[forward] + 0.4


def test_scan_decision_passes_on_the_same_side_as_the_true_positions():
    def make(layer):
        env = layer(HallwayRaycastEnv(subgoal_lookahead=3.0, n_pedestrians=1,
                                      range_noise=False))
        env.reset(seed=0, options={'spawn': (19.0, 0.0, 0.0), 'goal': (27.8, 0.0)})
        base = env.unwrapped
        base.pedestrians = np.array([[27.0, 0.5]])
        base._pedestrian_velocities = np.array([[-0.7, 0.0]])
        return env

    privileged, tracked = make(DecisionLayer), make(ScanDecisionLayer)
    agreed = compared = 0
    for _ in range(80):
        for env in (privileged, tracked):
            _, _, terminated, truncated, _ = env.step(downhill(env.unwrapped))
            assert not (terminated or truncated)
        true_offset = privileged.unwrapped.lane_offset
        # lane_offset on the base is what the layer just requested.
        if true_offset == 0.0:
            continue
        compared += 1
        agreed += int(np.sign(tracked.unwrapped.lane_offset) == np.sign(true_offset))
    assert compared >= 10
    assert agreed / compared >= 0.8


def test_a_track_sits_on_the_person_not_on_their_near_side():
    env = HallwayRaycastEnv(n_pedestrians=1, range_noise=False, subgoal_lookahead=1.5)
    for x in (9.5, 10.5, 12.0):
        _place(env, [x, 0.3])
        positions, _ = ScanTracker().update(env.unwrapped)
        assert len(positions) == 1
        assert np.hypot(*(positions[0] - env.unwrapped.pedestrians[0])) < 0.05


def test_a_stopped_person_reads_stopped_and_a_slow_walker_does_not():
    env = HallwayRaycastEnv(n_pedestrians=1, subgoal_lookahead=1.5)  # range noise on
    read_stopped = {0.0: [], 0.2: []}
    for seed in range(20):
        for speed in read_stopped:
            env.reset(seed=seed, options={'spawn': (8.0, 0.0, 0.0), 'goal': (22.0, 0.0)})
            env.pedestrians = np.array([[11.0, 0.3]])
            tracker = ScanTracker()
            for _ in range(12):  # fill the velocity window
                _, velocities = tracker.update(env)
                env.pedestrians[0, 0] -= speed * 0.1
            read_stopped[speed].append(np.linalg.norm(velocities[0]) < TRACK_STOPPED_SPEED)
    assert np.mean(read_stopped[0.0]) >= 0.8
    assert not any(read_stopped[0.2])


def test_the_body_check_runs_on_tracks():
    env = ScanDecisionLayer(HallwayRaycastEnv(n_pedestrians=1, range_noise=False,
                                              subgoal_lookahead=1.5), body_check=True)
    _place(env, [9.7, 0.0])
    for _ in range(4):  # a new track needs a few positions for its velocity
        env.step(np.zeros(2, dtype=np.float32))
    _, _, _, _, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
    assert info['body_checked']
    assert info['n_tracks'] == 1


def test_the_layer_sees_tracks_and_the_physics_keeps_the_true_people():
    env = ScanDecisionLayer(HallwayRaycastEnv(n_pedestrians=1, range_noise=False,
                                              subgoal_lookahead=1.5), wait=True, body_check=True)
    _place(env, [11.0, 0.3])
    seen = []
    original = env._check_body

    def spy(action):
        seen.append(np.array(env.unwrapped.pedestrians, copy=True))
        return original(action)

    env._check_body = spy
    true_before = np.array(env.unwrapped.pedestrians, copy=True)
    env.step(np.zeros(2, dtype=np.float32))
    env.step(np.zeros(2, dtype=np.float32))
    # Inside the layer: the track (off the true position by the scan's error).
    assert seen and not np.array_equal(seen[-1], env.unwrapped.pedestrians)
    # Outside it: the simulator's own person, walking on.
    assert not np.array_equal(env.unwrapped.pedestrians, true_before)


def test_a_held_side_follows_its_track_when_the_list_shifts():
    # Track 7 (index 0) was dropped; track 9 moved from index 1 to 0 and a new
    # track 12 arrived. Track 9 keeps its side, the new one has none.
    assert carry_sides({0: +1, 1: -1}, old_ids=[7, 9], new_ids=[9, 12]) == {0: -1}
    assert carry_sides({}, old_ids=[7], new_ids=[7]) == {}
