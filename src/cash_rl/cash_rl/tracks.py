"""People seen by comparing a dense LiDAR scan with the map.

The rule-based passing lane (decision.PedestrianLaneDecider) was written against
the simulator's true pedestrian positions. On the robot those positions have to
come from the scan. The policy's 36 beams miss a person about half the time at
4-6 m, which is where the rule commits to a side; a 1-degree scan sees them.
This tracker runs that dense scan, keeps returns that are closer than the map
at the same bearing, and follows those clusters from one step to the next.

ScanDecisionLayer is DecisionLayer with this tracker standing in for
env.pedestrians wherever the layer looks (lane rule, wait, escape, body check).
The physics pedestrians are unchanged. evaluate --decision-layer --scan-tracks
uses it.
"""
from contextlib import contextmanager

import numpy as np

from cash_rl import spec
from cash_rl.decision import DecisionLayer
from cash_rl.raycast_env import PEDESTRIAN_RADIUS, SAFETY_SCAN_ANGLES


# A return this much closer than the map (m) is a dynamic obstacle, not noise
# (the lidar's noise is 1.5 cm) and not the raycaster's half-cell sampling.
MARGIN = 0.4
# Ignore dynamic returns beyond this. The rule only acts inside 6 m.
MAX_RANGE = 8.0
# One noisy beam is not a person. A 0.5 m disc covers several 1-degree beams
# out to MAX_RANGE.
MIN_BEAMS = 2
# World-frame match distance (m). A person moves at most ~0.1 m per step.
ASSOC_DISTANCE = 0.45
# Keep a lost track this many steps so a one-frame miss does not drop the side
# the rule has committed to.
COAST_STEPS = 3
# The scan sees only a person's near side, so the mean of a cluster's points sat
# ~0.22 m on the robot's side of their center. The center is taken as the
# nearest return plus this radius, along the cluster's mean bearing. Exact for
# the simulator's discs; on the robot it is a parameter to measure.
PERSON_RADIUS = PEDESTRIAN_RADIUS
# Velocity is the least-squares slope over this many most recent positions
# (1 s). A one-step difference was off by a median 0.26 m/s (p90 0.97), which
# a 1.5 s body-check rollout turns into metres. 5 steps still left ~0.25 m/s
# (p90) of sideways jitter, from the cluster's bearing moving a beam at a time,
# and the body check then dodged people who were walking straight: head-on,
# 150 seeds, pedestrian hits were 12 with 5 steps, 4 with 10, 3 with true
# velocities.
VELOCITY_WINDOW = 10
# A track this slow (m/s) counts as stopped. DecisionLayer's 0.05 is for exact
# positions; with track noise it read only 34% of stopped people as stopped.
# 0.12 reads 66% of them, and 5% of moving people (the slowest walk ~0.19).
TRACK_STOPPED_SPEED = 0.12


class _Track:
    def __init__(self, xy, track_id):
        self.id = track_id
        self.xy = np.asarray(xy, dtype=np.float64)
        self.vel = np.zeros(2)
        self.missed = 0
        self.history = [self.xy]

    def observe(self, xy):
        self.xy = np.asarray(xy, dtype=np.float64)
        self.history = (self.history + [self.xy])[-VELOCITY_WINDOW:]
        self.vel = _slope(self.history)
        self.missed = 0

    def coast(self, dt):
        self.xy = self.xy + self.vel * dt
        self.history = (self.history + [self.xy])[-VELOCITY_WINDOW:]
        self.missed += 1


def _slope(history):
    """Least-squares velocity (2,) through positions one control period apart."""
    if len(history) < 2:
        return np.zeros(2)
    t = np.arange(len(history), dtype=np.float64) * spec.CONTROL_PERIOD
    t -= t.mean()
    points = np.asarray(history)
    return (t @ (points - points.mean(axis=0))) / (t @ t)


class ScanTracker:
    """Clusters of scan returns closer than the map, matched across steps."""

    def __init__(self):
        self.tracks = []
        self._next_id = 0

    def reset(self):
        self.tracks = []
        self._next_id = 0

    @property
    def ids(self):
        """Track ids, in the order update() returned them."""
        return [track.id for track in self.tracks]

    def update(self, base):
        """Return (positions, velocities), each (N, 2), in a stable order."""
        detections = _detections(base)
        dt = spec.CONTROL_PERIOD
        matched = np.zeros(len(detections), dtype=bool)
        for track in self.tracks:
            if len(detections):
                distance = np.linalg.norm(detections - track.xy, axis=1)
                distance[matched] = np.inf
                nearest = int(np.argmin(distance))
            else:
                nearest = None
            if nearest is not None and distance[nearest] <= ASSOC_DISTANCE:
                matched[nearest] = True
                track.observe(detections[nearest])
            else:
                track.coast(dt)
        for detection, taken in zip(detections, matched):
            if not taken:
                self.tracks.append(_Track(detection, self._next_id))
                self._next_id += 1
        self.tracks = [track for track in self.tracks if track.missed <= COAST_STEPS]
        if not self.tracks:
            return np.zeros((0, 2)), np.zeros((0, 2))
        return (np.stack([track.xy for track in self.tracks]),
                np.stack([track.vel for track in self.tracks]))


def _detections(base):
    """World points (K, 2) of dynamic clusters in the latest dense scan."""
    angles = SAFETY_SCAN_ANGLES
    live = base.raycast(angles=angles)
    if base.range_noise:
        live = live.copy()
        finite = np.isfinite(live)
        live[finite] += base.np_random.normal(
            0.0, spec.RANGE_NOISE_STDDEV, int(finite.sum()))
        live[base.np_random.random(len(live)) < spec.BEAM_DROPOUT_PROB] = np.inf
    static = base.raycast(angles=angles, include_pedestrians=False)
    static = np.where(np.isfinite(static), static, spec.MAX_RANGE)
    closer = np.isfinite(live) & (live + MARGIN < static) & (live < MAX_RANGE)
    groups = _clusters(closer)
    if not groups:
        return np.zeros((0, 2))
    x, y, yaw = base.pose
    c, s = np.cos(yaw), np.sin(yaw)
    lidar_x = x + c * spec.LIDAR_X
    lidar_y = y + s * spec.LIDAR_X
    beam_cos = c * np.cos(angles) - s * np.sin(angles)
    beam_sin = s * np.cos(angles) + c * np.sin(angles)
    points = []
    for group in groups:
        bearing = np.array([np.sum(beam_cos[group]), np.sum(beam_sin[group])])
        bearing /= np.linalg.norm(bearing)
        reach = float(np.min(live[group])) + PERSON_RADIUS
        points.append((lidar_x + reach * bearing[0], lidar_y + reach * bearing[1]))
    return np.asarray(points, dtype=np.float64)


def _clusters(closer):
    """Index groups of consecutive True beams, wrapping around the full scan."""
    index = np.flatnonzero(closer)
    if len(index) == 0:
        return []
    splits = np.where(np.diff(index) > 1)[0] + 1
    groups = np.split(index, splits)
    if (len(groups) > 1 and groups[0][0] == 0 and groups[-1][-1] == len(closer) - 1):
        groups = [np.concatenate([groups[-1], groups[0]])] + groups[1:-1]
    return [group for group in groups if len(group) >= MIN_BEAMS]


def carry_sides(sides, old_ids, new_ids):
    """Re-key {list index: side} from the old track order to the new one.

    A side held for a track that is gone is dropped.
    """
    new_index = {track_id: i for i, track_id in enumerate(new_ids)}
    return {new_index[old_ids[i]]: side for i, side in sides.items()
            if i < len(old_ids) and old_ids[i] in new_index}


class ScanDecisionLayer(DecisionLayer):
    """DecisionLayer whose pedestrians are ScanTracker's tracks, not the simulator's.

    The tracks stand in for env.pedestrians everywhere the layer looks: the
    lane rule, the wait and its escape, and the body check (body_check=True).
    Velocities are the tracker's, so a stopped person reads stopped from the
    scan. The physics pedestrians are only swapped out while the layer
    decides, never while the env steps.
    """

    def __init__(self, env, decider=None, prob=1.0, wait=False, body_check=False):
        super().__init__(env, decider=decider, prob=prob, wait=wait, body_check=body_check)
        self.tracker = ScanTracker()
        self._tracked = (np.zeros((0, 2)), np.zeros((0, 2)))

    def reset(self, *, seed=None, options=None):
        self.tracker.reset()
        self._tracked = (np.zeros((0, 2)), np.zeros((0, 2)))
        return super().reset(seed=seed, options=options)

    @contextmanager
    def _perceived(self):
        """Within the block, env.pedestrians and their velocities are the tracks."""
        base = self.env.unwrapped
        saved = base.pedestrians, base._pedestrian_velocities
        base.pedestrians, base._pedestrian_velocities = self._tracked
        try:
            yield
        finally:
            base.pedestrians, base._pedestrian_velocities = saved

    def _measured_velocities(self):
        return np.array(self.env.unwrapped._pedestrian_velocities, dtype=np.float64)

    def _stopped(self, index):
        speed = np.linalg.norm(self.env.unwrapped._pedestrian_velocities[index])
        return float(speed) < TRACK_STOPPED_SPEED

    def _command(self, action):
        with self._perceived():
            return super()._command(action)

    def _decide(self, info):
        # The decider holds each person's side by list index. Tracks come and go,
        # so move every held side to its track's new index (dropped tracks lose
        # theirs) instead of letting it land on whoever now has that index.
        old_ids = self.tracker.ids
        self._tracked = self.tracker.update(self.env.unwrapped)
        if getattr(self.decider, 'sides', None):
            self.decider.sides = carry_sides(self.decider.sides, old_ids, self.tracker.ids)
        with self._perceived():
            obs, info = super()._decide(info)
        info['n_tracks'] = len(self._tracked[0])
        return obs, info
