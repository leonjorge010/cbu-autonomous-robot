"""Play recorded escort runs (pick_runs.py output) in 2D, to choose the video's run.

    cd ~/ros2_ws_tracks
    PYTHONPATH=src/cash_rl python3 src/cash_rl/tools/view_runs.py \
        ~/ros2_ws/runs/video/candidates/p8 --top 6

Arguments are run JSONs (seed_NNN.json, export_trajectory.py runs) or folders of
them; with a folder, --top N keeps its N best by pick_runs' rank and --seeds keeps
those seeds. Left: the whole floor. Right: a close-up that follows the robot, with
each person's walking direction (arrow) and the person of the current avoidance
ringed. Bottom: the run's timeline, avoidances of a walking person in green (the
robot stepped aside) or orange (it only waited); click it to jump.

Keys: space pause | n / p next / previous run | e / E next / previous avoidance |
left / right -5 s / +5 s | up / down faster / slower | r restart | q quit.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pick_runs import DT, score  # noqa: E402

CLOSE_UP = 5.0  # m either side of the robot


def load_runs(paths, top, seeds, min_lane):
    runs = []
    for p in map(Path, paths):
        files = sorted(p.glob('seed_*.json')) if p.is_dir() else [p]
        found = []
        for f in files:
            data = json.loads(f.read_text())
            if seeds and data.get('seed') not in seeds:
                continue
            events, overlap, closest = score(data['frames'], min_lane)
            show = [e for e in events if e['showcase']]
            rank = sum(1.0 if e['stepped'] else 0.5 for e in show) - 0.5 * overlap
            found.append({'name': f'{p.name}/{f.stem}' if p.is_dir() else f.stem,
                          'data': data, 'events': events, 'show': show,
                          'overlap': overlap, 'closest': closest, 'rank': rank})
        found.sort(key=lambda r: -r['rank'])
        runs += found[:top] if p.is_dir() and top else found
    return runs


def describe(r):
    peds = len(r['data']['frames'][0]['pedestrians'])
    lines = [f"{r['name']}: {peds} people, {len(r['data']['frames']) * DT:.0f} s, "
             f"{len(r['show'])} avoidances of walking people, overlap {r['overlap']:.1f} s, "
             f"closest {r['closest']:.2f} m"]
    for e in r['show']:
        lines.append(f"  {e['time']:5.1f} s  {e['kind']:9s} person {e['pedestrian']}  "
                     f"gap {e['gap']:.2f} m  "
                     + (f"stepped {e['lane']:+.1f} m" if e['stepped'] else 'no step')
                     + ('  waited' if e['waited'] else ''))
    return '\n'.join(lines)


class Viewer:

    def __init__(self, runs, occupancy_map, speed):
        import matplotlib.pyplot as plt
        from matplotlib.collections import EllipseCollection
        from matplotlib.patches import Circle, Polygon

        self.plt, self.runs, self.speed = plt, runs, speed
        self.index, self.k, self.paused = 0, 0.0, False
        m = occupancy_map
        extent = [m.origin[0], m.origin[0] + m.width * m.resolution,
                  m.origin[1], m.origin[1] + m.height * m.resolution]
        self.fig = plt.figure(figsize=(15, 8.5))
        grid = self.fig.add_gridspec(2, 2, height_ratios=[12, 1], width_ratios=[1, 1.15])
        self.ax0 = self.fig.add_subplot(grid[0, 0])
        self.ax1 = self.fig.add_subplot(grid[0, 1])
        self.tl = self.fig.add_subplot(grid[1, :])
        self.bodies, self.discs, self.trails = [], [], []
        for ax in (self.ax0, self.ax1):
            ax.imshow(m.pixels, cmap='gray', origin='lower', vmin=0, vmax=255, extent=extent)
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
            self.trails.append(ax.plot([], [], color='tab:blue', lw=1.2)[0])
            self.bodies.append(ax.add_patch(Polygon(np.zeros((4, 2)), closed=True,
                                                    fc='tab:blue', ec='navy', zorder=4)))
            self.discs.append(ax.add_collection(EllipseCollection(
                0.5, 0.5, 0.0, units='xy', offsets=np.zeros((0, 2)),
                offset_transform=ax.transData, facecolors='tab:purple',
                edgecolors='indigo', zorder=3)))
        self.ax0.set_xlim(extent[0], extent[1])
        self.ax0.set_ylim(extent[2], extent[3])
        self.route, = self.ax0.plot([], [], color='tab:blue', lw=0.6, alpha=0.3)
        self.arrows = None
        self.labels = []
        self.ring = self.ax1.add_patch(Circle((0, 0), 0.5, fill=False, ec='tab:green',
                                              lw=2.5, zorder=6, visible=False))
        self.sub, = self.ax1.plot([], [], 'x', color='darkorange', ms=9, mew=2, zorder=6)
        self.clock = self.ax1.text(0.02, 0.97, '', transform=self.ax1.transAxes, va='top',
                                   fontsize=11, family='monospace', zorder=7,
                                   bbox={'fc': 'white', 'alpha': 0.85})
        self.cursor = None
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.04, hspace=0.12,
                                 wspace=0.02)
        self.load(0)

    def load(self, index):
        self.index = index % len(self.runs)
        r = self.runs[self.index]
        frames = r['data']['frames']
        self.robot = np.array([f['robot'] for f in frames])
        self.peds = np.array([f['pedestrians'] for f in frames])
        self.vel = np.gradient(self.peds, DT, axis=0)
        self.k = 0.0
        self.route.set_data(self.robot[:, 0], self.robot[:, 1])
        for t in self.labels:
            t.remove()
        if self.arrows is not None:
            self.arrows.remove()
        n = self.peds.shape[1]  # a quiver's arrow count is fixed when it is made
        self.arrows = self.ax1.quiver(np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
                                      color='indigo', angles='xy', scale_units='xy',
                                      scale=1.5, width=0.004, zorder=5)
        self.labels = [self.ax1.text(0, 0, str(i), fontsize=8, color='indigo', zorder=7,
                                     clip_on=True) for i in range(self.peds.shape[1])]
        self.fig.suptitle(f"[{self.index + 1}/{len(self.runs)}] {r['name']}   "
                          f"{len(r['show'])} avoidances of walking people   "
                          f"overlap {r['overlap']:.1f} s   (keys: space n p e E "
                          f"← → ↑ ↓ r q)", fontsize=11)
        tl = self.tl
        tl.clear()
        end = len(frames) * DT
        tl.set_xlim(0, end)
        tl.set_ylim(0, 1)
        tl.set_yticks([])
        for e in r['events']:
            color = ('tab:green' if e['showcase'] and e['stepped'] else
                     'tab:orange' if e['showcase'] else '0.8')
            tl.axvspan(e['time'], e['time'] + max(e['length'], 0.5), color=color, alpha=0.8)
            if e['showcase']:
                tl.text(e['time'], 0.5, f" {e['kind']} #{e['pedestrian']}", fontsize=8,
                        va='center')
        self.cursor = tl.axvline(0, color='k', lw=1.5)
        print('\n' + describe(r), flush=True)

    def current_event(self, t):
        for e in self.runs[self.index]['show']:
            if e['time'] - 1.0 <= t <= e['time'] + e['length'] + 1.0:
                return e
        return None

    def draw(self):
        k = int(self.k)
        x, y, yaw = self.robot[k]
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        corners = np.array([[0.25, 0.2], [0.25, -0.2], [-0.25, -0.2], [-0.25, 0.2]])
        for body, disc, trail in zip(self.bodies, self.discs, self.trails):
            body.set_xy(corners @ rot.T + (x, y))
            disc.set_offsets(self.peds[k])
            trail.set_data(self.robot[:k + 1, 0], self.robot[:k + 1, 1])
        self.arrows.set_offsets(self.peds[k])
        self.arrows.set_UVC(self.vel[k, :, 0], self.vel[k, :, 1])
        for i, t in enumerate(self.labels):
            t.set_position(self.peds[k, i] + 0.3)
        self.ax1.set_xlim(x - CLOSE_UP, x + CLOSE_UP)
        self.ax1.set_ylim(y - CLOSE_UP, y + CLOSE_UP)
        frame = self.runs[self.index]['data']['frames'][k]
        self.sub.set_data([frame['subgoal'][0]], [frame['subgoal'][1]])
        t = k * DT
        e = self.current_event(t)
        self.ring.set_visible(e is not None)
        if e is not None:
            self.ring.center = self.peds[k, e['pedestrian']]
            self.ring.set_edgecolor('tab:green' if e['stepped'] else 'tab:orange')
        gap = np.hypot(*(self.peds[k] - self.robot[k, :2]).T).min()
        self.clock.set_text(f"t {t:5.1f} s  x{self.speed:g}{'  PAUSED' if self.paused else ''}\n"
                            f"lane {frame.get('lane', 0.0):+.1f} m"
                            f"{'  WAIT' if frame['wait'] else ''}\n"
                            f"nearest person {gap:.2f} m"
                            + (f"\n{e['kind']} #{e['pedestrian']}" if e else ''))
        self.cursor.set_xdata([t, t])

    def seek(self, t):
        self.k = float(np.clip(t / DT, 0, len(self.robot) - 1))

    def on_key(self, event):
        t = self.k * DT
        show = self.runs[self.index]['show']
        if event.key == ' ':
            self.paused = not self.paused
        elif event.key == 'n':
            self.load(self.index + 1)
        elif event.key == 'p':
            self.load(self.index - 1)
        elif event.key == 'e':
            nxt = [e['time'] for e in show if e['time'] - 2.0 > t + 0.1]
            if nxt:
                self.seek(nxt[0] - 2.0)
        elif event.key == 'E':
            prev = [e['time'] for e in show if e['time'] - 2.0 < t - 0.5]
            if prev:
                self.seek(prev[-1] - 2.0)
        elif event.key == 'right':
            self.seek(t + 5)
        elif event.key == 'left':
            self.seek(t - 5)
        elif event.key == 'up':
            self.speed = min(self.speed * 2, 16)
        elif event.key == 'down':
            self.speed = max(self.speed / 2, 0.25)
        elif event.key == 'r':
            self.seek(0)
        elif event.key == 'q':
            self.plt.close(self.fig)

    def on_click(self, event):
        if event.inaxes is self.tl and event.xdata is not None:
            self.seek(event.xdata)

    def run(self):
        from matplotlib.animation import FuncAnimation
        interval = 50  # ms per redraw

        def tick(_):
            if not self.paused:
                self.k += self.speed * interval / 1000 / DT
                if self.k >= len(self.robot) - 1:
                    self.k = len(self.robot) - 1
                    self.paused = True
            self.draw()
        self.anim = FuncAnimation(self.fig, tick, interval=interval, cache_frame_data=False)
        self.plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', help='run JSONs or folders of seed_NNN.json')
    parser.add_argument('--top', type=int, default=6,
                        help="per folder, the best N by pick_runs' rank (0: all)")
    parser.add_argument('--seeds', type=int, nargs='*', help='only these seeds')
    parser.add_argument('--speed', type=float, default=2.0, help='playback speed (x real time)')
    parser.add_argument('--min-lane', type=float, default=0.4)
    args = parser.parse_args()

    runs = load_runs(args.runs, args.top, set(args.seeds or []), args.min_lane)
    if not runs:
        sys.exit('no runs found')
    from cash_rl.occupancy_map import OccupancyMap, resolve_map_yaml
    Viewer(runs, OccupancyMap(resolve_map_yaml(runs[0]['data'].get('map', 'cbu_floor2'))),
           args.speed).run()


if __name__ == '__main__':
    main()
