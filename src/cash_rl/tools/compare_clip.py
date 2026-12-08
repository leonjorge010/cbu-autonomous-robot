"""Side-by-side top-down clip of compare_runs.py output (policy alone vs full system).

    python3 src/cash_rl/tools/compare_clip.py runs/video/compare.json out.mp4 \
        2:150:300:pair 28:360:520:pair 3:30:110:fail

Each SEED:FIRST_STEP:LAST_STEP:MODE is one segment; 'pair' stacks both drivers,
'fail' shows the full system alone. 20 fps of 0.1 s steps = 2x speed (mp4v).
"""
import json, sys
from pathlib import Path
import numpy as np, cv2, yaml
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
R = json.load(open(sys.argv[1])); out = sys.argv[2]
M = str(Path(__file__).resolve().parents[3] / 'maps/cbu_floor2')
m = yaml.safe_load(open(M + '.yaml')); occ = np.asarray(Image.open(M + '.pgm'))
H, W = occ.shape; res = m['resolution']; ox, oy = m['origin'][:2]
ext = [ox, ox + W * res, oy, oy + H * res]
bg = np.where(occ[..., None] == 254, [246, 244, 238], [30, 47, 79]).astype(np.uint8)
ANG = np.linspace(-np.pi, np.pi, 36, endpoint=False)
NAVY = '#14213A'; BEAM = '#D9532F'; GOLD = '#C9962B'
def foot(p):
    x, y, t = p; c, s = np.cos(t), np.sin(t)
    pts = np.array([[.25, .2], [.25, -.2], [-.25, -.2], [-.25, .2]])
    return pts @ np.array([[c, s], [-s, c]]) + [x, y]
def label(o):
    return {'success': 'REACHED THE DOOR', 'pedestrian_collision': 'HIT THE PERSON', 'collision': 'HIT A WALL', 'timeout': 'TIMED OUT'}[o]
def clip(panels, title, k0, k1, writer, hold=40):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor='#F6F4EE')
    fig.text(0.03, 0.95, title, fontsize=30, color=NAVY, weight='bold', va='top')
    axes = [fig.add_axes([0.03, 0.50 - i * 0.46, 0.94, 0.38]) for i in range(len(panels))]
    n = max(k1 - k0, 1)
    for k in list(range(k0, k1)) + [k1 - 1] * hold:
        for ax, (name, (o, fr)) in zip(axes, panels):
            ax.clear(); j = min(k, len(fr) - 1); f = fr[j]; x, y, t = f['robot']
            ax.imshow(bg, extent=ext, origin='upper', interpolation='nearest')
            ax.set_xlim(x - 9, x + 9); ax.set_ylim(y - 2.5, y + 2.5); ax.set_aspect('equal'); ax.axis('off')
            lx, ly = x + .05 * np.cos(t), y + .05 * np.sin(t)
            for a, r in zip(ANG, f['ranges']):
                r = min(r, 10); ax.plot([lx, lx + r * np.cos(t + a)], [ly, ly + r * np.sin(t + a)], color=BEAM, lw=1, alpha=.55)
            tr = np.array([g['robot'][:2] for g in fr[:j + 1]]); ax.plot(tr[:, 0], tr[:, 1], color='#3B82C4', lw=3)
            for p in f['pedestrians']:
                ax.add_patch(Circle(p, .25, color='#7C3AED', zorder=5))
            ax.add_patch(Polygon(foot(f['robot']), color=NAVY, zorder=6))
            ax.plot(*f['subgoal'], marker='x', color=GOLD, ms=14, mew=4, zorder=7)
            done = j == len(fr) - 1
            txt = name + ('   ·   ' + label(o) if done else '')
            col = (BEAM if o != 'success' else '#1F7A4D') if done else NAVY
            ax.set_title(txt, fontsize=26, color=col, loc='left', weight='bold')
        fig.canvas.draw(); img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    plt.close(fig)
w = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), 20, (1920, 1080))
for spec in sys.argv[3:]:
    seed, k0, k1, mode = spec.split(':'); r = R[seed]
    if mode == 'pair':
        clip([('PPO alone (baseline)', r['base']), ('Full system: passing rule + wait + body check', r['final'])],
             f'Same trip, same person, two drivers  (trip {seed})', int(k0), int(k1), w)
    else:
        clip([('Full system', r['final'])], f'Where it still fails  (trip {seed})', int(k0), int(k1), w)
w.release()
