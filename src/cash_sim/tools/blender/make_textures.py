"""Cut tileable textures for build_scene.py out of the TEGR 2nd floor photos.

    python3 src/cash_sim/tools/blender/make_textures.py PHOTO_DIR OUT_DIR

PHOTO_DIR holds Ashlyn's 2026-12-05 photos (floor_texture.JPG, carpet_floor_texture.JPG,
accent_wall_texture1.JPG, learningzone3_facing-learningzone3_2.JPG). Each crop has its
lighting flattened (divided by a heavy blur, so the light streaks and vignetting go) and is
made seamless by cross-fading it with a half-period-shifted copy of itself, which only works
for textures without large structure (concrete speckle, carpet pile, the fine line wallpaper).
The egg-crate grille on the atrium side is regular, so it is drawn instead.

build_scene.py looks for these files in a textures/ folder next to SCENE.json.
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageOps

SIZE = 1024


def load(photo_dir, name):
    return ImageOps.exif_transpose(Image.open(Path(photo_dir) / f'{name}.JPG')).convert('RGB')


def crop_frac(im, x0, y0, x1, y1):
    w, h = im.size
    return im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))


def flatten(im, radius=60):
    """Divide out low-frequency lighting, keep the mean color."""
    a = np.asarray(im, dtype=np.float32)
    blur = np.asarray(im.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)
    out = a / np.maximum(blur, 1.0) * a.reshape(-1, 3).mean(axis=0)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def seamless(im):
    """Cross-fade with a copy rolled by half the size: edges come from the copy's middle."""
    a = np.asarray(im.resize((SIZE, SIZE), Image.LANCZOS), dtype=np.float32)
    b = np.roll(a, (SIZE // 2, SIZE // 2), axis=(0, 1))
    t = np.abs(np.linspace(-1, 1, SIZE))
    w = np.clip(1 - np.maximum(t[:, None], t[None, :]), 0, 1) ** 0.7  # 1 mid, 0 at edges
    w = np.clip(w * 2.0, 0, 1)[..., None]
    out = a * w + b * (1 - w)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def grille(cells=24, line=7, seam=12):
    """White egg-crate grille panel (one ~0.6 m panel per tile) over a dark void."""
    img = np.full((SIZE, SIZE, 3), 70, dtype=np.uint8)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    pitch = SIZE / cells
    # Cell interiors darken toward their middle (depth of the crate).
    fx, fy = (xx % pitch) / pitch, (yy % pitch) / pitch
    depth = 1 - 0.5 * (np.minimum(fx, 1 - fx) + np.minimum(fy, 1 - fy))
    img[:] = (40 + 60 * (1 - depth))[..., None].astype(np.uint8)
    lines = ((xx % pitch) < line) | ((yy % pitch) < line)
    img[lines] = (232, 233, 230)
    edge = (xx < seam) | (yy < seam)
    img[edge] = (215, 216, 214)
    return Image.fromarray(img)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    photos, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)

    # Polished concrete: left part of the shot, clear of the reflected light strip.
    floor = crop_frac(load(photos, 'floor_texture'), 0.02, 0.12, 0.52, 0.48)
    # The phone white-balanced it warm; the video reads light grey, so mostly desaturate.
    floor = seamless(flatten(floor))
    grey = floor.convert('L').convert('RGB')
    Image.blend(floor, grey, 0.7).point(lambda v: min(255, int(v * 1.08))).save(
        out / 'floor_concrete.jpg', quality=92)

    # Carpet tile (learning zones): one tile of the chevron pattern.
    carpet = crop_frac(load(photos, 'carpet_floor_texture'), 0.27, 0.19, 0.72, 0.50)
    flatten(carpet, 120).resize((SIZE, SIZE), Image.LANCZOS).save(out / 'carpet.jpg', quality=92)

    # Charcoal line-pattern wallcovering (door surrounds, accent walls).
    accent = crop_frac(load(photos, 'accent_wall_texture1'), 0.15, 0.25, 0.85, 0.75)
    seamless(flatten(accent, 80)).save(out / 'accent_wall.jpg', quality=92)

    # Triangle mosaic behind the Learning Zone 3 bar counter.
    mosaic = crop_frac(load(photos, 'learningzone3_facing-learningzone3_2'),
                       0.11, 0.29, 0.97, 0.505)
    mosaic.resize((2048, 572), Image.LANCZOS).save(out / 'mosaic.jpg', quality=92)

    # Navy geometric acoustic panel by Elevator 2 (one whole panel, not tiled).
    navy = crop_frac(load(photos, 'elevator2_facing-map_east_accent_wall'), 0.08, 0.04, 0.94, 0.96)
    navy.resize((900, 1100), Image.LANCZOS).save(out / 'navy_panel.jpg', quality=92)

    grille().save(out / 'grille.png')
    print('wrote', ', '.join(sorted(p.name for p in out.iterdir())))


if __name__ == '__main__':
    main()
