"""Pinned layouts for `generate.py --pin`.

FLUX.1 draws the object it is told to hide, so free generation almost never
yields a hidden_* image that shows the square alone. With --pin the model
doesn't get to draw the picture: generation runs through FluxInpaintPipeline,
and after every denoising step the pinned tokens are reset to the reference
picture noised to the next step's level. With --pin all that's every token, so
nothing is generated. With --pin square only the square (and half disc) is held
and the rest is generated from pure noise; FLUX then tends to draw a whole
second scene around the pinned square.

The layout depends only on the seed, so every condition of a seed gets the same
square in the same place, and the square's token mask is exact. Position and
size vary between seeds, so "inside the square" doesn't always mean "the middle
of the image".

Half-disc conditions (half_hidden_circle, semicircle) also pin a circle centred
on one edge of the square, drawn behind it, so exactly half shows. Both
conditions get identical pixels; only the prompt says whether the rest of the
circle is behind the square.
"""
import random

import numpy as np
from PIL import Image

PATCH = 16  # pixels per image token side: 8x VAE downsampling, then 2x2 patches

SQUARE_RGB = {"blue": (40, 90, 200), "green": (45, 150, 75), "black": (25, 25, 25)}
BACKGROUND_RGB = {"plain white background": (255, 255, 255),
                  "plain light grey background": (225, 225, 225)}
OBJECT_RGB = {"red": (215, 40, 40), "orange": (240, 130, 30), "yellow": (245, 200, 40)}
EDGES = ("top", "bottom", "left", "right")


def square_box(seed: int, grid: int, min_frac=0.3, max_frac=0.5, margin=2) -> list[int]:
    """[row0, col0, row1, col1] in tokens, end-exclusive. Depends only on seed and grid."""
    r = random.Random(f"square-layout:{seed}")  # own stream, so seed_choices() is unchanged
    side = r.randint(round(min_frac * grid), round(max_frac * grid))
    r0 = r.randint(margin, grid - margin - side)
    c0 = r.randint(margin, grid - margin - side)
    return [r0, c0, r0 + side, c0 + side]


def box_mask(box, grid: int) -> np.ndarray:
    """[grid, grid] bool, True on the square's tokens."""
    m = np.zeros((grid, grid), bool)
    r0, c0, r1, c1 = box
    m[r0:r1, c0:c1] = True
    return m


def half_disc(seed: int, box, grid: int, min_frac=0.2, max_frac=0.3, margin_px=16) -> dict:
    """A circle centred on one edge of the square, in pixels: {"edge", "cx", "cy", "r"}.
    The radius is 20-30% of the square's side. At least half a radius of square is
    left beside each end of the hidden half (the flank, see half_disc_regions), and
    there is room outside the square for the visible half. Depends only on seed and box."""
    rnd = random.Random(f"half-disc:{seed}")
    top, left, bottom, right = (v * PATCH for v in box)
    side, size = bottom - top, grid * PATCH
    r = rnd.uniform(min_frac, max_frac) * side
    room = {"top": top, "bottom": size - bottom, "left": left, "right": size - right}
    edge = rnd.choice([e for e in EDGES if room[e] >= r + margin_px])
    p = rnd.uniform(1.5 * r, side - 1.5 * r)   # centre's position along the edge
    if edge in ("top", "bottom"):
        cx, cy = left + p, top if edge == "top" else bottom
    else:
        cx, cy = left if edge == "left" else right, top + p
    return {"edge": edge, "cx": round(cx, 2), "cy": round(cy, 2), "r": round(r, 2)}


def disc_coverage(disc, size: int, ss: int = 4) -> np.ndarray:
    """[size, size] fraction of each pixel inside the circle (ss x ss supersampling)."""
    o = (np.arange(ss) + 0.5) / ss
    c = (np.arange(size)[:, None] + o).ravel()
    inside = ((c[:, None] - disc["cy"]) ** 2 + (c[None, :] - disc["cx"]) ** 2) <= disc["r"] ** 2
    return inside.reshape(size, ss, size, ss).mean(axis=(1, 3))


def _token_blocks(px: np.ndarray, grid: int) -> np.ndarray:
    return px.reshape(grid, PATCH, grid, PATCH).transpose(0, 2, 1, 3).reshape(grid, grid, -1)


def pinned_mask(box, grid: int, disc=None) -> np.ndarray:
    """[grid, grid] bool: the tokens held fixed. The square, plus, for a half disc,
    every token its visible half touches."""
    m = box_mask(box, grid)
    if disc is not None:
        m |= _token_blocks(disc_coverage(disc, grid * PATCH), grid).max(-1) > 0
    return m


def reference(box, square_colour: str, background: str, grid: int, disc=None,
              object_colour: str | None = None, pin_all: bool = False):
    """(image, mask_image) for FluxInpaintPipeline. The mask is black on the pinned
    tokens (kept) and white elsewhere (generated). Its edges fall on token
    boundaries, so the pinned tokens are exactly pinned_mask(box, grid, disc); with
    pin_all the mask is black everywhere and nothing is generated."""
    tok = np.ones((PATCH, PATCH), bool)
    sq = np.kron(box_mask(box, grid), tok)
    img = np.empty(sq.shape + (3,), float)
    img[:] = BACKGROUND_RGB[background]
    if disc is not None:   # drawn first, so the square covers its hidden half
        a = disc_coverage(disc, sq.shape[0])[..., None]
        img = img * (1 - a) + np.array(OBJECT_RGB[object_colour], float) * a
    img[sq] = SQUARE_RGB[square_colour]
    held = np.ones_like(sq) if pin_all else np.kron(pinned_mask(box, grid, disc), tok)
    return (Image.fromarray(img.round().astype(np.uint8)),
            Image.fromarray(np.where(held, 0, 255).astype(np.uint8)))


def half_disc_regions(disc, box, grid: int) -> dict:
    """Token regions behind the square for the completion test, all [grid, grid]:
      hidden  tokens at least half covered by the hidden half of the circle
      flank   square tokens the circle doesn't touch at all
      dist    distance in tokens from each token's centre to the visible half
              (inf outside the square)
      border  distance in tokens from each token's centre to the square's nearest
              edge (inf outside the square)
    Compare hidden with flank only at matched dist and border. Tokens next to the
    visible half can differ between the two prompts just because they're next to
    it, and tokens near the square's edges differ less than those deep inside it,
    wherever the implied circle is."""
    sq = box_mask(box, grid)
    cov = _token_blocks(disc_coverage(disc, grid * PATCH), grid).mean(-1)
    c = (np.arange(grid) + 0.5) * PATCH
    y, x = np.meshgrid(c, c, indexing="ij")
    e, r = disc["edge"], disc["r"]
    u = x - disc["cx"] if e in ("top", "bottom") else y - disc["cy"]   # along the edge
    v = {"top": y - disc["cy"], "bottom": disc["cy"] - y,             # depth into the square
         "left": x - disc["cx"], "right": disc["cx"] - x}[e]
    # nearest point of the visible half: straight up through its flat side if
    # that's within reach, else the nearer end of the flat side
    d = np.where(np.abs(u) <= r, v, np.hypot(np.abs(u) - r, v)) / PATCH
    r0, c0, r1, c1 = box
    i, j = np.meshgrid(np.arange(grid) + 0.5, np.arange(grid) + 0.5, indexing="ij")
    border = np.minimum.reduce([i - r0, r1 - i, j - c0, c1 - j])
    return {"hidden": sq & (cov >= 0.5), "flank": sq & (cov == 0),
            "dist": np.where(sq, d, np.inf), "border": np.where(sq, border, np.inf)}
