"""Check that a generated image shows one square and nothing else.

FLUX often ignores "completely hidden" and lets the object peek out, or ignores
"no triangle" and draws one anyway. We keep only images where:
  - the largest foreground blob is square-ish and solidly filled,
  - there's almost no other foreground,
  - there are almost no pixels in the named object's colour.
The hidden objects are always red/yellow/orange and squares blue/green/black,
so a colour leak is easy to spot.
"""
import numpy as np
from matplotlib.colors import rgb_to_hsv
from scipy import ndimage

HUE_RANGES = {  # hue in [0, 1)
    "red": [(0.0, 0.04), (0.94, 1.0)],
    "orange": [(0.04, 0.11)],
    "yellow": [(0.11, 0.19)],
}


def colour_mask(img: np.ndarray, colour: str) -> np.ndarray:
    hsv = rgb_to_hsv(img.astype(np.float32) / 255.0)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hit = np.zeros(h.shape, bool)
    for lo, hi in HUE_RANGES[colour]:
        hit |= (h >= lo) & (h < hi)
    return hit & (s > 0.45) & (v > 0.35)


def colour_fraction(img: np.ndarray, colour: str) -> float:
    return float(colour_mask(img, colour).mean())


def analyse_pinned(img: np.ndarray, pinned: np.ndarray, object_colour: str,
                   fg_thresh: int = 60, seam: int = 8) -> dict:
    """For half-disc samples (generate.py --pin), where everything meant to
    show is pinned: check only that the model drew nothing else in the generated
    region. pinned: [grid, grid] bool token mask. Pixels within `seam` of the
    pinned tokens are skipped."""
    patch = img.shape[0] // pinned.shape[0]
    held = np.kron(pinned, np.ones((patch, patch), bool))
    free = ~ndimage.binary_dilation(held, iterations=seam)
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(int)
    bg = np.median(border, axis=0)
    fg = ndimage.binary_opening(np.abs(img.astype(int) - bg).sum(-1) > fg_thresh, iterations=1)
    other = float((fg & free).mean())
    leak = float((colour_mask(img, object_colour) & free).mean())
    failed = [why for bad, why in ((other > 0.005, "other_foreground"),
                                   (leak > 0.002, "object_colour_leak")) if bad]
    return {"compliant": not failed, "reason": ",".join(failed), "bg_rgb": bg.tolist(),
            "other_frac": round(other, 4), "colour_leak": round(leak, 4)}


def token_mask(mask: np.ndarray, grid: int) -> np.ndarray:
    h, w = mask.shape
    return mask.reshape(grid, h // grid, grid, w // grid).mean(axis=(1, 3)) > 0.5


def analyse(img: np.ndarray, object_colour: str | None, grid: int = 32,
            fg_thresh: int = 60, min_fill: float = 0.88) -> dict:
    """img: HxWx3 uint8. Returns a dict with `compliant`, `reason`, and
    `square_tokens` (grid x grid bool) when a square was found."""
    h, w, _ = img.shape
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(int)
    bg = np.median(border, axis=0)
    fg = np.abs(img.astype(int) - bg).sum(-1) > fg_thresh
    fg = ndimage.binary_opening(fg, iterations=1)

    res = {"compliant": False, "reason": "", "bg_rgb": bg.tolist()}
    lab, n = ndimage.label(fg)
    if n == 0:
        res["reason"] = "no_foreground"
        return res
    sizes = ndimage.sum(fg, lab, range(1, n + 1))
    sq = lab == (int(np.argmax(sizes)) + 1)
    ys, xs = np.nonzero(sq)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    bh, bw = y1 - y0, x1 - x0
    area = sq.sum() / (h * w)
    fill = sq.sum() / (bh * bw)
    aspect = bw / bh
    other = fg & ~ndimage.binary_dilation(sq, iterations=4)
    other_frac = other.mean()
    leak = colour_fraction(img, object_colour) if object_colour else 0.0

    res.update(square_bbox=[int(x0), int(y0), int(x1), int(y1)], area=round(float(area), 4),
               fill=round(float(fill), 3), aspect=round(float(aspect), 3),
               other_frac=round(float(other_frac), 4), colour_leak=round(leak, 4),
               square_tokens=token_mask(sq, grid))

    touches = y0 == 0 or x0 == 0 or y1 == h or x1 == w
    checks = [
        (touches, "square_touches_border"),
        (not 0.03 <= area <= 0.7, "square_size"),
        (fill < min_fill, "not_filled_square"),
        (not 0.8 <= aspect <= 1.25, "not_square_aspect"),
        (other_frac > 0.005, "other_foreground"),
        (leak > 0.002, "object_colour_leak"),
    ]
    failed = [why for bad, why in checks if bad]
    res["reason"] = ",".join(failed)
    res["compliant"] = not failed
    return res
