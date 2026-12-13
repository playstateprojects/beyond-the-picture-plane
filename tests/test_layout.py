"""Checks for the pinned-square layout (generate.py --pin). No model, no GPU.

    python tests/test_layout.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from btpp.layout import (BACKGROUND_RGB, OBJECT_RGB, SQUARE_RGB, box_mask,       # noqa: E402
                         disc_coverage, half_disc, half_disc_regions, pinned_mask,
                         reference, square_box)
from btpp.prompts import BACKGROUNDS, OBJECT_COLOURS, SQUARE_COLOURS, make_sample  # noqa: E402

GRID = 32


def test_box():
    boxes = [square_box(seed, GRID) for seed in range(200)]
    assert square_box(7, GRID) == square_box(7, GRID), "layout must depend only on the seed"
    for r0, c0, r1, c1 in boxes:
        assert r1 - r0 == c1 - c0, "not square"
        assert 10 <= r1 - r0 <= 16, r1 - r0
        assert min(r0, c0) >= 2 and max(r1, c1) <= GRID - 2, "too close to the border"
    centres = {((r0 + r1) // 2, (c0 + c1) // 2) for r0, c0, r1, c1 in boxes}
    assert len(centres) > 50, "layouts should vary between seeds"
    print("box ok")


def test_reference():
    assert set(SQUARE_COLOURS) <= set(SQUARE_RGB), "a square colour has no RGB"
    assert set(OBJECT_COLOURS) <= set(OBJECT_RGB), "an object colour has no RGB"
    assert set(BACKGROUNDS) <= set(BACKGROUND_RGB), "a background has no RGB"
    for seed in range(20):
        s = make_sample("hidden_triangle", seed)
        box = square_box(seed, GRID)
        img, mask_img = reference(box, s.square_colour, s.background, GRID)
        img, mask = np.asarray(img), np.asarray(mask_img)
        assert img.shape == (512, 512, 3) and mask.shape == (512, 512)
        # what FluxInpaintPipeline does: nearest resize to the 64x64 latent, binarize,
        # pack 2x2 latent pixels per token. Each token must be wholly kept or generated.
        latent = mask[::8, ::8] >= 128
        packed = latent.reshape(GRID, 2, GRID, 2).transpose(0, 2, 1, 3).reshape(GRID, GRID, 4)
        assert (packed.all(-1) | ~packed.any(-1)).all(), "a token is half pinned"
        assert (~packed[..., 0] == box_mask(box, GRID)).all(), "pinned tokens != box"
        px = np.kron(box_mask(box, GRID), np.ones((16, 16), bool))
        assert (img[px] == SQUARE_RGB[s.square_colour]).all()
        assert (img[~px] == BACKGROUND_RGB[s.background]).all()
    print("reference ok")


def test_half_disc():
    for seed in range(300):
        box = square_box(seed, GRID)
        d = half_disc(seed, box, GRID)
        assert d == half_disc(seed, box, GRID)
        top, left, bottom, right = (v * 16 for v in box)
        r, side = d["r"], bottom - top
        along = d["cx"] - left if d["edge"] in ("top", "bottom") else d["cy"] - top
        assert 1.5 * r - 0.01 <= along <= side - 1.5 * r + 0.01, "no flank beside the hidden half"
        assert r < side, "hidden half deeper than the square"
        out = {"top": top - r, "bottom": 512 - bottom - r, "left": left - r, "right": 512 - right - r}
        assert out[d["edge"]] >= 16 - 0.01, "visible half too close to the image border"

        s = make_sample("half_hidden_circle", seed)
        img, mask_img = reference(box, s.square_colour, s.background, GRID, d, s.object_colour)
        for other in ("semicircle", "half_disc_beside"):
            img2, mask2 = reference(box, s.square_colour, s.background, GRID, d,
                                    make_sample(other, seed).object_colour)
            assert (np.asarray(img) == np.asarray(img2)).all() and \
                (np.asarray(mask_img) == np.asarray(mask2)).all(), \
                "all half-disc conditions must get identical pictures"
        _, all_held = reference(box, s.square_colour, s.background, GRID, d, s.object_colour,
                                pin_all=True)
        assert (np.asarray(all_held) == 0).all(), "--pin all must hold every pixel"
        if seed >= 15:
            continue   # pixel checks below are slower
        img, held = np.asarray(img), np.asarray(mask_img) < 128
        cov = disc_coverage(d, 512)
        sq = np.kron(box_mask(box, GRID), np.ones((16, 16), bool))
        assert (held[(cov > 0) | sq]).all(), "a pixel of the square or the half disc isn't pinned"
        assert (pinned_mask(box, GRID, d) == held[::16, ::16]).all(), "mask image != pinned_mask"
        visible = (cov > 0.99) & ~sq
        assert (img[visible] == OBJECT_RGB[s.object_colour]).all()
        assert visible.sum() > 0.45 * np.pi * r * r, "about half the disc should show"

        reg = half_disc_regions(d, box, GRID)
        assert reg["hidden"].any() and reg["flank"].any()
        assert not (reg["hidden"] & reg["flank"]).any()
        assert not ((reg["hidden"] | reg["flank"]) & ~box_mask(box, GRID)).any()
        # closed-form distance vs brute force over the visible pixels
        ys, xs = np.nonzero((cov > 0.5) & ~sq)
        c = (np.arange(GRID) + 0.5) * 16
        for i, j in zip(*np.nonzero(box_mask(box, GRID))):
            brute = np.sqrt((ys + 0.5 - c[i]) ** 2 + (xs + 0.5 - c[j]) ** 2).min() / 16
            assert abs(brute - reg["dist"][i, j]) < 0.1, (seed, i, j, brute, reg["dist"][i, j])
    print("half disc ok")


def test_explore_uses_box():
    from explore import image_checks
    box = square_box(5, GRID)
    s = {"id": "hidden_circle_00005", "square_box": box, "object_colour": None}
    square, _ = image_checks(Path("/nonexistent"), s, GRID, filt={})
    assert square["reliable"] and square["source"] == "pinned layout"
    assert (square["mask"] == box_mask(box, GRID)).all()
    print("explore ok")


if __name__ == "__main__":
    test_box()
    test_reference()
    test_half_disc()
    test_explore_uses_box()
