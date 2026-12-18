#!/usr/bin/env python
"""Write the generated half of the project page into site/public/beyond-the-picture-plane.

    .venv/bin/python site/build.py

index.html, style.css, app.js and fonts/ are written by hand. This script
writes the rest from the research outputs, and only needs re-running when they
change:

  data.json    probe results, the 200 pinned pictures with their prompts and
               probe regions, and the first-light prompts
  img/         first-light images and PCA tiles, fal images
  microscope/  the Picture Plane Microscope for first-light (scripts/explore.py)
  og.jpg       1200x630 share image

Reads runs/first-light (gitignored), results/pin-all-200,
social/instagram-occluded-limbs/assets/fal and the cover in site/assets.
"""
import csv
import json
import shutil
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from btpp.layout import (BACKGROUND_RGB, OBJECT_RGB, SQUARE_RGB,   # noqa: E402
                         half_disc, half_disc_regions, square_box)
from btpp.prompts import seed_choices                             # noqa: E402

OUT = HERE / "public" / "beyond-the-picture-plane"
PIN = REPO / "results" / "pin-all-200"
FL = REPO / "runs" / "first-light"
FAL = REPO / "social" / "instagram-occluded-limbs" / "assets" / "fal"
FONT = OUT / "fonts" / "hanken-grotesk-latin-wght-normal.woff2"
COVER = HERE / "assets" / "pink-square-arm-loosetee-seed693207013.png"   # Krea 2 on fal, 4:3

GRID = 32
N_SEEDS = 200
BLOCKS = ["d02", "d09", "d18", "s05", "s18", "s37"]
FREE_STEPS = [0, 3, 10, 20, 27]
FREE_IDS = ["hidden_circle_00000", "hidden_circle_00001", "hidden_triangle_00000",
            "hidden_triangle_00001", "square_only_00000", "square_only_00001"]
PIN_CONDITIONS = ["hidden_circle", "absent_circle", "absent_behind_circle", "square_only",
                  "named_square", "half_hidden_circle", "semicircle", "half_disc_beside"]
# Below this accuracy a region is too close to chance (the shuffled controls reach
# 0.564) for the inside/outside ratio of d' to mean anything.
MIN_ACC_FOR_RATIO = 0.57

# fal source file -> served name
FAL_IMAGES = {
    "2026-12-16_1739_flux-3.1-image_fast_2.jpg": "arm",
    "2026-12-13_2043_flux_dev_4.jpg": "sticker-flux-dev-1",
    "2026-12-13_2046_flux_dev_2.jpg": "sticker-flux-dev-2",
    "2026-12-13_2053_flux-3-image_1.jpg": "sticker-flux-3-image",
    "2026-12-13_2053_flux_krea_1.jpg": "sticker-flux-krea",
    "2026-12-13_2046_flux-2-klein_9b_base_2.png": "sticker-flux-2-klein-1",
    "2026-12-13_2046_flux-2-klein_9b_base_3.png": "sticker-flux-2-klein-2",
    "2026-12-13_2043_nano-banana-3_1.png": "sticker-nano-banana-3",
    "2026-12-13_2043_ideogram_v4.6_1.png": "sticker-ideogram-v4.6",
}


def hexcolour(rgb):
    return "#%02x%02x%02x" % tuple(rgb)


def mask_hex(m):
    """[32, 32] bool -> 256 hex chars, row-major, most significant bit first."""
    return np.packbits(m.ravel().astype(np.uint8)).tobytes().hex()


def dprime(acc):
    return 2 * NormalDist().inv_cdf(acc)


def probes():
    rows = list(csv.DictReader(open(PIN / "probe_results.csv")))
    steps = sorted({int(r["step"]) for r in rows})
    by = {(r["comparison"], r["block"], int(r["step"]), r["region"]): r for r in rows}
    out = {}
    for comp in dict.fromkeys(r["comparison"] for r in rows):
        regions = list(dict.fromkeys(r["region"] for r in rows if r["comparison"] == comp))
        cells = []
        for b in BLOCKS:
            row = []
            for s in steps:
                a, o = (by[(comp, b, s, reg)] for reg in regions)
                acc = [float(a["token_acc"]), float(o["token_acc"])]
                ratio = (dprime(acc[0]) / dprime(acc[1])
                         if min(acc) >= MIN_ACC_FOR_RATIO else None)
                row.append([round(acc[0], 4), round(acc[1], 4),
                            round(float(a["token_acc_shuffled"]), 4),
                            round(float(o["token_acc_shuffled"]), 4),
                            None if ratio is None else round(ratio, 3)])
            cells.append(row)
        out[comp] = {"regions": regions, "n_samples": int(rows[0]["n_samples"]), "cells": cells}
    return steps, out


def pinned():
    meta = [json.loads(l) for l in open(PIN / "meta.jsonl")]
    prompts = {c: [None] * N_SEEDS for c in PIN_CONDITIONS}
    boxes = {}
    for m in meta:
        prompts[m["condition"]][m["seed"]] = m["prompt"]
        boxes[m["seed"]] = m["square_box"]
    seeds = []
    for seed in range(N_SEEDS):
        c = seed_choices(seed)
        box = square_box(seed, GRID)
        assert box == boxes[seed], f"seed {seed}: layout differs from the run's meta.jsonl"
        disc = half_disc(seed, box, GRID)
        reg = half_disc_regions(disc, box, GRID)
        seeds.append({"bg": hexcolour(BACKGROUND_RGB[c["bg"]]), "sq": hexcolour(SQUARE_RGB[c["sq"]]),
                      "oc": hexcolour(OBJECT_RGB[c["oc"]]), "box": box,
                      "disc": [disc["cx"], disc["cy"], disc["r"]],
                      "hidden": mask_hex(reg["hidden"]), "flank": mask_hex(reg["flank"])})
    assert all(p for ps in prompts.values() for p in ps), "missing prompts"
    return seeds, prompts


def free_runs():
    meta = {m["id"]: m for m in map(json.loads, open(FL / "meta.jsonl"))}
    img = OUT / "img"
    (img / "free").mkdir(parents=True, exist_ok=True)
    for sid in FREE_IDS:
        Image.open(FL / "images" / f"{sid}.png").convert("RGB").save(
            img / "free" / f"{sid}.webp", quality=85)
        (img / "pca" / sid).mkdir(parents=True, exist_ok=True)
        for b in BLOCKS:
            for s in FREE_STEPS:
                key = f"{b}_t{s:02d}"
                tile = Image.open(FL / "microscope" / "maps" / key / f"{sid}_pca.png").convert("RGB")
                # the maps are the 32x32 token grid drawn 8x; NEAREST keeps each token's centre
                tile.resize((GRID, GRID), Image.NEAREST).save(img / "pca" / sid / f"{key}.png",
                                                              optimize=True)
    return [{"id": sid, "condition": meta[sid]["condition"], "seed": meta[sid]["seed"],
             "prompt": meta[sid]["prompt"]} for sid in FREE_IDS]


def fal_images():
    (OUT / "img" / "fal").mkdir(parents=True, exist_ok=True)
    for src, name in FAL_IMAGES.items():
        im = Image.open(FAL / src).convert("RGB")
        side = 1200 if name == "arm" else 720
        im.resize((side, side), Image.LANCZOS).save(OUT / "img" / "fal" / f"{name}.webp",
                                                     quality=82)
    Image.open(COVER).convert("RGB").resize((1200, 900), Image.LANCZOS).save(
        OUT / "img" / "fal" / "cover.webp", quality=85)


def microscope():
    src, dst = FL / "microscope", OUT / "microscope"
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir()
    for f in ("index.html", "manifest.js"):
        shutil.copy(src / f, dst / f)
    for d in ("data", "images"):   # maps/ is for slides, the viewer doesn't load it
        shutil.copytree(src / d, dst / d)


def font(size, weight):
    f = ImageFont.truetype(str(FONT), size)
    f.set_variation_by_axes([weight])
    return f


def og_image():
    """Share card: headline left, the cover's arm and square right. Black on white."""
    W, H, M = 1200, 630, 56
    im = Image.new("RGB", (W, H), "white")
    cover = Image.open(COVER).convert("RGB")
    crop = cover.crop((100, 0, 1470, cover.height))             # upper arm, square, hand
    crop = crop.resize((round(crop.width * H / crop.height), H), Image.LANCZOS)
    im.paste(crop, (W - crop.width, 0))
    d = ImageDraw.Draw(im)
    tw = W - crop.width - M - 24                                 # text column width
    eb = font(19, 800)
    d.text((M, M), "PLAYSTATE  ·  RESEARCH", font=eb, fill="black")
    d.rectangle([M, M + 34, M + tw, M + 36], fill="black")
    hf = font(54, 900)
    y, line = M + 70, ""
    words = "Do diffusion models dream of occluded limbs?".split()
    lines = []
    for w in words:
        trial = f"{line} {w}".strip()
        if hf.getlength(trial) <= tw or not line:
            line = trial
        else:
            lines.append(line)
            line = w
    lines.append(line)
    for ln in lines:
        d.text((M, y), ln, font=hf, fill="black")
        y += 58
    mf = font(30, 800)
    label = "Beyond the picture plane"
    x0, y0 = M, H - M - 44
    d.rectangle([x0, y0, x0 + mf.getlength(label) + 20, y0 + 44], fill="black")
    d.text((x0 + 10, y0 + 4), label, font=mf, fill="white")
    im.save(OUT / "og.jpg", quality=88)


def main():
    probe_steps, probe_data = probes()
    seeds, prompts = pinned()
    free = free_runs()
    fal_images()
    microscope()
    og_image()
    data = {"blocks": BLOCKS, "probe_steps": probe_steps, "probes": probe_data,
            "min_acc_for_ratio": MIN_ACC_FOR_RATIO, "seeds": seeds, "prompts": prompts,
            "free_steps": FREE_STEPS, "free": free}
    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"wrote {OUT.relative_to(REPO)} ({total / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
