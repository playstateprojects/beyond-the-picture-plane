"""Picture Plane Microscope: precompute a portable activation viewer for one run.

    python scripts/explore.py --run runs/first-light
    open runs/first-light/microscope/index.html

Reads    <run>/config.json, meta.jsonl, images/<id>.png, acts/<id>.pt
         and, if scripts/filter.py has been run, filter.jsonl and masks/<id>.npy
Writes   <run>/microscope/
           index.html        the viewer (a copy of viewer/index.html)
           manifest.json     run info, prompts, square masks, colour scales, PCA
                             explained variance and every summary number shown
           manifest.js       the same manifest as a script, so the page works when
                             opened straight from disk (file://), with no server
           data/<key>.js     per-token numbers for one capture point (float32,
                             base64); read_chunk() turns one back into numpy
           maps/<key>/*.png  each map rendered at its shared colour scale
           images/<id>.png   the final generated images

A key is one capture point: d09_t10 is double-stream block 9 at denoising step 10.
For each key this computes:
  - one 3-component PCA fitted on the tokens of every selected sample and applied
    to each of them, so a colour means the same direction in every panel (FLUX's
    rare huge-norm tokens are left out of the fit; see --pca-outlier-factor);
  - each token's activation norm;
  - for each pair of conditions sharing a seed, per-token L2 and cosine distance,
    their means, and the inside/outside-square ratio where both final images
    have a reliable square mask.
Needs only torch, numpy and pillow (requirements-local.txt): no model, no GPU.
"""
import argparse, base64, json, math, re, shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
KEY_RE = re.compile(r"^([ds]\d+)_t(\d+)$")
PATCH = 16   # pixels per token side: 8x VAE downsampling, then 2x2 patches

# Colour ramps, low -> high. The viewer reads them from the manifest, so PNGs and
# the page always agree. Blue is the documented one-hue ramp; the orange "heat"
# ramp was derived in OKLCH with lightness rising monotonically (0.22 -> 0.94).
NORM_RAMP = ["#0e3d7e", "#0f4a96", "#1757ac", "#1b64be", "#2370cd", "#257de0", "#338ced",
             "#519ced", "#6aabf1", "#84b9f3", "#9dc8f7", "#b6d5f8", "#cce3fd"]
DIFF_RAMP = ["#251712", "#531d02", "#743103", "#944803", "#b4620c", "#d57d09", "#ec9e3d",
             "#f7c482", "#f5ead9"]

# Square detection without scipy. Hues are PIL HSV (0-255 = 0-360 degrees).
SQUARE_HUES = {"blue": (125, 185), "green": (50, 125)}
OBJECT_HUES = {"red": [(0, 11), (240, 256)], "orange": [(11, 28)], "yellow": [(28, 49)]}
LEAK_THRESHOLD = 0.002   # same as btpp/compliance.py
# filter.py failure reasons that mean its square mask itself is untrustworthy
BAD_SQUARE = {"no_foreground", "square_touches_border", "square_size",
              "not_filled_square", "not_square_aspect"}


# ---------------------------------------------------------------- loading

def read_jsonl(path):
    rows = []
    if path.exists():
        for line in open(path):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass   # truncated last line after a preemption
    return rows


def load_acts(path):
    """{key: [tokens, dims] tensor}, memory-mapped so only what we touch is read."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:   # pre-zipfile format can't be memory-mapped
        return torch.load(path, map_location="cpu", weights_only=True)


def infer_grid(cfg, n_tokens):
    side = math.isqrt(n_tokens)
    if side * side != n_tokens:
        raise ValueError(f"{n_tokens} image tokens is not a square grid")
    if "size" in cfg and cfg["size"] // PATCH != side:
        raise ValueError(f"config size {cfg['size']} implies a {cfg['size'] // PATCH}-token grid, "
                         f"but the tensors hold {side}x{side}")
    return side


def select_samples(run, conditions, seeds, max_seeds):
    by_id = {s["id"]: s for s in read_jsonl(run / "meta.jsonl")
             if (run / "acts" / f"{s['id']}.pt").exists()}
    samples = list(by_id.values())
    if conditions:
        samples = [s for s in samples if s["condition"] in conditions]
    keep = set(seeds) if seeds else set(sorted({s["seed"] for s in samples})[:max_seeds])
    return [s for s in samples if s["seed"] in keep]


def parse_key(key):
    block, step = KEY_RE.match(key).groups()
    return block, int(step)


def block_order(block):
    return block[0] != "d", int(block[1:])   # double-stream first, then by index


# ---------------------------------------------------------------- square masks

def to_tokens(pixel_mask, grid):
    h, w = pixel_mask.shape
    return pixel_mask.reshape(grid, h // grid, grid, w // grid).mean(axis=(1, 3)) > 0.5


def square_from_image(img, square_colour, grid):
    """Heuristic stand-in for filter.py: a bounding box around the square's colour.
    Returns (token mask or None, list of reasons it can't be trusted)."""
    rgb = np.asarray(img, dtype=np.int16)
    h, s, v = np.moveaxis(np.asarray(img.convert("HSV"), dtype=np.int16), -1, 0)
    if square_colour == "black":
        sq = v < 70
    elif square_colour in SQUARE_HUES:
        lo, hi = SQUARE_HUES[square_colour]
        sq = (h >= lo) & (h < hi) & (s > 50) & (v > 40)
    else:
        return None, [f"no detector for a {square_colour!r} square"]
    if sq.mean() < 0.01:
        return None, ["no square-coloured region"]
    rows, cols = sq.sum(1), sq.sum(0)
    r, c = np.flatnonzero(rows >= 0.3 * rows.max()), np.flatnonzero(cols >= 0.3 * cols.max())
    y0, y1, x0, x1 = r[0], r[-1] + 1, c[0], c[-1] + 1
    H, W = sq.shape
    box = np.zeros_like(sq)
    box[y0:y1, x0:x1] = True
    pad = max(2, (y1 - y0) // 20)
    near = np.zeros_like(sq)
    near[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = True
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    fg = np.abs(rgb - np.median(border, axis=0)).sum(-1) > 60
    aspect = (x1 - x0) / (y1 - y0)
    checks = [
        (min(y0, x0) < 2 or y1 > H - 2 or x1 > W - 2, "touches the image border"),
        (not 0.8 <= aspect <= 1.25, f"not square (width/height {aspect:.2f})"),
        (not 0.03 <= box.mean() <= 0.7, f"implausible size ({box.mean():.0%} of image)"),
        (fg[box].mean() < 0.85, f"not solidly filled ({fg[box].mean():.0%})"),
        ((sq & ~near).sum() > 0.1 * sq.sum(), "square colour also far outside the box"),
    ]
    return to_tokens(box, grid), [why for bad, why in checks if bad]


def colour_fraction(img, colour):
    h, s, v = np.moveaxis(np.asarray(img.convert("HSV"), dtype=np.int16), -1, 0)
    hit = np.zeros(h.shape, bool)
    for lo, hi in OBJECT_HUES[colour]:
        hit |= (h >= lo) & (h < hi)
    return float((hit & (s > 115) & (v > 89)).mean())   # s > 0.45, v > 0.35


def image_checks(run, s, grid, filt):
    """Square mask (the pinned box from generate.py --pin, else filter.py's if
    it has run, else the heuristic above) and how much of the named object's colour
    shows in the final image."""
    img_path = run / "images" / f"{s['id']}.png"
    img = None
    if img_path.exists():
        img = Image.open(img_path).convert("RGB")
        if img.size != (grid * PATCH, grid * PATCH):
            img = img.resize((grid * PATCH, grid * PATCH))
    f = filt.get(s["id"])
    if s.get("square_box"):   # placed, not detected: exact whatever the image shows
        r0, c0, r1, c1 = s["square_box"]
        mask = np.zeros((grid, grid), bool)
        mask[r0:r1, c0:c1] = True
        problems, source = [], "pinned layout"
    elif f is not None:
        mask_path = run / "masks" / f"{s['id']}.npy"
        mask = np.load(mask_path).astype(bool) if mask_path.exists() else None
        problems = sorted(set(f.get("reason", "").split(",")) & BAD_SQUARE)
        if mask is None and not problems:
            problems = ["no mask saved"]
        source = "filter.py"
    elif img is not None:
        mask, problems = square_from_image(img, s.get("square_colour"), grid)
        source = "image heuristic"
    else:
        mask, problems, source = None, ["image missing"], "none"
    square = {"mask": mask, "reliable": mask is not None and not problems,
              "problems": problems, "source": source}
    oc = s.get("object_colour")
    visible = None
    if img is not None and oc in OBJECT_HUES and not s.get("half_disc"):  # half disc: meant to show
        leak = colour_fraction(img, oc)
        visible = {"colour": oc, "fraction": round(leak, 5), "visible": leak > LEAK_THRESHOLD}
    return square, visible


def neighbours(m):
    p = np.pad(m, 1, constant_values=False)
    return [p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]


def erode(m, n):
    for _ in range(n):
        m = np.logical_and.reduce(neighbours(m))
    return m


def dilate(m, n):
    for _ in range(n):
        m = np.logical_or.reduce(neighbours(m))
    return m


def pair_regions(sq_a, sq_b):
    """Tokens inside both squares (shrunk by one token) and outside both (grown by
    two), as in probe.py. None, with a reason, when that isn't trustworthy."""
    for side, sq in (("A", sq_a), ("B", sq_b)):
        if not sq["reliable"]:
            why = "; ".join(sq["problems"]) or "no mask"
            return None, f"no reliable square in {side} ({sq['source']}: {why})"
    a, b = sq_a["mask"], sq_b["mask"]
    inside, outside = erode(a & b, 1).ravel(), ~dilate(a | b, 2).ravel()
    if inside.sum() < 4 or outside.sum() < 4:
        return None, "the squares in A and B barely overlap"
    return (inside, outside), None


# ---------------------------------------------------------------- measurements

def fit_pca(X, k=3, seed=0, power_iters=4, oversample=10):
    """Top-k principal axes of X [n, d] by randomised SVD (Halko, Martinsson &
    Tropp 2011). The fixed seed makes it reproducible; power iterations make the
    top axes match an exact SVD closely. Returns the mean [d], the axes [k, d]
    (orthonormal rows) and the fraction of total variance each axis explains."""
    mean = X.mean(0)
    Xc = X - mean
    width = min(k + oversample, *X.shape)
    Y = Xc @ np.random.default_rng(seed).standard_normal((X.shape[1], width), dtype=np.float32)
    for _ in range(power_iters):
        Q, _ = np.linalg.qr(Y)
        Z, _ = np.linalg.qr(Xc.T @ Q)
        Y = Xc @ Z
    Q, _ = np.linalg.qr(Y)
    _, sv, vt = np.linalg.svd(Q.T @ Xc, full_matrices=False)
    total = float(np.square(Xc).sum(dtype=np.float64))
    return mean, vt[:k], sv[:k].astype(np.float64) ** 2 / total


def orient(axes, prev):
    """PCA signs are arbitrary. Point each axis the way it pointed at the previous
    captured step of the same block, so playback doesn't flicker; at the first
    step, make the largest loading positive."""
    for i, ax in enumerate(axes):
        ref = ax @ prev[i] if prev is not None else ax[np.argmax(np.abs(ax))]
        if ref < 0:
            axes[i] = -ax
    return axes


def distances(a, b):
    """Per-token L2 distance and cosine distance (1 - cosine similarity)."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    l2 = np.linalg.norm(a - b, axis=1)
    denom = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    cos = 1 - (a * b).sum(1) / denom
    return {"l2": l2.astype(np.float32), "cos": cos.astype(np.float32)}


def sig(x, digits=6):
    return None if x is None or not np.isfinite(x) else float(f"{x:.{digits}g}")


def summarise(values, regions):
    out = {"mean": sig(values.mean())}
    if regions is not None:
        inside, outside = (float(values[r].mean()) for r in regions)
        out.update(inside=sig(inside), outside=sig(outside),
                   ratio=sig(inside / outside) if outside > 0 else None)
    return out


# ---------------------------------------------------------------- export

def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


def bits(mask):
    """Token mask as a row-major string of 0s and 1s."""
    return "".join("1" if v else "0" for v in np.ravel(mask))


def read_chunk(path):
    """Decode a data/<key>.js file to {"samples": {id: {"pca": [T, 3], "norm": [T]}},
    "pairs": {pair_id: {"l2": [T], "cos": [T]}}} of float32 arrays."""
    text = Path(path).read_text()
    payload = json.loads(text[text.index("(") + 1:text.rindex(")")])
    dec = lambda s: np.frombuffer(base64.b64decode(s), dtype="<f4")
    return {
        "samples": {i: {"pca": dec(d["pca"]).reshape(-1, 3), "norm": dec(d["norm"])}
                    for i, d in payload["samples"].items()},
        "pairs": {p: {m: dec(v) for m, v in d.items()} for p, d in payload["pairs"].items()},
    }


def hex_rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def ramp_rgb(values, lo, hi, ramp):
    stops = np.array([hex_rgb(h) for h in ramp], float)
    t = np.clip((values - lo) / max(hi - lo, 1e-12), 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    f = (t - i)[..., None]
    return (stops[i] * (1 - f) + stops[i + 1] * f).round().astype(np.uint8)


def pca_rgb(scores, scale):
    """Each component -> one channel, centred on mid-grey, +-scale -> full range."""
    return (np.clip(0.5 + 0.5 * scores / np.maximum(scale, 1e-12), 0, 1) * 255).round().astype(np.uint8)


def save_png(rgb, grid, path, zoom=8):
    img = Image.fromarray(rgb.reshape(grid, grid, 3))
    img.resize((grid * zoom, grid * zoom), Image.NEAREST).save(path)


def prepare_out(out, run):
    if out.resolve() == run.resolve():
        raise SystemExit("--out must not be the run directory itself")
    if out.exists() and any(out.iterdir()) and not (out / "manifest.json").exists():
        raise SystemExit(f"{out} is not empty and isn't a microscope output; pick another --out")
    for sub in ("data", "maps", "images"):
        shutil.rmtree(out / sub, ignore_errors=True)
        (out / sub).mkdir(parents=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", help="default: <run>/microscope")
    ap.add_argument("--conditions", help="comma-separated; default all")
    ap.add_argument("--seeds", help="comma-separated; default the first --max-seeds")
    ap.add_argument("--max-seeds", type=int, default=8)
    ap.add_argument("--blocks", help="e.g. d09,s18; default all")
    ap.add_argument("--pca-seed", type=int, default=0)
    ap.add_argument("--pca-outlier-factor", type=float, default=2.0,
                    help="fit PCA without tokens whose norm exceeds this multiple of the "
                         "median (they are still projected); 0 keeps every token")
    ap.add_argument("--no-png", action="store_true", help="skip maps/*.png")
    args = ap.parse_args(argv)
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()] if s else None

    run = Path(args.run)
    out = Path(args.out) if args.out else run / "microscope"
    cfg = json.loads((run / "config.json").read_text())
    samples = select_samples(run, split(args.conditions),
                             [int(x) for x in split(args.seeds) or []], args.max_seeds)
    if not samples:
        raise SystemExit(f"no samples with activations found in {run}")
    conditions = list(dict.fromkeys(s["condition"] for s in samples))   # run order
    seeds = sorted({s["seed"] for s in samples})
    samples.sort(key=lambda s: (s["seed"], conditions.index(s["condition"])))
    ids = [s["id"] for s in samples]
    index = {(s["condition"], s["seed"]): i for i, s in enumerate(samples)}

    acts = {s["id"]: load_acts(run / "acts" / f"{s['id']}.pt") for s in samples}
    keys = set.intersection(*(set(a) for a in acts.values()))
    keys = sorted((k for k in keys if KEY_RE.match(k)),
                  key=lambda k: (block_order(parse_key(k)[0]), parse_key(k)[1]))
    if args.blocks:
        keys = [k for k in keys if parse_key(k)[0] in split(args.blocks)]
    if not keys:
        raise SystemExit("no capture keys shared by all selected samples")
    n_tokens, dim = acts[ids[0]][keys[0]].shape
    grid = infer_grid(cfg, n_tokens)
    blocks = list(dict.fromkeys(parse_key(k)[0] for k in keys))
    steps = sorted({parse_key(k)[1] for k in keys})

    filt = {f["id"]: f for f in read_jsonl(run / "filter.jsonl")}
    checks = {s["id"]: image_checks(run, s, grid, filt) for s in samples}
    # Pair id "condA|condB|seed"; the same seed means the same starting noise.
    pairs, members, regions = {}, {}, {}
    for ca, cb in combinations(conditions, 2):
        for seed in seeds:
            if (ca, seed) in index and (cb, seed) in index:
                pid = f"{ca}|{cb}|{seed}"
                ia, ib = members[pid] = index[ca, seed], index[cb, seed]
                regions[pid], why = pair_regions(checks[ids[ia]][0], checks[ids[ib]][0])
                pairs[pid] = {"a": ids[ia], "b": ids[ib], "conditions": [ca, cb], "seed": seed,
                              "regions": None if why else {"inside": bits(regions[pid][0]),
                                                           "outside": bits(regions[pid][1])},
                              "regions_note": why, "stats": {}}

    prepare_out(out, run)
    print(f"{len(samples)} samples ({len(conditions)} conditions x {len(seeds)} seeds), "
          f"{len(keys)} keys, {grid}x{grid} tokens x {dim} dims, {len(pairs)} seed-matched pairs")

    pca_info, norms, diffs, prev_axes = {}, {}, {}, {}
    for key in keys:
        block, _ = parse_key(key)
        X = np.stack([acts[i][key].float().numpy() for i in ids])     # [N, T, D]
        norm = np.linalg.norm(X, axis=2)
        maps = {pid: distances(X[ia], X[ib]) for pid, (ia, ib) in members.items()}
        # FLUX has a few "massive activation" tokens (norms up to ~30x the rest)
        # that would otherwise own PC1. Fit without them, but project everything.
        flat = X.reshape(-1, dim)
        cutoff = args.pca_outlier_factor * float(np.median(norm)) if args.pca_outlier_factor else np.inf
        fit = norm.ravel() <= cutoff
        mean, axes, explained = fit_pca(flat[fit], seed=args.pca_seed)
        axes = prev_axes[block] = orient(axes, prev_axes.get(block))
        scores = (flat @ axes.T - mean @ axes.T).reshape(len(ids), n_tokens, 3)
        del X, flat
        scale = np.percentile(np.abs(scores.reshape(-1, 3)[fit]), 99, axis=0)
        pca_info[key] = {"explained": [sig(e) for e in explained], "scale": [sig(s) for s in scale],
                         "n_fit": int(fit.sum()), "n_tokens": int(fit.size),
                         "outlier_norm": sig(cutoff) if np.isfinite(cutoff) else None}
        norms[key], diffs[key] = norm, maps
        for pid, m in maps.items():
            pairs[pid]["stats"][key] = {metric: summarise(v, regions[pid]) for metric, v in m.items()}
            pairs[pid]["stats"][key]["norm_mean"] = sig(norm[list(members[pid])].mean())
        chunk = {"key": key,
                 "samples": {i: {"pca": b64(scores[n]), "norm": b64(norm[n])} for n, i in enumerate(ids)},
                 "pairs": {pid: {m: b64(v) for m, v in d.items()} for pid, d in maps.items()}}
        (out / "data" / f"{key}.js").write_text(f"Microscope.addChunk({json.dumps(chunk)});\n")
        if not args.no_png:
            (out / "maps" / key).mkdir()
            for n, i in enumerate(ids):
                save_png(pca_rgb(scores[n], scale), grid, out / "maps" / key / f"{i}_pca.png")
        print(f"  {key}  PCA explains " + " ".join(f"{e:6.1%}" for e in explained))

    # Shared colour scales: norms per block (all steps and samples); differences
    # per condition pair, metric and block (all steps and seeds). Robust
    # percentiles, because FLUX has a few tokens with enormous norms.
    norm_scale = {b: [sig(v) for v in np.percentile(
        np.concatenate([norms[k].ravel() for k in keys if parse_key(k)[0] == b]), [1, 99])]
        for b in blocks}
    diff_scale = {}
    for cpair in dict.fromkeys("|".join(p["conditions"]) for p in pairs.values()):
        same = [pid for pid, p in pairs.items() if "|".join(p["conditions"]) == cpair]
        diff_scale[cpair] = {metric: {b: [0.0, sig(np.percentile(np.concatenate(
            [diffs[k][pid][metric] for k in keys if parse_key(k)[0] == b for pid in same]), 99))]
            for b in blocks} for metric in ("l2", "cos")}

    if not args.no_png:
        for key in keys:
            b = parse_key(key)[0]
            for n, i in enumerate(ids):
                save_png(ramp_rgb(norms[key][n], *norm_scale[b], NORM_RAMP), grid,
                         out / "maps" / key / f"{i}_norm.png")
            for pid, m in diffs[key].items():
                ca, cb, seed = pid.split("|")
                for metric, v in m.items():
                    lo, hi = diff_scale[f"{ca}|{cb}"][metric][b]
                    save_png(ramp_rgb(v, lo, hi, DIFF_RAMP), grid,
                             out / "maps" / key / f"{ca}-vs-{cb}_seed{seed}_{metric}.png")

    sample_info = {}
    for s in samples:
        square, visible = checks[s["id"]]
        img = run / "images" / f"{s['id']}.png"
        if img.exists():
            shutil.copy2(img, out / "images" / img.name)
        f = filt.get(s["id"])
        sample_info[s["id"]] = {
            **{k: s.get(k) for k in ("condition", "seed", "prompt", "object_colour",
                                     "object_shape", "square_colour")},
            "image": f"images/{img.name}" if img.exists() else None,
            "square": {"mask": None if square["mask"] is None else bits(square["mask"]),
                       **{k: square[k] for k in ("reliable", "problems", "source")}},
            "object_visible": visible,
            "filter": None if f is None else {"compliant": f.get("compliant"), "reason": f.get("reason")},
        }

    manifest = {
        "version": 1,
        "run": {"name": run.resolve().name, "model": cfg.get("model"), "size": cfg.get("size"),
                "total_steps": cfg.get("steps"), "guidance": cfg.get("guidance"),
                "proj_dim": cfg.get("proj_dim"), "feature_dim": int(dim), "grid": grid},
        "conditions": conditions, "seeds": seeds, "blocks": blocks, "steps": steps,
        "keys": {b: {str(parse_key(k)[1]): k for k in keys if parse_key(k)[0] == b} for b in blocks},
        "samples": sample_info, "pairs": pairs, "pca": pca_info,
        "scales": {"norm": norm_scale, "diff": diff_scale},
        "ramps": {"norm": NORM_RAMP, "diff": DIFF_RAMP},
        "pca_seed": args.pca_seed, "pca_outlier_factor": args.pca_outlier_factor,
    }
    text = json.dumps(manifest, separators=(",", ":"))
    (out / "manifest.json").write_text(text)
    (out / "manifest.js").write_text(f"window.MICROSCOPE_MANIFEST = {text};\n")
    shutil.copy2(ROOT / "viewer" / "index.html", out / "index.html")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"wrote {out} ({size / 1e6:.1f} MB). Open {out / 'index.html'} in a browser,\n"
          f"or serve it: python -m http.server -d {out} 8000")


if __name__ == "__main__":
    main()
