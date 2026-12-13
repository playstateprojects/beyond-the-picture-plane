"""Linear probes on image tokens: where does the hidden object live?

    python scripts/probe.py --run runs/v1

For each comparison (e.g. hidden_triangle vs absent_triangle), block and step,
we train a per-token logistic-regression probe twice:
  - on tokens INSIDE the square (where a hidden object would have to be)
  - on tokens OUTSIDE the square (background)
If the signal is just the prompt broadcast everywhere, both regions decode
equally. If the model put the object somewhere, inside beats outside.

The "completion" comparison (half_hidden_circle vs semicircle, from a
--pin run) uses two other regions behind the square, matched for distance
from the visible half disc and from the square's edges:
  - HIDDEN: tokens inside the implied circle (where its hidden half would be)
  - FLANK:  tokens outside it
Both prompts get identical pixels. If the model completes the circle, hidden
beats flank; if the prompt just leaks out from the visible half, they tie.
"completion_placebo" applies the same regions to hidden_circle vs absent_circle,
whose pictures have no disc, to show what the regions' positions alone give.
"wording_control" compares semicircle with half_disc_beside: the same picture,
other words, nothing behind the square in either. It shows what a prompt
difference spreading out from the visible half gives on its own.

Cross-validation is grouped by seed, so a seed's samples never appear in both
train and test. The shuffled control flips labels within each seed pair.

Writes runs/v1/probe_results.csv and runs/v1/plots/<comparison>.png
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from btpp.layout import half_disc, half_disc_regions   # noqa: E402

COMPARISONS = {
    # does the model keep track of WHICH hidden shape?
    "shape_hidden": ("hidden_circle", "hidden_triangle"),
    # does "hidden X" differ from "no X", when both prompts contain the word X?
    "exists_triangle": ("hidden_triangle", "absent_triangle"),
    "exists_circle": ("hidden_circle", "absent_circle"),
    # does merely mentioning a triangle leave a trace?
    "word_trace": ("absent_triangle", "square_only"),
    "word_trace_circle": ("absent_circle", "square_only"),
    # same pinned picture: is the rest of the circle represented behind the square?
    "completion": ("half_hidden_circle", "semicircle"),
    # the same regions on pictures with no disc: what position alone gives
    "completion_placebo": ("hidden_circle", "absent_circle"),
    # same picture, other words, nothing behind the square in either: what a prompt
    # difference spreading out from the visible half gives
    "wording_control": ("semicircle", "half_disc_beside"),
}
# the two regions each comparison is trained on (default: inside vs outside the square)
REGIONS = {c: ("hidden", "flank") for c in ("completion", "completion_placebo", "wording_control")}
REGION_TITLES = {"inside": "Inside square", "outside": "Outside square",
                 "hidden": "Behind square, inside the implied circle",
                 "flank": "Behind square, outside it (same distances)"}


def regions(mask: np.ndarray):
    inside = ndimage.binary_erosion(mask, iterations=1)
    outside = ~ndimage.binary_dilation(mask, iterations=2)
    return np.flatnonzero(inside), np.flatnonzero(outside)


def completion_tokens(s, grid, n_max, seed):
    """Hidden and flank token indices with the same joint histogram of distance to
    the visible half and distance to the square's edge (1-token bins), at most n_max
    each. Seeded by the seed, so both conditions of a seed use the same tokens. The
    geometry depends only on seed and square, so pinned samples without a disc
    (the placebo) get the regions their seed's half disc would have."""
    disc = s.get("half_disc") or half_disc(s["seed"], s["square_box"], grid)
    reg = half_disc_regions(disc, s["square_box"], grid)
    rng = np.random.default_rng(seed)
    bins = (np.floor(np.minimum(reg["dist"], 999)) * 1000
            + np.floor(np.minimum(reg["border"], 999))).astype(int).ravel()
    h, f = np.flatnonzero(reg["hidden"]), np.flatnonzero(reg["flank"])
    bh, bf = bins[h], bins[f]
    H, F = [np.array([], int)], [np.array([], int)]
    for b in np.intersect1d(bh, bf):
        hb, fb = rng.permutation(h[bh == b]), rng.permutation(f[bf == b])
        n = min(len(hb), len(fb))
        H.append(hb[:n])
        F.append(fb[:n])
    H, F = np.concatenate(H), np.concatenate(F)
    keep = rng.permutation(len(H))[:n_max]   # the same pairs from both, so bins stay matched
    return H[keep], F[keep]


def load_comparison(run, comp, filt, samples, grid, tokens_per_region, rng, paired):
    a, b = COMPARISONS[comp]
    names = REGIONS.get(comp, ("inside", "outside"))
    # the half-disc regions need a pinned square: unpinned samples sit out those comparisons
    usable = lambda r: r["compliant"] and (comp not in REGIONS or "square_box" in samples.get(r["id"], {}))
    ok = {c: {r["id"]: r for r in filt if r["condition"] == c and usable(r)} for c in (a, b)}
    seeds = {c: {int(i.rsplit("_", 1)[1]): i for i in ok[c]} for c in (a, b)}
    if paired:
        common = sorted(set(seeds[a]) & set(seeds[b]))
        chosen = [(seeds[a][s], 0, s) for s in common] + [(seeds[b][s], 1, s) for s in common]
    else:
        chosen = [(i, 0, s) for s, i in seeds[a].items()] + [(i, 1, s) for s, i in seeds[b].items()]

    feats = defaultdict(lambda: {r: [] for r in names})
    meta = {r: [] for r in names}   # (label, seed, sample_idx) per token
    for k, (sid, label, seed) in enumerate(chosen):
        acts = torch.load(run / "acts" / f"{sid}.pt")
        if comp in REGIONS:
            picks = dict(zip(names, completion_tokens(samples[sid], grid, tokens_per_region, seed)))
        else:
            picks = {}
            for region, idx in zip(names, regions(np.load(run / "masks" / f"{sid}.npy"))):
                if len(idx):
                    picks[region] = rng.choice(idx, size=min(tokens_per_region, len(idx)),
                                               replace=False)
        for region, pick in picks.items():
            if len(pick) == 0:
                continue
            for key, x in acts.items():
                feats[key][region].append(x[pick].float().numpy())
            meta[region].extend([(label, seed, k)] * len(pick))
    out = {}
    for key, regs in feats.items():
        out[key] = {r: (np.concatenate(v), np.array(meta[r])) for r, v in regs.items() if v}
    return out, len(chosen)


def evaluate(X, m, C, n_splits, rng):
    y, groups, sample = m[:, 0], m[:, 1], m[:, 2]
    # control: flip each seed's labels with p=0.5 (keeps pairing, breaks condition)
    flip = {g: rng.random() < 0.5 for g in np.unique(groups)}
    y_shuf = np.array([1 - yy if flip[g] else yy for yy, g in zip(y, groups)])
    res = {}
    for name, target in (("", y), ("_shuffled", y_shuf)):
        tok_correct, samp_prob = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=n_splits).split(X, target, groups):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
            clf.fit(X[tr], target[tr])
            p = clf.predict_proba(X[te])[:, 1]
            samp_prob[te] = p
            tok_correct[te] = (p > 0.5) == target[te]
        df = pd.DataFrame({"s": sample, "p": samp_prob, "y": target})
        agg = df.groupby("s").agg(p=("p", "mean"), y=("y", "first"))
        res[f"token_acc{name}"] = tok_correct.mean()
        res[f"sample_acc{name}"] = ((agg.p > 0.5) == agg.y).mean()
    return res


def plot(df, comp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df[df.comparison == comp]
    blocks = sorted(d.block.unique(), key=lambda b: (b[0] != "d", int(b[1:])))
    steps = sorted(d.step.unique())
    grid = lambda region: (d[d.region == region]
                           .pivot(index="block", columns="step", values="token_acc")
                           .reindex(index=blocks, columns=steps))
    r1, r2 = REGIONS.get(comp, ("inside", "outside"))
    ins, outs = grid(r1), grid(r2)
    diff = ins - outs
    lim = max(0.05, float(np.nanmax(np.abs(diff.values))))

    fig, axes = plt.subplots(1, 3, figsize=(13, 0.45 * len(blocks) + 2), constrained_layout=True)
    panels = [(ins, f"{REGION_TITLES[r1]}: token accuracy", "Blues", 0.5, 1.0),
              (outs, f"{REGION_TITLES[r2]}: token accuracy", "Blues", 0.5, 1.0),
              (diff, f"{r1.capitalize()} minus {r2}", "RdBu_r", -lim, lim)]
    for ax, (g, title, cmap, lo, hi) in zip(axes, panels):
        im = ax.imshow(g.values, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
        ax.set_xticks(range(len(steps)), steps)
        ax.set_yticks(range(len(blocks)), blocks)
        ax.set_xlabel("denoising step")
        ax.set_title(title, fontsize=10, loc="left")
        for (r, c), v in np.ndenumerate(g.values):
            if np.isfinite(v):
                frac = (v - lo) / (hi - lo)
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if (frac > 0.65 or (cmap == "RdBu_r" and abs(frac - .5) > .3)) else "#222")
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, shrink=0.8)
    a, b = COMPARISONS[comp]
    n = int(d.n_samples.iloc[0])
    fig.suptitle(f"{comp}: {a} vs {b}  (n={n} samples, chance = 0.50; d = double-stream, s = single-stream block)",
                 fontsize=11, x=0.01, ha="left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/v1")
    ap.add_argument("--comparisons", default=",".join(COMPARISONS))
    ap.add_argument("--tokens-per-region", type=int, default=32)
    ap.add_argument("--C", type=float, default=0.05, help="inverse L2 strength")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--unpaired", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = Path(args.run)
    filt = [json.loads(l) for l in open(run / "filter.jsonl")]
    samples = {}
    for line in open(run / "meta.jsonl"):
        try:
            s = json.loads(line)
        except json.JSONDecodeError:
            continue   # truncated last line after a preemption
        samples[s["id"]] = s
    grid = json.loads((run / "config.json").read_text())["size"] // 16
    (run / "plots").mkdir(exist_ok=True)
    rows = []
    for comp in args.comparisons.split(","):
        data, n = load_comparison(run, comp, filt, samples, grid, args.tokens_per_region,
                                  np.random.default_rng(args.seed), not args.unpaired)
        if n < 2 * args.folds:
            print(f"{comp}: only {n} usable samples, skipping")
            continue
        jobs = [(key, region, X, m) for key, regs in data.items() for region, (X, m) in regs.items()]
        results = Parallel(n_jobs=args.jobs)(
            delayed(evaluate)(X, m, args.C, args.folds, np.random.default_rng(args.seed + i))
            for i, (_, _, X, m) in enumerate(jobs))
        for (key, region, X, m), r in zip(jobs, results):
            block, step = key.split("_t")
            rows.append({"comparison": comp, "block": block, "step": int(step), "region": region,
                         "n_samples": n, "n_tokens": len(X), **r})
        df = pd.DataFrame(rows)
        plot(df, comp, run / "plots" / f"{comp}.png")
        best = df[(df.comparison == comp)].sort_values("token_acc", ascending=False).iloc[0]
        print(f"{comp:16s} n={n:4d}  best: {best.block} t{best.step} {best.region} "
              f"acc={best.token_acc:.3f} (shuffled {best.token_acc_shuffled:.3f})")
    pd.DataFrame(rows).to_csv(run / "probe_results.csv", index=False)
    print(f"wrote {run / 'probe_results.csv'} and plots/")


if __name__ == "__main__":
    main()
