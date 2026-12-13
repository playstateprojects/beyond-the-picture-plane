"""Synthetic check of the Picture Plane Microscope (scripts/explore.py).

    python tests/test_explore.py        (or: pytest tests/test_explore.py)

Needs only torch, numpy and pillow: no FLUX, no GPU, a few seconds. Builds a
tiny fake run (3 conditions x 2 seeds, 8x8 tokens, 32 dims) with known
structure, runs explore.py on it, and checks:
  1. PCA consistency: the shared basis matches an exact SVD; one affine
     projection explains every sample's exported scores; reruns are identical.
  2. Paired differences: exported L2/cosine maps and their summaries match a
     direct recomputation, and the planted inside-square signal is found.
  3. Export: viewer, manifest, data chunks, PNG maps; no tensors copied.
"""
import json, sys, tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import explore   # noqa: E402

GRID, DIM, SIZE = 8, 32, 128
CONDS = ["hidden_circle", "hidden_triangle", "square_only"]
KEYS = ["d02_t00", "d02_t05", "s05_t00", "s05_t05"]
OUTLIER = 0                                    # token with a huge norm in every sample
WIDE = ("square_only", 1)                      # drawn as a 2:1 rectangle: no reliable mask
LEAKS = ("hidden_circle", 1)                   # its red object shows in the final image


def square_tokens(seed):
    m = np.zeros((GRID, GRID), bool)
    o = 2 + seed % 2
    m[o:o + 4, o:o + 4] = True
    return m


def build_run(run: Path):
    for sub in ("images", "acts"):
        (run / sub).mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"size": SIZE, "steps": 6, "proj_dim": DIM}))
    rng = np.random.default_rng(0)
    # planted signal: a direction per hidden shape, sized so tokens stay within the
    # ordinary norm range (as in FLUX, where only the rare outliers exceed ~1.5x)
    shape_vec = {s: 6 * v / np.linalg.norm(v) for s, v in
                 (("circle", rng.normal(size=DIM)), ("triangle", rng.normal(size=DIM)))}
    spectrum = np.geomspace(4, 0.2, DIM)       # distinct eigenvalues, so PCA is well posed
    with open(run / "meta.jsonl", "w") as meta:
        for seed in (0, 1):
            base = {k: np.random.default_rng([seed, i]).normal(size=(GRID * GRID, DIM)) * spectrum
                    for i, k in enumerate(KEYS)}
            for b in base.values():
                b[OUTLIER] *= 25
            inside = square_tokens(seed).ravel()
            for c in CONDS:
                shape = c.split("_")[1] if c.startswith("hidden") else None
                sid = f"{c}_{seed:05d}"
                img = Image.new("RGB", (SIZE, SIZE), (250, 250, 250))
                d = ImageDraw.Draw(img)
                o = (2 + seed % 2) * 16
                if (c, seed) == WIDE:
                    d.rectangle([8, o, SIZE - 9, o + 63], fill=(40, 80, 200))
                else:
                    d.rectangle([o, o, o + 63, o + 63], fill=(40, 80, 200))
                if (c, seed) == LEAKS:
                    d.ellipse([2, 2, 20, 20], fill=(220, 30, 30))
                img.save(run / "images" / f"{sid}.png")
                acts = {}
                for i, k in enumerate(KEYS):
                    noise = np.random.default_rng([seed, i, CONDS.index(c)]).normal(size=base[k].shape)
                    a = base[k] + 0.05 * noise
                    if shape:
                        a[inside] += shape_vec[shape]
                    acts[k] = torch.tensor(a, dtype=torch.float16)
                torch.save(acts, run / "acts" / f"{sid}.pt")
                meta.write(json.dumps({"id": sid, "condition": c, "seed": seed, "prompt": f"{c} prompt",
                                       "square_colour": "blue", "object_shape": shape,
                                       "object_colour": "red" if shape else None}) + "\n")


def tensors(run, sid, key):
    return torch.load(run / "acts" / f"{sid}.pt", map_location="cpu", weights_only=True)[key].double().numpy()


def check_pca(run, out, m):
    prev = {}
    for key in KEYS:
        chunk = explore.read_chunk(out / "data" / f"{key}.js")
        ids = list(m["samples"])
        X = np.concatenate([tensors(run, i, key) for i in ids])
        S = np.concatenate([chunk["samples"][i]["pca"] for i in ids]).astype(np.float64)
        info = m["pca"][key]
        # the huge-norm token is left out of the fit in every sample
        assert info["n_fit"] == info["n_tokens"] - len(ids), info
        # exact PCA on the same tokens
        fit = np.linalg.norm(X, axis=1) <= info["outlier_norm"]
        Xc = X[fit] - X[fit].mean(0)
        _, sv, vt = np.linalg.svd(Xc, full_matrices=False)
        exact = sv[:3] ** 2 / (sv ** 2).sum()
        assert np.allclose(info["explained"], exact, rtol=1e-3), (info["explained"], exact)
        for k in range(3):
            r = np.corrcoef(S[fit, k], Xc @ vt[k])[0, 1]
            assert abs(r) > 0.9999, (key, k, r)
        # one shared basis: a single affine map reproduces every sample's scores
        A = np.c_[X, np.ones(len(X))]
        coef, *_ = np.linalg.lstsq(A, S, rcond=None)
        resid = np.abs(A @ coef - S).max() / np.abs(S).max()
        assert resid < 1e-4, (key, resid)
        W = coef[:-1]                                  # [D, 3]: the axes
        assert np.allclose(W.T @ W, np.eye(3), atol=1e-3)
        # signs agree with the previous captured step of the same block
        block = key.split("_")[0]
        if block in prev:
            assert (np.diag(prev[block].T @ W) > 0).all(), key
        prev[block] = W
    print("PCA consistency ok")


def check_pairs(run, out, m):
    assert len(m["pairs"]) == 3 * 2
    for pid, p in m["pairs"].items():
        for key in KEYS:
            a, b = tensors(run, p["a"], key), tensors(run, p["b"], key)
            l2 = np.linalg.norm(a - b, axis=1)
            cos = 1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            got = explore.read_chunk(out / "data" / f"{key}.js")["pairs"][pid]
            assert np.allclose(got["l2"], l2, rtol=1e-5, atol=1e-5), (pid, key)
            assert np.allclose(got["cos"], cos, rtol=1e-4, atol=1e-6), (pid, key)
            st = p["stats"][key]
            assert np.isclose(st["l2"]["mean"], l2.mean(), rtol=1e-5)
            assert np.isclose(st["cos"]["mean"], cos.mean(), rtol=1e-4)
            if p["regions"]:
                ins = np.array([c == "1" for c in p["regions"]["inside"]])
                outs = np.array([c == "1" for c in p["regions"]["outside"]])
                assert np.isclose(st["l2"]["inside"], l2[ins].mean(), rtol=1e-5)
                assert np.isclose(st["l2"]["ratio"], l2[ins].mean() / l2[outs].mean(), rtol=1e-4)
                assert st["l2"]["ratio"] > 10, (pid, key, st["l2"])   # planted: inside only
        # the 2:1 rectangle has no reliable mask, so its pairs get no ratio
        has_wide = "square_only" in p["conditions"] and p["seed"] == 1
        assert (p["regions"] is None) == has_wide, (pid, p["regions_note"])
    # each scale is shared by all seeds and steps of a block
    scale = m["scales"]["diff"]["hidden_circle|square_only"]["l2"]["d02"]
    vals = [explore.read_chunk(out / "data" / f"{k}.js")["pairs"][f"hidden_circle|square_only|{s}"]["l2"]
            for k in ("d02_t00", "d02_t05") for s in (0, 1)]
    assert np.isclose(scale[1], np.percentile(np.concatenate(vals), 99), rtol=1e-5)
    print("paired differences ok")


def check_masks(m):
    for sid, s in m["samples"].items():
        cond, seed = sid.rsplit("_", 1)
        seed = int(seed)
        if (cond, seed) == WIDE:
            assert not s["square"]["reliable"] and "not square" in s["square"]["problems"][0], s["square"]
        else:
            assert s["square"]["reliable"], (sid, s["square"])
            assert s["square"]["mask"] == explore.bits(square_tokens(seed)), sid
        vis = s["object_visible"]
        assert (vis is not None and vis["visible"]) == ((cond, seed) == LEAKS), (sid, vis)
    print("square masks ok")


def check_export(run, out, m):
    assert (out / "index.html").read_text() == (ROOT / "viewer" / "index.html").read_text()
    js = (out / "manifest.js").read_text()
    assert js.startswith("window.MICROSCOPE_MANIFEST = ")
    assert json.loads(js[js.index("=") + 1:].strip().rstrip(";")) == m
    assert m["run"]["grid"] == GRID and m["run"]["feature_dim"] == DIM
    assert m["blocks"] == ["d02", "s05"] and m["steps"] == [0, 5]
    assert m["keys"] == {"d02": {"0": "d02_t00", "5": "d02_t05"}, "s05": {"0": "s05_t00", "5": "s05_t05"}}
    for key in KEYS:
        chunk = explore.read_chunk(out / "data" / f"{key}.js")
        for d in chunk["samples"].values():
            assert d["pca"].shape == (GRID * GRID, 3) and d["norm"].shape == (GRID * GRID,)
    for s in m["samples"].values():
        assert (out / s["image"]).exists()
    pngs = list((out / "maps").rglob("*.png"))
    assert len(pngs) == len(KEYS) * (6 * 2 + 6 * 2), len(pngs)
    assert all(Image.open(p).size == (GRID * 8, GRID * 8) for p in pngs)
    files = [f for f in out.rglob("*") if f.is_file()]
    assert not [f for f in files if f.suffix == ".pt"]
    assert sum(f.stat().st_size for f in files) < 1_000_000
    print("viewer export ok")


def test_grid_inference():
    assert explore.infer_grid({}, 64) == 8
    assert explore.infer_grid({"size": 512}, 1024) == 32
    for cfg, n in (({"size": 512}, 64), ({}, 60)):
        try:
            explore.infer_grid(cfg, n)
        except ValueError:
            continue
        raise AssertionError(f"infer_grid({cfg}, {n}) should fail")


def test_explore():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        build_run(run)
        explore.main(["--run", str(run)])
        out = run / "microscope"
        m = json.loads((out / "manifest.json").read_text())
        check_pca(run, out, m)
        check_pairs(run, out, m)
        check_masks(m)
        check_export(run, out, m)
        # reproducible: a second run writes identical numbers
        explore.main(["--run", str(run), "--out", str(Path(tmp) / "again"), "--no-png"])
        again = Path(tmp) / "again"
        assert (again / "manifest.json").read_text() == (out / "manifest.json").read_text()
        for key in KEYS:
            assert (again / "data" / f"{key}.js").read_bytes() == (out / "data" / f"{key}.js").read_bytes()
        print("reproducible ok")


if __name__ == "__main__":
    test_grid_inference()
    test_explore()
    print("all explore checks passed")
