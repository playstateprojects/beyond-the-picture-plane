"""End-to-end check of hooks, filter and probes without FLUX or a GPU.

    python tests/smoke_test.py

1. Hooks: a dummy transformer with both block-output layouts.
2. Pipeline: fake images + fake activations with a planted signal, then
   filter.py and probe.py. The planted ground truth:
     - hidden_* conditions: a shape-specific vector added ONLY inside the square
     - any prompt mentioning a triangle: a "word" vector added EVERYWHERE
   so the probes should find: exists_triangle -> inside >> outside,
   shape_hidden -> inside >> outside, word_trace -> inside ~ outside, both high.
"""
import json, subprocess, sys, tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from btpp.hooks import ActivationCapture   # noqa: E402
from btpp.prompts import make_sample       # noqa: E402

N_IMG, N_TXT, D = 1024, 256, 3072


def test_hooks():
    class Double(torch.nn.Module):     # returns (text, image) separately
        def forward(self, x):
            return torch.zeros(x.shape[0], N_TXT, D), x
    class Single(torch.nn.Module):     # returns concatenated [text, image]
        def forward(self, x):
            return torch.cat([torch.zeros(x.shape[0], N_TXT, D), x], 1)
    class T(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([Double() for _ in range(3)])
            self.single_transformer_blocks = torch.nn.ModuleList([Single() for _ in range(3)])
    t = T()
    cap = ActivationCapture(t, [1], [2], N_IMG, N_TXT, capture_steps=[0, 2], proj_dim=64)
    x = torch.randn(2, N_IMG, D)
    for step in range(3):
        for blk in list(t.transformer_blocks) + list(t.single_transformer_blocks):
            blk(x)
        cap.on_step_end(None, step, None, {})
    assert set(cap.buf) == {"d01_t00", "d01_t02", "s02_t00", "s02_t02"}, cap.buf.keys()
    assert cap.buf["s02_t02"].shape == (2, N_IMG, 64)
    # both layouts must yield the same (image) tokens
    assert torch.allclose(cap.buf["d01_t00"].float(), cap.buf["s02_t00"].float(), atol=1e-2, rtol=1e-3)
    print("hooks ok")


def build_fake_run(run: Path, n_seeds=40):
    conds = ["hidden_circle", "hidden_triangle", "absent_circle", "absent_triangle", "square_only"]
    rng = np.random.default_rng(0)
    vec = {k: rng.normal(size=64) for k in ("circle", "triangle", "word")}
    for sub in ("images", "acts"):
        (run / sub).mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"size": 512}))
    with open(run / "meta.jsonl", "w") as meta:
        for seed in range(n_seeds):
            r = np.random.default_rng(seed)
            side = int(r.integers(120, 260))
            x0, y0 = (int(v) for v in r.integers(40, 512 - side - 40, 2))
            for c in conds:
                s = make_sample(c, seed)
                img = Image.new("RGB", (512, 512), (250, 250, 250))
                d = ImageDraw.Draw(img)
                d.rectangle([x0, y0, x0 + side, y0 + side], fill=(40, 80, 200))
                if c == "hidden_circle" and seed % 10 == 0:   # non-compliant: object peeks out
                    d.ellipse([x0 - 30, y0 - 30, x0 + 30, y0 + 30], fill=(220, 40, 40))
                img.save(run / "images" / f"{s.id}.png")

                tok = np.zeros((32, 32), bool)
                tok[(y0 + 8) // 16:(y0 + side - 8) // 16, (x0 + 8) // 16:(x0 + side - 8) // 16] = True
                acts = {}
                for key in ("d09_t03", "s18_t10"):
                    a = r.normal(size=(N_IMG, 64)) * 3
                    if c.startswith("hidden"):
                        a[tok.ravel()] += 0.6 * vec[s.object_shape]
                    if "triangle" in s.prompt:
                        a += 0.6 * vec["word"]
                    acts[key] = torch.tensor(a, dtype=torch.float16)
                torch.save(acts, run / "acts" / f"{s.id}.pt")
                meta.write(json.dumps(asdict(s)) + "\n")


def test_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        build_fake_run(run)
        py = sys.executable
        subprocess.run([py, ROOT / "scripts/filter.py", "--run", run], check=True)
        subprocess.run([py, ROOT / "scripts/probe.py", "--run", run, "--jobs", "2"], check=True)
        df = pd.read_csv(run / "probe_results.csv")
        acc = df.groupby(["comparison", "region"]).token_acc.mean().unstack()
        print(acc.round(3))
        assert acc.loc["exists_triangle", "inside"] > acc.loc["exists_triangle", "outside"] + 0.15
        # circle-vs-triangle also differs in the WORD, which is planted everywhere,
        # so outside decodes too; inside must still be clearly better
        assert acc.loc["shape_hidden", "outside"] > 0.65
        assert acc.loc["shape_hidden", "inside"] > acc.loc["shape_hidden", "outside"] + 0.08
        assert abs(acc.loc["word_trace", "inside"] - acc.loc["word_trace", "outside"]) < 0.1
        assert acc.loc["word_trace", "outside"] > 0.6
        assert df.token_acc_shuffled.max() < 0.6
        filt = [json.loads(l) for l in open(run / "filter.jsonl")]
        bad = [f for f in filt if f["compliant"] is False]
        assert len(bad) == 4 and all(f["condition"] == "hidden_circle" for f in bad), bad
    print("pipeline ok")


if __name__ == "__main__":
    test_hooks()
    test_pipeline()
