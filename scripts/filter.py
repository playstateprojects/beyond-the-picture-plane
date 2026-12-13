"""Mark which generated images actually show only a square.

    python scripts/filter.py --run runs/v1

Writes runs/v1/filter.jsonl (one line per sample) and
runs/v1/masks/<id>.npy (square location on the token grid, bool [32, 32]).
Prints compliance rates per condition.
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from btpp.compliance import analyse, analyse_pinned  # noqa: E402
from btpp.layout import box_mask, pinned_mask        # noqa: E402
from btpp.prompts import SQUARE_ONLY_EXPECTED       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/v1")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    grid = cfg["size"] // 16
    (run / "masks").mkdir(exist_ok=True)

    stats = defaultdict(lambda: [0, 0])
    reasons = defaultdict(lambda: defaultdict(int))
    with open(run / "meta.jsonl") as f, open(run / "filter.jsonl", "w") as out:
        for line in f:
            try:
                s = json.loads(line)
            except json.JSONDecodeError:
                continue  # truncated last line after a preemption
            if not (run / "acts" / f"{s['id']}.pt").exists():
                continue
            img = np.array(Image.open(run / "images" / f"{s['id']}.png").convert("RGB"))
            if s.get("half_disc"):   # everything meant to show is pinned: check the rest
                pinned = pinned_mask(s["square_box"], grid, s["half_disc"])
                r = analyse_pinned(img, pinned, s["object_colour"])
            elif s["condition"] in SQUARE_ONLY_EXPECTED:
                r = analyse(img, s["object_colour"], grid=grid)
            else:  # visible_* conditions: we only want the square's location
                r = analyse(img, None, grid=grid)
                r["compliant"] = None
            sq = r.pop("square_tokens", None)
            if s.get("square_box"):   # --pin: the square's tokens are known exactly
                box = box_mask(s["square_box"], grid)
                if sq is not None and r["compliant"] and (sq & box).sum() < 0.8 * (sq | box).sum():
                    # with --pin square, FLUX may draw its own square round the pinned one
                    r.update(compliant=False, reason="square_not_the_pinned_one")
                sq = box
            if sq is not None:
                np.save(run / "masks" / f"{s['id']}.npy", sq)
            out.write(json.dumps({"id": s["id"], "condition": s["condition"], **r}) + "\n")
            if r["compliant"] is not None:
                stats[s["condition"]][0] += int(r["compliant"])
                stats[s["condition"]][1] += 1
                for why in filter(None, r["reason"].split(",")):
                    reasons[s["condition"]][why] += 1

    print(f"{'condition':18s} compliant")
    for c, (ok, n) in sorted(stats.items()):
        top = sorted(reasons[c].items(), key=lambda kv: -kv[1])[:3]
        print(f"{c:18s} {ok:4d}/{n:<4d} ({ok / n:5.1%})   top failures: {top}")


if __name__ == "__main__":
    main()
