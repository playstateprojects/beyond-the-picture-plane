"""Generate images with frozen FLUX and capture image-token activations.

    python scripts/generate.py --out runs/v1 --n-seeds 200

Writes, per sample:
    runs/v1/images/<id>.png
    runs/v1/acts/<id>.pt      {"d09_t06": [n_img, proj_dim] float16, ...}
    runs/v1/meta.jsonl        one line per sample (prompt, seed, condition, ...)
    runs/v1/config.json       run settings
Re-running skips samples whose activation file already exists.
"""
import argparse, json, sys, time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from btpp.prompts import CONDITIONS, make_sample  # noqa: E402
from btpp.hooks import ActivationCapture          # noqa: E402


def ints(s):
    return [int(x) for x in s.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="black-forest-labs/FLUX.1-dev")
    ap.add_argument("--out", default="runs/v1")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--n-seeds", type=int, default=200)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--max-seq", type=int, default=256, help="T5 tokens")
    ap.add_argument("--capture-steps", default="1,3,6,10,15,22",
                    help="0-indexed denoising steps to record")
    ap.add_argument("--double-blocks", default="2,9,18")
    ap.add_argument("--single-blocks", default="5,18,37")
    ap.add_argument("--proj-dim", type=int, default=512, help="0 = store full 3072 dims")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--cpu-offload", action="store_true", help="for GPUs < 40GB")
    args = ap.parse_args()

    from diffusers import FluxPipeline

    out = Path(args.out)
    for sub in ("images", "acts"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    pipe = FluxPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    n_img = (args.size // 16) ** 2
    cap = ActivationCapture(pipe.transformer, ints(args.double_blocks), ints(args.single_blocks),
                            n_img=n_img, n_txt=args.max_seq,
                            capture_steps=ints(args.capture_steps), proj_dim=args.proj_dim)

    todo = [make_sample(c, s)
            for s in range(args.seed_offset, args.seed_offset + args.n_seeds)
            for c in args.conditions.split(",")]
    # A sample counts as done only once its meta line is written, which happens
    # after its image and activations are on disk. A preemption mid-batch then
    # just means those samples are regenerated (partial files get overwritten).
    done_ids = set()
    if (out / "meta.jsonl").exists():
        for line in open(out / "meta.jsonl"):
            try:
                done_ids.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                pass  # truncated last line from a kill
    todo = [s for s in todo if s.id not in done_ids]
    print(f"{len(done_ids)} already done, {len(todo)} samples to generate")

    meta = open(out / "meta.jsonl", "a")
    t0 = time.time()
    for b in range(0, len(todo), args.batch):
        batch = todo[b:b + args.batch]
        cap.reset()
        gens = [torch.Generator("cpu").manual_seed(s.seed) for s in batch]
        with torch.inference_mode():
            images = pipe(
                prompt=[s.prompt for s in batch],
                height=args.size, width=args.size,
                num_inference_steps=args.steps, guidance_scale=args.guidance,
                max_sequence_length=args.max_seq, generator=gens,
                callback_on_step_end=cap.on_step_end,
            ).images
        missing = set(f"{n}_t{t:02d}" for n in
                      [f"d{i:02d}" for i in ints(args.double_blocks)] +
                      [f"s{i:02d}" for i in ints(args.single_blocks)]
                      for t in ints(args.capture_steps)) - set(cap.buf)
        if missing:
            raise RuntimeError(f"activations not captured: {sorted(missing)[:5]}...")
        for j, s in enumerate(batch):
            images[j].save(out / "images" / f"{s.id}.png")
            tmp = out / "acts" / f"{s.id}.pt.tmp"
            torch.save({k: v[j].clone() for k, v in cap.buf.items()}, tmp)
            tmp.replace(out / "acts" / f"{s.id}.pt")   # atomic: never a half-written .pt
            meta.write(json.dumps(asdict(s)) + "\n")
            meta.flush()
        done = b + len(batch)
        rate = (time.time() - t0) / done
        print(f"{done}/{len(todo)}  {rate:.1f}s/sample  eta {rate * (len(todo) - done) / 60:.0f} min")
    cap.remove()


if __name__ == "__main__":
    main()
