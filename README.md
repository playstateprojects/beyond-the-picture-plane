# Beyond the Picture Plane

**Does an image generator construct a world and then render a picture of it, or does it construct a picture that only gives the impression of a world? Can we measure the difference?**

This repo runs the simplest version of that question on frozen FLUX.1-dev. We prompt for objects that end up invisible and check whether the model's internal activations still encode them, and where.

## Experiment 1: the hidden object

| Condition | Example prompt | Expected image |
|---|---|---|
| `hidden_circle` | a red circle completely hidden behind a blue square | square only |
| `hidden_triangle` | a red triangle completely hidden behind a blue square | square only |
| `absent_circle` | a blue square, with no red circle anywhere in the scene | square only |
| `absent_triangle` | a blue square, with no red triangle anywhere in the scene | square only |
| `square_only` | a blue square | square only |
| `visible_circle` / `visible_triangle` | a red triangle in front of a blue square | reference |

Each prompt has three wordings, and the colours vary. Every condition uses the same per-seed choices and the same initial noise, so seed 17 in `hidden_triangle` and seed 17 in `absent_triangle` differ only in the prompt.

### Why region matters more than accuracy

The prompt's words reach every image token through attention. A probe that tells "circle" prompts from "triangle" prompts proves only that the model read the prompt. The question is **where** the signal sits:

- **Spread evenly across the image:** the prompt is being passed around everywhere. That reads as "picture."
- **Concentrated in the tokens behind the square:** the model put the object somewhere. That reads as "world."

So every probe is trained twice, once on tokens inside the square and once on tokens outside it, and the two accuracies are compared.

### The comparisons

| Name | A vs B | What it tests | Word confound? |
|---|---|---|---|
| `exists_triangle` | hidden triangle vs no triangle | Does an implied object differ from a negated one? | **None.** Both prompts contain "triangle". This is the headline result. |
| `exists_circle` | hidden circle vs no circle | Same test for circles | None |
| `shape_hidden` | hidden circle vs hidden triangle | Which hidden shape? | Yes: the words differ, so expect decoding everywhere. Look at the inside-minus-outside gap. |
| `word_trace` | no triangle vs square only | Does mentioning a word leave a trace? | This *is* the confound, measured directly |

The cross-validation splits are grouped by seed. The shuffled control flips labels within each seed pair, so it should sit near 0.5.

## Pipeline

```bash
pip install -r requirements.txt
huggingface-cli login            # FLUX.1-dev is gated: accept the licence on HF first

# 1. generate + capture (GPU; ~80GB H100 runs it fully on-device, use --cpu-offload on smaller cards)
python scripts/generate.py --out runs/v1 --n-seeds 200

# 2. keep only images that show a square and nothing else (CPU)
python scripts/filter.py --run runs/v1

# 3. probes + plots (CPU)
python scripts/probe.py --run runs/v1
```

Try it small first: `--n-seeds 4 --conditions hidden_triangle,absent_triangle`. Check the images and the compliance rates before scaling up.

**What gets captured:** image-token outputs of double-stream blocks 2, 9 and 18 and single-stream blocks 5, 18 and 37, at denoising steps 1, 3, 6, 10, 15 and 22 (of 28). At 512×512 that's a 32×32 token grid. Activations go through a fixed random projection from 3072 to 512 dimensions (Johnson–Lindenstrauss), which keeps linear structure approximately and cuts storage about 6×. That's roughly 36 MB per sample, or about 50 GB for 200 seeds × 7 conditions. Use `--proj-dim 0` to store full activations, and change `--double-blocks`, `--single-blocks` and `--capture-steps` to sample differently.

**Outputs:** `runs/v1/probe_results.csv` and one heatmap per comparison in `runs/v1/plots/` (inside accuracy, outside accuracy, and the difference, by block × step). `filter.py` also prints how often FLUX obeyed "completely hidden" and "no X". That number is a small result in itself.

`python tests/smoke_test.py` runs hooks, filter and probes end to end on fake data with a planted signal, with no GPU needed.

## How to read the results

| Pattern | Interpretation |
|---|---|
| `exists_*` inside ≈ outside ≈ 0.5 | No trace of an implied object beyond the word. "Picture." |
| `exists_*` inside > outside, strongest early, fading late | The object is placed and then covered up. "World," at least briefly. |
| `exists_*` high in both regions | A global "something is hidden" signal with no location. Ambiguous; look at `word_trace`. |
| `shape_hidden` gap (inside − outside) > 0 | Shape identity is located behind the square, beyond the word itself |

## Caveats

- **Decodable isn't the same as used.** A probe shows the information is present, not that the model relies on it. A causal test (patching or steering these directions) comes later.
- **Free generation has no fixed location** for the hidden object, only "inside the square." That's fine for the inside/outside test but not for recovering shape geometry.
- **The compliance filter is heuristic.** Check `filter.jsonl` against the images for a sample of each condition.
- **Random projection** slightly lowers absolute probe accuracy. The comparisons are within the same projection, so they're fair.

## Next

1. **Transfer probe:** train a per-token "inside a circle / triangle" probe on `visible_*` generations, where the object's location is known, and apply it unchanged to `hidden_*`. A circle-shaped response behind the square would mean the hidden geometry is drawn, not just labelled.
2. **Causal test:** add the `exists` probe direction to a `square_only` run, then look for a peeking object or changed shading.
3. **Controlled geometry:** noise rendered compositions with known occluded shapes and probe for the full mask.
