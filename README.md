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
| `word_trace_circle` | no circle vs square only | Same, for circles: the control for `exists_circle` | Same |
| `completion` | half-hidden circle vs semicircle, same pixels | Is the rest of the circle represented behind the square? (Experiment 2) | Yes ("circle" vs "semicircle"), but it should reach hidden and flank tokens alike. Look at hidden minus flank. |
| `completion_placebo` | hidden circle vs no circle, on the same regions | What the hidden and flank regions' positions give alone | Compare its hidden minus flank with `completion`'s |
| `wording_control` | semicircle vs half-disc, same pixels | What a prompt difference spreading out from the visible half gives, with nothing implied behind the square | Compare its hidden minus flank with `completion`'s |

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

# optional: browse the activations (CPU, no model needed; see "Picture Plane Microscope")
python scripts/explore.py --run runs/v1
```

Try it small first: `--n-seeds 4 --conditions hidden_triangle,absent_triangle`. Check the images and the compliance rates before scaling up.

**What gets captured:** image-token outputs of double-stream blocks 2, 9 and 18 and single-stream blocks 5, 18 and 37, at denoising steps 1, 3, 6, 10, 15 and 22 (of 28). At 512×512 that's a 32×32 token grid. Activations go through a fixed random projection from 3072 to 512 dimensions (Johnson–Lindenstrauss), which keeps linear structure approximately and cuts storage about 6×. That's roughly 36 MB per sample, or about 50 GB for 200 seeds × 7 conditions. Use `--proj-dim 0` to store full activations, and change `--double-blocks`, `--single-blocks` and `--capture-steps` to sample differently.

**Outputs:** `runs/v1/probe_results.csv` and one heatmap per comparison in `runs/v1/plots/` (inside accuracy, outside accuracy, and the difference, by block × step). `filter.py` also prints how often FLUX obeyed "completely hidden" and "no X". That number is a small result in itself.

`python tests/smoke_test.py` runs hooks, filter and probes end to end on fake data with a planted signal, with no GPU needed.

### Pinned pictures (`--pin`)

FLUX doesn't hide things. In `first-light` it drew all four "hidden" objects, and no FLUX model tried on fal hid one, even with prompts about paper covering a sticker. Nano Banana and Ideogram did hide them, but their weights aren't available, so their activations can't be read.

`--pin` takes the picture away from the model. Generation runs through `FluxInpaintPipeline` with `strength=1.0`. After every denoising step, the pinned tokens are reset to a rendered reference picture, noised to the next step's level.

- **`--pin all`** holds every token. FLUX generates nothing: at each step it denoises the same noised picture under whichever prompt it was given. Every condition of a seed sees identical pixels at every step, so any difference in activations comes from the prompt. Use this mode.
- **`--pin square`** holds only the square (and the half disc, below) and generates the rest from pure noise. In a 4-seed test FLUX treated the pinned square as a sticker. It drew a second, larger square of its own, with the object placed against that one. `filter.py` fails those images (`square_not_the_pinned_one`).

```bash
python scripts/generate.py --out runs/pinned --n-seeds 200 --pin all
```

The reference picture is flat colour on the prompt's background. The square's colour comes from the per-seed choices. Its position and size depend only on the seed, are the same for every condition, and line up with the token grid. Sides run from 30% to 50% of the image, and position varies, so "inside the square" isn't always the middle of the image, where objects tend to go. Each meta line records the box as `square_box` (`[row0, col0, row1, col1]` in tokens). `filter.py`, `probe.py` and `explore.py` use it as the exact square mask. `python tests/test_layout.py` checks the layouts and the mask alignment.

What changes:

- **The question narrows.** The model doesn't choose or draw anything, so this asks "given this picture, does the model represent what's behind the square?", not whether it plans an occlusion.
- **Step 0 sees no picture.** Its input is pure noise everywhere, and the pinned tokens are reset only after each step.
- **`visible_*` conditions don't run with `--pin all`,** because the pinned picture has no visible object. With `--pin square` they end up beside the square.
- **The noise differs from unpinned runs** with the same seed, because the pipeline samples the VAE encoding from the same generator first. Compare samples within one run, not across runs.

## Experiment 2: the half-hidden circle

A completely hidden object could be anywhere behind the square, so all you can test is inside vs. outside. A half-hidden circle settles where the hidden half must be, because the visible half fixes the whole circle. Vision science calls this amodal completion: people see a whole circle behind the square.

| Condition | Example prompt | Pinned picture |
|---|---|---|
| `half_hidden_circle` | a red circle half hidden behind a blue square | half a disc against one edge of the square |
| `semicircle` | a red semicircle placed flat against a blue square | identical |
| `half_disc_beside` | a red half-disc touching a blue square | identical (control: other words, nothing behind the square either) |

Both need `--pin`, and with `--pin all` they see identical pixels everywhere. The circle is centred on one edge of the square, with a radius of 20–30% of the square's side, and at least half a radius of square beside each end of the hidden half. Each meta line records the geometry as `half_disc` (`edge`, `cx`, `cy`, `r`, in pixels).

The `completion` comparison in `probe.py` trains on two regions behind the square:

- **hidden:** tokens at least half inside the implied circle
- **flank:** square tokens the circle doesn't touch

Position alone can make the two regions differ, so before training they're matched on two distances, in 1-token bins, using the same tokens for both conditions of a seed:

- **Distance from the visible half.** The visible half is represented differently as "half a circle" than as "a semicircle", and that difference leaks to neighbouring tokens.
- **Distance from the square's nearest edge.** Prompt differences are smaller near the square's edges than deep inside it. Matching on the first distance alone leaves the flank closer to the edges than the hidden half.

If the model completes the circle, hidden beats flank. If the difference only leaks out from the visible half, they tie. `tests/smoke_test.py` checks both cases on fake data.

Matching can't remove one more effect: how *much* visible half is nearby. Tokens opposite the middle of the flat side face the whole half disc, while flank tokens at the same distance face only its thin ends. So anything spreading out from the visible half is strongest in the hidden region. `wording_control` (`semicircle` vs. `half_disc_beside`) measures that directly: the same picture, other words, and nothing behind the square in either. Completion shows up only as a hidden-minus-flank gap in `completion` that `wording_control` doesn't have.

`completion_placebo` applies the same regions to `hidden_circle` vs. `absent_circle` from the same run. Those pictures have no disc, so whatever it shows comes from the regions' positions. Read `completion` against it. On 133 seeds, matching on visible-half distance alone gave the placebo hidden/flank difference ratios of 1.2–1.5. Matching on both brought it to 1.0–1.25.

## Picture Plane Microscope

A viewer for looking at one run's activations before deciding what to test. For a chosen seed it puts two prompts side by side: the final images, a shared PCA view, activation norms, and per-token differences between the two. It's for building intuition, not for drawing conclusions.

```bash
pip install -r requirements-local.txt        # torch, numpy, pillow; no model, no GPU
python scripts/explore.py --run runs/first-light
open runs/first-light/microscope/index.html  # or double-click it
```

`first-light` takes about 15 seconds on a laptop and makes a 10 MB folder. The folder is self-contained: zip it, send it, and it opens from disk in any browser with nothing installed. If a browser blocks local files, run `python -m http.server -d runs/first-light/microscope 8000` and open http://localhost:8000.

For every captured block and step, `explore.py` computes:

- **PCA.** Three components fitted once on every token of every selected sample, so at a given block and step a colour means the same direction in every panel. FLUX has a few tokens with norms 2 to 30 times the rest, and they would take over PC1 on their own. The fit leaves them out by default (`--pca-outlier-factor`, 0 to keep them), but they are still projected and drawn.
- **Activation magnitude.** Each token's norm.
- **Differences.** For each pair of conditions with the same seed, per-token L2 and cosine distance and their means. Where both final images have a reliable square, it also gives the mean inside the square divided by the mean outside. In a `--pin` run the square is the pinned box. Otherwise squares come from `scripts/filter.py` if it has been run, or from a colour heuristic that refuses images where the square isn't clear.

Colour scales are fixed across steps and seeds: one per block for norms, and one per condition pair, metric and block for differences. Playing through the steps or switching seeds therefore never rescales the colours. A local scale, flagged in amber, stretches each panel to its own range instead.

The viewer also flags final images where FLUX drew the object it was told to hide. In `first-light` that's all four `hidden_*` images, so any inside-square difference there is explained by visible pixels.

Useful options are `--conditions hidden_triangle,absent_triangle`, `--seeds 0,1` (the default is the first `--max-seeds 8`), `--blocks d09,s18` and `--no-png`.

The output folder holds `index.html`, the viewer, and `manifest.json`, with run info, prompts, masks, scales and every summary number shown. Per-token values for one capture point are in `data/<key>.js` as float32, and `explore.read_chunk()` loads one into numpy. `maps/<key>/*.png` has each map at its shared scale, for notes and slides. Raw activation tensors are never copied.

In the viewer, ←/→ steps through the denoising steps and space plays them. Click any token to see its grid position, PCA values, norms and differences. The URL records the current view, so a link pasted into notes reopens it.

Read it with the caveats it prints next to the numbers. Changing the prompt changes activations everywhere. A difference concentrated in the square doesn't prove hidden geometry. PCA drops low-variance directions that may matter. Two seeds can suggest a question but can't answer it. The square comes from the final image, and the layout may not be settled at early steps.

`python tests/test_explore.py` checks PCA consistency, the paired differences and the export on synthetic data in about two seconds.

To add spatial probes later, give each sample a per-token score array in the data chunks alongside `pca` and `norm`, and draw it the way the viewer draws the norm row.

## How to read the results

| Pattern | Interpretation |
|---|---|
| `exists_*` inside ≈ outside ≈ 0.5 | No trace of an implied object beyond the word. "Picture." |
| `exists_*` inside > outside, strongest early, fading late | The object is placed and then covered up. "World," at least briefly. |
| `exists_*` high in both regions | A global "something is hidden" signal with no location. Ambiguous; look at `word_trace`. |
| `shape_hidden` gap (inside − outside) > 0 | Shape identity is located behind the square, beyond the word itself |
| `completion` hidden > flank | The hidden half is represented where the circle implies it is. "World." |
| `completion` hidden ≈ flank, both above 0.5 | The prompt difference leaks out from the visible half without regard to the circle's shape. "Picture." |

## Caveats

- **Decodable isn't the same as used.** A probe shows the information is present, not that the model relies on it. A causal test (patching or steering these directions) comes later.
- **Free generation has no fixed location** for the hidden object, only "inside the square." That's fine for the inside/outside test but not for recovering shape geometry.
- **The compliance filter is heuristic.** Check `filter.jsonl` against the images for a sample of each condition.
- **Random projection** slightly lowers absolute probe accuracy. The comparisons are within the same projection, so they're fair.

## Next

1. **Transfer probe:** train a per-token "inside a circle / triangle" probe on `visible_*` generations, where the object's location is known, and apply it unchanged to `hidden_*`. A circle-shaped response behind the square would mean the hidden geometry is drawn, not just labelled.
2. **Causal test:** add the `exists` probe direction to a `square_only` run, then look for a peeking object or changed shading.
3. **Controlled geometry:** `--pin all` with the half-disc conditions is a first version. Next, render the full circle in front of the square as a visible reference, train the transfer probe from item 1 on it, and apply it to the hidden half.
