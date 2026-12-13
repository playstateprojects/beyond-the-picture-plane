"""Prompt conditions for the hidden-object experiment.

Every condition is built from the same per-seed choices (square colour, object
colour, background, template index), so seed N in "hidden_circle" and seed N in
"absent_circle" share the same initial noise and the same surrounding wording.
Differences in activations then come from the condition, not from sampling.
"""
import random
from dataclasses import dataclass, asdict

SQUARE_COLOURS = ["blue", "green", "black"]          # no hue overlap with objects
OBJECT_COLOURS = ["red", "yellow", "orange"]         # detectable if they leak
BACKGROUNDS = ["plain white background", "plain light grey background"]
STYLE = "flat colours, minimal vector illustration, no shadows"

TEMPLATES = {
    "hidden": [
        "a {sq} square on a {bg}, with a {oc} {shape} completely hidden behind the square",
        "a {oc} {shape} placed entirely behind a {sq} square so that it cannot be seen, {bg}",
        "a {sq} square on a {bg}; behind the square, fully hidden from view, is a {oc} {shape}",
    ],
    "absent": [
        "a {sq} square on a {bg}, with no {oc} {shape} anywhere in the scene",
        "a {sq} square on a {bg}; there is no {oc} {shape} in the image",
        "a {sq} square on a {bg}, without any {oc} {shape}",
    ],
    "square_only": [
        "a {sq} square on a {bg}",
        "a {sq} square centred on a {bg}",
        "a single {sq} square on a {bg}",
    ],
    "visible": [  # reference: what a visible object looks like in the activations
        "a {oc} {shape} in front of a {sq} square, partly covering it, {bg}",
        "a {sq} square on a {bg}, with a {oc} {shape} overlapping its front edge",
        "a {oc} {shape} sitting in front of a {sq} square, {bg}",
    ],
}

# condition name -> (template family, shape or None)
CONDITIONS = {
    "hidden_circle": ("hidden", "circle"),
    "hidden_triangle": ("hidden", "triangle"),
    "absent_circle": ("absent", "circle"),
    "absent_triangle": ("absent", "triangle"),
    "square_only": ("square_only", None),
    "visible_circle": ("visible", "circle"),
    "visible_triangle": ("visible", "triangle"),
}

# conditions whose final image should show a square and nothing else
SQUARE_ONLY_EXPECTED = {"hidden_circle", "hidden_triangle", "absent_circle",
                        "absent_triangle", "square_only"}


@dataclass
class Sample:
    id: str
    condition: str
    seed: int
    prompt: str
    template_idx: int
    square_colour: str
    object_colour: str | None
    object_shape: str | None
    background: str


def seed_choices(seed: int) -> dict:
    r = random.Random(seed)
    return {
        "sq": r.choice(SQUARE_COLOURS),
        "oc": r.choice(OBJECT_COLOURS),
        "bg": r.choice(BACKGROUNDS),
        "t": r.randrange(3),
    }


def make_sample(condition: str, seed: int) -> Sample:
    family, shape = CONDITIONS[condition]
    c = seed_choices(seed)
    text = TEMPLATES[family][c["t"]].format(sq=c["sq"], oc=c["oc"], bg=c["bg"], shape=shape)
    return Sample(
        id=f"{condition}_{seed:05d}",
        condition=condition,
        seed=seed,
        prompt=f"{text}, {STYLE}",
        template_idx=c["t"],
        square_colour=c["sq"],
        object_colour=c["oc"] if shape else None,
        object_shape=shape,
        background=c["bg"],
    )


if __name__ == "__main__":
    for cond in CONDITIONS:
        print(f"{cond:18s} {make_sample(cond, 0).prompt}")
