"""F11 extension for the frozen F10 exploration runtime."""
import random
import math
import torch
import numpy as np

from .observation import RunEncoder, Tokens

PARENT = "06ceeffcaab45f36f4533f681f992f216878201e601da24effc8aa3314dc04cc"


def check(state, expected):
    level = state.get("ascension")
    if type(level) is not int or not 0 <= level <= 10 or level != expected:
        raise ValueError(f"invalid ascension {level!r}, expected {expected}")


def append_level(obs, level):
    run = obs["run"]
    bits = (np.arange(10) < level).astype(np.float32)[None, :]
    obs["run"] = Tokens(np.concatenate((run.features, bits), axis=1), run.ids)
    return obs


class AscensionEncoder(RunEncoder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.v5:
            raise ValueError("F11 requires v5")
        width, ids = self.groups["run"]
        if ids:
            raise ValueError("unexpected run IDs")
        self.groups["run"] = width + 10, ids
        self.inputs.version = 7

    def encode(self, state):
        check(state, state.get("ascension"))
        return append_level(super().encode(state), state["ascension"])


def assign(seeds, history):
    # Reserve half uniformly. Tilt the remainder toward challenging, learnable
    # levels, retaining a preference for higher ascensions including A10.
    weights = []
    for a in range(11):
        rows = [b["ascensions"][a] for b in history[-10:]]
        p = (1 + sum(r["wins"] for r in rows)) / (2 + sum(r["n"] for r in rows))
        weights.append((1 + a / 5) * math.sqrt(p * (1 - p)))
    quotas = [len(seeds) * (.5 / 11 + .5 * w / sum(weights)) for w in weights]
    counts = [int(q) for q in quotas]
    for a in sorted(range(11), key=lambda i: counts[i] - quotas[i])[:len(seeds)-sum(counts)]:
        counts[a] += 1
    levels = [a for a, count in enumerate(counts) for _ in range(count)]
    random.Random("F11:" + seeds[0]).shuffle(levels)
    return dict(zip(seeds, levels, strict=True))




def widen(payload, model):
    if payload["input_version"] != 5 or payload["settings"]["input_version"] != 5:
        raise ValueError("expected F10 v5")
    name = "projections.run.weight"
    group, = payload["optimizer"]["param_groups"]
    indices = dict(zip(dict(model.named_parameters()), group["params"], strict=True))
    moments = payload["optimizer"]["state"][indices[name]]
    for container, key in [(payload["model"], name), (moments, "exp_avg"), (moments, "exp_avg_sq")]:
        x = container[key]
        if x.shape != model.projections["run"].weight[:, :-10].shape:
            raise ValueError("run projection mismatch")
        container[key] = torch.nn.functional.pad(x, (0, 10))
    payload["input_version"] = 7
    payload["settings"]["input_version"] = 7
