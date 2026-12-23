"""Compare greedy choices on the same R0 trajectories, without training traffic."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import torch
import evaluate as ev

LEVELS = (0, 5, 10)
R35_SHA = "155fb350fa412ac9f7311be08acbe389068ed6555619b1ecb5fa872c6d86598e"


def init(engine, baseline, candidate):
    global reference
    ev.init(engine, baseline)
    reference = ev.model
    ev.init(engine, candidate)


@torch.inference_mode()
def probe(level, cache=False):
    choices_log = []
    counts, differences = Counter(), Counter()
    changed = set()
    trace = hashlib.sha256()
    with ExitStack() as stack:
        envs = [stack.enter_context(ev.combat.Combat()) for _ in range(16)]
        states = {i: e.run_reset(f"F11FIX{i:06}", ascension=level, swap_potions=True)
                  for i, e in enumerate(envs)}
        for _ in range(2500):
            if not states:
                break
            for state in states.values():
                ev.check(state, level)
            batch = ev.collate([ev.encoder.encode(s) for s in states.values()], ev.CPU)
            choices = []
            for model in (reference, ev.model):
                policy, values = model(batch)
                if not torch.isfinite(policy.probs).all() or not torch.isfinite(values).all():
                    raise ValueError("non-finite inference")
                choices.append(policy.logits.argmax(-1).tolist())
            sizes = batch["action"].mask.sum(1).tolist()
            for i, a, b, size in zip(list(states), *choices, sizes, strict=True):
                state = states[i]
                phase = state["phase"]
                trace.update(f"{i}/{phase}/{size}/{a};".encode())
                if size > 1:
                    if cache:
                        choices_log.append((i, phase, b))
                    counts[phase] += 1
                    differences[phase] += int(a != b)
                    if a != b:
                        changed.add(i)
                nxt = envs[i].run_step(a)
                ev.check(nxt, level)
                ev.encoder.advance(state, nxt, a)
                if nxt["phase"] in ("unsupported", "stopped"):
                    raise ValueError((level, i, nxt["phase"]))
                if nxt["phase"] in ("victory", "game_over"):
                    del states[i]
                else:
                    states[i] = nxt
        if states:
            raise ValueError("truncated reference trajectory")
    if cache:
        return dict(trace=trace.hexdigest(), actions=choices_log)
    return dict(trace=trace.hexdigest(), changed=len(changed),
                phases={p: [differences[p], counts[p]] for p in sorted(counts)})


def weights(r, digest, *, captured=False):
    path = Path("target/f11_route/35.pt") if r == 35 else ev.ROOT / f"{r}.pt"
    if captured:
        path = ev.ROOT / "policy" / f"{r}.pt"
        expected = path.with_suffix(".sha").read_text().strip()
    else:
        expected = R35_SHA if r == 35 else json.loads((ev.ROOT / f"eval-{r}.json").read_bytes())["sha"]
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != expected:
        raise ValueError("checkpoint digest mismatch")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["settings"]
    if not (ck["updates"] == r and cfg["experiment"] == "F11" and
            cfg["initial_sha256"] == ev.PARENT and cfg["visible_schema"] == ev.ancient_inputs.schema(False)
            and cfg["vocabulary_sha256"] == digest and ck["input_version"] == cfg["input_version"] == 7
            and cfg["ascension_schema"] == hashlib.sha256(Path(__file__).with_name("ascension.py").read_bytes()).hexdigest()):
        raise ValueError("wrong checkpoint or schema")
    return sha, ck["model"]


if __name__ == "__main__":
    r = int(sys.argv[1])
    engine, digest = ev.f7.preflight()
    base_sha, base = weights(0, digest)
    sha, model = weights(r, digest)
    with ProcessPoolExecutor(3, mp_context=ev.mp.get_context("spawn"), initializer=init,
                             initargs=(engine, base, model)) as pool:
        levels = dict(zip(LEVELS, pool.map(probe, LEVELS), strict=True))
    if r != 35:
        baseline = json.loads(Path(__file__).with_name("disagreement-35.json").read_bytes())
        if baseline["reference"] != base_sha or any(
                levels[a]["trace"] != baseline["levels"][str(a)]["trace"] for a in LEVELS):
            raise ValueError("R0 replay changed")
    report = dict(round=r, sha=sha, reference=base_sha, levels=levels)
    tmp = ev.ROOT / f"disagreement-{r}.tmp"
    tmp.write_text(json.dumps(report, indent=2)+"\n")
    tmp.replace(tmp.with_suffix(".json"))
