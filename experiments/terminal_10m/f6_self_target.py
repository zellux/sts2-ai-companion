"""Offline F6 target-type sensitivity probe. See f6_self_target.md for usage."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from combat import Combat
from sts2_rl.terminal_10m.env import FullRunEnv
from sts2_rl.terminal_10m.evaluate import load_split
from sts2_rl.terminal_10m.model import RunTransformer
from sts2_rl.terminal_10m.observation import RunEncoder, Tokens, collate


def recordings(paths, encoder, digest):
    """Restore original float32 observations, including instance IDs across draws."""
    for path in paths:
        with path.open() as stream:
            if json.loads(next(stream))["sha256"] != digest:
                raise ValueError(f"Checkpoint mismatch in {path}")
            for line in stream:
                r = json.loads(line)
                if "snapshot" in r:
                    s = r["snapshot"]
                    obs = None
                if r.get("phase") == "combat" and s["status"] == "play":
                    obs = {}
                    for key, data in r["inputs"].items():
                        width, _ = encoder.groups[key]
                        features = np.asarray(data["features"], np.float32).reshape(-1, width)
                        obs[key] = Tokens(features, tuple(np.asarray(i, np.int64) for i in data["ids"]))
                if "indices" in r and obs is not None:
                    actions = [s["actions"][i] for i in r["indices"]]
                    yield obs, s["hand"], actions, r["probabilities"]


def simulated(encoder, model, count):
    with Combat() as engine:
        env = FullRunEnv(engine)
        for seed in load_split("dev")[0][:count]:
            tr = env.reset(seed)
            while not tr.done:
                state = tr.state
                obs = encoder.encode(state)
                policy, _ = model(collate([obs], torch.device("cpu")))
                if state["phase"] == "combat":
                    c = state["combat"]
                    yield obs, c["hand"], c["actions"], policy.probs[0].tolist()
                tr = env.step(int(policy.probs.argmax()))
                encoder.advance(state, tr.state)


def summarize(samples, offsets, model, migrated):
    totals = Counter()
    kinds = Counter()
    deltas = []
    baseline_error = migration_error = 0.
    worst = {}
    for obs, hand, actions, logged in samples:
        totals["states"] += 1
        totals["hand_rows"] += len(hand)
        totals["action_rows"] += len(actions)
        cards = [(hand[a["slot"]] if a["type"] == "play" else a["card"]
                  if a["type"] == "choose_pick" else {}) for a in actions]
        edited = deepcopy(obs)
        affected = False
        for group, rows in [("hand", hand), ("action", cards)]:
            off = offsets[group]
            x = edited[group].features
            for i, card in enumerate(rows):
                if card.get("target_type") in ("Self", "Myself"):
                    assert x[i, off] == 1 and x[i, off + 2] == 0
                    x[i, off], x[i, off + 2] = 0, 1
                    totals[group + "_self"] += 1
                    if group == "hand":
                        kinds[card["kind"]] += 1
                    affected = True
        if not affected:
            continue
        totals["affected"] += 1
        original, v = model(collate([obs], torch.device("cpu")))
        p = original.probs[0].numpy()
        baseline_error = max(baseline_error, float(np.max(abs(p - logged))))
        batch = collate([edited], torch.device("cpu"))
        changed, _ = model(batch)
        same, value = migrated(batch)
        migration_error = max(migration_error, (same.probs - original.probs).abs().max().item(),
                              (v - value).abs().max().item())
        if len(actions) > 1:
            q = changed.probs[0].numpy()
            delta = float(abs(p - q).sum() / 2)
            deltas.append(delta)
            i, j = int(p.argmax()), int(q.argmax())
            totals["migrated_changed"] += int(i != int(same.probs.argmax()))
            labels = [(a["type"], c.get("kind", a.get("potion_kind")), a.get("target"))
                      for a, c in zip(actions, cards, strict=True)]
            totals["label_changed"] += int(labels[i] != labels[j])
            if delta > worst.get("tv", -1):
                worst = dict(tv=delta, before=labels[i], after=labels[j],
                             old_probability=float(p[i]), new_probability=float(q[i]))
            totals["top1_changed"] += int(i != j)
            defend = ("play", "DefendIronclad")
            totals["defend_changed"] += int((labels[i][:2] == defend) != (labels[j][:2] == defend))
    if max(baseline_error, migration_error) > 1e-5:
        raise ValueError("Unexpected baseline or migration error")
    return dict(counts=totals, multiple=len(deltas), kinds=kinds, baseline_max_error=baseline_error,
                largest_policy_shift=worst,
                copied_max_error=migration_error,
                tv_mean_p95_max=[np.mean(deltas), *np.percentile(deltas, [95, 100])] if deltas else [])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("logs", nargs="*", type=Path)
    parser.add_argument("--dev", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(1)
    encoder = RunEncoder(f6=True)
    p = encoder.combat.protocol
    assert p.target_type_to_idx["__UNKNOWN__"] == 0 and p.target_type_to_idx["Self_"] == 2
    offsets = dict(hand=13 + len(p.card_type_to_idx), action=26 + len(p.card_type_to_idx))
    model = RunTransformer(encoder, num_value_heads=5).eval()
    payload = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    assert payload["settings"]["arm"] == "F6"
    model.load_state_dict(payload["model"])
    migrated = deepcopy(model)
    for name, off in offsets.items():
        w = migrated.projections[name].weight
        w[:, off + 2].copy_(w[:, off])
    with Combat() as engine:
        catalog = engine.list_catalog()["ironclad_cards"]
        counts = Counter()
        for c in catalog:
            s = engine.reset(1, encounter=16, deck=[c["kind"]], no_relic=True)
            card, = s["hand"]
            assert c["kind"] == card["kind"]
            counts[card["target_type"] + "/" + card["card_type"]] += 1
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    print(json.dumps(dict(checkpoint=digest, offsets=offsets, catalog=counts)), flush=True)
    if args.logs:
        print(json.dumps({"live": summarize(recordings(args.logs, encoder, digest), offsets, model, migrated)}),
              flush=True)
    if args.dev:
        print(json.dumps({"dev": summarize(simulated(encoder, model, args.dev), offsets, model, migrated)}))


if __name__ == "__main__":
    main()
