"""Mechanism checks for skill_history. Use the same input directory and checkpoints."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from combat import Combat
from . import checkpoint
from .model import RunTransformer
from .observation import RunEncoder, collate
from .skill_history import PANELS, DRAFT, catalog, collect, panel, summarize


def cases(root, encoder):
    for folder, stage, offset in PANELS:
        logs = list(panel(root, folder, stage, offset))
        cards = catalog(logs)
        with Combat() as engine:
            for key, outcome, log in logs:
                for name, idx, state in collect(engine, key, outcome, log, cards):
                    if name in ("lethal", "last"):
                        obs = encoder.encode(state)
                        # Stage2Encoder action columns 24 and 25 are is_lethal
                        # and useful_blk. Keep raw HP and enemy intent intact.
                        column = 24 if name == "lethal" else 25
                        obs["action"].features[:, column] = 0
                        yield stage, name, idx, obs
                    if name in DRAFT:
                        # Replace the fixed rival with a rotating pair of other
                        # real reward candidates from this map.
                        target = DRAFT[name][0]
                        excluded = set(DRAFT[name])
                        choices = []
                        for event in log:
                            if event[0] != "rewards":
                                continue
                            for action in event[6]:
                                c = action.get("card")
                                if c and c["kind"] not in excluded:
                                    choices.append(c)
                                    excluded.add(c["kind"])
                            if len(choices) >= 2:
                                break
                        if len(choices) < 2:
                            continue
                        i = int(key[6:]) % 3
                        menu = choices[:2]
                        menu.insert(i, cards[target])
                        actions = [dict(type="pick_card", card=c, card_index=j, reward_index=0)
                                   for j, c in enumerate(menu)]
                        actions.append(state["actions"][-1])
                        yield stage, name, [i], encoder.encode(dict(state, actions=actions))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("target"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    enc = RunEncoder()
    rows = defaultdict(list)
    for stage, name, idx, obs in cases(args.logs, enc):
        rows[stage, name].append((idx, obs))
    # Restore only the explicit count of existing copies in the candidate
    # features. The deck multiset still reflects the added card.
    for (stage, name), group in list(rows.items()):
        if name not in ("copy", "power"):
            continue
        masked = rows[stage, name + "_masked"]
        for (idx, a), (other_idx, b) in zip(group[::2], group[1::2], strict=True):
            assert idx == other_idx
            delta = b["action"].features - a["action"].features
            assert (delta != 0).sum() <= 1
            assert abs(float(delta.sum())) < 1e-6 or abs(float(delta.sum()) - 1 / 3) < 1e-6
            masked.extend([(idx, a), (idx, dict(b, action=a["action"]))])
    for r in [100, 300, 500, 700, 900, 1220, 1400, 1500, 1700, 1757]:
        model = RunTransformer(enc, num_value_heads=5).eval()
        checkpoint.load_weights(args.weights / f"terminal_10m_f5/tier-{r:03}.pt", model)
        result = defaultdict(dict)
        for (stage, name), group in rows.items():
            scores = []
            for start in range(0, len(group), 96):
                batch = group[start:start + 96]
                p = model(collate([obs for _, obs in batch], torch.device("cpu")))[0].probs.tolist()
                scores.extend(sum(v[i] for i in idx) for (idx, _), v in zip(batch, p, strict=True))
            result[stage][name] = summarize(scores)
        print(json.dumps([f"R{r}", result]), flush=True)


if __name__ == "__main__":
    main()
