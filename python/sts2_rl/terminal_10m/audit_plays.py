"""Audit F6 greedy dev trajectories offline. Diagnostic evidence never enters observations."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import torch

from combat import Combat, ENGINE
from .checkpoint import load_weights
from .env import FullRunEnv
from .evaluate import load_split
from .learning import Choice, play_episode, policy_episodes
from .model import RunTransformer
from .observation import RunEncoder


class AuditCombat(Combat):
    def __init__(self, logs):
        super().__init__()
        self.logs = logs

    def run_reset(self, seed, **kwargs):
        self.log = self.logs[seed] = []
        self.state = self._request(op="run_reset", seed=seed, audit_play=True, **kwargs)
        return self.state

    def run_step(self, index):
        before = self.state
        self.state = self._request(op="run_step", index=index, audit_play=True)
        evidence = self.state.pop("_audit", None)
        self.log.append((before.get("combat"), evidence))
        return self.state


def audit(episodes, logs, scale):
    counts = Counter()
    issues = []
    for ep in episodes:
        for step, (obs, choice, (combat, raw)) in enumerate(zip(
                ep.observations, ep.choices, logs[ep.seed], strict=True)):
            if not combat:
                continue
            act = combat["actions"][choice.action]
            if act["type"] != "play":
                continue
            counts["plays"] += 1
            card = combat["hand"][act["slot"]]
            preview = act["preview"]
            row = obs["action"].features[choice.action]
            if raw is None or (act["card_id"], act["target"]) != (raw["card_id"], raw["target"]):
                raise ValueError(f"Bridge action mismatch at {ep.seed} step {step}")
            detail = dict(seed=ep.seed, step=step, action=choice.action, card=card["kind"],
                          upgraded=card["upgraded"], encounter=combat["encounter"],
                          preview=preview, engine=raw)
            for field in ("Damage", "Block"):
                values = [v for k, v in raw["vars"] if k in (field, "Calculated" + field)]
                if not values:
                    continue
                counts[field + "_checked"] += 1
                if max(0, *values) != preview[field.lower()]:
                    counts[field + "_overrides"] += 1
                    issues.append(dict(detail, check=field))
            if round(row[13] * scale) != preview["damage"]:
                raise ValueError(f"Encoder damage mismatch at {ep.seed} step {step}")
            if card["card_type"] != "Attack":
                continue
            counts["attacks"] += 1
            if act["target"] is None:
                counts["untargeted"] += 1
                continue
            if "hits" not in raw or pending_choice(logs[ep.seed], step):
                counts["unresolved"] += 1
                continue
            enemy = next(e for e in combat["enemies"] if e["id"] == act["target"])
            hits = [h for h in raw["hits"] if h[0] == act["target"]]
            hp = enemy["hp"]
            lost = sum(h[2] for h in hits)
            predicted = min(hp, round(row[23] * scale))
            actual = min(hp, lost)
            counts["resolved"] += 1
            flags = []
            if predicted != actual:
                flags.append("hp")
            if raw.get("remaining") is not None:
                counts["lethal_checked"] += 1
                if bool(row[24]) != (raw["remaining"] <= 0):
                    flags.append("lethal")
            if enemy["block"]:
                counts["blocked"] += 1
            if len(combat["enemies"]) > 1:
                counts["multi_enemy"] += 1
            if flags:
                counts.update(flags)
                issues.append(dict(detail, check=flags, predicted=predicted, actual=actual,
                                   hp=hp, block=enemy["block"], powers=enemy["powers"],
                                   player_powers=combat["player"]["powers"], relics=combat["relics"]))
    return dict(counts=counts, issues=issues)


def pending_choice(log, step):
    successor = log[step + 1][0] if step + 1 < len(log) else None
    return successor is not None and successor["status"] != "play"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay", type=Path, help="reuse recorded actions, bypass policy inference")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()
    torch.set_num_threads(1)
    encoder = RunEncoder(f6=True)
    model = RunTransformer(encoder, num_value_heads=5, value_logits=True)
    load_weights(args.checkpoint, model)
    device = torch.device(args.device)
    model.eval()
    if not args.replay:
        model.to(device)
    logs = {}
    seeds = load_split("dev")[0][:args.count]
    with ExitStack() as stack:
        if args.replay:
            source = json.loads(args.replay.read_text())
            if source["checkpoint"] != hashlib.sha256(args.checkpoint.read_bytes()).hexdigest():
                raise ValueError("Wrong checkpoint for replay")
            env = FullRunEnv(stack.enter_context(AuditCombat(logs)))
            runs = []
            for seed, actions in source["actions"].items():
                it = iter(actions)
                ep = play_episode(env, encoder, seed, lambda state, obs: Choice(next(it)))
                if len(ep.choices) != len(actions) or ep.end.state["phase"] != source["phases"][seed]:
                    raise ValueError(f"Replay diverged for {seed}")
                runs.append(ep)
        else:
            envs = [FullRunEnv(stack.enter_context(AuditCombat(logs))) for _ in range(min(30, len(seeds)))]
            runs = policy_episodes(envs, encoder, seeds, model, device, greedy=True)
    report = audit(runs, logs, encoder.combat.protocol.norm["damage_scale"])
    report.update(replay=str(args.replay) if args.replay else None, bridge=hashlib.sha256(ENGINE.read_bytes()).hexdigest(),
                  checkpoint=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  phases={ep.seed: ep.end.state["phase"] for ep in runs},
                  actions={ep.seed: [c.action for c in ep.choices] for ep in runs})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report))
    print(report["counts"])


if __name__ == "__main__":
    main()
