"""Collect greedy F5 trajectories for auditing player heuristics."""

from contextlib import ExitStack
import gzip
import json
from pathlib import Path

import torch

from combat import Combat
from ..optim.it12_boss_search import predict
from .boss_ablation import alternatives, card_choice
from .env import FullRunEnv, legal_actions
from .preference_pair import RunEncoder, load
from .observation import collate

OUT = Path("target/f5_player")
WEIGHTS = "tier-700.pt"
MULTI = set("TwinStrike SwordBoomerang Conflagration Thrash FightMe".split())


@torch.inference_mode()
def collect():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    encoder = RunEncoder()
    device = torch.device("cuda")
    model = load(WEIGHTS, encoder, device)
    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in range(128)]
        for start in range(0, 512, 128):
            active = {}
            for i, engine in enumerate(engines):
                seed = f"F5PLAYER{start + i}"
                env = FullRunEnv(engine)
                env.reset(seed)
                active[seed] = env
            with gzip.open(OUT / f"trace{start}.gz", "wt", compresslevel=1) as log:
                while active:
                    states = {k: e.current.state for k, e in active.items()}
                    batch = []
                    offsets = {}
                    for k, s in states.items():
                        acts = legal_actions(s)
                        if len(acts) > 1:
                            offsets[k] = len(batch)
                            batch.append(s)
                            if s["phase"] == "rewards" and any(map(card_choice, acts)):
                                batch.extend(dict(s, boss_id=b) for b in alternatives(k, s))
                    scores = predict(batch, model, encoder, device)
                    for k, s in states.items():
                        pos = offsets.get(k)
                        probs = scores[pos] if pos is not None else [1.0]
                        idx = probs.index(max(probs))
                        probe = []
                        if (
                            s["phase"] == "rewards"
                            and pos is not None
                            and any(map(card_choice, legal_actions(s)))
                        ):
                            probe = [p.index(max(p)) for p in scores[pos + 1 : pos + 3]]
                        combat = s.get("combat") or {}
                        keep = s["phase"] != "combat" or combat["room"] == "Boss"
                        step = active[k].steps
                        t = active[k].step(idx)
                        record = [
                            k,
                            step,
                            idx,
                            s if keep else None,
                            probe,
                            (t.truncation or t.state["phase"]) if t.done else None,
                        ]
                        log.write(json.dumps(record, separators=(",", ":")) + "\n")
                        if t.done:
                            del active[k]
            print(start + 128, flush=True)


def read(limit=512):
    for start in range(0, limit, 128):
        with gzip.open(OUT / f"trace{start}.gz", "rt") as log:
            for line in log:
                yield json.loads(line)


def targets(actions):
    return [
        [
            j
            for j, act in enumerate(actions)
            if act.get("purpose") == "remove" and act["card"]["kind"] == name and not act["card"]["upgraded"]
        ]
        for name in ("StrikeIronclad", "DefendIronclad")
    ]


@torch.inference_mode()
def branches():
    """Replay to the first affordable Act 1 shop, then pay for either base removal."""
    torch.set_num_threads(1)
    encoder = RunEncoder()
    device = torch.device("cuda")
    model = load(WEIGHTS, encoder, device)
    prefixes, shops, ends = {}, {}, {}
    for k, step, idx, s, _, end in read(256):
        if end:
            ends[k] = end
        if k in shops:
            continue
        prefix = prefixes.setdefault(k, [])
        if s and s["phase"] == "shop" and s["act_index"] == 0:
            rm = next(
                (
                    j
                    for j, a in enumerate(s["actions"])
                    if a["type"] == "remove_card" and a["price"] <= s["gold"]
                ),
                None,
            )
            if rm is not None:
                shops[k] = (s, rm)
                continue
        prefix.append(idx)
    rows = {}
    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in range(128)]
        for start in range(0, len(shops), 128):
            roots = {}
            for e, k in zip(engines, list(shops)[start : start + 128]):
                env = FullRunEnv(e)
                env.reset(k)
                for idx in prefixes[k]:
                    env.step(idx)
                s, rm = shops[k]
                assert env.current.state["actions"] == s["actions"]
                sel = env.step(rm).state
                if not all(targets(sel["actions"])):
                    continue
                e.run_save()
                roots[k] = (e, sel)
                rows[k] = dict(floor=s["total_floor"], free=ends[k], price=s["actions"][rm]["price"])
            for k, p in zip(roots, predict([s for _, s in roots.values()], model, encoder, device)):
                actions = roots[k][1]["actions"]
                st, de = targets(actions)
                choice = actions[p.index(max(p))]
                rows[k].update(
                    idx=p.index(max(p)),
                    choice=choice.get("card", {}).get("kind", choice["type"]),
                    prefer_strike=max(p[j] for j in st) > max(p[j] for j in de),
                )
            for k, (_, state) in roots.items():
                obs = encoder.encode(state)
                col = encoder.combat.action_feat_dim + encoder.macro.s7d_action_feat_dim + 2
                st, de = targets(state["actions"])
                f = obs["action"].features
                assert f[st[0], col] == 1 and f[de[0], col + 1] == 1
                f[:, col : col + 2] = 0
                scores = model(collate([obs], device))[0].logits[0]
                rows[k]["masked_strike"] = bool(scores[st].max() > scores[de].max())
                rows[k]["masked_choice"] = (
                    state["actions"][int(scores.argmax())].get("card", {}).get("kind", "cancel")
                )
            for kind in ("strike", "defend", "policy"):
                active = {}
                for k, (engine, sel) in roots.items():
                    env = FullRunEnv(engine)
                    state = engine.run_load()
                    assert state["actions"] == sel["actions"]
                    env.current = env._transition(state)
                    env.steps = len(prefixes[k]) + 1
                    idx = (
                        rows[k]["idx"]
                        if kind == "policy"
                        else targets(state["actions"])[int(kind == "defend")][0]
                    )
                    nxt = env.step(idx).state
                    assert len(nxt["deck"]) == len(state["deck"]) - 1
                    assert nxt["gold"] == state["gold"] - rows[k]["price"]
                    active[k] = env
                while active:
                    keys = [k for k, e in active.items() if len(legal_actions(e.current.state)) > 1]
                    ps = predict([active[k].current.state for k in keys], model, encoder, device)
                    choices = {k: p.index(max(p)) for k, p in zip(keys, ps)}
                    for k in list(active):
                        t = active[k].step(choices.get(k, 0))
                        if t.done:
                            rows[k][kind] = [
                                t.truncation or t.state["phase"],
                                t.state["act_index"],
                                t.state["total_floor"],
                            ]
                            del active[k]
                print(start, kind, len(roots), flush=True)
    (OUT / "branches.json").write_text(json.dumps(rows))


def summarize():
    from collections import Counter, defaultdict
    import numpy as np
    from .preference_pair import ROOT, sha256

    enc = RunEncoder()
    protocol = enc.combat.protocol
    powers = protocol.power_to_idx
    stats = Counter()
    stages = [Counter() for _ in range(3)]
    shops, entered = set(), {}
    elite = Counter()
    boss = defaultdict(Counter)
    end = {}
    amounts = defaultdict(Counter)
    unseen = Counter()
    decks = []
    aoe = set("Breakthrough Conflagration HowlFromBeyond PactsEnd Stomp Thunderclap Whirlwind".split())
    multi = MULTI
    named = set("Breakthrough Whirlwind Armaments PrimalForce Offering Rupture".split())
    for k, step, i, s, probe, terminal in read():
        if terminal:
            end[k] = terminal
        if not s:
            continue
        act = s["act_index"]
        r = stages[act]
        a = legal_actions(s)
        pick = a[i]
        kind = pick.get("card", {}).get("kind", "")
        phase = s["phase"]
        if phase == "combat":
            c = s["combat"]
            name = s["boss_id"]
            if (k, act) not in entered:
                entered[k, act] = name
                boss[name]["arrivals"] += 1
                if act == 0:
                    stats["act1_elites_" + str(elite[k])] += 1
                    stats["act1_aoe"] += any(z["kind"] in aoe for z in s["deck"])
                if act == 2:
                    decks.append(len(s["deck"]))
            player = dict(c["player"]["powers"])
            for power in player:
                if power not in powers:
                    unseen["player/" + power] += 1
            if "ChainsOfBinding" in player:
                stats["chains"] += 1
                stats["bound_markers"] += any("Bound" in str(z) for z in c["hand"])
            for enemy in c["enemies"]:
                if enemy["hp"] <= 0:
                    continue
                for power, amt in enemy["powers"]:
                    if power not in powers:
                        unseen["enemy/" + power] += 1
                    if power in ("WitheringPresence", "Slippery", "Plow", "Sandpit", "Intangible"):
                        amounts[power][amt] += 1
                        if len(c["enemies"]) == 1:
                            col = 8 + enc.combat.num_intents + powers[power]
                            actual = enc.encode(s)["enemy"].features[0, col]
                            assert np.isclose(actual, np.clip(amt / protocol.norm["power_scale"], -5, 5))
                    if power == "WitheringPresence":
                        stats["wither_in_hand"] += any(z["kind"] == "Wither" for z in c["hand"])
            continue
        if phase == "map" and pick["type"] == "choose_node":
            opts = {z["point_type"] for z in a if z["type"] == "choose_node"}
            if "Elite" in opts and len(opts) > 1:
                r["elite_choice"] += 1
                r["elite_taken"] += pick["point_type"] == "Elite"
            if act == 0 and pick["point_type"] == "Elite":
                elite[k] += 1
            if "Monster" in opts and opts & {"RestSite", "Unknown"}:
                r["route_choice"] += 1
                r["route_quiet"] += pick["point_type"] in ("RestSite", "Unknown")
                r["route_monster"] += pick["point_type"] == "Monster"
        if phase == "shop":
            if any(z["type"] == "remove_card" and z["price"] <= s["gold"] for z in a):
                shops.add((k, s["total_floor"], act))
            if pick["type"] == "remove_card":
                r["paid"] += 1
        if pick.get("purpose") == "remove":
            r["remove_" + kind] += 1
        if pick.get("purpose") == "upgrade" and any(z.get("card", {}).get("kind") == "Bash" for z in a):
            r["bash_available"] += 1
            r["bash_upgraded"] += kind == "Bash"
        if phase == "rewards" and (card_choice(pick) or pick["type"] == "proceed"):
            offered = {z["card"]["kind"] for z in a if z["type"] == "pick_card"}
            if not offered:
                continue
            r["offers"] += 1
            for z in a:
                if z["type"] == "pick_card" and z["card"]["card_type"] == "Skill":
                    r["skills"] += 1
                    r["block_key"] += "gains_block" in z["card"]
            r["skips"] += pick["type"] in ("skip_reward", "proceed")
            for card in offered & named:
                r[card + "_seen"] += 1
                r[card + "_taken"] += kind == card
            if offered & aoe:
                r["aoe_seen"] += 1
                r["aoe_taken"] += kind in aoe
            if act == 0 and offered & multi:
                counter = boss[s["boss_id"]]
                counter["multi_seen"] += 1
                counter["multi_taken"] += kind in multi
            if probe and card_choice(pick):
                r["probe"] += 1
                for key, j in zip(("hidden", "wrong"), probe):
                    if j != i:
                        r[key + ("_change" if card_choice(a[j]) else "_other")] += 1
    assert len(end) == 512
    for _, _, act in shops:
        stages[act]["affordable_shops"] += 1
    for (k, act), name in entered.items():
        if act == 2:
            boss[name]["wins"] += end[k] == "victory"
    assert len(decks) == sum(v["arrivals"] for v in boss.values() if "wins" in v)
    stats["boss3_deck_median"] = float(np.median(decks))
    stats["boss3_deck_le20"] = sum(x <= 20 for x in decks)
    stats["boss3_count"] = len(decks)
    result = dict(
        weights=sha256(ROOT / WEIGHTS),
        ends=Counter(end.values()),
        stages=stages,
        stats=stats,
        boss=boss,
        amounts=amounts,
        unknown=unseen,
        chains_index=powers.get("ChainsOfBinding"),
    )
    return result


@torch.inference_mode()
def vantom():
    """Rescore the same Act 1 screens with only the upcoming boss ID changed."""
    from collections import Counter
    from ..stage6.protocol import ALL_BOSS_IDS

    torch.set_num_threads(1)
    enc = RunEncoder()
    device = torch.device("cuda")
    model = load(WEIGHTS, enc, device)
    screens = []
    counts = Counter()
    for k, step, i, s, probe, terminal in read():
        if not s or s["act_index"] or s["phase"] != "rewards":
            continue
        a = s["actions"]
        if not (card_choice(a[i]) or a[i]["type"] == "proceed"):
            continue
        slots = [j for j, z in enumerate(a) if z["type"] == "pick_card" and z["card"]["kind"] in MULTI]
        if slots:
            screens.append((s, slots))
    for start in range(0, len(screens), 64):
        part = screens[start : start + 64]
        batch = [dict(s, boss_id=b) for s, _ in part for b in ALL_BOSS_IDS[1:4]]
        ps = predict(batch, model, enc, device)
        for j, (s, slots) in enumerate(part):
            picks = [p.index(max(p)) for p in ps[3 * j : 3 * j + 3]]
            counts["screens"] += 1
            for b, idx in zip(ALL_BOSS_IDS[1:4], picks):
                counts[b] += idx in slots
            counts["any_switch"] += len(set(picks)) > 1
            counts["multi_switch"] += len({idx in slots for idx in picks}) > 1
    return counts


@torch.inference_mode()
def alternatives_play():
    """Force the first eligible reward or upgrade, retaining all earlier decisions."""
    torch.set_num_threads(1)
    enc = RunEncoder()
    device = torch.device("cuda")
    model = load(WEIGHTS, enc, device)
    prefixes, ends, first_rest, prev = {}, {}, {}, {}
    cases = {"Armaments": {}, "Bash": {}}
    for k, step, idx, s, _, end in read():
        if end:
            ends[k] = end
        prefix = prefixes.setdefault(k, [])
        if s and not s["act_index"] and s["phase"] != "combat":
            acts = s["actions"]
            choice = acts[idx]
            if s["phase"] == "rest_site":
                first_rest.setdefault(k, s["total_floor"])
            eligible = None
            if s["phase"] == "rewards" and choice["type"] in ("pick_card", "proceed"):
                eligible = "Armaments"
            if (
                s["phase"] == "card_select"
                and first_rest.get(k) == s["total_floor"]
                and choice.get("purpose") == "upgrade"
                and prev.get(k) == "SMITH"
                and not any(c["kind"] == "Uppercut" for c in s["deck"])
            ):
                eligible = "Bash"
            if eligible and k not in cases[eligible]:
                for j, z in enumerate(acts):
                    if z.get("card", {}).get("kind") == eligible:
                        cases[eligible][k] = (prefix.copy(), acts, idx, j)
                        break
            prev[k] = choice.get("kind", "")
        prefix.append(idx)
    out = {}
    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in range(128)]
        for kind, roots in cases.items():
            out[kind] = {}
            for start in range(0, len(roots), 128):
                active = {}
                for e, k in zip(engines, list(roots)[start : start + 128]):
                    prefix, acts, idx, j = roots[k]
                    env = FullRunEnv(e)
                    env.reset(k)
                    for action in prefix:
                        env.step(action)
                    assert env.current.state["actions"] == acts
                    t = env.step(j)
                    assert any(
                        z["kind"] == kind and (kind != "Bash" or z["upgraded"]) for z in t.state["deck"]
                    )
                    out[kind][k] = dict(
                        baseline=ends[k],
                        same=idx == j,
                        passed=False,
                        original=acts[idx].get("card", {}).get("kind", "skip"),
                    )
                    active[k] = env
                while active:
                    keys = [k for k, e in active.items() if len(legal_actions(e.current.state)) > 1]
                    ps = predict([active[k].current.state for k in keys], model, enc, device)
                    choices = {k: p.index(max(p)) for k, p in zip(keys, ps)}
                    for k in list(active):
                        t = active[k].step(choices.get(k, 0))
                        if t.done:
                            out[kind][k].update(
                                end=t.truncation or t.state["phase"], passed=t.state["act_index"] > 0
                            )
                            del active[k]
                print(kind, start, len(out[kind]), flush=True)
    (OUT / "other.json").write_text(json.dumps(out))


def report():
    import numpy as np
    from collections import Counter

    result = summarize()
    reached = {k for k, _, _, s, _, _ in read() if s and s["act_index"] >= 1}
    result["vantom"] = vantom()
    data = json.loads((OUT / "branches.json").read_text())
    results = dict(
        n=len(data),
        choices=Counter(r["choice"] for r in data.values()),
        strike=sum(r["prefer_strike"] for r in data.values()),
        masked_strike=sum(r["masked_strike"] for r in data.values()),
        changed=sum(r["choice"] != r["masked_choice"] for r in data.values()),
    )
    results["free_act2"] = sum(k in reached for k in data)
    scores = {"free": np.array([r["free"] == "victory" for r in data.values()], int)}
    for kind in ("strike", "defend", "policy"):
        outcomes = [r[kind] for r in data.values()]
        results[kind + "_end"] = Counter(x[0] for x in outcomes)
        results[kind + "_act2"] = sum(x[1] >= 1 for x in outcomes)
        scores[kind] = np.array([x[0] == "victory" for x in outcomes], int)
    results["wins"] = {k: int(v.sum()) for k, v in scores.items()}
    for a, b in [
        ("defend", "strike"),
        ("free", "defend"),
        ("free", "strike"),
        ("free", "policy"),
        ("defend", "policy"),
    ]:
        d = scores[a] - scores[b]
        ci = np.quantile(np.random.default_rng(42).choice(d, (10000, len(d))).mean(1) * 100, [0.025, 0.975])
        results[a + "_minus_" + b] = dict(
            gain=int((d > 0).sum()),
            loss=int((d < 0).sum()),
            delta=round(float(100 * d.mean()), 3),
            ci=ci.round(3).tolist(),
        )
    result["branches"] = results
    other = json.loads((OUT / "other.json").read_text())
    assert set(other) == {"Bash", "Armaments"}
    for key, rows in other.items():
        base = np.array([r["baseline"] == "victory" for r in rows.values()], int)
        forced = np.array([r["end"] == "victory" for r in rows.values()], int)
        d = forced - base
        ci = np.quantile(np.random.default_rng(42).choice(d, (10000, len(d))).mean(1) * 100, [0.025, 0.975])
        result[key] = dict(
            n=len(rows),
            base=int(base.sum()),
            baseline_act2=sum(k in reached for k in rows),
            forced_act2=sum(r["passed"] for r in rows.values()),
            forced=int(forced.sum()),
            already=sum(r["same"] for r in rows.values()),
            gain=int((d > 0).sum()),
            loss=int((d < 0).sum()),
            delta=round(float(100 * d.mean()), 3),
            ci=ci.round(3).tolist(),
            endpoints=Counter(r["end"] for r in rows.values()),
            original=Counter(r["original"] for r in rows.values()),
        )
    Path("experiments/terminal_10m/f5_player.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("collect", "branches", "alternatives", "report"))
    {"alternatives": alternatives_play, "collect": collect, "branches": branches, "report": report}[
        parser.parse_args().task
    ]()
