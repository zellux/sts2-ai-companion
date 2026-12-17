"""Compare policy choices on paired reward offers and engine-generated opening hands."""
from contextlib import ExitStack
from pathlib import Path
import json

import numpy as np
import torch

from combat import Combat
from ..optim.it12_boss_search import predict
from . import checkpoint
from .evaluate_boss import sha256
from .env import FullRunEnv, legal_actions
from .model import RunTransformer
from .observation import RunEncoder, collate
from .representation_probe import inputs

ROOT = Path("target/terminal_10m_f5")
CACHE = Path("target/f5_atlas/preference_states.json")
N = 256


def play_ids(s, kind):
    c = s["combat"]
    return [i for i, a in enumerate(c["actions"]) if a["type"] == "play"
            and c["hand"][a["slot"]]["kind"] == kind]


def opening(engine, original, pick):
    """Swap hand and draw slots, keeping the multiset of cards in the deck identical."""
    if original["phase"] != "combat":
        return {}
    c = original["combat"]
    ids = {x["id"] for x in c["hand"]}
    deck = original["deck"]
    if c["energy"] < 3 or any(i >= len(deck) for i in ids):
        return {}
    if any(deck[x["id"]]["kind"] != x["kind"] for x in c["hand"]):
        return {}
    if any(x["kind"] in ("Cinder", "EvilEye", "ShrugItOff", "PerfectedStrike") for x in deck):
        return {}
    slots = [i for i, x in enumerate(deck) if not x["upgraded"] and
             x["kind"] in ("StrikeIronclad", "DefendIronclad")]
    hand, draw = [[i for i in slots if (i in ids) == present] for present in (True, False)]
    if len(hand) < 3 or not draw:
        return {}
    names = ["CINDER", "PERFECTED_STRIKE", "EVIL_EYE", "SHRUG_IT_OFF"]
    result = {}
    for name, order in [("eye", [0, 1, 2, 3]), ("shrug", [0, 1, 3, 2]),
                        ("cinder", [2, 3, 0, 1]), ("perfected", [2, 3, 1, 0])]:
        engine.run_load("open")
        engine.run_deck_probe([dict(index=i, id=names[j]) for i, j in zip(hand[:3]+draw[:1], order)])
        state = engine.run_step(pick)
        if state["phase"] != "combat" or state["combat"]["status"] != "play":
            return {}
        result[name] = state
        if name in ("cinder", "perfected"):
            inds = play_ids(state, "Cinder" if name == "cinder" else "PerfectedStrike")
            if inds:
                result["after_" + name] = engine.run_step(inds[0])
    return result


def collect(model, enc, device):
    rewards, fights = {}, {}
    with ExitStack() as stack:
        engines = [stack.enter_context(Combat()) for _ in range(128)]
        for offset in range(0, N, len(engines)):
            envs = {}
            for i, engine in enumerate(engines):
                seed = offset+i
                envs[seed] = FullRunEnv(engine)
                envs[seed].reset(f"F5COND{seed}")
            visited = set()
            while envs:
                states = {k: e.current.state for k, e in envs.items()}
                keys = [k for k, s in states.items() if len(legal_actions(s)) > 1]
                ps = predict([states[k] for k in keys], model, enc, device)
                choices = {k: p.index(max(p)) for k, p in zip(keys, ps, strict=True)}
                for k, s in states.items():
                    env = envs[k]
                    pick = choices.get(k, 0)
                    if s["phase"] == "map" and k not in visited:
                        visited.add(k)
                        e = env.engine
                        e.run_save("open")
                        branch = opening(e, e.run_step(pick), pick)
                        if branch:
                            fights[k] = branch
                        if e.run_load("open") != s:
                            raise RuntimeError("opening restore mismatch")
                    if (s["total_floor"] >= 5 and s["phase"] == "rewards" and
                            sum(a["type"] == "pick_card" for a in s["actions"]) == 3):
                        rewards[k] = s
                        del envs[k]
                    elif s["act_index"] > 0 or env.step(pick).done:
                        del envs[k]
            print("reward and opening states", len(rewards), len(fights), flush=True)
    CACHE.write_text(json.dumps(dict(rewards=rewards, fights=fights, checkpoint=sha256(ROOT/"tier-580.pt"))))


def load(name, enc, device):
    model = RunTransformer(enc)
    checkpoint.load_weights(ROOT/name, model)
    return model.eval().to(device)


def reward_sets(data, cards, relics):
    # Fixed head-to-head, a third actual offer and skip. Non-card rewards are held out.
    for label, source, control, target, rival in [
        ("draft_eye", "Cinder", "PerfectedStrike", "EvilEye", "ShrugItOff"),
        ("draft_eye_alt", "Cinder", "Uppercut", "EvilEye", "ShrugItOff"),
        ("draft_cinder", "EvilEye", "ShrugItOff", "Cinder", "PerfectedStrike"),
        ("draft_exhaust", "BurningPact", "ShrugItOff", "EvilEye", "Taunt"),
        ("draft_strength", "Inflame", "Rupture", "TwinStrike", "Headbutt"),
        ("draft_dummy", "StrikeDummy", None, "TwinStrike", "Headbutt"),
        ("draft_ashes", "CharonsAshes", None, "Cinder", "PerfectedStrike"),
    ]:
        trials = []
        for seed, s in data["rewards"].items():
            owned = {x["kind"] for x in s["deck"] + s["relics"]}
            excluded = {source, control, target, rival}
            if owned & (excluded | {"MoltenEgg", "ToxicEgg", "FrozenEgg"}):
                continue
            third = next((a["card"] for a in s["actions"] if a["type"] == "pick_card"
                          and a["card"]["kind"] not in excluded), None)
            if third is None:
                continue
            offer = [cards[target], cards[rival], third]
            if int(seed) % 2:
                offer.reverse()
            actions = [dict(type="pick_card", card=c, card_index=j, reward_index=0)
                       for j, c in enumerate(offer)]
            actions.append(dict(type="skip_reward", reward_index=0, reward_kind="card"))
            pair = []
            for item in (control, source):
                t = dict(s, actions=actions)
                if item in cards:
                    t["deck"] = s["deck"] + [cards[item]]
                elif item:
                    t["relics"] = s["relics"] + [relics[item]]
                pair.append((t, [offer.index(cards[target])], [1]))
            trials.append(pair)
        yield label, trials


def natural_sets(data, cards, relics):
    # Keep two real competitors and compare the focal reward with skip. Use the
    # same contexts for the no-card and matched-control contrasts.
    for key, source, control, target in [
        ("eye", "Cinder", "PerfectedStrike", "EvilEye"),
        ("shrug", "Cinder", "PerfectedStrike", "ShrugItOff"),
        ("cinder", "EvilEye", "ShrugItOff", "Cinder"),
        ("uppercut", "EvilEye", "ShrugItOff", "Uppercut"),
        ("dummy_strike", "StrikeDummy", None, "TwinStrike"),
        ("dummy_plain", "StrikeDummy", None, "Headbutt"),
        ("twin", "Inflame", "Rupture", "TwinStrike"),
        ("slam", "Impervious", "FlameBarrier", "BodySlam"),
        ("pain", "BurningPact", "ShrugItOff", "FeelNoPain"),
    ]:
        pairs, matched = [], []
        for seed, s in data["rewards"].items():
            exclude = {source, control, target}
            if key in ("eye", "shrug"):
                exclude.update(["EvilEye", "ShrugItOff"])
            if key in ("cinder", "uppercut"):
                exclude.update(["Cinder", "Uppercut"])
            if key.startswith("dummy_"):
                exclude.update(["TwinStrike", "Headbutt"])
            owned = {x["kind"] for x in s["deck"] + s["relics"]}
            if owned & (exclude | {"MoltenEgg", "ToxicEgg", "FrozenEgg"}):
                continue
            options = [a["card"] for a in s["actions"] if a["type"] == "pick_card"
                       and a["card"]["kind"] not in exclude]
            if len(options) < 2:
                continue
            pos = int(seed) % 3
            offer = options[:2]
            offer.insert(pos, cards[target])
            actions = [dict(type="pick_card", card=c, card_index=j, reward_index=0)
                       for j, c in enumerate(offer)]
            actions.append(dict(type="skip_reward", reward_index=0, reward_kind="card"))
            def make(item):
                state = dict(s, actions=actions)
                if item in cards:
                    state["deck"] = s["deck"] + [cards[item]]
                elif item in relics:
                    state["relics"] = s["relics"] + [relics[item]]
                return state, [pos], [3]
            base, other, partner = map(make, (None, control, source))
            pairs.append((base, partner))
            matched.append((other, partner))
        yield "add_" + key, pairs
        if control:
            yield "swap_" + key, matched


def combat_sets(data):
    for label, left, right, target, rival in [
        ("play_cinder", "shrug", "eye", "Cinder", "PerfectedStrike"),
        ("play_eye_before", "perfected", "cinder", "EvilEye", "ShrugItOff"),
        ("play_eye_after", "after_perfected", "after_cinder", "EvilEye", "ShrugItOff")
    ]:
        trials = []
        for branch in data["fights"].values():
            pair = []
            for k in (left, right):
                s = branch.get(k)
                if not s or s["phase"] != "combat":
                    break
                a, b = play_ids(s, target), play_ids(s, rival)
                if not a or not b:
                    break
                if label == "play_eye_after":
                    assert all(s["combat"]["actions"][i]["preview"]["block"] == 8 for i in a+b)
                pair.append((s, a, b))
            if len(pair) != 2:
                continue
            if label != "play_eye_after":
                l, r = [x[0]["combat"] for x in pair]
                assert l["deck"] == r["deck"] and l["enemies"] == r["enemies"]
                assert l["player"] == r["player"] and l["energy"] == r["energy"]
                assert pair[0][1:] == pair[1][1:]
            trials.append(pair)
        yield label, trials


@torch.inference_mode()
def evaluate(trials, model, enc, device):
    x = []
    for start in range(0, len(trials), 64):
        batch = [case for pair in trials[start:start+64] for case in pair]
        logits = model(collate([enc.encode(s) for s, _, _ in batch], device))[0].logits.cpu()
        for row, (s, a, b) in zip(logits, batch, strict=True):
            # Sum probabilities across enemy targets for each attack.
            delta = row[a].logsumexp(0) - row[b].logsumexp(0)
            x.append([float(delta), float(delta.sigmoid()), float(row[a].exp().sum()),
                      int(row.argmax()) in a, float(delta) > 0])
    values = np.asarray(x).reshape(-1, 2, 5)
    diff = values[:, 1] - values[:, 0]
    n = len(values)
    indices = np.random.default_rng(580).integers(n, size=(5000, n))
    out = dict(n=n)
    for i, key in enumerate(["log_ratio", "pair_share", "policy_share", "top_choice", "beats_rival"]):
        v = diff[:, i]
        out[key] = dict(control=values[:, 0, i].mean(), partner=values[:, 1, i].mean(),
                        delta=v.mean(), ci95=np.quantile(v[indices].mean(1), [.025, .975]).tolist(),
                        up=int((v > 0).sum()), down=int((v < 0).sum()))
    return out, values


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    enc, device = RunEncoder(), torch.device("cuda")
    model = load("tier-580.pt", enc, device)
    if not args.reuse:
        collect(model, enc, device)
    data = json.loads(CACHE.read_text())
    assert data["checkpoint"] == sha256(ROOT/"tier-580.pt")
    with Combat() as e:
        cards, relics = inputs(e)
    cards = {c["kind"]: dict(c, upgraded=0, upgradable=True) for c in cards}
    relics = {r["kind"]: r for r in relics}
    cases = dict(reward_sets(data, cards, relics))
    cases.update(combat_sets(data))
    cases.update(natural_sets(data, cards, relics))
    result = {}
    for name in ("tier-580.pt", "initial.pt", "tier-640.pt"):
        if name != "tier-580.pt":
            model = load(name, enc, device)
        results = {k: evaluate(v, model, enc, device) for k, v in cases.items()}
        stats = {k: v[0] for k, v in results.items()}
        for label, focal, ref in [("add", "eye", "shrug"), ("swap", "eye", "shrug"),
                                  ("add", "cinder", "uppercut"), ("swap", "cinder", "uppercut"),
                                  ("add", "dummy_strike", "dummy_plain")]:
            a, b = [results[label + "_" + k][1] for k in (focal, ref)]
            diff = (a[:, 1] - a[:, 0]) - (b[:, 1] - b[:, 0])
            boot = np.random.default_rng(580).integers(len(diff), size=(5000, len(diff)))
            stats[label+"_"+focal]["net_of_"+ref] = {
                key: dict(delta=diff[:, i].mean(),
                          ci95=np.quantile(diff[:, i][boot].mean(1), [.025, .975]).tolist())
                for key, i in [("log_ratio", 0), ("policy_share", 2)]}
        result[name] = dict(checkpoint=sha256(ROOT/name), tests=stats)
        for k, s in stats.items():
            print(name, k, s["n"], np.round([s["pair_share"][x]*100 for x in ("control","partner","delta")],2),
                  np.round(np.array(s["pair_share"]["ci95"])*100,2), "top",
                  s["top_choice"]["up"], s["top_choice"]["down"], flush=True)
    Path("experiments/terminal_10m/f5_preference_pair.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
