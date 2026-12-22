"""Bounded lookahead on copies of visible observations. Never issues game commands."""
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

from coach_f5 import F5, LiveAdapter
from sts2_rl.terminal_10m.env import legal_actions


@dataclass(frozen=True)
class Decision:
    ranking: list  # (original game index, unmodified network preference)
    branches: int
    depth: int
    prior: int
    # Projected plays in original hand coordinates, never command indices.
    line: tuple[tuple[int, int | None], ...] = ()
    clears_board: bool = False


def extend_line(line, action):
    if action["type"] != "play":
        return line
    slot = action["slot"]
    for removed in sorted(i for i, _ in line):
        if removed <= slot:
            slot += 1
    return line + ((slot, action.get("target")),)


def combat_child(root, action):
    """Approximate one visible play. Stop before unknown draws and triggered choices."""
    if action["type"] != "play":
        return None
    slot = action["slot"]
    card = root["combat"]["hand"][slot]
    p = action.get("preview") or card.get("preview") or {}
    if card.get("is_x_cost") or not any(p.get(k) for k in
            ("damage", "block", "strength", "weak", "vulnerable", "energy")):
        return None
    state = deepcopy(root)
    c = state["combat"]
    player = c["player"]
    player["hp"] -= p.get("hp_loss", 0)
    if player["hp"] <= 0:
        return None
    state["hp"] = player["hp"]
    powers = dict(player["powers"])
    block = p.get("block", 0)
    if block and not action.get("preview"):
        block = max(0, block + powers.get("Dexterity", 0))
        block = int(block * (.75 if powers.get("Frail", 0) > 0 else 1))
    player["block"] += block
    for e in c["enemies"]:
        if e["id"] != action.get("target") and card.get("target_type") != "AllEnemies":
            continue
        ep = dict(e["powers"])
        if p.get("damage", 0) > 0:
            hit = p["damage"]
            # Engine action previews already include the current modifiers.
            if not action.get("preview"):
                hit = max(0, hit + powers.get("Strength", 0))
                if powers.get("Weak", 0) > 0:
                    hit *= .75
                if ep.get("Vulnerable", 0) > 0:
                    hit *= 1.5
            damage = int(hit) * max(1, p.get("repeat", 1))
            e["hp"] -= max(0, damage - e["block"])
            e["block"] = max(0, e["block"] - damage)
        for key in ("Vulnerable", "Weak"):
            if p.get(key.lower()):
                if key == "Weak" and not ep.get(key):
                    for intent in e["intents"]:
                        if intent.get("attack"):
                            intent["attack"][0] = int(intent["attack"][0] * .75)
                ep[key] = ep.get(key, 0) + p[key.lower()]
        e["powers"] = list(ep.items())
    if p.get("strength"):
        powers["Strength"] = powers.get("Strength", 0) + p["strength"]
        player["powers"] = list(powers.items())
    c["enemies"] = [e for e in c["enemies"] if e["hp"] > 0]
    alive = {e["id"] for e in c["enemies"]}
    c["energy"] += p.get("energy", 0) - max(0, card["cost"])
    c["hand"].pop(slot)
    if card["card_type"] != "Power":
        pile = "exhaust" if "Exhaust" in card.get("keywords", []) else "discard"
        c[pile + "_pile"].append(card["kind"])
        c[pile + "_count"] += 1
    remaining = []
    for a in c["actions"]:
        if a["type"] == "play":
            i = a["slot"]
            if i == slot or (a.get("target") is not None and a["target"] not in alive):
                continue
            a["slot"] -= int(i > slot)
            other = c["hand"][a["slot"]]
            if other["cost"] > c["energy"] or other.get("preview", {}).get("hp_loss", 0) >= player["hp"]:
                continue
        elif a["type"] == "potion" and a.get("target") is not None and a["target"] not in alive:
            continue
        remaining.append(a)
    c["actions"] = remaining
    c["horizon"] = bool(p.get("cards")) or not alive
    return state


def run_child(root, action):
    """Project only advertised changes. Never invent the next room or event outcome."""
    t = action["type"]
    state = deepcopy(root)
    if t in ("pick_card", "buy_card"):
        state["deck"].append(action["card"])
    elif t in ("ancient_option", "take_relic", "buy_relic") and (
            kind := action.get("relic_kind") or action.get("kind")):
        state["relics"].append(dict(kind=kind))
    elif t == "buy_potion":
        used = {p["slot"] for p in state["potions"]}
        slot = next((i for i in range(state["potion_slots"]) if i not in used), None)
        if slot is None:
            return None
        state["potions"].append(dict(kind=action["kind"], slot=slot))
    elif t == "select_card" and action.get("purpose") in ("upgrade", "remove", "clone", "add"):
        card = action["card"]
        if action["purpose"] in ("clone", "add"):
            state["deck"].append(card)
        else:
            match = next((c for c in state["deck"] if c["kind"] == card["kind"]
                          and c["upgraded"] == card["upgraded"]), None)
            if match is None:
                return None
            if action["purpose"] == "remove":
                state["deck"].remove(match)
            else:
                match["upgraded"] += 1
                match["upgradable"] = False
    elif t == "rest_option" and action["kind"] == "HEAL":
        state["hp"] = min(state["max_hp"], state["hp"] + action.get("heal_amount", int(.3 * state["max_hp"])))
    elif t == "claim_reward" and action["reward_kind"] == "gold":
        state["gold"] += action["gold"]
    elif t == "choose_node" and action.get("children"):
        state["act_floor"] += 1
        state["total_floor"] += 1
        state["actions"] = action["children"]
        return state
    elif t not in ("skip_reward", "proceed"):
        return None
    state["gold"] -= action.get("price", 0)
    state["actions"] = [dict(type="proceed")]
    if t.startswith("buy_"):
        state["actions"] += [a for a in root["actions"] if a is not action
                             and a["type"].startswith("buy_") and a["price"] <= state["gold"]]
    return state


def project(root, action):
    if root["phase"] == "combat":
        return combat_child(root, action)
    return run_child(root, action)


def candidates(state, probs, width):
    """Cover distinct visible plays first, filling spare slots with duplicate copies."""
    actions = legal_actions(state)
    seen, unique, duplicates = set(), [], []
    for i in sorted(range(len(actions)), key=lambda i: -probs[i]):
        a = actions[i]
        if a["type"] != "play":
            unique.append(i)
            continue
        card = state["combat"]["hand"][a["slot"]]
        preview = a.get("preview") or card.get("preview") or {}
        key = (a.get("target"), card["kind"], card["cost"], card.get("upgraded"),
               tuple(sorted(preview.items())))
        (duplicates if key in seen else unique).append(i)
        seen.add(key)
    return (unique + duplicates)[:width]


class DecisionLayer:
    def __init__(self, model=None):
        self.model = model or F5()
        self.adapter = LiveAdapter()

    def decide(self, live):
        state, indices = self.adapter.prepare(live)
        if len(indices) == 1:
            return Decision([(indices[0], 1.)], 0, 0, indices[0])
        return self.search(state, indices)

    def search(self, state, indices):
        start = perf_counter()
        (probs, base), = self.model.evaluate([state])
        actions = legal_actions(state)
        prior = max(range(len(actions)), key=probs.__getitem__)
        roots = candidates(state, probs, 8)
        # Temper saturated policy logits. Compare distinct alternatives even if the
        # network assigns virtually all mass to a single move.
        scores = [p ** .15 for p in probs]
        frontier = [(i, project(state, actions[i])) for i in roots]
        frontier = [(i, child, extend_line((), actions[i]))
                    for i, child in frontier if child is not None]
        count = depth = 0
        best = {}
        projections = {}
        for level in range(1, 4):
            if not frontier or (level > 1 and perf_counter() - start > .14):
                break
            results = self.model.evaluate([child for _, child, _ in frontier])
            count += len(results)
            depth = level
            following = []
            for (i, child, line), (policy, value) in zip(frontier, results, strict=True):
                c = child.get("combat")
                bonus = max(-.35, min(.35, 6 * (value - base)))
                cleared = bool(c and state["combat"]["enemies"] and not c["enemies"])
                if cleared:
                    bonus = 2.0 - .05 * level
                if bonus > best.get(i, -1.):
                    best[i] = bonus
                    if line:
                        projections[i] = (line, cleared)
                if level == 3 or (c and c["horizon"]):
                    continue
                options = legal_actions(child)
                if len(options) <= 1:
                    continue
                for j in candidates(child, policy, 2):
                    nxt = project(child, options[j])
                    if nxt is not None:
                        following.append((i, nxt, extend_line(line, options[j])))
            frontier = following[:24]
        for i, bonus in best.items():
            scores[i] += bonus
        # Opaque events have no reliable forward model. Compare each contender
        # against the incumbent under a restricted legal set instead.
        if not count and len(roots) > 1:
            pairs = [[prior, i] for i in roots if i != prior]
            trials = []
            for pair in pairs:
                subset = [actions[i] for i in pair]
                if state["phase"] == "combat":
                    trials.append(dict(state, combat=dict(state["combat"], actions=subset)))
                else:
                    trials.append(dict(state, actions=subset))
            for (_, i), (p, _) in zip(pairs, self.model.evaluate(trials), strict=True):
                scores[i] += .5 * (p[1] - p[0])
            count = len(trials)
        order = sorted(roots, key=lambda i: -scores[i])
        print(f"F5 {state['phase']} branches={count} depth={depth} prior={indices[prior]} "
              f"chosen={indices[order[0]]} ms={(perf_counter()-start)*1000:.0f}", flush=True)
        return Decision([(indices[i], probs[i]) for i in order[:3]], count, depth,
                        indices[prior], *projections.get(order[0], ()))
