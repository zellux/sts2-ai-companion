"""Paired multi-decision search with fixed, observation-dependent continuations."""
from collections import Counter
import random

from . import search_corpus as sc
from .env import FullRunEnv, legal_actions

DISCOVERY = 4
VERIFY = 8
QUOTA = dict(turn=1000, fight=300, map=200)


def best(p):
    return p.index(max(p))


def continuation(mode, style, state, p, delta, forks):
    """Return a legal move and whether this was an active plan decision."""
    order = sorted(range(len(p)), key=p.__getitem__, reverse=True)
    top = order[0]
    if not style or len(p) < 2:
        return top, False
    if mode == "map":
        if state["phase"] != "map" or forks >= 2:
            return top, False
        return order[min(style[forks], len(order)-1)], True
    if mode == "fight" and delta != 1:
        return top, False
    if mode == "turn" and delta != 0:
        return top, False
    if forks >= 7:
        return top, False
    if isinstance(style, (tuple, list)):
        rank = style[forks] if forks < len(style) else 0
        return order[min(rank, len(order)-1)], True
    c = state["combat"]

    def score(i):
        a = c["actions"][i]
        preview = a.get("preview") or {}
        if a["type"] != "play":
            return 0
        card = c["hand"][a["slot"]]
        if style == "build":
            return 3 * (card["card_type"] == "Power") + (preview.get("energy") or 0) + (preview.get("cards") or 0)
        if style == "block":
            return preview.get("block") or 0
        if style == "hit":
            return (preview.get("damage") or 0) * max(1, preview.get("repeat") or 1)
        raise ValueError(style)

    return max(order, key=score), True


def plans(mode, p):
    if mode == "map":
        styles = [(1, 0), (0, 1), (1, 1)]
    else:
        styles = [(1,), (0, 1), (1, 1), (2,), "build", "block", "hit"]
    first = sorted(range(len(p)), key=p.__getitem__, reverse=True)
    # Explicit one-step controls for each candidate first move.
    return [(a, None) for a in first] + [(a, s) for a in first for s in styles]


def finish(mode, s, root):
    if mode == "map":
        if s["phase"] in ("stopped", "unsupported"):
            return "reject"
        if s["phase"] == "game_over":
            return [0, 0, s["potions_held"]]
        if s["phase"] == "victory" or s["act_index"] > root["act_index"]:
            return [1, s["hp"], s["potions_held"]]
    else:
        if not s or s["status"] == "unsupported":
            return "reject"
        if s["status"] in ("won", "lost"):
            win = int(s["status"] == "won")
            return [win, win * s["player"]["hp"], len(s["potions"])]
    return None


def simulate(engine, mode, root, plans_, base, worlds, record=False):
    macro = mode == "map"
    n = len(plans_)
    jobs = plans_ * worlds
    if macro:
        engine.runs_fork("root", len(jobs))
        snaps = engine.runs_step([dict(reseed=base+j//n, index=a) for j, (a, _) in enumerate(jobs)])
        if not all(s.pop("reseed_ok") for s in snaps):
            raise ValueError("map reseed failed")
    else:
        snaps = engine.search_init([a for a, _ in plans_], source="run", worlds=worlds,
                                   seed_base=base, perfect=False)
    parents = [root] * len(jobs)
    forks = Counter()
    changed = Counter()
    traces = [[] for _ in jobs]
    scores = [None] * len(jobs)
    for _ in range(900 if macro else 160):
        active = []
        for j, snap in enumerate(snaps):
            if scores[j] is not None:
                continue
            outcome = finish(mode, snap, root)
            if outcome == "reject":
                return None
            if outcome is not None:
                scores[j] = outcome
                continue
            if macro:
                sc.encoder.advance(parents[j], snap)
                parents[j] = snap
            else:
                parents[j] = sc.branch_state(parents[j], snap)
            active.append(j)
        if not active:
            return [dict(scores=scores[i::n], changed=sum(bool(changed[j]) for j in range(i, len(jobs), n)),
                         paths=traces[i::n] if record else []) for i in range(n)]
        commands = [None] * len(jobs)
        for start in range(0, len(active), 128):
            ids = active[start:start + 128]
            for j, p in zip(ids, sc.predict([parents[k] for k in ids]), strict=True):
                s = parents[j]
                delta = 0 if macro else s["combat"]["round"] - root["combat"]["round"]
                a, targeted = continuation(mode, jobs[j][1], s, p, delta, forks[j])
                if targeted:
                    forks[j] += 1
                    changed[j] += int(a != best(p))
                if record and jobs[j][1]:
                    # Keep every index for replay, plus observations at planned decisions.
                    traces[j].append(dict(action=a, greedy=best(p), state=s) if targeted else a)
                commands[j] = dict(index=a) if macro else a
        snaps = engine.runs_step(commands) if macro else engine.search_step(commands)
    return None


def totals(result):
    return tuple(map(sum, zip(*result["scores"], strict=True)))


def improves(mode, candidate, control):
    a, b = totals(candidate), totals(control)
    n = len(candidate["scores"])
    if mode == "map":
        # Act transition HP can include healing. Require additional act clears.
        return a[0] > b[0]
    return a[2] >= b[2] and (a[0] > b[0] or (a[0] == b[0] and a[1]-b[1] >= 2*n))


def search(engine, mode, root, p, seed, step):
    base = int(sc.digest(f"{seed}/{mode}/{step}".encode())[:15], 16)
    options = plans(mode, p)
    found = simulate(engine, mode, root, options, base, DISCOVERY)
    if found is None:
        return None
    eligible = [i for i, r in enumerate(found) if r["changed"]]
    if not eligible:
        return None
    k = max(eligible, key=lambda i: (totals(found[i]), found[i]["changed"]))
    first, style = options[k]
    single = options.index((first, None))
    arms = [options[i] for i in (0, single, k)]
    check = simulate(engine, mode, root, arms, base+DISCOVERY, VERIFY, record=True)
    if not check or not check[2]["changed"]:
        return None
    paths = check[2].pop("paths")
    stages = ([found[0], found[single], found[k]], check)
    confirmed = all(improves(mode, stage[2], control) for stage in stages for control in stage[:2])
    return dict(mode=mode, step=step, base=base, state=root, probs=p, first=first, style=style,
                fingerprint=sc.fingerprint(sc.encoder.encode(root)), confirmed=confirmed,
                discovery=stages[0], verify=check, paths=paths, proposals=len(options))


def harvest(engine, seed):
    """Sample one root per fight and map fork, then replay the greedy prefix."""
    env = FullRunEnv(engine)
    rng = random.Random(seed)
    t = env.reset(seed)
    actions, roots = [], {k: {} for k in QUOTA}
    seen = Counter()
    while not t.done:
        s = t.state
        p, = sc.predict([s])
        floor = s["total_floor"]
        kinds = []
        if len(p) >= 2 and s["phase"] == "map" and 3 <= s["act_floor"] <= 12:
            kinds = ["map"]
        if s["phase"] == "combat" and s["combat"]["status"] == "play" and len(p) >= 3:
            c = s["combat"]
            if c["energy"] >= 2 and sum(a["type"] == "play" for a in c["actions"]) >= 2:
                kinds.append("turn")
            if c["round"] <= 2 and c["room"] in ("Elite", "Boss"):
                kinds.append("fight")
        for mode in kinds:
            seen[mode, floor] += 1
            if rng.randrange(seen[mode, floor]) == 0:
                roots[mode][floor] = (len(actions), s, p)
        a = best(p)
        actions.append(a)
        t = env.step(a)
        sc.encoder.advance(s, t.state)
    for group in roots.values():
        for step, s, p in group.values():
            if actions[step] != best(p):
                raise ValueError("root policy mismatch")
    return actions, roots, t.truncation
