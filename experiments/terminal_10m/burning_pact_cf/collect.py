"""Burning Pact combat counterfactual collection (frozen F8-R120).

For each fresh source run (BPCF + six digits) F8 plays greedily (deck A). Up to K combat entries
on the visited path are chosen at random. From the map decision that enters each combat, one
unupgraded Burning Pact is appended to the deck before the engine shuffles (deck B). F8 plays the
injected combat greedily until the first state where Burning Pact can legally be played (the
window). At the window every candidate is compared on paired determinized worlds:

  orig        F8's own greedy action, then F8 to the end of combat
  bp:<kind>   play Burning Pact now and exhaust a hand card of that kind, then F8

Determinization (Combat::determinize via runs_step combat_seed) reshuffles the unseen draw pile
and replaces combat and monster RNG at the window, before the candidate move. Candidates share
the same world seeds. Screening, verification and evaluation use disjoint seed sets.
Only the first window per combat is used.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

K_ENTRIES = 3
SCREEN, VERIFY, EVAL = 4, 16, 16
MAX_COMBAT_STEPS = 600
COMBAT_ROOMS = ("Monster", "Elite", "Boss")


def split_of(seed):
    h = int(sha256(seed.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "dev" if h < 85 else "holdout"


def world_seeds(key, offset, n):
    base = int(sha256(key.encode()).hexdigest()[:12], 16) % (1 << 40)
    return [base * 4096 + offset + i for i in range(n)]


def digest(state):
    s = {k: v for k, v in state.items() if k not in ("snapshot_id", "_card_instances")}
    return sha256(json.dumps(s, sort_keys=True, default=str).encode()).hexdigest()


def legal(s):
    from sts2_rl.terminal_10m.env import legal_actions
    return legal_actions(s)


def bp_ids(s):
    if s["phase"] != "combat":
        return set()
    return {h["id"] for h in s["combat"]["hand"] if h.get("kind") == "BurningPact"}


def bp_play_index(s):
    ids = bp_ids(s)
    for i, a in enumerate(legal(s)):
        if a["type"] == "play" and a.get("card_id") in ids:
            return i
    return None


def bp_instance(s):
    ids = bp_ids(s)
    return min(ids) if ids else None


def is_bp_pick(s):
    d = s["phase"] == "combat" and (s["combat"].get("decision") or {})
    return bool(d) and d.get("prompt_source") == "Card:BurningPact"


def target_key(card):
    return f"{card['kind']}+{card['upgraded']}"


def advance(e, s, a):
    nxt = e.run_step(int(a))
    C.G["enc"].advance(s, nxt)
    return nxt


def rollout(e, slot, root, specs, which="model"):
    """specs: list of (world_seed, first_index, pick_key or None). Returns per-branch dicts.

    pick_key names the hand card kind to exhaust when the Burning Pact prompt appears right after
    the first action. Everything else follows the greedy policy `which` until combat exit."""
    n = len(specs)
    e.runs_fork(slot, n)
    bp_id = bp_instance(root)
    res = [dict(win=None, hp=None, potions=0, steps=0, timeout=False, illegal=False,
                bp_played=False, bp_target=None) for _ in specs]
    cmds = [dict(combat_seed=int(w), index=int(a)) for w, a, _ in specs]
    parents = [root] * n
    first = [True] * n
    for _ in range(MAX_COMBAT_STEPS + 2):
        # record what is being played
        for j, cmd in enumerate(cmds):
            if cmd is None:
                continue
            a = legal(parents[j])[cmd["index"]]
            if a["type"] == "play" and a.get("card_id") == bp_id:
                res[j]["bp_played"] = True
            if a["type"] == "choose_pick" and is_bp_pick(parents[j]):
                res[j]["bp_target"] = target_key(a["card"])
            if a["type"] in ("potion", "use_potion"):
                res[j]["potions"] += 1
            res[j]["steps"] += 1
        snaps = e.runs_step(cmds)
        active = []
        for j, cmd in enumerate(cmds):
            if cmd is None:
                continue
            nxt = snaps[j]
            if nxt["phase"] == "combat":
                C.G["enc"].advance(parents[j], nxt)
                parents[j] = nxt
                if res[j]["steps"] >= MAX_COMBAT_STEPS:
                    res[j]["timeout"] = True
                    continue
                active.append(j)
            else:
                res[j]["win"] = nxt["phase"] != "game_over"
                res[j]["hp"] = 0 if nxt["phase"] == "game_over" else nxt["hp"]
        cmds = [None] * n
        if not active:
            break
        need = []
        for j in active:
            pick = specs[j][2]
            if first[j] and pick is not None:
                first[j] = False
                if not is_bp_pick(parents[j]):
                    res[j]["illegal"] = True
                    continue
                idx = [i for i, a in enumerate(legal(parents[j]))
                       if a["type"] == "choose_pick" and target_key(a["card"]) == pick]
                if not idx:
                    res[j]["illegal"] = True
                    continue
                cmds[j] = dict(index=idx[0])
            else:
                first[j] = False
                need.append(j)
        if need:
            for j, a in zip(need, C.greedy([parents[j] for j in need], which)):
                cmds[j] = dict(index=a)
        if all(c is None for c in cmds):
            break
    return res


def summarize(rs):
    ok = [r for r in rs if r["win"] is not None and not r["timeout"] and not r["illegal"]]
    return dict(n=len(rs), valid=len(ok), wins=sum(r["win"] for r in ok),
                hp=sum(r["hp"] for r in ok) / max(1, len(ok)), potions=sum(r["potions"] for r in ok),
                timeouts=sum(r["timeout"] for r in rs), illegal=sum(r["illegal"] for r in rs),
                bp_played=sum(r["bp_played"] for r in ok),
                bp_targets=dict(Counter(r["bp_target"] for r in ok if r["bp_target"])))


def compare(a, b, room):
    """Paired comparison of candidate a against orig b on the same worlds."""
    pairs = [(x, y) for x, y in zip(a, b) if all(r["win"] is not None and not r["timeout"] and not r["illegal"]
                                                  for r in (x, y))]
    gained = sum(x["win"] and not y["win"] for x, y in pairs)
    lost = sum(y["win"] and not x["win"] for x, y in pairs)
    both = [(x, y) for x, y in pairs if x["win"] and y["win"]]
    hp_gain = sum(x["hp"] - y["hp"] for x, y in both) / max(1, len(both))
    not_worse = sum(x["hp"] >= y["hp"] for x, y in both)
    pot_a = sum(x["potions"] for x, _ in pairs)
    pot_b = sum(y["potions"] for _, y in pairs)
    win_label = len(pairs) == len(a) and gained >= 5 and lost == 0
    hp_label = (room != "Boss" and len(pairs) == len(a) and len(both) == len(pairs) and pot_a <= pot_b
                and hp_gain >= 3 and not_worse >= 12)
    return dict(pairs=len(pairs), gained=gained, lost=lost, both=len(both), hp_gain=hp_gain,
                not_worse=not_worse, potions=[pot_a, pot_b], win_label=win_label, hp_label=hp_label)


def score(sm):
    return (sm["wins"], sm["hp"], -sm["potions"])


def study_window(e, key, w_state, room):
    """Search, verify and evaluate one window. The window state is saved in slot 'w'."""
    out = dict(key=key, room=room)
    e.run_save("w")
    back = e.run_load("w")
    out["restored"] = digest(back) == digest(w_state)
    if not out["restored"]:
        return out
    p_w = C.probs([w_state])[0]
    g = int(p_w.argmax())
    bp = bp_play_index(w_state)
    out.update(greedy=g, greedy_is_bp=g == bp, p_bp=float(p_w[bp]), p_greedy=float(p_w[g]),
               legal_n=len(p_w), energy=w_state["combat"]["energy"], round=w_state["combat"]["round"],
               hand=[target_key(h) for h in w_state["combat"]["hand"]])
    # Probe the exhaust prompt once (no world change needed: hand is identical in every world).
    e.runs_fork("w", 1)
    nxt = e.runs_step([dict(index=bp)])[0]
    pick_state = None
    targets = [None]
    if nxt["phase"] == "combat" and is_bp_pick(nxt):
        C.G["enc"].advance(w_state, nxt)
        pick_state = nxt
        p_pick = C.probs([nxt])[0]
        opts = {}
        for i, a in enumerate(legal(nxt)):
            if a["type"] == "choose_pick":
                opts.setdefault(target_key(a["card"]), []).append(float(p_pick[i]))
        targets = sorted(opts)
        out["pick_probs"] = {k: sum(v) for k, v in opts.items()}
    out["targets"] = targets
    cands = [("orig", g, None)] + [(f"bp:{t}", bp, t) for t in targets]
    # Screening on 4 worlds.
    ws = world_seeds(key, 0, SCREEN)
    specs = [(w, a, t) for _, a, t in cands for w in ws]
    rs = rollout(e, "w", w_state, specs)
    screen = {}
    for i, (name, _, _) in enumerate(cands):
        screen[name] = summarize(rs[i * SCREEN:(i + 1) * SCREEN])
        screen[name]["raw"] = rs[i * SCREEN:(i + 1) * SCREEN]
    # Which bp candidate coincides with what F8 itself would do (if it plays BP now)?
    own = screen["orig"]["bp_targets"]
    out["orig_own_target"] = max(own, key=own.get) if (out["greedy_is_bp"] and own) else None
    alts = [c for c in cands[1:] if not (out["greedy_is_bp"] and c[2] == out["orig_own_target"])]
    best = max(alts, key=lambda c: score(screen[c[0]])) if alts else None
    out["screen"] = {k: {kk: vv for kk, vv in v.items() if kk != "raw"} for k, v in screen.items()}
    out["screen_raw"] = {k: [(r["win"], r["hp"], r["potions"]) for r in v["raw"]] for k, v in screen.items()}
    decision = "orig"
    if best is not None and score(screen[best[0]]) > score(screen["orig"]):
        out["screen_winner"] = best[0]
        wv = world_seeds(key, 1000, VERIFY)
        rv = rollout(e, "w", w_state, [(w, best[1], best[2]) for w in wv] + [(w, g, None) for w in wv])
        ver = compare(rv[:VERIFY], rv[VERIFY:], room)
        ver["cand"] = summarize(rv[:VERIFY])
        ver["orig"] = summarize(rv[VERIFY:])
        out["verify"] = ver
        if ver["win_label"] or ver["hp_label"]:
            decision = best[0]
    out["decision"] = decision
    # Evaluation on unseen worlds: B (orig) always; C only if it differs.
    we = world_seeds(key, 2000, EVAL)
    chosen = next(c for c in cands if c[0] == decision)
    specs = [(w, g, None) for w in we]
    if decision != "orig":
        specs += [(w, chosen[1], chosen[2]) for w in we]
    re_ = rollout(e, "w", w_state, specs)
    out["eval_b"] = summarize(re_[:EVAL])
    out["eval_b_raw"] = [(r["win"], r["hp"], r["potions"]) for r in re_[:EVAL]]
    if decision != "orig":
        out["eval_c"] = summarize(re_[EVAL:])
        out["eval_c_raw"] = [(r["win"], r["hp"], r["potions"]) for r in re_[EVAL:]]
        out["eval_cmp"] = compare(re_[EVAL:], re_[:EVAL], room)
    out["_states"] = dict(window=w_state, pick=pick_state)
    return out


def play_combat(e, s, cap=MAX_COMBAT_STEPS):
    """Greedy F8 from the first combat state; stop at the first Burning Pact window or exit."""
    steps = 0
    while s["phase"] == "combat" and steps < cap:
        if bp_play_index(s) is not None:
            return s, "window", steps
        a = C.greedy([s])[0]
        s = advance(e, s, a)
        steps += 1
    return s, ("exit" if s["phase"] != "combat" else "timeout"), steps


def finish_combat(e, s, cap=MAX_COMBAT_STEPS):
    bp_id = bp_instance(s)
    played = False
    target = None
    steps = 0
    while s["phase"] == "combat" and steps < cap:
        a = C.greedy([s])[0]
        act = legal(s)[a]
        if act["type"] == "play" and act.get("card_id") == bp_id:
            played = True
        if act["type"] == "choose_pick" and is_bp_pick(s):
            target = target_key(act["card"])
        s = advance(e, s, a)
        steps += 1
    return s, dict(win=s["phase"] != "game_over" if s["phase"] != "combat" else None,
                   hp=(0 if s["phase"] == "game_over" else s.get("hp")), steps=steps, bp_played=played,
                   bp_target=target)


def source(seed):
    from combat import Combat
    path = C.OUT / "windows" / f"{seed}.json.gz"
    if path.exists():
        return None
    t0 = time.perf_counter()
    rng = random.Random(seed)
    rec = dict(seed=seed, split=split_of(seed), entries=[])
    with Combat() as e:
        s = e.run_reset(seed)
        entries = []
        steps = 0
        combat_start = None
        while s["phase"] not in ("victory", "game_over") and steps < 2500:
            acts = legal(s)
            a = C.greedy([s])[0]
            if s["phase"] == "map" and acts[a].get("point_type") in COMBAT_ROOMS:
                slot = f"e{len(entries)}"
                e.run_save(slot)
                entries.append(dict(slot=slot, floor=s["total_floor"], act=s["act_index"],
                                    point=acts[a]["point_type"], action=a, hp=s["hp"],
                                    potions=len(s["potions"]), deck=len(s["deck"])))
                combat_start = len(entries) - 1
            prev = s
            s = advance(e, s, a)
            steps += 1
            if combat_start is not None and prev["phase"] == "combat" and s["phase"] != "combat":
                entries[combat_start]["a_win"] = s["phase"] != "game_over"
                entries[combat_start]["a_hp"] = 0 if s["phase"] == "game_over" else s["hp"]
                combat_start = None
            elif combat_start is not None and s["phase"] == "combat" and "encounter" not in entries[combat_start]:
                entries[combat_start]["encounter"] = s["combat"]["encounter"]
                entries[combat_start]["room"] = s["combat"]["room"]
        rec["run_end"] = s["phase"]
        chosen = sorted(rng.sample(range(len(entries)), min(K_ENTRIES, len(entries))))
        for i in chosen:
            ent = entries[i]
            m = e.run_load(ent["slot"])
            check_hp = m["hp"] == ent["hp"]
            e.run_deck_probe([{"id": C.CARD}])
            # run_deck_probe edits the restored map snapshot in place (no acquisition hooks).
            s0 = e.run_step(ent["action"])
            info = {k: v for k, v in ent.items() if k != "slot"}
            info.update(restored_map=check_hp, b_encounter=s0["combat"]["encounter"] if s0["phase"] == "combat" else None)
            if s0["phase"] != "combat":
                info["status"] = "no-combat"
                rec["entries"].append(info)
                continue
            key = f"{seed}/{i}"
            w, how, pre = play_combat(e, s0)
            info.update(status=how, pre_steps=pre)
            if how == "window":
                info["window"] = study_window(e, key, w, s0["combat"]["room"])
                # True-RNG B continuation from the window (single draw, for usage statistics).
                e.run_load("w")
                _, info["b_true"] = finish_combat(e, w)
            else:
                info["b_true"] = dict(win=w["phase"] != "game_over" if w["phase"] != "combat" else None)
            rec["entries"].append(info)
    rec["seconds"] = time.perf_counter() - t0
    rec["checked"] = C.G["checked"][0]; C.G["checked"][0] = 0
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(rec, f, separators=(",", ":"), default=str)
    tmp.replace(path)
    n_w = sum(1 for x in rec["entries"] if x.get("status") == "window")
    return seed, n_w, round(rec["seconds"], 1)


def worker_init(engine, contract):
    C.init(engine, contract)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    (C.OUT / "windows").mkdir(parents=True, exist_ok=True)
    pre = C.preflight()
    seeds = [f"BPCF{i:06}" for i in range(args.start, args.start + args.n)]
    print("collector", os.getpid(), args, flush=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers, initializer=worker_init, initargs=pre) as pool:
        for r in pool.imap_unordered(source, seeds):
            if r:
                print(*r, round(time.perf_counter() - t0, 1), flush=True)
    print("done", round(time.perf_counter() - t0, 1), flush=True)
