"""Iteration 11 probe: how often does a full potion belt force the current stack to pass on a potion?

The engine never lists `ClaimReward` for a potion while the belt is full, and `DiscardPotion` is not a
legal action in our bridge, so the policy cannot swap a held potion for a better one. This counts, on
the frozen It-09 combat + It-11 macro (pure, no search):
  * potion rewards offered, claimed, and passed with a full belt (the skipped potion's id is not
    exposed by the bridge, so only the belt contents at that moment are recorded),
  * shop visits with a full belt,
  * potions used in combat by room type, and potions still held at death / victory.

  PYTHONPATH=python .venv/bin/python python/sts2_rl/optim/it11_probe_potions.py 3000
"""
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def work(seeds):
    from combat import Combat
    from sts2_rl.stage4.combat_policies import Stage2OnnxCombatPolicy
    from sts2_rl.stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
    cp = Stage2OnnxCombatPolicy(package_dir=Path('experiments/it09_combat_package'), conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(Path('experiments/it11_macro_package'))
    out = []
    with Combat() as eng:
        for s in seeds:
            st = eng.run_reset(s)
            mp.reset_episode()
            r = {'seed': s, 'offered': 0, 'claimed': 0, 'forced_skip': [], 'shop_full': 0, 'shop_visits': 0,
                 'used': Counter(), 'boss_entry_held': []}
            last_reward_key = None
            last_shop_key = None
            in_fight = None
            last_held, last_belt = 0, []
            for _ in range(6000):
                ph = st['phase']
                if ph in ('victory', 'game_over', 'stopped'):
                    break
                last_held, last_belt = int(st.get('potions_held', 0)), [p['kind'] for p in st.get('potions', [])]
                full = int(st.get('potions_held', 0)) >= int(st.get('potion_slots', 3))
                if ph == 'combat':
                    c = st['combat']
                    acts = c.get('actions') or []
                    if not acts:
                        break
                    key = (st.get('act_index'), st.get('total_floor'))
                    room = str(c.get('room') or '?')
                    if in_fight != key:
                        in_fight = key
                        if 'boss' in room.lower():
                            r['boss_entry_held'].append([int(st.get('act_index', 0)), int(st.get('potions_held', 0))])
                    i = cp.act(c)
                    if acts[i].get('type') in ('potion', 'use_potion'):
                        r['used'][room] += 1
                    st = eng.run_step(i)
                    continue
                acts = st.get('actions') or []
                if not acts:
                    break
                key = (st.get('act_index'), st.get('total_floor'))
                if ph == 'rewards' and key != last_reward_key:
                    last_reward_key = key
                    pot_idx = {a['reward_index'] for a in acts if a.get('type') == 'skip_reward' and a.get('reward_kind') == 'potion'}
                    claim_idx = {a['reward_index'] for a in acts if a.get('type') == 'claim_reward' and a.get('reward_kind') == 'potion'}
                    r['offered'] += len(pot_idx)
                    for _ in pot_idx - claim_idx:
                        r['forced_skip'].append({'act': int(st.get('act_index', 0)), 'floor': int(st.get('total_floor', 0)),
                                                 'full': full, 'belt': [p['kind'] for p in st.get('potions', [])]})
                if ph == 'shop' and key != last_shop_key:
                    last_shop_key = key
                    r['shop_visits'] += 1
                    r['shop_full'] += int(full)
                i = mp.act(st)
                a = acts[i]
                if a.get('type') == 'claim_reward' and a.get('reward_kind') == 'potion':
                    r['claimed'] += 1
                st = eng.run_step(i)
            r['victory'] = st.get('phase') == 'victory'
            r['act'] = int(st.get('act_index', 0))
            r['floor'] = int(st.get('total_floor', 0))
            r['held_end'] = last_held
            r['belt_end'] = last_belt
            r['used'] = dict(r['used'])
            out.append(r)
    return out


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 14
    seeds = [f'S11PT{i}' for i in range(n)]
    with ProcessPoolExecutor(w) as ex:
        eps = [e for p in ex.map(work, [seeds[k::w] for k in range(w)]) for e in p]
    out = Path('experiments/it11_diag/probe_potions.json')
    out.write_text(json.dumps(eps))
    N = len(eps)
    fs = [f for e in eps for f in e['forced_skip']]
    print('runs', N, 'victories', sum(e['victory'] for e in eps) / N)
    print('potion rewards offered/run', sum(e['offered'] for e in eps) / N, 'claimed/run', sum(e['claimed'] for e in eps) / N)
    print('forced skips/run', len(fs) / N, 'runs with >=1', sum(1 for e in eps if e['forced_skip']) / N,
          'with full belt', sum(f['full'] for f in fs))
    print('forced skips by act', Counter(f['act'] for f in fs))
    print('belt kinds at forced skip', Counter(k for f in fs for k in f['belt']).most_common(15))
    print('shop visits/run', sum(e['shop_visits'] for e in eps) / N, 'with full belt', sum(e['shop_full'] for e in eps) / N)
    used = Counter()
    for e in eps:
        used.update(e['used'])
    print('potions used/run by room', {k: round(v / N, 3) for k, v in used.items()})
    dead = [e for e in eps if not e['victory']]
    print('held at death', Counter(e['held_end'] for e in dead), 'held at victory', Counter(e['held_end'] for e in eps if e['victory']))
    print('belt kinds at death', Counter(k for e in dead for k in e['belt_end']).most_common(15))
    be = Counter()
    for e in eps:
        for a, h in e['boss_entry_held']:
            be[(a, h)] += 1
    print('boss entry (act, held)', sorted(be.items()))
