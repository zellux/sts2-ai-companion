"""Iteration 11 probe: is swapping potions worth anything? (whole-run paired intervention, no retraining)

Arms on the same seeds, frozen It-09 combat + It-11 macro (pure everywhere else):
  off: the current stack; a full belt passes on potion rewards / shop potions (bridge flag off).
  on:  bridge `swap_potions`; whenever "swap_potion" actions are listed, a fixed-candidate macro search
       (same run value V, worlds, horizon and override gate as It-11 search) compares the stack's own
       choice (swaps hidden) against every swap; everything else is the unchanged pure stack.
The macro network never sees swap actions (they are stripped before every policy call, in rollouts too).

  PYTHONPATH=python .venv/bin/python python/sts2_rl/optim/it11_probe_swap.py 3000
"""
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

MACRO = Path('experiments/it11_macro_package')


def work(args):
    seeds, on, cfg = args
    from combat import Combat
    from sts2_rl.optim.it11_macro_search import MacroSearch, MacroSearchConfig, RunValue, strip_swaps
    from sts2_rl.stage4.combat_policies import Stage2OnnxCombatPolicy
    from sts2_rl.stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
    cp = Stage2OnnxCombatPolicy(package_dir=Path('experiments/it09_combat_package'), conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(MACRO)
    out = []
    with Combat() as eng:
        ms = MacroSearch(eng, cp, mp, Cycle5OnnxMacroPolicy(MACRO), RunValue(), MacroSearchConfig(**cfg)) if on else None
        for s in seeds:
            st = eng.run_reset(s, swap_potions=on)
            mp.reset_episode()
            r = {'seed': s, 'searched': 0, 'swaps': [], 'secs': 0.0}
            for _ in range(6000):
                ph = st['phase']
                if ph in ('victory', 'game_over', 'stopped'):
                    break
                if ph == 'combat':
                    c = st['combat']
                    if not c.get('actions'):
                        break
                    st = eng.run_step(cp.act(c))
                    continue
                acts = st.get('actions') or []
                if not acts:
                    break
                sw = [i for i, a in enumerate(acts) if a.get('type') == 'swap_potion']
                i_ref = mp.act(strip_swaps(st))
                i = i_ref
                if sw:
                    t0 = time.time()
                    i = ms.act_cands(st, s, i_ref, sw)
                    r['secs'] += time.time() - t0
                    r['searched'] += 1
                    if i != i_ref:
                        a = acts[i]
                        r['swaps'].append({'act': int(st.get('act_index', 0)), 'floor': int(st.get('total_floor', 0)),
                                           'via': a.get('via'), 'drop': a.get('discard_kind'), 'take': a.get('kind'),
                                           'price': a.get('price', 0)})
                st = eng.run_step(i)
            won = st.get('phase') == 'victory'
            act = int(st.get('act_index', 0))
            r.update({'victory': won, 'a1': won or act >= 1, 'a2': won or act >= 2, 'floor': int(st.get('total_floor', 0))})
            out.append(r)
    return out


if __name__ == '__main__':
    from sts2_rl.eval import _paired_ci
    from sts2_rl.optim.it11_macro_search import MacroSearchConfig
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 14
    cfg = asdict(MacroSearchConfig(worlds=12, prior_w=0.0))
    seeds = [f'S11SW{i}' for i in range(n)]
    res = {}
    for name, on in [('off', False), ('on', True)]:
        with ProcessPoolExecutor(w) as ex:
            eps = [e for p in ex.map(work, [(seeds[k::w], on, cfg) for k in range(w)]) for e in p]
        by = {e['seed']: e for e in eps}
        res[name] = [by[s] for s in seeds]
    a, b = res['on'], res['off']
    rep = {'n': n, 'cfg': cfg, 'metrics': {}}
    for m in ['victory', 'a1', 'a2', 'floor']:
        c = _paired_ci(np.array([float(x[m]) - float(y[m]) for x, y in zip(a, b)]))
        rep['metrics'][m] = {'off': float(np.mean([float(y[m]) for y in b])), 'on': float(np.mean([float(x[m]) for x in a])), **c}
        print(m, round(rep['metrics'][m]['off'], 4), '->', round(rep['metrics'][m]['on'], 4),
              f"d={c['mean']:+.4f} [{c['ci95_low']:+.4f},{c['ci95_high']:+.4f}]")
    sws = [x for e in a for x in e['swaps']]
    rep['searched_per_run'] = sum(e['searched'] for e in a) / n
    rep['swaps_per_run'] = len(sws) / n
    rep['search_secs_per_run'] = sum(e['secs'] for e in a) / n
    rep['swaps_by_act'] = dict(Counter(x['act'] for x in sws))
    rep['swaps_via'] = dict(Counter(x['via'] for x in sws))
    rep['dropped'] = Counter(x['drop'] for x in sws).most_common(20)
    rep['taken'] = Counter(x['take'] for x in sws).most_common(20)
    for k in ['searched_per_run', 'swaps_per_run', 'search_secs_per_run', 'swaps_by_act', 'swaps_via', 'dropped', 'taken']:
        print(k, rep[k])
    out = Path('experiments/it11_diag/probe_swap.json')
    out.write_text(json.dumps({'report': rep, 'runs': res}))
