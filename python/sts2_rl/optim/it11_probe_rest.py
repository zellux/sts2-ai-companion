"""Iteration 11 probe: does forcing Smith instead of Heal at >=80% HP help the round-5 macro? (whole-run paired intervention)

  PYTHONPATH=python .venv/bin/python python/sts2_rl/optim/it11_probe_rest.py 4000
"""
import sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
def work(args):
    seeds, rule, thr = args
    from combat import Combat
    from sts2_rl.stage4.combat_policies import Stage2OnnxCombatPolicy
    from sts2_rl.stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
    cp = Stage2OnnxCombatPolicy(package_dir=Path('experiments/it09_combat_package'), conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(Path('experiments/it11_macro/distill_v5_r5/pkg'))
    out = []
    with Combat() as eng:
        for s in seeds:
            st = eng.run_reset(s); mp.reset_episode(); n_fix = 0; fl_fix = []
            for _ in range(5000):
                ph = st['phase']
                if ph in ('victory', 'game_over', 'stopped'): break
                if ph == 'combat':
                    c = st['combat']
                    if not c.get('actions'): break
                    st = eng.run_step(cp.act(c)); continue
                acts = st.get('actions') or []
                if not acts: break
                i = mp.act(st)
                if rule and ph == 'rest_site' and acts[i].get('kind') == 'HEAL' and st['hp'] >= thr * st['max_hp']:
                    sm = [j for j, a in enumerate(acts) if a.get('kind') == 'SMITH']
                    if sm:
                        i = sm[0]; n_fix += 1; fl_fix.append(st.get('total_floor'))
                st = eng.run_step(i)
            won = st.get('phase') == 'victory'; act = int(st.get('act_index', 0))
            out.append({'seed': s, 'victory': won, 'a1': won or act >= 1, 'a2': won or act >= 2, 'floor': int(st.get('total_floor', 0)), 'fix': n_fix, 'fix_floors': fl_fix})
    return out
if __name__ == '__main__':
    from sts2_rl.eval import _paired_ci
    n = int(sys.argv[1]); seeds = [f'S11RR{i}' for i in range(n)]
    res = {}
    for name, rule, thr in [('pure', False, 0), ('smith80', True, 0.8)]:
        with ProcessPoolExecutor(14) as ex:
            eps = [e for p in ex.map(work, [(seeds[k::14], rule, thr) for k in range(14)]) for e in p]
        by = {e['seed']: e for e in eps}; res[name] = [by[s] for s in seeds]
    a, b = res['smith80'], res['pure']
    print('fixes/run', np.mean([e['fix'] for e in a]))
    from collections import Counter
    print('fix floors', Counter(f for e in a for f in e['fix_floors']).most_common(12))
    for m in ['victory', 'a1', 'a2', 'floor']:
        c = _paired_ci(np.array([float(x[m]) - float(y[m]) for x, y in zip(a, b)]))
        print(m, round(np.mean([float(y[m]) for y in b]), 4), '->', round(np.mean([float(x[m]) for x in a]), 4), f"d={c['mean']:+.4f} [{c['ci95_low']:+.4f},{c['ci95_high']:+.4f}]")
    json.dump(res, open('/tmp/rest_rule.json', 'w'))
