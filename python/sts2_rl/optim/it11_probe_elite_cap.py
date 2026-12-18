"""Iteration 11 probe: cap the number of Act 1 Elites (0 / 1 / 2) on the round-5 macro (whole-run paired intervention)

  PYTHONPATH=python .venv/bin/python python/sts2_rl/optim/it11_probe_elite_cap.py 4000 <out.json>
"""
import sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
def work(args):
    seeds, rule = args
    from combat import Combat
    from sts2_rl.stage4.combat_policies import Stage2OnnxCombatPolicy
    from sts2_rl.stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
    from sts2_rl.stage4.protocol import MACRO_OBS_KEYS
    cp = Stage2OnnxCombatPolicy(package_dir=Path('experiments/it09_combat_package'), conserve_potions=True)
    mp = Cycle5OnnxMacroPolicy(Path('experiments/it11_macro/distill_v5_r5/pkg'))
    out = []
    with Combat() as eng:
        for s in seeds:
            st = eng.run_reset(s); mp.reset_episode(); n_fix = 0; n_el = 0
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
                if rule and ph == 'map' and acts[i].get('point_type') == 'Elite':
                    act = int(st.get('act_index', 0)); hpf = st['hp'] / st['max_hp']
                    npot = sum(1 for p in st.get('potions', []) if p)
                    hp_thr, need_pot, acts_on, cap = (rule + (99,))[:4] if len(rule) == 3 else rule
                    if act in acts_on and (hpf < hp_thr or (need_pot and npot == 0) or n_el >= cap):
                        alt = [j for j, a in enumerate(acts) if a.get('type') == 'choose_node' and a.get('point_type') != 'Elite']
                        if alt:
                            obs = mp.encoder.encode(st)
                            lg = mp.session.run(None, {k: obs[k][None, :] for k in MACRO_OBS_KEYS})[0][0]
                            i = max(alt, key=lambda j: lg[j]); n_fix += 1
                if ph == 'map' and acts[i].get('point_type') == 'Elite' and int(st.get('act_index', 0)) == 0:
                    n_el += 1
                st = eng.run_step(i)
            won = st.get('phase') == 'victory'; act = int(st.get('act_index', 0))
            out.append({'seed': s, 'victory': won, 'a1': won or act >= 1, 'a2': won or act >= 2, 'floor': int(st.get('total_floor', 0)), 'fix': n_fix})
    return out
if __name__ == '__main__':
    from sts2_rl.eval import _paired_ci
    n = int(sys.argv[1]); seeds = [f'S11ER{i}' for i in range(n)]
    arms = {'pure': None, 'a1_cap0': (0.0, False, (0,), 0), 'a1_cap1': (0.0, False, (0,), 1), 'a1_cap2': (0.0, False, (0,), 2)}
    res = {}
    for name, rule in arms.items():
        with ProcessPoolExecutor(14) as ex:
            eps = [e for p in ex.map(work, [(seeds[k::14], rule) for k in range(14)]) for e in p]
        by = {e['seed']: e for e in eps}; res[name] = [by[s] for s in seeds]
    b = res['pure']
    print('pure', {m: round(np.mean([float(y[m]) for y in b]), 4) for m in ['victory', 'a1', 'a2', 'floor']})
    for name in list(arms)[1:]:
        a = res[name]; row = [f"fix/run {np.mean([e['fix'] for e in a]):.2f}"]
        for m in ['victory', 'a1', 'a2', 'floor']:
            c = _paired_ci(np.array([float(x[m]) - float(y[m]) for x, y in zip(a, b)]))
            row.append(f"{m} {c['mean']:+.4f} [{c['ci95_low']:+.4f},{c['ci95_high']:+.4f}]")
        print(name, ' | '.join(row))
    json.dump(res, open(sys.argv[2], 'w'))
