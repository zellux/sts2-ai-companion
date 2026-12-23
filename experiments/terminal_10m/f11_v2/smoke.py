"""End-to-end F11 v2 smoke test: real A0-A10 rollouts + double-boss observations + warmup & PPO."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import sys

import torch
import combat

import sts2_rl.terminal_10m as runtime

runtime.__path__.append(str(Path(__file__).resolve().parent))
from sts2_rl.terminal_10m import ascension_v2 as v2, f7  # noqa: E402
from sts2_rl.terminal_10m.curriculum import MULTI_HEAD, Progress  # noqa: E402
from sts2_rl.terminal_10m.learning import Choice, Episode, MultiHeadTrainingBatch, update_multihead  # noqa: E402
from sts2_rl.terminal_10m.model import RunTransformer  # noqa: E402
from sts2_rl.terminal_10m.observation import collate  # noqa: E402
from sts2_rl.terminal_10m.env import Transition  # noqa: E402


def _observe_v2(prog: Progress, before: dict, result: Transition, step: int) -> None:
    if len(prog.milestone_hits) != 6:
        prog.milestone_hits = [None] * 6
    after = result.state
    phase = after["phase"]
    floor = after["total_floor"]
    prog.reached = max(prog.reached, floor)
    if phase == "combat" and after["combat"]["room"] == "Boss":
        act = after["act_index"] + 1
        if act not in prog.arrivals:
            prog.arrivals.append(act)
    if phase in ("stopped", "unsupported"):
        return
    prog.cleared = max(prog.cleared, floor - 1)
    if phase in ("map", "victory"):
        prog.cleared = max(prog.cleared, floor)
    if before["phase"] == "combat" and phase not in ("combat", "game_over"):
        prog.first_win = prog.first_win or step
        prog.cleared = max(prog.cleared, before["total_floor"])
        if before["combat"]["room"] == "Boss":
            act = before["act_index"] + 1
            if act not in prog.passes:
                prog.passes.append(act)
    if phase == "victory":
        prog.victory_floor = floor
    done = (
        1 in prog.passes or phase == "victory",
        2 in prog.arrivals or phase == "victory",
        2 in prog.passes or phase == "victory",
        3 in prog.arrivals or phase == "victory",
        3 in prog.passes or phase == "victory",
        phase == "victory",
    )
    for i, flag in enumerate(done):
        if flag and prog.milestone_hits[i] is None:
            prog.milestone_hits[i] = step


def main() -> None:
    if len(sys.argv) > 1:
        parent = Path(sys.argv[1])
    elif Path("../f11_mix/boost").exists():
        parent = v2.latest_v1_checkpoint(Path("../f11_mix/boost"))
    else:
        parent = Path("target/f11_eval/policy/155.pt")

    engine, digest = f7.preflight()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = device.type == "cuda"
    enc = v2.AscensionV2Encoder(f6=True, v5=True, event_offers=True, guard=f7.configure(engine, Path("target/f11_v2_smoke")))
    model = RunTransformer(enc, num_value_heads=6, value_logits=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), fused=bf16)

    payload = torch.load(parent, map_location="cpu", weights_only=True)
    v2.widen_v1_to_v2(payload, model)
    assert payload["settings"]["vocabulary_sha256"] == digest
    model.load_state_dict(payload["model"])
    opt.load_state_dict(payload["optimizer"])
    for st in opt.state.values():
        for k, val in list(st.items()):
            if isinstance(val, torch.Tensor):
                st[k] = val.to(device)
    model.eval()

    # Roll out 16 games: A0, A5, A8, A9, and 12 A10 runs (guaranteed to hit Boss 1 & Boss 2!)
    levels = [0, 5, 8, 9] + [10] * 12
    seeds = [f"F11V2SMK{i:06}" for i in range(len(levels))]
    episodes, progresses = [], []
    seen_double_ahead = 0
    seen_on_second = 0
    second_boss_id_matches_enemy = 0
    first_boss_no_leak = 0

    with torch.inference_mode(), ExitStack() as ctx:
        envs = [ctx.enter_context(combat.Combat()) for _ in seeds]
        states = {i: e.run_reset(sd, ascension=lv, swap_potions=True) for i, (e, sd, lv) in enumerate(zip(envs, seeds, levels))}
        progs = {i: Progress(reached=states[i]["total_floor"], milestone_hits=[None] * 6) for i in states}
        obs_buf = {i: [] for i in states}
        ch_buf = {i: [] for i in states}
        rew_buf = {i: [] for i in states}
        b1_enc = {i: None for i in states}
        done_eps = {}
        for step_idx in range(1, 2501):
            if not states:
                break
            idxs = list(states)
            rows = []
            for i in idxs:
                s = states[i]
                v2.check(s, levels[i])
                o = enc.encode(s)
                assert o["run"].features[0, -12:-2].sum() == levels[i]
                if levels[i] == 10 and s["act_index"] == 2:
                    if s["on_second_boss"]:
                        seen_on_second += 1
                        assert o["run"].features[0, -2] == 0.0 and o["run"].features[0, -1] == 1.0
                        if s["phase"] == "combat":
                            assert s["boss_id"] == s["combat"]["encounter"], (s["boss_id"], s["combat"]["encounter"])
                            assert b1_enc[i] is None or s["boss_id"] != b1_enc[i]
                            second_boss_id_matches_enemy += 1
                    else:
                        seen_double_ahead += 1
                        assert o["run"].features[0, -2] == 1.0 and o["run"].features[0, -1] == 0.0
                        if s["phase"] == "combat" and s["combat"]["room"] == "Boss":
                            b1_enc[i] = s["combat"]["encounter"]
                            assert s["boss_id"] == s["combat"]["encounter"]
                            first_boss_no_leak += 1
                else:
                    assert o["run"].features[0, -2] == 0.0 and o["run"].features[0, -1] == 0.0
                rows.append(o)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                pi, raw_v = model(collate(rows, device))
            acts = pi.sample()
            lps = pi.log_prob(acts)
            vals = raw_v.sigmoid()
            for pos, i in enumerate(idxs):
                a = int(acts[pos].item())
                lp = float(lps[pos].item())
                pv = tuple(vals[pos].tolist())
                s = states[i]
                t = envs[i].run_step(a)
                enc.advance(s, t, a)
                term = t["phase"] in ("victory", "game_over")
                tr = Transition(t, float(t["phase"] == "victory"), term, None)
                _observe_v2(progs[i], s, tr, len(ch_buf[i]) + 1)
                obs_buf[i].append(rows[pos])
                ch_buf[i].append(Choice(a, lp, pv[-1], pv))
                rew_buf[i].append(tr.reward)
                if term or t["phase"] in ("unsupported", "stopped"):
                    assert term, t["phase"]
                    done_eps[i] = Episode(seeds[i], tr, obs_buf[i], ch_buf[i], rew_buf[i], {}, 0)
                    del states[i]
                else:
                    states[i] = t
        assert not states, f"truncated {len(states)} smoke games"
        episodes = [done_eps[i] for i in range(len(seeds))]
        progresses = [progs[i] for i in range(len(seeds))]

    assert seen_double_ahead > 0 and first_boss_no_leak > 0
    print(
        f"Rolled out {len(episodes)} games ({sum(len(e.choices) for e in episodes)} steps): "
        f"double_boss_ahead={seen_double_ahead}, b1_checks={first_boss_no_leak}, "
        f"on_second_boss={seen_on_second}, b2_id_match={second_boss_id_matches_enemy}"
    )

    batch = MultiHeadTrainingBatch.build(
        episodes, progresses, num_heads=6, gamma=1.0, gae_lambda=0.95,
        episode_groups=[v2.bucket(lv) for lv in levels],
    )
    weights = v2.milestone_weights_v2([], victory_min_weight=0.60)
    warm = update_multihead(
        model, opt, batch, device, head_weights=weights, batch_size=64, epochs=1,
        target_kl=0.01, bf16=bf16, critic_only=True, critic_warmup_lr=1e-4,
    )
    assert warm["policy_kl"] == 0.0 and len(warm["head_value_loss"]) == 6
    ppo = update_multihead(
        model, opt, batch, device, head_weights=weights, batch_size=64, epochs=1,
        target_kl=0.01, bf16=bf16, critic_only=False,
    )
    assert ppo["policy_kl"] >= 0.0 and len(ppo["head_value_loss"]) == 6
    print(f"PASS smoke: warmup_kl={warm['policy_kl']:.6f}, ppo_kl={ppo['policy_kl']:.6f}, heads_vloss={[round(x, 3) for x in ppo['head_value_loss']]}")


if __name__ == "__main__":
    main()
