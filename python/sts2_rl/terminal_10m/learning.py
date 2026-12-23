"""Teacher trajectory collection, behavior cloning, and terminal-only PPO."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from ..protocol import ROOT
from ..stage4.combat_policies import Stage2OnnxCombatPolicy
from ..stage7_opt.train_7e_macro import Cycle5OnnxMacroPolicy
from .env import FullRunEnv, Transition
from .model import RunTransformer
from .observation import Observation, RunEncoder, collate


# A few Crystal Sphere rows carry 170-200 actions and would pad the whole minibatch.
WIDE_ACTIONS = 64


@dataclass(frozen=True)
class Choice:
    action: int
    log_prob: float = 0.0
    value: float = 0.0
    values: tuple[float, ...] | None = None


@dataclass
class Episode:
    seed: str
    end: Transition
    observations: list[Observation]
    choices: list[Choice]
    rewards: list[float]
    phases: Counter[str]
    combat_exits: int
    bootstrap: float | None = None
    bootstrap_values: list[float] | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "steps": len(self.choices),
            "phases": dict(self.phases),
            "combat_exits": self.combat_exits,
            "act_index": self.end.state["act_index"],
            "floor": self.end.state["total_floor"],
            "phase": self.end.state["phase"],
            "terminated": self.end.terminated,
            "truncation": self.end.truncation,
            "return": sum(self.rewards),
            "bootstrap": self.bootstrap,
        }


class Teachers:
    def __init__(self) -> None:
        self.combat = Stage2OnnxCombatPolicy(
            ROOT / "experiments" / "stage7e_combat_package", conserve_potions=True
        )
        self.macro = Cycle5OnnxMacroPolicy(ROOT / "experiments" / "stage7f_macro_package")

    def play(self, env: FullRunEnv, encoder: RunEncoder, seed: str) -> Episode:
        self.macro.reset_episode()

        def choose(state: dict, _: Observation) -> Choice:
            if state["phase"] == "combat":
                return Choice(self.combat.act(state["combat"]))
            return Choice(self.macro.act(state))

        return play_episode(env, encoder, seed, choose)


def play_episode(
    env: FullRunEnv,
    encoder: RunEncoder,
    seed: str,
    choose: Callable[[dict, Observation], Choice],
) -> Episode:
    trajectory = _episode_steps(env, encoder, seed)
    try:
        state, observation = next(trajectory)
        while True:
            state, observation = trajectory.send(choose(state, observation))
    except StopIteration as finished:
        return finished.value


def _episode_steps(
    env: FullRunEnv, encoder: RunEncoder, seed: str
) -> Generator[tuple[dict, Observation], Choice, Episode]:
    if isinstance(env, FullRunEnv):
        env.swap_potions = getattr(encoder, "v5", False)
    result = env.reset(seed)
    observations = []
    choices = []
    rewards = []
    phases: Counter[str] = Counter()
    combat_exits = 0
    while not result.done:
        state = result.state
        observation = encoder.encode(state)
        choice = yield state, observation
        result = env.step(choice.action)
        encoder.advance(state, result.state, choice.action)
        phase = state["phase"]
        phases[phase] += 1
        if phase == "combat" and result.state["phase"] != "combat":
            combat_exits += 1
        observations.append(observation)
        choices.append(choice)
        rewards.append(result.reward)
    return Episode(seed, result, observations, choices, rewards, phases, combat_exits)


@torch.no_grad()
def policy_episode(
    env: FullRunEnv, encoder: RunEncoder, seed: str, model: RunTransformer, device: torch.device,
    *, greedy: bool = False,
) -> Episode:
    # Collection and optimization use the same forward path with dropout disabled.
    def choose(_: dict, obs: Observation) -> Choice:
        policy, value = model(collate([obs], device))
        action = policy.logits.argmax(dim=-1) if greedy else policy.sample()
        action_idx, log_prob, estimate = torch.stack((action, policy.log_prob(action), value)).flatten().tolist()
        return Choice(int(action_idx), log_prob, estimate)

    episode = play_episode(env, encoder, seed, choose)
    if episode.end.truncation == "step_limit":
        tail = encoder.encode(episode.end.state)
        _, value = model(collate([tail], device))
        episode.bootstrap = value.item()
    return episode


@torch.no_grad()
def policy_episodes(
    envs: list[FullRunEnv],
    encoder: RunEncoder,
    seeds: list[str],
    model: RunTransformer,
    device: torch.device,
    *,
    greedy: bool = False,
    bf16: bool = False,
) -> list[Episode]:
    """Advance independent runs together, batching each round of policy inference."""
    if not envs:
        raise ValueError("at least one environment is required")
    use_bf16 = bf16 and device.type == "cuda"
    active = {}
    pending = iter(enumerate(seeds))
    completed = {}

    def advance(env, idx, trajectory, action):
        # A worker can immediately start its next seed when a run finishes.
        while True:
            try:
                _, observation = trajectory.send(action)
                active[env] = (idx, trajectory, observation)
                return
            except StopIteration as finished:
                completed[idx] = finished.value
            following = next(pending, None)
            if following is None:
                active.pop(env, None)
                return
            idx, seed = following
            trajectory = _episode_steps(env, encoder, seed)
            action = None

    for env in envs:
        following = next(pending, None)
        if following is None:
            break
        idx, seed = following
        advance(env, idx, _episode_steps(env, encoder, seed), None)
    multi_head = model.num_value_heads > 1 and model.value_logits
    while active:
        current = list(active.items())
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            policy, raw_value = model(collate([item[2] for _, item in current], device))
        actions = policy.logits.argmax(dim=-1) if greedy else policy.sample()
        log_probs = policy.log_prob(actions)
        if multi_head:
            probs = raw_value.sigmoid() if model.value_logits else raw_value
            a_list = actions.tolist()
            lp_list = log_probs.tolist()
            v_list = probs.tolist()
            for (env, (idx, trajectory, _)), a, lp, pv in zip(current, a_list, lp_list, v_list, strict=True):
                advance(env, idx, trajectory, Choice(int(a), lp, pv[-1], tuple(pv)))
        else:
            value = raw_value.squeeze(-1).sigmoid() if model.value_logits else raw_value
            choices = torch.stack((actions, log_probs, value), dim=1).tolist()
            for (env, (idx, trajectory, _)), (action, log_prob, estimate) in zip(current, choices, strict=True):
                advance(env, idx, trajectory, Choice(int(action), log_prob, estimate))

    episodes = [completed[i] for i in range(len(seeds))]
    limited = [episode for episode in episodes if episode.end.truncation == "step_limit"]
    for offset in range(0, len(limited), len(envs)):
        batch = limited[offset:offset + len(envs)]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _, raw_values = model(collate([encoder.encode(episode.end.state) for episode in batch], device))
        if multi_head:
            probs = raw_values.sigmoid() if model.value_logits else raw_values
            for episode, pv in zip(batch, probs.tolist(), strict=True):
                episode.bootstrap_values = list(pv)
                episode.bootstrap = pv[-1]
        else:
            values = raw_values.squeeze(-1).sigmoid() if model.value_logits else raw_values
            for episode, value in zip(batch, values.tolist(), strict=True):
                episode.bootstrap = value
    return episodes


def episode_returns(episode: Episode) -> np.ndarray | None:
    """Undiscounted Monte Carlo targets with a tail value at a live step limit."""
    if episode.end.terminated:
        tail = 0.0
    elif episode.bootstrap is not None:
        tail = episode.bootstrap
    else:
        # A simulator stop gives no valid observation for estimating continuation.
        return None
    rewards = np.asarray(episode.rewards, dtype=np.float32)
    return np.cumsum(rewards[::-1])[::-1] + tail


@dataclass
class TrainingBatch:
    observations: list[Observation] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    returns: list[float] = field(default_factory=list)
    value_known: list[bool] = field(default_factory=list)
    old_log_probs: list[float] = field(default_factory=list)
    old_values: list[float] = field(default_factory=list)

    @classmethod
    def build(cls, episodes: list[Episode], *, ppo: bool) -> TrainingBatch:
        batch = cls()
        for episode in episodes:
            targets = episode_returns(episode)
            if ppo and targets is None:
                continue
            count = len(episode.choices)
            batch.observations.extend(episode.observations)
            batch.actions.extend(c.action for c in episode.choices)
            batch.returns.extend(targets.tolist() if targets is not None else [0.0] * count)
            batch.value_known.extend([targets is not None] * count)
            if ppo:
                batch.old_log_probs.extend(c.log_prob for c in episode.choices)
                batch.old_values.extend(c.value for c in episode.choices)
        return batch


@torch.no_grad()
def probe_kl(model, probes, *, bf16: bool = False) -> float:
    """Mean KL(old || current) across the probe states, summing all legal actions."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        pairs = [(old, model(obs)[0], obs["action"].mask) for obs, old in probes]
        terms = [torch.distributions.kl_divergence(old, new) for old, new, mask in pairs]
    result = torch.cat(terms).mean().item()
    if result == float("inf"):
        # Categorical KL treats softmax underflow as a loss of support.
        for i, (old, new, mask) in enumerate(pairs):
            bad = terms[i].isposinf()
            if not bad.any():
                continue
            for logits in (old.logits, new.logits):
                if not logits[mask].isfinite().all() or not logits[~mask].isneginf().all():
                    raise RuntimeError("invalid policy support")
            lost = (old.probs > 0) & (new.probs == 0) & mask
            if not torch.equal(lost.any(-1), bad):
                raise RuntimeError("unexplained infinite policy KL")
            a, b = (x.logits[bad].double().log_softmax(-1) for x in (old, new))
            delta = a.masked_fill(~mask[bad], 0) - b.masked_fill(~mask[bad], 0)
            stable = (a.exp() * delta).sum(-1)
            terms[i][bad] = stable.to(terms[i])
        result = torch.cat(terms).mean().item()
    if not np.isfinite(result):
        raise RuntimeError("nonfinite policy KL")
    return max(0.0, result)


def update(
    model: RunTransformer,
    optimizer: torch.optim.Optimizer,
    data: TrainingBatch,
    device: torch.device,
    *,
    batch_size: int,
    epochs: int,
    ppo: bool,
    bc_victory_weight: float = 1.0,
    entropy_coef: float = 0.01,
    target_kl: float | None = None,
    reference: RunTransformer | None = None,
    kl_interval: int = 32,
    bf16: bool = False,
) -> dict[str, float | int]:
    if target_kl is not None and (not ppo or not np.isfinite(target_kl) or target_kl <= 0 or kl_interval < 1):
        raise ValueError("KL early stopping needs PPO, a positive threshold and a positive interval")
    use_bf16 = bf16 and device.type == "cuda"
    mode = "PPO" if ppo else "BC"
    size = len(data.actions)
    if not size:
        raise RuntimeError(f"{mode} collected no usable transitions")
    actions = torch.tensor(data.actions, device=device)
    returns = torch.tensor(data.returns, device=device)
    value_known = torch.tensor(data.value_known, device=device)
    bc_weights = None
    if not ppo and bc_victory_weight != 1:
        bc_weights = torch.where(returns == 1.0, bc_victory_weight, 1.0)
    if ppo:
        old_log_probs = torch.tensor(data.old_log_probs, device=device)
        advantages = np.asarray(data.returns, np.float32) - np.asarray(data.old_values, np.float32)
        deviation = advantages.std()
        if deviation > 1e-8:
            advantages = (advantages - advantages.mean()) / deviation
        advantages = torch.as_tensor(advantages, device=device)

    diagnostics = {}
    policy_probes = []
    if target_kl is not None:
        # Keep the policy sampling and minibatch RNG streams unchanged.
        sample = np.random.default_rng(42).choice(size, min(size, 512), replace=False)
        with torch.no_grad():
            for offset in range(0, len(sample), batch_size):
                obs = collate([data.observations[i] for i in sample[offset:offset + batch_size]], device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    policy_probes.append((obs, model(obs)[0]))
        diagnostics = dict(target_kl=target_kl, probe_count=len(sample), kl_interval=kl_interval,
                           advantage_std=float(deviation), planned_steps=epochs * ((size + batch_size - 1) // batch_size))
        variance = np.var(data.returns)
        if variance > 0:
            diagnostics["explained_variance"] = float(1 - deviation**2 / variance)
    probes = {
        "policy": model.policy_head.weight,
        "value": model.value_head.weight,
        "transformer": model.blocks[0].linear1.weight,
    }
    before = {name: weight.detach().clone() for name, weight in probes.items()}
    metrics = []
    drift = []
    checked = 0
    used = 0
    stopped = False
    for _ in range(epochs):
        for indices in torch.randperm(size).split(batch_size):
            obs = collate([data.observations[i] for i in indices.tolist()], device)
            indices = indices.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                policy, value = model(obs)
            log_prob = policy.log_prob(actions[indices])
            entropy = policy.entropy().mean()
            value_error = F.mse_loss(value, returns[indices], reduction="none")
            if ppo:
                log_ratio = log_prob - old_log_probs[indices]
                ratio = log_ratio.exp()
                if policy_probes:
                    with torch.no_grad():
                        drift.append(torch.stack(((ratio - 1 - log_ratio).sum(),
                                                  ((ratio - 1).abs() > 0.2).float().sum())))
                    used += len(indices)
                advantage = advantages[indices]
                actor_loss = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
                value_loss = value_error.mean()
                loss = actor_loss + 0.5 * value_loss
                if entropy_coef:
                    loss = loss - entropy_coef * entropy
            else:
                known = value_known[indices]
                if bc_weights is None:
                    actor_loss = -log_prob.mean()
                else:
                    weights = bc_weights[indices]
                    actor_loss = -(weights * log_prob).sum() / weights.sum()
                value_loss = (value_error * known).sum() / known.sum().clamp_min(1)
                loss = actor_loss + 0.5 * value_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            metrics.append(torch.stack((actor_loss.detach(), value_loss.detach(), entropy.detach(), norm)))
            if policy_probes and len(metrics) % kl_interval == 0:
                checked = len(metrics)
                kl = probe_kl(model, policy_probes, bf16=use_bf16)
                if kl >= target_kl:
                    stopped = checked < diagnostics["planned_steps"]
                    break
        if stopped:
            break
    if policy_probes:
        if checked != len(metrics):
            kl = probe_kl(model, policy_probes, bf16=use_bf16)
        approx, clipped = (torch.stack(drift).sum(0) / used).tolist()
        diagnostics.update(policy_kl=kl, early_stop=stopped, approx_kl=approx,
                           clip_fraction=clipped, optimized_transitions=used)
        if reference is not None:
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    frozen = [(obs, reference(obs)[0]) for obs, _ in policy_probes]
            diagnostics["reference_kl"] = probe_kl(model, frozen, bf16=use_bf16)
    actor, value, entropy, grad_norm = torch.stack(metrics).mean(0).tolist()
    changes = {f"{name}_weight_change_max": (weight.detach() - before[name]).abs().max().item()
               for name, weight in probes.items()}
    return {
        "transitions": size,
        "optimizer_steps": len(metrics),
        "actor_loss": actor,
        "value_loss": value,
        "entropy": entropy,
        "grad_norm": grad_norm,
        **changes, **diagnostics,
    }


@dataclass
class MultiHeadTrainingBatch:
    observations: list[Observation]
    actions: np.ndarray
    old_log_probs: np.ndarray
    old_values: np.ndarray
    returns: np.ndarray
    advantages: np.ndarray
    masks: np.ndarray
    act3_boss_steps: int
    trace_metrics: dict | None = None
    groups: np.ndarray | None = None

    @classmethod
    def build(
        cls,
        episodes: list[Episode],
        progresses: list[Any],
        *,
        num_heads: int,
        gamma: float = 0.996,
        gae_lambda: float = 0.95,
        victory_long_lambda: float | None = None,
        victory_long_weight: float = 0.0,
        episode_groups: list[int] | None = None,
    ) -> MultiHeadTrainingBatch:
        dual = victory_long_lambda is not None
        if (dual and (num_heads != 5 or not gae_lambda < victory_long_lambda <= 1
                      or not 0 < victory_long_weight < 1)) or (not dual and victory_long_weight != 0):
            raise ValueError("invalid victory trace configuration")
        long_chunks = []
        if len(episodes) != len(progresses):
            raise ValueError("episodes and progresses must have equal length")
        if episode_groups is not None and len(episode_groups) != len(episodes):
            raise ValueError("episodes and episode_groups must have equal length")
        if not 0.0 < gamma <= 1.0 or not 0.0 <= gae_lambda <= 1.0:
            raise ValueError("gamma must be in (0, 1] and gae_lambda in [0, 1]")
        obs_all: list[Observation] = []
        act_chunks: list[np.ndarray] = []
        lp_chunks: list[np.ndarray] = []
        val_chunks: list[np.ndarray] = []
        ret_chunks: list[np.ndarray] = []
        adv_chunks: list[np.ndarray] = []
        mask_chunks: list[np.ndarray] = []
        group_chunks: list[np.ndarray] = []
        act3_boss_steps = 0

        for ep_idx, (ep, prog) in enumerate(zip(episodes, progresses, strict=True)):
            length = len(ep.choices)
            if length == 0:
                continue
            if len(prog.milestone_hits) != num_heads:
                raise ValueError(f"expected {num_heads} milestone_hits, got {len(prog.milestone_hits)}")
            old_v = np.asarray([c.values for c in ep.choices], dtype=np.float32)
            if old_v.shape != (length, num_heads):
                raise ValueError(f"expected per-step values shape {(length, num_heads)}, got {old_v.shape}")

            ep_returns = np.zeros((length, num_heads), dtype=np.float32)
            ep_adv = np.zeros((length, num_heads), dtype=np.float32)
            ep_long = np.zeros(length, dtype=np.float32) if dual else None
            ep_mask = np.zeros((length, num_heads), dtype=bool)

            for k in range(num_heads):
                hit_step = prog.milestone_hits[k]
                if hit_step is not None:
                    if not 1 <= hit_step <= length:
                        raise ValueError(f"milestone {k} hit step {hit_step} outside rollout length {length}")
                    t_end = hit_step
                    hit_k = True
                    tail_v = 0.0
                elif ep.end.terminated:
                    t_end = length
                    hit_k = False
                    tail_v = 0.0
                elif ep.end.truncation == "step_limit" and ep.bootstrap_values is not None:
                    t_end = length
                    hit_k = False
                    tail_v = float(ep.bootstrap_values[k])
                else:
                    continue

                ep_mask[:t_end, k] = True
                g = tail_v
                gae = long_gae = 0.0
                next_v = tail_v
                for t in range(t_end - 1, -1, -1):
                    r = 1.0 if (hit_k and t == t_end - 1) else 0.0
                    g = r + gamma * g
                    ep_returns[t, k] = g
                    delta = r + gamma * next_v - old_v[t, k]
                    gae = delta + gamma * gae_lambda * gae
                    ep_adv[t, k] = gae
                    if dual and k == 4:
                        long_gae = delta + gamma * victory_long_lambda * long_gae
                        ep_long[t] = long_gae
                    next_v = old_v[t, k]

            keep = ep_mask.any(axis=1)
            if not keep.any():
                continue
            if num_heads >= 5 and prog.milestone_hits[3] is not None:
                arr_step = prog.milestone_hits[3]
                if arr_step < length:
                    act3_boss_steps += int(ep_mask[arr_step:, -1].sum())

            keep_idx = np.flatnonzero(keep)
            obs_all.extend(ep.observations[i] for i in keep_idx.tolist())
            act_chunks.append(np.asarray([ep.choices[i].action for i in keep_idx.tolist()], dtype=np.int64))
            lp_chunks.append(np.asarray([ep.choices[i].log_prob for i in keep_idx.tolist()], dtype=np.float32))
            val_chunks.append(old_v[keep_idx])
            ret_chunks.append(ep_returns[keep_idx])
            adv_chunks.append(ep_adv[keep_idx])
            mask_chunks.append(ep_mask[keep_idx])
            if episode_groups is not None:
                group_chunks.append(np.full(len(keep_idx), episode_groups[ep_idx], dtype=np.int32))
            if dual:
                long_chunks.append(ep_long[ep_mask[:, 4]])

        if not obs_all:
            return cls(
                [], np.empty(0, np.int64), np.empty(0, np.float32),
                np.empty((0, num_heads), np.float32), np.empty((0, num_heads), np.float32),
                np.empty((0, num_heads), np.float32), np.empty((0, num_heads), bool), 0,
                groups=np.empty(0, np.int32) if episode_groups is not None else None,
            )
        advantages = np.concatenate(adv_chunks)
        masks = np.concatenate(mask_chunks)
        trace_metrics = None
        if dual and masks[:, 4].any():
            from ..optim.it17_dual_gae import mix_victory
            valid = masks[:, 4]
            advantages[valid, 4], trace_metrics = mix_victory(
                advantages[valid, 4], np.concatenate(long_chunks), victory_long_weight)
        return cls(
            trace_metrics=trace_metrics,
            observations=obs_all,
            actions=np.concatenate(act_chunks),
            old_log_probs=np.concatenate(lp_chunks),
            old_values=np.concatenate(val_chunks),
            returns=np.concatenate(ret_chunks),
            advantages=advantages,
            masks=masks,
            act3_boss_steps=act3_boss_steps,
            groups=np.concatenate(group_chunks) if episode_groups is not None else None,
        )


def micro_batches(rows: list[Observation]) -> list[list[int]]:
    """Positions to pad together: ordinary rows, then rows with more than WIDE_ACTIONS actions."""
    groups = ([], [])
    for i, obs in enumerate(rows):
        groups[len(obs["action"].features) > WIDE_ACTIONS].append(i)
    return [group for group in groups if group]


def update_multihead(
    model: RunTransformer,
    optimizer: torch.optim.Optimizer,
    data: MultiHeadTrainingBatch,
    device: torch.device,
    *,
    head_weights: list[float],
    batch_size: int,
    epochs: int,
    entropy_coef: float = 0.0,
    value_coef: float = 0.5,
    vf_clip: float = 0.25,
    target_kl: float | None = 0.01,
    kl_interval: int = 32,
    probe_size: int = 512,
    log_diagnostics: bool = False,
    bf16: bool = False,
    critic_only: bool = False,
    critic_warmup_lr: float = 1e-4,
) -> dict[str, Any]:
    if not model.value_logits or model.num_value_heads != len(head_weights):
        raise ValueError("update_multihead requires a multi-head value_logits model matching head_weights")
    if target_kl is not None and (not np.isfinite(target_kl) or target_kl <= 0 or kl_interval < 1 or probe_size < 1):
        raise ValueError("KL early stopping needs a positive threshold and interval")
    size = len(data.actions)
    if not size:
        raise RuntimeError("multi-head PPO collected no usable transitions")
    num_heads = len(head_weights)
    use_bf16 = bf16 and device.type == "cuda"

    # Per-head explained variance (pre-update, strictly on valid steps for each head).
    head_ev: list[float] = []
    head_valid_steps: list[int] = []
    norm_adv = np.zeros_like(data.advantages, dtype=np.float32)
    groups = data.groups
    if groups is not None and len(groups) != size:
        raise ValueError(f"groups length {len(groups)} does not match batch size {size}")
    unique_groups = np.unique(groups) if groups is not None else None
    for k in range(num_heads):
        valid = data.masks[:, k]
        count = int(valid.sum())
        head_valid_steps.append(count)
        if count == 0:
            head_ev.append(0.0)
            continue
        y_k = data.returns[valid, k]
        v_k = data.old_values[valid, k]
        var_y = float(np.var(y_k))
        head_ev.append(float(1.0 - np.var(y_k - v_k) / var_y) if var_y > 1e-12 else 0.0)
        if unique_groups is None:
            a_k = data.advantages[valid, k]
            std_k = float(a_k.std())
            if std_k > 1e-8:
                norm_adv[valid, k] = (a_k - float(a_k.mean())) / std_k
        else:
            for g in unique_groups:
                sel = valid & (groups == g)
                if int(sel.sum()) < 2:
                    continue
                a_g = data.advantages[sel, k]
                std_g = float(a_g.std())
                if std_g > 1e-8:
                    norm_adv[sel, k] = (a_g - float(a_g.mean())) / std_g

    # Aggregate active (unachieved) milestone advantages per step with adaptive weights.
    w = np.asarray(head_weights, dtype=np.float32)
    active_w = data.masks.astype(np.float32) * w[None, :]
    denom = np.maximum(active_w.sum(axis=1), 1e-8)
    combined = (norm_adv * active_w).sum(axis=1) / denom
    deviation = float(combined.std())
    if deviation > 1e-8:
        combined = (combined - float(combined.mean())) / deviation

    actions = torch.as_tensor(data.actions, device=device)
    returns = torch.as_tensor(data.returns, device=device)
    masks = torch.as_tensor(data.masks, device=device)
    old_log_probs = torch.as_tensor(data.old_log_probs, device=device)
    old_value_logits = torch.logit(torch.as_tensor(data.old_values, device=device), eps=1e-6)
    advantages = torch.as_tensor(combined, device=device)

    policy_probes = []
    diagnostics: dict[str, Any] = {}
    if target_kl is not None:
        sample = np.random.default_rng(42).choice(size, min(size, probe_size), replace=False)
        with torch.no_grad():
            for offset in range(0, len(sample), batch_size):
                rows = [data.observations[i] for i in sample[offset:offset + batch_size]]
                for group in micro_batches(rows):
                    obs = collate([rows[i] for i in group], device)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        policy_probes.append((obs, model(obs)[0]))
        diagnostics = dict(
            target_kl=target_kl,
            probe_count=len(sample),
            kl_interval=kl_interval,
            advantage_std=deviation,
            planned_steps=epochs * ((size + batch_size - 1) // batch_size),
            explained_variance=float(sum(head_ev) / num_heads),
            head_explained_variance=head_ev,
            head_valid_steps=head_valid_steps,
            head_weights=[float(x) for x in head_weights],
            act3_boss_steps=data.act3_boss_steps,
            critic_warmup=critic_only,
        )

    probes = {
        "policy": model.policy_head.weight,
        "value": model.value_head.weight,
        "transformer": model.blocks[0].linear1.weight,
    }
    before = {name: weight.detach().clone() for name, weight in probes.items()}

    # In critic-only warmup, freeze backbone + policy head completely so policy KL stays identically 0.
    kl_trace = []
    active_opt = optimizer
    frozen_params = []
    if critic_only:
        value_param_ids = {id(p) for p in model.value_head.parameters()}
        for p in model.parameters():
            if id(p) not in value_param_ids and p.requires_grad:
                p.requires_grad_(False)
                frozen_params.append(p)
        active_opt = torch.optim.AdamW(
            model.value_head.parameters(),
            lr=critic_warmup_lr,
            weight_decay=0.05,
            fused=(use_bf16 and device.type == "cuda"),
        )

    metrics = []
    drift = []
    head_loss_sums = torch.zeros(num_heads, device=device, dtype=torch.float64)
    head_loss_counts = torch.zeros(num_heads, device=device, dtype=torch.float64)
    checked = 0
    used = 0
    stopped = False
    try:
        for _ in range(epochs):
            for indices in torch.randperm(size).split(batch_size):
                rows = [data.observations[i] for i in indices.tolist()]
                h_counts = masks[indices.to(device)].float().sum(dim=0)
                active_heads = h_counts > 0
                actor_loss = torch.zeros((), device=device)
                value_loss = torch.zeros((), device=device)
                entropy = torch.zeros((), device=device)
                batch_drift = torch.zeros(2, device=device)
                active_opt.zero_grad(set_to_none=True)
                for group in micro_batches(rows):
                    # Normalize by the whole minibatch so that accumulated gradients match one padded pass.
                    part = indices[group].to(device)
                    obs = collate([rows[i] for i in group], device)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        policy, value_logits = model(obs)
                    mask_f = masks[part].float()
                    raw_bce = F.binary_cross_entropy_with_logits(value_logits, returns[part], reduction="none")
                    if not critic_only and vf_clip > 0.0:
                        old_z = old_value_logits[part]
                        z_clipped = old_z + (value_logits - old_z).clamp(-vf_clip, vf_clip)
                        bce_clipped = F.binary_cross_entropy_with_logits(z_clipped, returns[part], reduction="none")
                        bce = torch.maximum(raw_bce, bce_clipped)
                    else:
                        bce = raw_bce
                    head_bce = (bce * mask_f).sum(dim=0) / h_counts.clamp_min(1.0)
                    part_value = head_bce[active_heads].sum() / active_heads.sum()
                    part_entropy = policy.entropy().sum() / len(rows)
                    with torch.no_grad():
                        head_loss_sums += (raw_bce * mask_f).sum(dim=0).double()
                        entropy += part_entropy
                        value_loss += part_value

                    if critic_only:
                        loss = part_value
                    else:
                        log_ratio = policy.log_prob(actions[part]) - old_log_probs[part]
                        ratio = log_ratio.exp()
                        advantage = advantages[part]
                        part_actor = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).sum() / len(rows)
                        with torch.no_grad():
                            actor_loss += part_actor
                            batch_drift += torch.stack((
                                (ratio - 1 - log_ratio).sum(),
                                ((ratio - 1).abs() > 0.2).float().sum(),
                            ))
                        loss = part_actor + value_coef * part_value
                        if entropy_coef:
                            loss = loss - entropy_coef * part_entropy
                    loss.backward()
                head_loss_counts += h_counts.double()
                if policy_probes:
                    drift.append(batch_drift)
                    used += len(rows)
                grad_params = model.value_head.parameters() if critic_only else model.parameters()
                norm = torch.nn.utils.clip_grad_norm_(grad_params, 1.0, error_if_nonfinite=True)
                active_opt.step()
                metrics.append(torch.stack((actor_loss, value_loss, entropy, norm)))
                if policy_probes and not critic_only and len(metrics) % kl_interval == 0:
                    checked = len(metrics)
                    kl = probe_kl(model, policy_probes, bf16=use_bf16)
                    kl_trace.append([checked, kl])
                    if kl >= target_kl:
                        stopped = checked < diagnostics["planned_steps"]
                        break
            if stopped:
                break
    finally:
        for p in frozen_params:
            p.requires_grad_(True)

    if policy_probes:
        if critic_only:
            kl = probe_kl(model, policy_probes, bf16=use_bf16)
        elif checked != len(metrics):
            kl = probe_kl(model, policy_probes, bf16=use_bf16)
        approx, clipped = (torch.stack(drift).sum(0) / max(1, used)).tolist()
        diagnostics.update(
            policy_kl=kl,
            early_stop=stopped,
            approx_kl=approx,
            clip_fraction=clipped,
            optimized_transitions=used,
        )
    values = torch.stack(metrics)
    if log_diagnostics:
        norms = values[:, 3].float()
        if policy_probes and checked != len(metrics):
            kl_trace.append([len(metrics), kl])
        diagnostics.update(grad_clip_rate=float((norms > 1).float().mean()),
                           grad_p50=float(norms.median()), grad_p95=float(norms.quantile(0.95)),
                           grad_max=float(norms.max()), kl_trace=kl_trace)
    actor, value, entropy, grad_norm = values.mean(0).tolist()
    head_vloss = [
        float((head_loss_sums[k] / head_loss_counts[k]).item()) if head_loss_counts[k].item() > 0 else 0.0
        for k in range(num_heads)
    ]
    changes = {
        f"{name}_weight_change_max": (weight.detach() - before[name]).abs().max().item()
        for name, weight in probes.items()
    }
    return {
        "transitions": size,
        "optimizer_steps": len(metrics),
        "actor_loss": actor,
        "value_loss": value,
        "head_value_loss": head_vloss,
        "entropy": entropy,
        "grad_norm": grad_norm,
        **changes,
        **diagnostics,
    }
