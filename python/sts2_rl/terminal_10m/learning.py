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


@dataclass(frozen=True)
class Choice:
    action: int
    log_prob: float = 0.0
    value: float = 0.0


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
    while active:
        current = list(active.items())
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            policy, value = model(collate([item[2] for _, item in current], device))
        actions = policy.logits.argmax(dim=-1) if greedy else policy.sample()
        choices = torch.stack((actions, policy.log_prob(actions), value), dim=1).tolist()
        for (env, (idx, trajectory, _)), (action, log_prob, estimate) in zip(current, choices, strict=True):
            advance(env, idx, trajectory, Choice(int(action), log_prob, estimate))

    episodes = [completed[i] for i in range(len(seeds))]
    limited = [episode for episode in episodes if episode.end.truncation == "step_limit"]
    for offset in range(0, len(limited), len(envs)):
        batch = limited[offset:offset + len(envs)]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _, values = model(collate([encoder.encode(episode.end.state) for episode in batch], device))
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
        terms = [torch.distributions.kl_divergence(old, model(obs)[0]) for obs, old in probes]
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
