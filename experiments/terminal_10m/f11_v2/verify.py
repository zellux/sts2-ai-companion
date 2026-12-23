"""Verify F11 v2 v7->v8 & 5->6 head migration, parity, AdamW moments, and checks.

Works on both CPU (Mac Studio) and CUDA (RTX 4090). Pass parent checkpoint path as argv[1]
or rely on the default sibling F11 v1 latest checkpoint.
"""
from __future__ import annotations

import gzip
import pickle
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import sts2_rl.terminal_10m as runtime

runtime.__path__.append(str(Path(__file__).resolve().parent))
from sts2_rl.terminal_10m import ascension_v2 as v2, checkpoint  # noqa: E402
from sts2_rl.terminal_10m.learning import Choice, Episode, MultiHeadTrainingBatch, update_multihead  # noqa: E402
from sts2_rl.terminal_10m.model import RunTransformer  # noqa: E402
from sts2_rl.terminal_10m.observation import RunEncoder, Tokens, collate  # noqa: E402
from sts2_rl.terminal_10m.visible_v4 import PILE_FIELDS  # noqa: E402


class _V1Encoder(RunEncoder):
    """Minimal F11 v1 (input_version=7) encoder for exact migration parity checks."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        width, ids = self.groups["run"]
        self.groups["run"] = width + 10, ids
        self.inputs.version = 7


def _load_v1_into(path: Path, model: RunTransformer, opt: torch.optim.Optimizer, device: torch.device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"])
    opt.load_state_dict(payload["optimizer"])
    for st in opt.state.values():
        for k, val in list(st.items()):
            if isinstance(val, torch.Tensor):
                st[k] = val.to(device)
    return payload


def _make_sample_obs(enc: RunEncoder, level: int, double_boss_ahead: bool = False, on_second: bool = False):
    counts = {"run": 1, "combat": 1, "enemy": 1, "hand": 2, "pile": 3, "relic": 1, "potion": 1, "action": 3}
    obs = {}
    for name, (width, vocab) in enc.groups.items():
        n = counts[name]
        ids = tuple(np.ones(n, np.int64) if v in enc.vocab_sizes else np.zeros(n, np.int64) for v in vocab)
        obs[name] = Tokens(np.zeros((n, width), np.float32), ids)
    obs["pile_cards"] = Tokens(np.zeros((1, 1 + PILE_FIELDS), np.float32), (np.array([2], np.int64),))
    obs["run"].features[0, :5] = np.array([0.67, 0.94, 0.98, 0.85, 1.0], np.float32)
    extra = v2.V2_RUN_EXTRA if isinstance(enc, v2.AscensionV2Encoder) else v2.V1_RUN_EXTRA
    base = obs["run"].features.shape[1] - extra
    obs["run"].features[0, base:base + 10] = (np.arange(10) < level).astype(np.float32)
    if isinstance(enc, v2.AscensionV2Encoder):
        obs["run"].features[0, -2] = float(double_boss_ahead)
        obs["run"].features[0, -1] = float(on_second)
    return obs


def main() -> None:
    if len(sys.argv) > 1:
        parent = Path(sys.argv[1])
    elif Path("../f11_mix/boost").exists():
        parent = v2.latest_v1_checkpoint(Path("../f11_mix/boost"))
    else:
        parent = Path("target/f11_eval/policy/155.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fused = device.type == "cuda"
    print(f"Verifying F11 v2 migration from {parent} on {device}")

    def build(cls, heads: int):
        encoder = cls(f6=True, event_offers=True, v5=True)
        model = RunTransformer(encoder, num_value_heads=heads, value_logits=True).to(device)
        return encoder, model, torch.optim.AdamW(model.parameters(), fused=fused)

    enc1, old, opt = build(_V1Encoder, 5)
    enc2, new, adam = build(v2.AscensionV2Encoder, 6)

    raw_old = _load_v1_into(parent, old, opt, device)
    old.eval()
    new.eval()

    # Run widen_v1_to_v2 directly (identical path used by checkpoint.load(..., from_f11_v1=True))
    payload = torch.load(parent, map_location="cpu", weights_only=True)
    v2.widen_v1_to_v2(payload, new)
    assert payload["input_version"] == 8 and payload["settings"]["num_value_heads"] == 6
    new.load_state_dict(payload["model"])
    adam.load_state_dict(payload["optimizer"])
    for st in adam.state.values():
        for k, val in list(st.items()):
            if isinstance(val, torch.Tensor):
                st[k] = val.to(device)

    # 1. Verify exact parameter & AdamW moment migration
    for (name, x), (name2, y) in zip(old.named_parameters(), new.named_parameters(), strict=True):
        assert name == name2
        for k, v in opt.state[x].items():
            w = adam.state[y][k]
            if name == "projections.run.weight" and isinstance(v, torch.Tensor) and v.ndim == 2:
                assert w.shape == (v.shape[0], v.shape[1] + 2)
                assert not w[:, -2:].count_nonzero()
                assert torch.equal(v, w[:, :-2])
            elif name in ("value_head.weight", "value_head.bias") and isinstance(v, torch.Tensor) and v.ndim >= 1:
                assert w.shape[0] == 6
                assert torch.equal(v[:4], w[:4])
                assert not w[4].count_nonzero(), f"expected zeroed AdamW {k} on new head 4"
                assert torch.equal(v[4], w[5])
            else:
                assert torch.equal(v, w), f"AdamW mismatch on {name}.{k}"

    # 2. Verify exact policy & value parity on probe bank (or synthetic states)
    if Path("probes.gz").exists():
        with gzip.open("probes.gz", "rb") as f:
            base_rows = [x[0] for x in pickle.load(f)[:32]]
        rows1, rows2 = [], []
        for i, r in enumerate(base_rows):
            lvl = i % 11
            r1 = dict(r)
            bits1 = (np.arange(10) < lvl).astype(np.float32)[None, :]
            r1["run"] = Tokens(np.concatenate((r["run"].features, bits1), axis=1), r["run"].ids)
            rows1.append(r1)
            rows2.append(v2.append_v2(dict(r), lvl, double_boss_ahead=(lvl == 10 and i % 2 == 0), on_second_boss=(lvl == 10 and i % 2 == 1)))
    else:
        rows1 = [_make_sample_obs(enc1, i % 11) for i in range(22)]
        rows2 = [
            _make_sample_obs(enc2, i % 11, double_boss_ahead=(i % 11 == 10 and i < 11), on_second=(i % 11 == 10 and i >= 11))
            for i in range(22)
        ]

    with torch.no_grad():
        p, val1 = old(collate(rows1, device))
        q, val2 = new(collate(rows2, device))
        torch.testing.assert_close(p.logits, q.logits, atol=2e-5, rtol=1e-5)
        assert torch.equal(p.probs.argmax(-1), q.probs.argmax(-1))
        torch.testing.assert_close(val1[:, :4], val2[:, :4], atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(val1[:, 4], val2[:, 5], atol=2e-5, rtol=1e-5)
        # Warm-started pass_act3_boss1 head matches victory head at R0
        torch.testing.assert_close(val1[:, 4], val2[:, 4], atol=2e-5, rtol=1e-5)

    # 3. Verify save / resume round-trip on v8 6-head checkpoint
    with TemporaryDirectory() as folder:
        path = Path(folder) / "resume.pt"
        settings = dict(payload["settings"], experiment="F11-v2")
        checkpoint.save(path, new, adam, device, next_seed=raw_old["next_seed"], updates=0, settings=settings)
        _, restored, opt2 = build(v2.AscensionV2Encoder, 6)
        assert checkpoint.load(path, restored, opt2, device) == (raw_old["next_seed"], 0, settings)
        for x, y in zip(new.parameters(), restored.parameters(), strict=True):
            assert torch.equal(x, y)
            assert all(torch.equal(t, opt2.state[y][k]) for k, t in adam.state[x].items())

    # 4. Verify quota assignment, buckets, milestone weights, and strict state checks
    seeds = [f"F11V2TEST{i:06}" for i in range(512)]
    diff = v2.assign(seeds)
    counts = [sum(lv == a for lv in diff.values()) for a in range(11)]
    assert tuple(counts) == v2.BASE_QUOTAS, counts
    assert [v2.bucket(a) for a in range(11)] == [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3]
    w6 = v2.milestone_weights_v2([], victory_min_weight=0.60)
    assert len(w6) == 6 and abs(sum(w6) - 1.0) < 1e-6 and w6[-1] >= 0.60 - 1e-6

    for bad in [
        {"ascension": None, "has_second_boss": False, "on_second_boss": False, "boss_encounters_visited": 0, "act_index": 0, "phase": "map"},
        {"ascension": 11, "has_second_boss": False, "on_second_boss": False, "boss_encounters_visited": 0, "act_index": 0, "phase": "map"},
        {"ascension": 10, "has_second_boss": False, "on_second_boss": False, "boss_encounters_visited": 0, "act_index": 2, "phase": "map"},
        {"ascension": 9, "has_second_boss": True, "on_second_boss": False, "boss_encounters_visited": 0, "act_index": 2, "phase": "map"},
        {"ascension": 10, "has_second_boss": True, "on_second_boss": True, "boss_encounters_visited": 1, "act_index": 2, "phase": "combat"},
    ]:
        try:
            v2.check(bad, bad["ascension"] if isinstance(bad["ascension"], int) else 0)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid state: {bad}")

    # 5. Verify per-bucket advantage normalization + critic-only warmup with 6 heads
    dummy = _make_sample_obs(enc2, 10, double_boss_ahead=True)
    # Build two synthetic episodes in distinct buckets (A8 vs A10) with vastly different residual scales
    from dataclasses import dataclass

    @dataclass
    class _Prog:
        milestone_hits: list[int | None]

    ep_a8 = Episode(
        "A8",
        type("Tr", (), {"terminated": True, "truncation": None})(),
        [dummy] * 4,
        [Choice(0, -1.0, 0.5, (0.9, 0.8, 0.7, 0.6, 0.5, 0.5)) for _ in range(4)],
        [0.0, 0.0, 0.0, 1.0],
        {},
        1,
    )
    ep_a10 = Episode(
        "A10",
        type("Tr", (), {"terminated": True, "truncation": None})(),
        [dummy] * 4,
        [Choice(1, -1.0, 0.05, (0.8, 0.7, 0.6, 0.5, 0.25, 0.05)) for _ in range(4)],
        [0.0, 0.0, 0.0, 0.0],
        {},
        1,
    )
    batch = MultiHeadTrainingBatch.build(
        [ep_a8, ep_a10],
        [_Prog([1, 2, 3, 4, 4, 4]), _Prog([1, 2, 3, 3, 4, None])],
        num_heads=6,
        gamma=1.0,
        gae_lambda=0.95,
        episode_groups=[v2.bucket(8), v2.bucket(10)],
    )
    assert batch.groups is not None and set(batch.groups.tolist()) == {1, 3}
    assert batch.masks[:, 4].tolist() == [True, True, True, True, True, True, True, True]
    assert batch.masks[:, 5].tolist() == [True, True, True, True, True, True, True, True]
    warm = update_multihead(
        new, adam, batch, device, head_weights=w6, batch_size=4, epochs=1, critic_only=True, target_kl=0.01
    )
    assert warm["policy_kl"] == 0.0 and warm["critic_warmup"] is True
    assert len(warm["head_value_loss"]) == 6

    print("PASS F11 v2 policy/value parity, AdamW migration, resume, quotas, guards, and 6-head warmup")


if __name__ == "__main__":
    main()
