"""Exercise both reset paths with the exact migration and strict worker guards."""
from pathlib import Path
import torch
from sts2_rl.terminal_10m import ascension, checkpoint, explore, f7
from sts2_rl.terminal_10m.model import RunTransformer
from sts2_rl.terminal_10m.rollout_pool import ParallelCurriculumPool


if __name__ == "__main__":
    engine, digest = f7.preflight()
    device = torch.device("cuda")
    enc = ascension.AscensionEncoder(f6=True, v5=True, event_offers=True)
    model = RunTransformer(enc, num_value_heads=5, value_logits=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), fused=True)
    _, _, cfg = checkpoint.load(Path("../f9_gamma1/boost/tier-1200.pt"), model, opt, device, from_f10=True)
    assert digest == cfg["vocabulary_sha256"]
    seeds = [f"F11SMOKE{i:06}" for i in range(66)]
    targets = {s: (-500, i % 11) for i, s in enumerate(seeds)}
    explore.chosen = set()
    with ParallelCurriculumPool(4, 12, 2500, f6=True, v5=True, strict_run=(engine, Path("smoke"))) as pool:
        runs, progress = pool.collect(seeds, targets, model, device, bf16=True, packed=True)
    for i, run in enumerate(runs):
        assert run.seed == seeds[i]
        assert all(obs["run"].features[0, -10:].sum() == i % 11 for obs in run.observations)
        assert run.end.terminated, run.end.truncation
    print("checked", sum(len(r.choices) for r in runs), "decisions")
    print("A10", [(r.end.state["phase"], r.end.state["total_floor"]) for r in runs[10::11]])
