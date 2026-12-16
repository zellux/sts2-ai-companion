# Act 3 Boss PPO pilot

## Training

Start with the shared PPO1 policy and AdamW state. Replay the 256 training runs from weighted BC, recover the 55 first Act 3 Boss entries and check every restored observation. Each of four rounds samples two new continuations per entry under the current policy. Only post-entry decisions enter PPO. The full-run step limit includes the replayed prefix. Final Victory pays 1, all other steps pay 0 and gamma stays at 1.

| Round | Attempts | Victories before update | Decisions | AdamW steps |
| --- | ---: | ---: | ---: | ---: |
| 1 | 110 | 5 | 3,651 | 58 |
| 2 | 110 | 3 | 3,661 | 58 |
| 3 | 110 | 7 | 3,683 | 58 |
| 4 | 110 | 8 | 3,706 | 58 |

Each round freezes the policy for collection. PPO uses one shuffled epoch of minibatches of up to 64 decisions at a learning rate of 0.000005. The first round has 57 full minibatches and one of size 3. Each minibatch triggers one backward pass and optimizer step. All 232 steps together used 14,701 decisions. All three weight probes changed in every round. No attempts were truncated.

On an RTX 4090, initial recovery took 70.2 s, collection including prefix replay took 41.2 s (357 learned decisions/s), and optimization took 4.3 s. Peak PyTorch memory was 1,052 MiB allocated and 1,738 MiB reserved. Other evaluation jobs shared the GPU during part of the experiment. The saved checkpoint retains the original full-run settings for future full-run training and advances the seed cursor to 10256. The Boss pilot settings are in the [training and evaluation report](a0_boss_ppo.json).

## Frozen evaluation

| Metric | PPO1 | After four rounds |
| --- | ---: | ---: |
| Greedy wins on training entries | 2/55 | 3/55 |
| Sampled wins on training entries | 20/440 | 24/440 |
| Entries with any sampled win | 6/55 | 5/55 |
| Full dev Boss arrivals | 30/180 | 34/180 |
| Dev wins given arrival | 7/30 | 5/34 |
| Full dev victories | 7/180 | 5/180 |

Each dev arm used the same 60 seeds with three policy RNG seeds. The runs share maps, and the policies can reach different Boss states. Victory counts are too small to establish a reliable difference. Training entries yielded more sampled wins concentrated in fewer starts. Keep PPO1 as the baseline. A follow-up could collect more distinct Boss entries from fresh training runs. The blind milestone remains sealed.

## Reproduction

Use the [existing local checkpoints and 256-run report](a0_ppo_progress.md#reproduction). Choose a new output directory for each training run.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python
base=target/terminal_10m_teacher_challenge
out=target/terminal_10m_boss_ppo1
eval_dir=target/terminal_10m_boss_eval
.venv/bin/python -m sts2_rl.terminal_10m.train_boss \
  --source-report "$base/ppo256/report.json" --collection-checkpoint "$base/bc512w4/checkpoint.pt" \
  --checkpoint "$base/ppo1/checkpoint.pt" --out-dir "$out" --updates 4 --repeats 2 \
  --workers 16 --lr 5e-6 --seed 4096

for arm in before after; do
  checkpoint="$base/ppo1/checkpoint.pt"
  if [ "$arm" = after ]; then checkpoint="$out/checkpoint.pt"; fi
  for seed in 1 2 3; do
    .venv/bin/python -m sts2_rl.terminal_10m.evaluate --checkpoint "$checkpoint" \
      --split dev --sample --seed "$seed" --workers 16 --out "$eval_dir/$arm$seed.json"
  done
  .venv/bin/python -m sts2_rl.terminal_10m.evaluate_boss --checkpoint "$checkpoint" \
    --source-report "$base/ppo256/report.json" --collection-checkpoint "$base/bc512w4/checkpoint.pt" \
    --workers 16 --sample-repeats 8 --seed 2027 --out "$eval_dir/matched_$arm.json"
done
```
