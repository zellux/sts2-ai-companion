# Scaling the Act 3 training pool

Frozen PPO1 sampled 2,000 complete Ironclad A0 runs on S6TR10256 through S6TR12255. All 716,223 decisions came from the shared masked policy. The runs yielded 362 first Act 3 Boss entries and 32 Victories with no truncations. These are training data. [Collection, optimizer and dev metrics](a0_pool2k.json).

## Parallel collection

The i7-13700K host exposed 24 logical CPUs and 15 GiB RAM in WSL with an RTX 4090. Each Python process drove 16 persistent simulator workers per shard and batched inference on the same GPU. Shards used 50 different seeds each. Timings include startup and shutdown. These short measurements use different runs and provide approximate scaling estimates.

| Processes | Runs | Runs/s | Decisions/s |
| ---: | ---: | ---: | ---: |
| 1 | 50 | 3.28 | 1,268 |
| 2 | 100 | 5.96 | 2,209 |
| 4 | 200 | 8.93 | 3,228 |
| 6 | 300 | 9.44 | 3,300 |
| 6 | 1,350 | 10.23 | 3,660 |

The five collection jobs took 218.1 seconds combined, excluding time between jobs. A six-process snapshot showed 91% GPU utilization, 4,303 MiB GPU memory in use and 7.5 GiB available system RAM. Four processes offer a lighter option with similar short-run decision throughput.

## Terminal PPO and evaluation

The pilot started from PPO1. We shuffled the entries into disjoint groups of 91, 91, 90 and 90. Each prefix restored the recorded first Boss observation. Only fresh post-entry actions contributed to the loss. Final Victory remained the sole reward with gamma 1. The four groups yielded 6, 7, 11 and 6 victories during collection. Rollouts took 34.4 seconds and optimization took 3.8 seconds with 1,805 MiB peak allocated GPU memory.

Six Python processes shared one RTX 4090. Collection took 218 seconds across five jobs. Frozen PPO1 reached 362 distinct Act 3 Boss entries in 2,000 new training runs. Four PPO rounds used each entry once, with 11,999 post-entry decisions and 190 optimizer steps. On the same 60 dev seeds sampled three times each, Boss arrivals rose from 30 to 33 and victories fell from 7/180 to 5/180. The small win counts leave the effect uncertain. We kept PPO1 as the baseline.

The original 55-entry pilot also yielded 5/180 dev wins. The new experiment changed the collection policy, starting positions and number of attempts. The two pilots cannot isolate the effect of diversity. The blind milestone remains unopened.

## Reproduction

Use the [PPO1 checkpoint](a0_ppo_progress.md#reproduction) and fresh local output directories. The baseline uses the three saved PPO1 dev evaluations from the [first pilot](a0_boss_ppo.md#reproduction). Raw prefixes, observations and model weights stay under target.

```bash
set -e
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=target/terminal_10m_teacher_challenge/ppo1/checkpoint.pt
pool=target/terminal_10m_pool2k
out=target/terminal_10m_boss_2k
for spec in "10256 1 1" "10306 2 2" "10406 4 4" "10606 6 6" "10906 27 6"; do
  read -r start shards processes <<< "$spec"
  .venv/bin/python -m sts2_rl.terminal_10m.collect_boss --checkpoint "$base" --out-dir "$pool" \
    --start "$start" --shards "$shards" --processes "$processes"
done
.venv/bin/python -m sts2_rl.terminal_10m.train_boss --pool-dir "$pool" --collection-checkpoint "$base" --checkpoint "$base" --out-dir "$out" --updates 4 --repeats 1 --workers 16 --lr 5e-6 --seed 4096
for seed in 1 2 3; do
  .venv/bin/python -m sts2_rl.terminal_10m.evaluate --checkpoint "$out/checkpoint.pt" --out "$out/dev$seed.json" --workers 16 --sample --seed "$seed" --split dev &
done
wait
```
