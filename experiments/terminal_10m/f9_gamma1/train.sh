#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH" PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 9>>../f9_explore36/schedule.lock
flock -n 9
exec 8>>../f9_explore36/boost/lock
flock -n 8
exec .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum \
  --f8 --v5 --first-offset 539136 --seed-prefix F6HUD \
  --initial ../f8_v5/target/terminal_10m_f8_v5/tier-200.pt --out boost \
  --device cuda --bf16 --size 512 --batch-size 256 --critic-warmup-rounds 0 \
  --rollout-procs 8 --engines-per-proc 16 --keep-every 100 --rounds "${1:-1800}" \
  --gamma 1 --gae-lambda 0.95
