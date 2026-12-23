#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH" PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 9>>../f9_explore36/schedule.lock
flock -n 9
exec 8>>../f9_explore36/boost/lock
flock -n 8
PARENT="${PARENT:-../f11_mix/boost/tier-179.pt}"
FIRST_OFFSET="${FIRST_OFFSET:-1257984}"
exec .venv/bin/python -u -m sts2_rl.terminal_10m.train_curriculum \
  --f8 --v5 --first-offset "$FIRST_OFFSET" --seed-prefix F6HUD \
  --initial "$PARENT" --out boost \
  --device cuda --bf16 --size 512 --batch-size 256 \
  --critic-warmup-rounds 2 --victory-min-weight 0.60 \
  --rollout-procs 8 --engines-per-proc 16 --keep-every 50 --rounds "${1:-400}" \
  --gamma 1 --gae-lambda 0.95
