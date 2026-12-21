#!/bin/bash
set -eu
M="$HOME/projects/sts2-ai-companion"
export PYTHONPATH="$M/target/compare363/python" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
exec "$M/.venv/bin/python" -u run.py "$1" --workers "$2" >>"$1.log" 2>&1
