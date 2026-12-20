#!/bin/bash
set -eu
cd "$(dirname "$0")"
source ~/.cargo/env
export PYTHONPATH="$PWD/python" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
exec ../../.venv/bin/python -u "$1.py" >>"$1.log" 2>&1
