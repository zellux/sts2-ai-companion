#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/python" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
exec ~/projects/sts2-ai-companion/.venv/bin/python -u dev60.py "$@" >>dev60.log 2>&1
