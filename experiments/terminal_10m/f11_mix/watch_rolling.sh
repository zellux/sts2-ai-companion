#!/bin/bash
# Keep inference independent of short-lived checkpoint capture.
set -eu
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dir=target/f11_eval/policy
host=192.168.1.100
root=projects/sts2-terminal-10m/target/f11_mix
mkdir -p "$dir"
for r in 35 $(seq 75 10 345) 350 355 365 375 385 390 395 400; do
    if [[ $r != 35 ]]; then
        until [[ -s "$dir/$r.pt" || -f "$dir/$r.missed" ]]; do sleep 15; done
        [[ -s "$dir/$r.pt" ]] || continue
    fi
    if [[ ! -s "$dir/choices-$r.json" ]]; then
        .venv/bin/python -u experiments/terminal_10m/f11_mix/rolling.py "$r"
    fi
    for lag in 10 50; do
        report=lag-$lag-$r.json
        [[ -s "$dir/$report" ]] || continue
        until scp -q "$dir/$report" "$host:$root/$report.part" &&
            ssh "$host" "cd $root && mv $report.part $report"; do sleep 60; done
        echo "Published R$r vs R$((r-lag))"
    done
done
