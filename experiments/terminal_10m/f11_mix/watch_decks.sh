#!/bin/bash
set -eu
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dir=target/f11_eval
scripts=experiments/terminal_10m/f11_mix
host=192.168.1.100
root=projects/sts2-terminal-10m/target/f11_mix
for r in 0 100 200 300 400; do
    until [[ -s "$dir/eval-$r.json" ]]; do sleep 60; done
    if [[ ! -s "$dir/decks-$r.json" ]]; then
        .venv/bin/python "$scripts/deck_probe.py" "$r"
    fi
    if [[ $r == 0 ]]; then continue; fi
    .venv/bin/python "$scripts/deck_summary.py" "$r"
    report=builds-$r.json
    until scp -q "$dir/$report" "$host:$root/$report.part" &&
          ssh "$host" "cd $root && mv $report.part $report"; do sleep 60; done
    echo "Published deck comparison R$r"
done
