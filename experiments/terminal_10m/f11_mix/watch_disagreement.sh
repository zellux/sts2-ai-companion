#!/bin/bash
# Run alongside watch.sh on the Studio. Never block the main win-rate panel.
set -eu
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dir=target/f11_eval
host=192.168.1.100
root=projects/sts2-terminal-10m/target/f11_mix
for round in 35 100 200 300 400; do
    report=disagreement-$round.json
    if [[ $round == 35 ]]; then
        source_file=experiments/terminal_10m/f11_mix/disagreement-35.json
    else
        until [[ -s "$dir/eval-$round.json" ]]; do sleep 60; done
        source_file="$dir/$report"
        if [[ ! -s "$source_file" ]]; then
            .venv/bin/python -u experiments/terminal_10m/f11_mix/disagreement.py "$round"
        fi
    fi
    until scp -q "$source_file" "$host:$root/$report.part" &&
          ssh "$host" "cd $root && mv $report.part $report"; do sleep 60; done
    echo "Published disagreement R$round"
done
