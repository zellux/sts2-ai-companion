#!/bin/bash
# Run from repo root on the Studio. Only complete reports are published.
set -eu
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dir=target/f11_eval
host=192.168.1.100
root=projects/sts2-terminal-10m/target/f11_mix
mkdir -p "$dir"
for round in 0 100 200 300 400; do
    checkpoint=tier-$round.pt
    if [[ $round == 0 ]]; then checkpoint=initial.pt; fi
    if [[ ! -s "$dir/$round.pt" ]]; then
        until ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s $root/boost/$checkpoint" &&
              scp -q "$host:$root/boost/$checkpoint" "$dir/$round.part"; do sleep 60; done
        mv "$dir/$round.part" "$dir/$round.pt"
    fi
    report=eval-$round.json
    if [[ ! -s "$dir/$report" ]]; then
        .venv/bin/python -u experiments/terminal_10m/f11_mix/evaluate.py "$round"
    fi
    .venv/bin/python - "$dir/$round.pt" "$dir/$report" <<'PY'
import hashlib, json, pathlib, sys
path, report = map(pathlib.Path, sys.argv[1:])
if hashlib.sha256(path.read_bytes()).hexdigest() != json.loads(report.read_bytes())["sha"]:
    raise ValueError("report digest mismatch")
PY
    until scp -q "$dir/$report" "$host:$root/$report.part" &&
          ssh "$host" "cd $root && mv $report.part $report"; do sleep 60; done
    echo "Published R$round"
done
