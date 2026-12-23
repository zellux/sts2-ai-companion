#!/bin/bash
# Copy retained samples to the Studio before the next update rotates the file.
set -eu
host=192.168.1.100
root=projects/sts2-terminal-10m/target/f11_mix/boost
dir=target/f11_eval/policy
mkdir -p "$dir"
for r in $(seq 75 10 345) 350 355 365 375 385 390 395 400; do
    [[ ! -s "$dir/$r.pt" ]] || continue
    name=$(printf 'tier-%03d.pt' "$r")
    while true; do
        if remote=$(ssh -o BatchMode=yes -o ConnectTimeout=6 "$host" "cd $root && if test -s $name; then sha256sum $name; else python3 -c 'import json;print(len(json.load(open(\"curve.json\"))[\"training\"]))'; fi"); then
            if [[ $remote == *" $name" ]]; then
                if scp -q "$host:$root/$name" "$dir/$r.part" && [[ $(shasum -a 256 "$dir/$r.part" | cut -d' ' -f1) == "${remote%% *}" ]]; then
                    echo "${remote%% *}" > "$dir/$r.sha"
                    mv "$dir/$r.part" "$dir/$r.pt"
                    echo "Saved R$r"
                    break
                fi
            elif [[ $remote =~ ^[0-9]+$ ]] && ((remote > r)); then
                touch "$dir/$r.missed"
                echo "Missed R$r"
                break
            fi
        fi
        sleep 20
    done
done
