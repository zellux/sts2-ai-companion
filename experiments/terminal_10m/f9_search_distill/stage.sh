#!/bin/bash
# Run once from the WSL training checkout root. Refuse to replace any prior run.
set -eu
d=target/f9_search_distill
mkdir "$d"
cp -r src python contracts Cargo.toml Cargo.lock "$d"
ln -s "$PWD/third_party" "$d/third_party"
cp "$(dirname "$0")"/{collect.py,train.py,start.sh} "$d"
test "$(grep -c 'let mut reseed_ok = None;' "$d/src/main.rs")" = 1
if ! grep -q 'cmd\["combat_seed"\]' "$d/src/main.rs"; then
    sed -i '/let mut reseed_ok = None;/i\                if let Some(seed) = cmd["combat_seed"].as_u64() { if !sess.run.determinize_combat(seed) { return Err("combat branch required".into()); } }' "$d/src/main.rs"
fi
