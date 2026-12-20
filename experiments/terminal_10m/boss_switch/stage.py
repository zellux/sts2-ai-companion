"""Prepare an isolated v3 runtime with the local combat-only determinization command."""
from pathlib import Path
import shutil

base = Path("target/compare363")
dest = Path("target/boss_switch/runtime")
dest.mkdir(parents=True,exist_ok=False)
for d in ("src","python","contracts"):
    shutil.copytree(base/d,dest/d,ignore=shutil.ignore_patterns("__pycache__"))
for f in ("Cargo.lock","Cargo.toml"):
    shutil.copyfile(base/f,dest/f)
(dest/"third_party").symlink_to(Path("third_party").resolve())
rust = dest/"src/main.rs"
source = rust.read_text()
anchor = "                let mut reseed_ok = None;"
assert source.count(anchor)==1
rust.write_text(source.replace(anchor,'''                if let Some(seed) = cmd["combat_seed"].as_u64() {
                    if !sess.run.determinize_combat(seed) {
                        return Err("combat_seed requires a combat branch".into());
                    }
                }
'''+anchor))
