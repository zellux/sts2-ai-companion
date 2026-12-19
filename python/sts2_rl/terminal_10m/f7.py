"""F7 uses the F6 five-head policy with v3 inputs and strict rollout validation."""
import hashlib
import json
from pathlib import Path
import subprocess

from ..protocol import CONTRACTS_DIR
from .input_catalog import PATH, audit
from .input_guard import InputGuard


def preflight():
    root = CONTRACTS_DIR.parent
    build = subprocess.run(
        ["cargo", "build", "--release", "--locked", "--target-dir", "target/coverage-build",
         "--message-format=json"], cwd=root, check=True, text=True, stdout=subprocess.PIPE)
    messages = [json.loads(line) for line in build.stdout.splitlines()]
    registry, = [Path(m["out_dir"]) / "content" for m in messages
                 if m["reason"] == "build-script-executed" and "sts2-core" in m["package_id"]]
    audit(registry)
    from .event_inputs import RULES
    from coach_event_tags import generate, EVENTS, TAGS
    events = set(json.loads(PATH.read_text())["events"]) - {"Neow", "TestActGated", "TestEventCombat"}
    if events != RULES.keys() or generate(EVENTS) != TAGS:
        raise ValueError("refresh event option contracts before rollout")
    engine, = [m["executable"] for m in messages if m.get("executable") and m["target"]["name"] == "combat-bridge"]
    digest = hashlib.sha256((CONTRACTS_DIR / "stage7e_protocol.json").read_bytes() + PATH.read_bytes())
    for path in (Path(__file__).with_name("event_inputs.py"), root / "python/coach_event_tags.py",
                 CONTRACTS_DIR / "coach_event_tags.json"):
        digest.update(path.read_bytes())
    return engine, digest.hexdigest()


def configure(engine, out):
    import combat
    combat.ENGINE = Path(engine)
    return InputGuard(out / "input-errors")


def validate_parent(cursor, updates, settings, cfg):
    if (settings["arm"] != "F6" or settings["num_value_heads"] != 5
            or cursor != settings["first_offset"] + updates * settings["size"]
            or cursor != cfg["first_offset"] or settings["seed_prefix"] != cfg["seed_prefix"]
            or settings["learning_rate"] != cfg["learning_rate"]):
        raise ValueError("F7 requires an F6 checkpoint and matching next seed and learning rate")


def parent_history(initial, updates, settings):
    """Carry the rolling ten-round weight window without counting F6 games as F7."""
    state = json.loads(initial.with_name("state.json").read_text())
    if any(settings.get(k) != v for k, v in state["config"].items()):
        raise ValueError("F6 history configuration mismatch")
    rows = state["batches"][max(0, updates - 10):updates]
    if [b["round"] for b in rows] != list(range(max(1, updates - 9), updates + 1)):
        raise ValueError("incomplete F6 milestone history")
    return [{k: b[k] for k in ("size", "boss_arrivals", "boss_passes", "wins")} for b in rows]
