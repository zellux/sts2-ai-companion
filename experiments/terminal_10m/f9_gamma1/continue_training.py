"""Hand off from the current trainer and run F10 in 100-round blocks until HOLD or STOP."""
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

OUT = Path("boost")
ARCHIVE = Path("/mnt/d/Projects/sts2-ai/f9_gamma1/boost")
PARENT = 800


def stopped():
    return any((p / name).exists() for p in (Path("."), OUT) for name in ("HOLD", "STOP"))


def check():
    state = json.loads((OUT / "state.json").read_bytes())
    cfg = state["config"]
    rows = state["batches"]
    n = len(rows)
    path = OUT / f"tier-{n:03}.pt"
    if (cfg["gamma"], cfg["gae_lambda"], cfg["input_version"], cfg["size"]) != (1, .95, 5, 512):
        raise ValueError("Unexpected training settings")
    if (n <= PARENT or Path(state["path"]) != path or not path.is_file()
            or rows[-1]["optimizer_steps"] <= 0 or rows[-1]["policy_weight_change_max"] <= 0
            or any(b["round"] != i or b["first"] != 539136 + (i-1)*512
                   or b["input_errors"] or not b["inputs_checked"]
                   for i, b in enumerate(rows[PARENT:], PARENT+1))):
        raise ValueError("Incomplete or invalid checkpoint history")
    return n


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def archive(n):
    # Keep the current checkpoint local. Publish older milestones via atomic links.
    src = OUT / f"tier-{n:03}.pt"
    dest = ARCHIVE / src.name
    if src.is_symlink():
        if src.resolve() != dest or not dest.is_file():
            raise RuntimeError(f"Invalid archive link: {src}")
        return
    ARCHIVE.mkdir(exist_ok=True, parents=True)
    expected = digest(src)
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        shutil.copyfile(src, tmp)
        if digest(tmp) != expected:
            raise IOError("Archive copy mismatch")
        tmp.replace(dest)
    if digest(dest) != expected:
        raise IOError("Archive checksum mismatch")
    dest.with_suffix(".sha256").write_text(f"{expected}  {src.name}\n")
    link = src.with_suffix(".link")
    link.unlink(missing_ok=True)
    link.symlink_to(dest)
    link.replace(src)
    print("Archived", n-PARENT, expected, flush=True)


def main(first):
    with Path("continue.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("Waiting for trainer through F10 R", first-PARENT, flush=True)
        with (OUT / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if stopped():
                return
            n = check()
            if n != first:
                raise RuntimeError(f"Expected cumulative {first}, found {n}")
        while not stopped():
            if not Path("/mnt/d").is_mount() or shutil.disk_usage("/mnt/d").free < 5 * 1024**3:
                raise RuntimeError("Archive drive unavailable or low on space")
            for i in range(PARENT+100, n, 100):
                archive(i)
            if stopped():
                return
            goal = (n // 100 + 1) * 100
            print("Training through F10 R", goal-PARENT, flush=True)
            subprocess.run(["bash", "train.sh", str(goal)], check=True)
            if stopped():
                return
            n = check()
            if n != goal:
                raise RuntimeError("Unexpected trainer exit")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        print("Verified F10 R", check()-PARENT)
    else:
        main(int(sys.argv[1]))
