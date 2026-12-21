"""Build an isolated source tree for the retired printed-input model family."""
import io
from pathlib import Path
import shutil
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REVISION = "bafe08e3a0c70b6ca0050838e136368d13c278b3"


def main():
    out = ROOT / "target" / "legacy_printed"
    simulator = ROOT / "third_party" / "spireborn"
    if out.exists():
        raise SystemExit(f"Already exists, leaving untouched: {out}")
    if not (simulator / "crates" / "sts2-core").is_dir():
        raise SystemExit(f"Missing simulator checkout: {simulator}")
    # Restore the matching bridge, shared Python dependencies and contracts.
    source = subprocess.check_output(
        ["git", "archive", "--format=zip", REVISION, "--", "Cargo.toml",
         "Cargo.lock", "pyproject.toml", "contracts", "src", "python",
         "docs/refs", "experiments/terminal_10m"], cwd=ROOT,
    )
    out.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(source)) as archive:
        archive.extractall(out)
    # Use the archived model modules from this checkout, including local edits.
    shutil.copytree(HERE / "python", out / "python", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "third_party").mkdir()
    (out / "third_party" / "spireborn").symlink_to(simulator.resolve(), target_is_directory=True)
    if (ROOT / ".venv").is_dir():
        (out / ".venv").symlink_to((ROOT / ".venv").resolve(), target_is_directory=True)
    print(out)


if __name__ == "__main__":
    main()
