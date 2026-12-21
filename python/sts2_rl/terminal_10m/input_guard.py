"""Fail a rollout before optimization, or warn once per live input defect."""
import json
from pathlib import Path
import sys
import tempfile

from .audit_inputs import audit


class InputGuard:
    def __init__(self, directory, *, live=False):
        self.directory = Path(directory)
        self.live = live
        self.reported = set()

    def __call__(self, state):
        try:
            issues = sorted(audit([state], live=self.live)["unresolved"])
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            issues = [f"{type(exc).__name__}: {exc}"]
        self.report(state, issues)

    def report(self, state, issues):
        if not issues or (self.live and self.reported.issuperset(issues)):
            return
        message = f"Input contract violation: {issues}"
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=self.directory, prefix="input-",
                                             suffix=".json", delete=False) as f:
                json.dump(dict(issues=issues, state=state), f, ensure_ascii=False)
                message += f" saved to {f.name}"
        except OSError as exc:
            message += f" snapshot failed: {exc}"
        print(message, file=sys.stderr, flush=True)
        if not self.live:
            raise ValueError(message)
        self.reported.update(issues)
