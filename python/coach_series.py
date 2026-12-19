"""Opt-in multi-run control. Only the game's final screen can credit a win."""
import json
from pathlib import Path


TIMELINE = {"timeline_open", "timeline_reveal", "timeline_continue", "timeline_confirm", "timeline_back"}


def series_frame(frame):
    """Only the opt-in series client can promote mandatory timeline controls."""
    if not frame or not frame.get("token"):
        return frame
    actions = frame.get("actions", [])
    if (frame.get("status") == "manual" and frame.get("screen") == "StartRun"
            and len(actions) == 1 and actions[0]["type"] in TIMELINE):
        return dict(frame, status="run")
    if frame.get("status") == "finished" and frame.get("screen") == "GameOver":
        return dict(frame, status="run")
    return frame


class Series:
    def __init__(self, path: Path, goal: int, checkpoint: str):
        if goal < 1:
            raise ValueError("Positive victory target required")
        self.path = path
        self.stop_file = path.with_suffix(".stop")
        self.goal = goal
        self.checkpoint = checkpoint
        self.results = {}
        if path.exists():
            old = json.loads(path.read_text())
            if (old["checkpoint"], old["goal"]) != (checkpoint, goal):
                raise ValueError("Series settings changed")
            self.results = old["results"]
        self.session = None
        self.playing = False
        self.returning = False

    @property
    def wins(self):
        return sum(r["won"] for r in self.results.values())

    @property
    def complete(self):
        return self.wins >= self.goal

    def save(self, status, stamp, live):
        progress = dict(goal=self.goal, checkpoint=self.checkpoint, results=self.results,
                        wins=self.wins, losses=len(self.results) - self.wins, status=status,
                        time=stamp, floor=live.get("floor"), act=live.get("act"),
                        screen=live.get("screen", live.get("status")))
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(progress, indent=2) + "\n")
        tmp.replace(self.path)

    def accept(self, live, stamp):
        """Return True only when a new game session starts."""
        sid = live.get("session")
        if not sid or not live.get("token"):
            raise ValueError("Missing series identity")
        menu = live.get("screen") == "StartRun"
        new = sid != self.session
        if new:
            if self.session and not (self.returning and menu and live["actions"][0]["type"] in ("solo", "timeline_open")):
                raise ValueError("Unexpected session change")
            self.session, self.returning, self.playing = sid, False, False
        if live.get("screen") == "GameOver":
            key = live["result_id"]
            if (not self.playing or type(live["won"]) is not bool or
                    live["actions"] != [{"type": "return_menu"}]):
                raise ValueError("Unverified end of run")
            if key not in self.results:
                self.results[key] = dict(time=stamp, won=live["won"], floor=live["floor"], act=live["act"])
            self.returning = True
        elif self.returning or (menu and self.playing):
            raise ValueError("Unexpected return to play")
        elif not menu:
            self.playing = True
        self.save("complete" if self.complete else "running", stamp, live)
        return new
