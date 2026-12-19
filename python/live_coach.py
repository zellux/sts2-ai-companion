"""Windowed local consumer for the SpireCoach v0.111.1 game adapter."""
import argparse
import json
import zlib
from pathlib import Path
import socket
import time

from coach_decision import DecisionLayer
from coach_run import describe_run

ROOT = Path(__file__).resolve().parents[1]
ADDRESS = ("127.0.0.1", 47222)
LANGUAGE_FILE = ROOT / ".local/coach-language"
EN = {
    "title": "Spire Coach",
    "pin": "Always on top",
    "auto": "Auto-play this combat",
    "run": "Auto-play this run",
    "stop_run": "Stop full run",
    "finished": "Run finished",
    "potion": "Use {name}",
    "stop": "Stop auto-play",
    "manual": "Manual control",
    "footer": "End2End F5 · Local CPU",
    "scope": "Ironclad · A0",
    "idle": "Connected · Waiting for combat",
    "busy": "Waiting for the game",
    "unsupported": "Single-player Ironclad only · A0",
    "error": "Read failed · Check game log",
    "version": "Unsupported game version",
    "offline": "Waiting for Spire Coach mod",
    "invalid": "Invalid data · Advice paused",
    "end": "End Turn",
    "slot": "Card {slot} · {name}",
    "target": " → {kind} ({hp} HP)",
    "hud": "Turn {round} · Energy {energy} · HP {hp}",
    "intent": "Incoming {incoming} · Block {block}",
    "preference": "Policy {prob:.1%} · Not win rate",
}
ZH = {
    "title": "尖塔教练",
    "pin": "始终置顶",
    "auto": "自动打完本场战斗",
    "run": "全自动打完本局",
    "stop_run": "停止整局托管",
    "finished": "本局结束",
    "potion": "使用 {name}",
    "stop": "停止自动战斗",
    "manual": "已交还手动操作",
    "footer": "端到端 F5  ·  本机 CPU",
    "scope": "铁甲战士 · A0",
    "invalid": "数据异常，暂停建议",
    "end": "结束回合",
    "slot": "第 {slot} 张 · {name}",
    "target": " → {kind}（生命 {hp}）",
    "hud": "第 {round} 回合   ·   能量 {energy}   ·   生命 {hp}",
    "intent": "攻击意图合计 {incoming}   ·   格挡 {block}",
    "preference": "模型偏好 {prob:.1%}  ·  非胜率",
    "idle": "已连接，等待战斗",
    "busy": "等待游戏结算",
    "unsupported": "仅支持单人铁甲战士 A0",
    "error": "读取失败，请检查游戏日志",
    "version": "暂不支持此游戏版本",
    "offline": "等待 Spire Coach 插件",
}


def load_ui(path=LANGUAGE_FILE):
    try:
        return ZH if path.read_text().strip() == "zh" else EN
    except OSError:
        return EN


def save_ui(ui, path=LANGUAGE_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("zh" if ui is ZH else "en")


def describe(state, ranking, ui=EN):
    def label(index):
        action = state["actions"][index]
        if action["type"] == "end":
            return ui["end"]
        slot = action["slot"]
        if action["type"] == "potion":
            text = ui["potion"].format(name=action.get("label") or action["potion_kind"])
        else:
            card = state["hand"][slot]
            name = card.get("label") or card["kind"]
            text = ui["slot"].format(slot=slot + 1, name=name)
        if action.get("target") is not None:
            enemy = next(e for e in state["enemies"] if e["id"] == action["target"])
            text += ui["target"].format(**enemy)
        return text

    player = state["player"]
    incoming = sum(hit * times for e in state["enemies"] for i in e["intents"]
                   if i.get("attack") for hit, times in [i["attack"]])
    index, prob = ranking[0]
    others = "\n".join(f"{label(i)}   {p:.1%}" for i, p in ranking[1:])
    return (ui["hud"].format(round=state["round"], energy=state["energy"], hp=player["hp"]),
            label(index), ui["intent"].format(incoming=incoming, block=player["block"]),
            ui["preference"].format(prob=prob), others)


def describe_decision(state, decision, ui):
    ranking = decision.ranking
    choice, prob = ranking[0]
    if state["status"] == "play":
        lines = describe(state, ranking, ui)
    else:
        lines = describe_run(state, choice, ui is ZH)
    if decision.branches:
        if decision.depth:
            detail = (f"搜索 {decision.branches} 个局面 · 深度 {decision.depth}" if ui is ZH else
                      f"{decision.branches} states · depth {decision.depth}")
        else:
            detail = (f"候选比较 {decision.branches} 次" if ui is ZH else
                      f"{decision.branches} pair comparisons")
        lines = (*lines[:3], detail + "\n" + ui["preference"].format(prob=prob), lines[4])
    elif state["status"] == "play":
        lines = (*lines[:3], "唯一可用动作" if ui is ZH else "Only legal action", "")
    if choice != decision.prior:
        if state["status"] == "play":
            prior = describe(state, [(decision.prior, 0.)], ui)[1]
        else:
            prior = describe_run(state, decision.prior, ui is ZH)[1]
        change = "搜索改选 · 原首选 " if ui is ZH else "Search changed pick · Initial choice "
        lines = (*lines[:4], change + prior)
    return lines


def receive(sock, last_time):
    latest = None
    for _ in range(64):
        try:
            data, peer = sock.recvfrom(65535)
        except BlockingIOError:
            break
        try:
            if data.startswith(b"\x1f\x8b"):
                decoder = zlib.decompressobj(31)
                data = decoder.decompress(data, 256 * 1024)
                if not decoder.eof:
                    continue
            msg = json.loads(data)
            stamp = msg["time"]
            if stamp <= last_time or not 0 <= time.time() * 1000 - stamp < 500:
                continue
            latest = msg["snapshot"] if msg["version"] == "v0.111.1" else {"status": "version"}
            if not isinstance(latest, dict):
                latest = {"status": "error"}
            if (msg.get("battle") or msg.get("session")) and peer[0] == ADDRESS[0]:
                latest.update(session=msg.get("session"), battle=msg.get("battle"), token=msg.get("token"), peer=peer)
            last_time = stamp
        except (zlib.error, ValueError, KeyError, TypeError, RecursionError):
            continue
    return latest, last_time


class StableDecision:
    """Require two successive matching game observations before ranking a choice."""
    def __init__(self):
        self.pending = None
        self.last_stamp = 0

    def update(self, frame, stamp):
        if frame is None:
            return None
        actionable = frame.get("status") in ("run", "play")
        matched = self.pending == frame and 0 < stamp - self.last_stamp < 500
        self.pending = frame if actionable else None
        self.last_stamp = stamp
        if actionable and not matched:
            return {"status": "busy", "session": frame.get("session"), "battle": frame.get("battle")}
        return frame


def stale_state(current, elapsed_ms):
    # Rendering and resource loads can pause Godot frames. Immediately remove
    # actionable data, keeping only identity for a brief same-run reconnect.
    if elapsed_ms >= 12000 or not current.get("session"):
        return {"status": "offline"}
    return {"status": "busy", "session": current["session"], "battle": current.get("battle")}


class AutoCombat:
    """Keep combat-only and full-run grants separate and tied to live IDs."""
    def __init__(self):
        self.session = None
        self.battle = None
        self.sent = None
        self.sent_stamp = 0
        self.sent_index = None
        self.ended_round = None
        self.ready_at = 0.0

    def stop(self):
        self.battle = self.session = None
        self.ended_round = None

    def arm(self, state, full=False):
        self.stop()
        if not state.get("token"):
            return
        if full and state.get("status") in ("play", "run"):
            self.session = state.get("session")
        elif state.get("status") == "play":
            self.battle = state.get("battle")
        self.ready_at = time.monotonic() + 1

    def matches(self, state):
        if self.session:
            return self.session == state.get("session")
        return bool(self.battle) and self.battle == state.get("battle")

    def observe(self, state):
        if not self.matches(state) or state["status"] not in ("play", "run", "busy"):
            self.stop()
        # The skip button can appear before the reward rows fade in.
        only_skip = (state.get("screen") == "NRewardsScreen" and state.get("actions")
                     and all(a["type"] == "skip" for a in state["actions"]))
        self.ready_at = max(self.ready_at, time.monotonic() + (1.4 if only_skip else 0.6))

    def step(self, sock, state, index, stamp):
        token = state.get("token")
        if (not self.matches(state) or state["status"] not in ("play", "run")
                or not token or index is None or time.monotonic() < self.ready_at
                or not 0 <= time.time() * 1000 - stamp < 200):
            return
        # The bridge consumes a token before running its callback. A fresh
        # observation still advertising that token is proof it was not consumed.
        if token == self.sent:
            if index == self.sent_index and stamp - self.sent_stamp >= 1000:
                payload = json.dumps(dict(token=token, index=index, time=stamp)).encode()
                sock.sendto(payload, state["peer"])
                self.sent_stamp = stamp
                print("retried unconsumed token", index, flush=True)
            return
        # Never repeat an end command on the old hand or an empty draw transition.
        if (state["status"] == "play" and self.ended_round is not None
                and self.ended_round[0] == state.get("battle")
                and (state["round"] <= self.ended_round[1] or
                     (not state.get("phase_verified") and not state["hand"]))):
            return
        if state["status"] == "play" and not state.get("phase_verified") and not state["hand"] and self.session:
            return
        payload = json.dumps(dict(token=token, index=index, time=stamp)).encode()
        sock.sendto(payload, state["peer"])
        self.sent = token
        self.sent_stamp = stamp
        self.sent_index = index
        if state["actions"][index]["type"] == "end":
            self.ended_round = (state.get("battle"), state["round"])
        print("sent", index, state["actions"][index], flush=True)
        return True


def main():
    import tkinter as tk

    parser = argparse.ArgumentParser()
    parser.add_argument("--auto-current", action="store_true", help="Arm only the first live frame if playable")
    parser.add_argument("--auto-run", action="store_true", help="Arm the currently observed run only")
    args = parser.parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(ADDRESS)
    sock.setblocking(False)
    policy = DecisionLayer()
    stable = StableDecision()
    root = tk.Tk()
    icon = tk.PhotoImage(file=str(ROOT / "desktop/coach.png"))
    root.iconphoto(True, icon)
    badge = icon.subsample(18)
    ui = load_ui()
    root.geometry("262x500-7+94")
    root.minsize(255, 400)
    root.configure(bg="#131e26")
    toolbar = tk.Frame(root, bg="#131e26")
    toolbar.pack(fill="x", padx=8, pady=(6, 0))
    tk.Label(toolbar, image=badge, bg="#131e26").pack(side="left")
    pinned = tk.BooleanVar(value=False)
    pin = tk.Checkbutton(toolbar, variable=pinned, bg="#131e26", fg="#80efd0",
                         font=("PingFang SC", 12),
                         command=lambda: root.attributes("-topmost", pinned.get()))
    pin.pack(side="left")
    switch = tk.Button(toolbar, font=("PingFang SC", 12))
    switch.pack(side="right")
    auto = AutoCombat()
    action = tk.Button(root, font=("PingFang SC", 13))
    action.pack(fill="x", padx=12, pady=4)
    run_action = tk.Button(root, font=("PingFang SC", 13))
    run_action.pack(fill="x", padx=12)
    choice = None
    labels = []
    for size, color in [(13, "#94b6bf"), (18, "#80efd0"), (13, "#ffcf88"),
                        (12, "#afc3ca"), (13, "#e1ecef")]:
        widget = tk.Label(root, bg="#131e26", fg=color, anchor="w", justify="left",
                          font=("PingFang SC", size), wraplength=235)
        widget.pack(fill="x", padx=13, pady=7)
        labels.append(widget)
    footer = tk.Label(root, bg="#131e26",
             fg="#94b6bf", font=("PingFang SC", 11))
    footer.pack(side="bottom", pady=10)
    current = {"status": "offline"}
    stamp = 0

    decision = None
    def render():
        nonlocal choice, decision
        choice = None
        root.title(ui["title"])
        pin.configure(text=ui["pin"])
        switch.configure(text="English" if ui is ZH else "中文")
        footer.configure(text=ui["footer"])
        try:
            status = current["status"]
            if status in ("play", "run"):
                if decision is None:
                    decision = policy.decide(current)
                choice = decision.ranking[0][0]
                lines = describe_decision(current, decision, ui)
            else:
                lines = (ui["title"] + "   /   STS2", ui[status], ui["scope"], "", "")
            print(status, current.get("screen", ""), lines[1], current.get("controls") or "", flush=True)
        except Exception as exc:
            print(type(exc).__name__, str(exc)[:160], flush=True)
            auto.stop()
            lines = ("", ui["invalid"], "", "", "")
        ready = choice is not None and current.get("token")
        run_enabled = auto.session or (not auto.battle and ready and current.get("session"))
        run_action.configure(text=ui["stop_run" if auto.session else "run"],
                             state="normal" if run_enabled else "disabled")
        enabled = auto.battle or (not auto.session and ready and current["status"] == "play")
        action.configure(text=ui["stop" if auto.battle else "auto"],
                         state="normal" if enabled else "disabled")
        for widget, text in zip(labels, lines):
            widget.configure(text=text)

    def toggle():
        nonlocal ui
        ui = EN if ui is ZH else ZH
        render()
        try:
            save_ui(ui)
        except OSError as exc:
            print(exc, flush=True)

    def toggle_auto(full=False):
        if auto.battle or auto.session:
            auto.stop()
        else:
            auto.arm(current, full)
        render()

    def tick():
        nonlocal current, stamp, decision
        state, stamp = receive(sock, stamp)
        elapsed = time.time() * 1000 - stamp
        if elapsed >= 500:
            state = stale_state(current, elapsed)
        state = stable.update(state, stamp)
        if state is not None and state != current:
            decision = None
            current = state
            auto.observe(current)
            if (args.auto_current or args.auto_run) and state.get("status") not in ("busy", "idle", "offline"):
                auto.arm(current, args.auto_run)
                args.auto_current = args.auto_run = False
            render()
        try:
            if auto.step(sock, current, choice, stamp):
                policy.adapter.on_sent(current, choice)
        except OSError as exc:
            auto.stop()
            print(exc, flush=True)
            render()
        root.after(30, tick)

    run_action.configure(command=lambda: toggle_auto(True))
    action.configure(command=toggle_auto)
    switch.configure(command=toggle)
    render()
    tick()
    root.mainloop()


if __name__ == "__main__":
    main()
