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


def combat_label(state, index, ui, *, numbered=False):
    action = state["actions"][index]
    if action["type"] == "end":
        return ui["end"]
    slot = action["slot"]
    if action["type"] == "potion":
        text = ui["potion"].format(name=action.get("label") or action["potion_kind"])
    else:
        card = state["hand"][slot]
        text = ui["slot"].format(slot=slot + 1, name=card.get("label") or card["kind"])
    if action.get("target") is not None:
        enemy = next(e for e in state["enemies"] if e["id"] == action["target"])
        prefix = f"#{enemy['id']}  " if numbered else ""
        text += ui["target"].format(kind=prefix + enemy["kind"], hp=enemy["hp"])
    return text


def incoming_damage(state):
    return sum(hit * times for e in state["enemies"] for i in e["intents"]
               if i.get("attack") for hit, times in [i["attack"]])


def describe(state, ranking, ui=EN):
    def label(index):
        return combat_label(state, index, ui)

    player = state["player"]
    incoming = incoming_damage(state)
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


def panel_labels(state, decision, ui):
    """Format the ranked choices and projected plays from the same observation."""
    play = state["status"] == "play"
    labels = {}
    for index in dict.fromkeys([i for i, _ in decision.ranking] + [decision.prior]):
        if play:
            text = combat_label(state, index, ui, numbered=True)
        else:
            text = describe_run(state, index, ui is ZH)[1]
            action = state["actions"][index]
            if action["type"] == "travel" and action.get("label"):
                text += "  " + action["label"]
            if action["type"] == "relic":
                relic = (action.get("features") or {}).get("relic_kind")
                if relic:
                    text += " · " + relic
            if action["type"] == "bundle":
                text += f"  #{index+1}"
        labels[index] = text
    if play:
        labels["incoming"] = incoming_damage(state)
        turn = state["round"]
        context = f"第 {turn} 回合" if ui is ZH else f"Turn {turn}"
        if "floor" in state:
            context = (f"第 {state['floor']} 层" if ui is ZH else f"Floor {state['floor']}") + "   /   " + context
        labels["context"] = context, ""
        steps = []
        for slot, target in decision.line:
            card = state["hand"][slot]
            name = card.get("label") or card["kind"]
            steps.append(f"{slot+1} {name}" + (f" → #{target}" if target is not None else ""))
        labels["line"] = "  ›  ".join(steps)
    else:
        context, _, detail, _, _ = describe_run(state, decision.ranking[0][0], ui is ZH)
        labels["context"] = context, detail
    return labels


def demo_frame(zh):
    from coach_decision import Decision
    names = ("防御", "痛击", "打击") if zh else ("Defend", "Bash", "Strike")
    state = dict(status="play", round=3, floor=9, energy=3, draw_count=6, discard_count=4, exhaust_count=0, player=dict(hp=52, block=5),
                 hand=[dict(label=name) for name in names],
                 enemies=[dict(id=1, kind="守卫" if zh else "Guard", hp=28,
                               intents=[dict(attack=[6, 2])])],
                 actions=[dict(type="play", slot=1, target=1), dict(type="play", slot=0),
                          dict(type="play", slot=2, target=1)])
    return state, Decision([(0, .37), (1, .51), (2, .12)], 18, 3, 1, ((1, 1), (2, 1)))


def main():
    import tkinter as tk

    parser = argparse.ArgumentParser()
    parser.add_argument("--auto-current", action="store_true", help="Arm only the first live frame if playable")
    parser.add_argument("--auto-run", action="store_true", help="Arm the currently observed run only")
    parser.add_argument("--demo", action="store_true", help="Show an offline example without game access")
    args = parser.parse_args()
    if args.demo and (args.auto_current or args.auto_run):
        parser.error("Demo mode cannot control the game")
    from coach_panel import Panel
    if not args.demo:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(ADDRESS)
        sock.setblocking(False)
        policy = DecisionLayer()
    stable = StableDecision()
    root = tk.Tk()
    icon = tk.PhotoImage(file=str(ROOT / "desktop/coach.png"))
    ui = load_ui()
    auto = AutoCombat()
    current = {"status": "offline"}
    stamp = ms = 0
    choice = decision = None

    def render():
        nonlocal choice, decision, current, ms
        choice = None
        if args.demo:
            current, decision = demo_frame(ui is ZH)
        try:
            status = current["status"]
            labels = {}
            if status in ("play", "run"):
                if decision is None:
                    start = time.perf_counter()
                    decision = policy.decide(current)
                    ms = round((time.perf_counter()-start)*1000)
                labels = panel_labels(current, decision, ui)
                choice = decision.ranking[0][0]
            print(status, current.get("screen", ""), labels.get(choice, ""), flush=True)
            panel.update(current, decision, auto, ui, ui is ZH, labels, ms)
        except Exception as exc:
            print(type(exc).__name__, str(exc)[:160], flush=True)
            auto.stop()
            choice = decision = None
            panel.update({"status": "invalid"}, None, auto, ui, ui is ZH, {}, 0)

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

    panel = Panel(root, icon, toggle, toggle_auto, args.demo)
    render()
    if not args.demo:
        tick()
    root.mainloop()


if __name__ == "__main__":
    main()
