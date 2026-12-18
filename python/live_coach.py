"""Windowed local consumer for the SpireCoach v0.111.1 game adapter."""
import json
from pathlib import Path
import socket
import time
import tkinter as tk

import onnxruntime as ort
from sts2_rl.stage2.encoder import Stage2Encoder

ROOT = Path(__file__).resolve().parents[1]
ADDRESS = ("127.0.0.1", 47222)
MESSAGES = {
    "idle": "已连接，等待战斗",
    "busy": "等待出牌阶段",
    "unsupported": "仅支持单人铁甲战士 A0 第一幕",
    "error": "读取失败，请检查游戏日志",
    "version": "暂不支持此游戏版本",
    "offline": "等待 Spire Coach 插件",
}


class Policy:
    def __init__(self):
        self.encoder = Stage2Encoder()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(ROOT / "experiments/stage2_model_package/model.onnx"),
            options, providers=["CPUExecutionProvider"])
        self.keys = [x.name for x in self.model.get_inputs()]

    def rank(self, state):
        # The live envelope has its own version gate. Encode against the frozen training schema.
        p = self.encoder.protocol
        obs = self.encoder.encode(dict(state, game_version=p.game_version, protocol_version=p.protocol_version))
        probs = self.model.run(None, {k: obs[k][None, :] for k in self.keys})[1][0]
        return sorted(enumerate(probs[:len(state["actions"])]), key=lambda item: -item[1])[:3]


def describe(state, ranking):
    def label(index):
        action = state["actions"][index]
        if action["type"] == "end":
            return "结束回合"
        slot = action["slot"]
        card = state["hand"][slot]
        name = card.get("label") or card["kind"]
        text = f"第 {slot + 1} 张 · {name}"
        if action.get("target") is not None:
            enemy = next(e for e in state["enemies"] if e["id"] == action["target"])
            text += f" → {enemy['kind']} ({enemy['hp']} HP)"
        return text

    player = state["player"]
    incoming = sum(hit * times for e in state["enemies"] for i in e["intents"]
                   if i.get("attack") for hit, times in [i["attack"]])
    index, prob = ranking[0]
    others = "\n".join(f"{label(i)}   {p:.1%}" for i, p in ranking[1:])
    return (f"第 {state['round']} 回合   ·   能量 {state['energy']}   ·   生命 {player['hp']}",
            label(index), f"攻击意图合计 {incoming}   ·   格挡 {player['block']}",
            f"模型偏好 {prob:.1%}  ·  非胜率", others)


def receive(sock, last_time):
    latest = None
    for _ in range(64):
        try:
            data = sock.recv(65535)
        except BlockingIOError:
            break
        try:
            msg = json.loads(data)
            stamp = msg["time"]
            if stamp <= last_time or not 0 <= time.time() * 1000 - stamp < 500:
                continue
            latest = msg["snapshot"] if msg["version"] == "v0.111.1" else {"status": "version"}
            last_time = stamp
        except (ValueError, KeyError, TypeError, RecursionError):
            continue
    return latest, last_time


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(ADDRESS)
    sock.setblocking(False)
    policy = Policy()
    root = tk.Tk()
    root.title("尖塔教练")
    root.geometry("262x372-7+94")
    root.minsize(255, 360)
    root.configure(bg="#131e26")
    labels = []
    for size, color in [(13, "#94b6bf"), (18, "#80efd0"), (13, "#ffcf88"),
                        (12, "#afc3ca"), (13, "#e1ecef")]:
        widget = tk.Label(root, bg="#131e26", fg=color, anchor="w", justify="left",
                          font=("PingFang SC", size), wraplength=235)
        widget.pack(fill="x", padx=13, pady=7)
        labels.append(widget)
    tk.Label(root, text="只读  ·  仅出牌与结束回合  ·  本机 CPU", bg="#131e26",
             fg="#94b6bf", font=("PingFang SC", 11)).pack(side="bottom", pady=10)
    previous = None
    stamp = 0

    def tick():
        nonlocal previous, stamp
        try:
            state, stamp = receive(sock, stamp)
            if time.time() * 1000 - stamp >= 500:
                state = {"status": "offline"}
            if state is None or state == previous:
                return
            status = state["status"]
            if status == "play":
                lines = describe(state, policy.rank(state))
            else:
                lines = ("尖塔教练   /   STS2", MESSAGES[status], "铁甲战士 · A0 · 第一幕", "", "")
            previous = state
            print(status, lines[1], flush=True)
        except Exception as exc:
            previous = None
            print(type(exc).__name__, str(exc)[:160], flush=True)
            lines = ("", "数据异常，暂停建议", "", "", "")
        finally:
            root.after(30, tick)
        for widget, text in zip(labels, lines):
            widget.configure(text=text)

    tick()
    root.mainloop()


if __name__ == "__main__":
    main()
