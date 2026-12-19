"""Run missing F6 milestones and publish local mechanics curves."""
import json
import os
from pathlib import Path
import subprocess
import sys


def chart(result, key):
    def line(n):
        return " ".join(f'{45+30*j},{215-200*r[key][n]["probability"]:.2f}'
                        for j, r in enumerate(result["curve"]))
    ticks = "".join(f'<text x="{45+30*j}" y="236">{j+1}</text>' for j in range(20))
    return f"""<svg viewBox="0 0 640 246" role="img" aria-label="攻击概率随敌人 HP 的变化">
    <rect x="210" y="15" width="180" height="200" fill="#fff2cb"/>
    <path d="M40 15H620 M40 115H620 M40 215H620" stroke="#ccd7d8"/>
    <text x="20" y="20">100%</text><text x="20" y="119">50%</text><text x="20" y="215">0%</text>{ticks}
    <polyline points="{line(0)}" stroke="#165aa5" stroke-width="5" fill="none"/>
    <polyline points="{line(2)}" stroke="#da482a" stroke-width="3" stroke-dasharray="6 4" fill="none"/>
    </svg>"""


def publish(root):
    paths = sorted((root / "mechanics").glob("[0-9]*.json"), key=lambda p: int(p.stem))
    if not paths:
        return
    rows = []
    for path in reversed(paths):
        d = json.loads(path.read_text())
        def pair(key):
            a = d[key]
            return f'<td>{a[0]["probability"]:.4%} → {a[-1]["probability"]:.4%}</td>'
        rows.append(f"""<tr><th>{int(path.stem)}</th>{pair("bonus_window")}
        <td>{d["bonus_window"][2]["greedy"]:.0%}</td><td>{d["survival_accuracy"][2]:.0%}</td>
        {pair("combo")}{pair("multi")}{pair("buy")}</tr>""")
    latest = json.loads(paths[-1].read_text())
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>F6 · Kusarigama</title><style>
    body{{max-width:1120px;margin:4vh auto;padding:0 16px;color:#18353e;font:16px/1.6 system-ui;background:#f4f7f6}}
    article,section{{background:white;border-radius:12px;padding:14px;overflow:auto}}
    main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(400px,100%),1fr));gap:12px}}
    svg{{font-size:13px;text-anchor:middle;width:100%}}table{{font-size:14px;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums}}
    td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:right}}a{{color:#165aa5}}
    </style><a href="/f6/">← F6</a><h1>Kusarigama · 第 {int(paths[-1].stem)} 轮</h1>
    <p>横轴为敌人 HP，纵轴为打击概率。<b style="color:#165aa5">蓝实线为计数 0</b>，
    <b style="color:#da482a">红虚线为计数 2</b>。黄色区域内，仅触发遗物时能击杀。两线重合表示策略反应相近。</p>
    <main><article>玩家 5 HP · 不击杀就必须防御{chart(latest,"strike")}</article>
    <article>玩家 30 HP · 可以承受攻击{chart(latest,"safe")}</article></main>
    <h2>各轮策略对照</h2><section><table><tr><th>轮次</th><th>7–12 HP 打击</th><th>触发时抓住击杀</th>
    <th>触发时总体正确</th><th>连击起手</th><th>双敌选高血量</th><th>购买倾向</th></tr>
    {''.join(rows)}</table></section>
    <p>单敌测试有 1 点能量，打击 6，防御 5，敌人攻击 8 或 9。表内战斗测试玩家 5 HP，箭头表示计数 0 → 2（连击为 0 → 1）。
    两列正确率按最高概率动作计算，分别覆盖敌人 7–12 和 1–20 HP。其余列为动作概率。</p>
    <p>连击测两张打击能否打出 18 伤害时的起手。双敌分别剩 6 和 7–12 HP，先攻击高血量目标才有机会双杀。
    商店比较加三张 Uppercut → 加三张 Anger 时，在同价 Vajra 和离开选项下购买 Kusarigama 的概率。</p>
    <p>合成局面仅测试策略反应，不能代表实战胜率或遗物的长期价值。每 100 轮自动评测，另含手动抽样。</p></html>"""
    tmp = root / "mechanics.tmp"
    tmp.write_text(html)
    tmp.replace(root / "mechanics.html")


def update(root):
    last = json.loads((root / "state.json").read_text())["batches"][-1]["round"]
    for n in range(0, last + 1, 100):
        out = root / "mechanics" / f"{n:03}.json"
        if out.exists():
            continue
        checkpoint = root / (f"tier-{n:03}.pt" if n else "initial.pt")
        subprocess.run([sys.executable, "-m", "sts2_rl.terminal_10m.mechanics",
                        str(checkpoint), str(out)], check=True, timeout=90,
                       env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
    publish(root)


if __name__ == "__main__":
    update(Path("target/terminal_10m_f6"))
