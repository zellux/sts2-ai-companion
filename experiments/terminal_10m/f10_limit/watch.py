"""Render only aggregate results to the existing LAN reader."""
import json
import time
import subprocess
from pathlib import Path

root = Path("target/f10_limit")
page = Path("target/blog/public/f10.html")
baseline = [610,649,573,533,457,412,418,362,242,84,3]


def render(data, status):
    rows = []
    for a, ref in enumerate(baseline):
        d = data.get(str(a))
        if not d:
            continue
        n = d["n"]
        g,s = d["greedy"],d["search"]
        rows.append(f"""<tr><th>A{a}</th><td>{ref/10:.1f}%</td>
        <td>{g['wins']}/{n} · {100*g['wins']/n:.1f}%</td>
        <td>{s['wins']}/{n} · {100*s['wins']/n:.1f}%</td>
        <td>{d['delta_pp']:+.1f}</td><td>{d['gains']} / {d['losses']}</td>
        <td>{g['trunc']} / {s['trunc']}</td></tr>""")
    funnel = ""
    if data:
        d = data["10"]
        for k,label in [('greedy','直接出牌'),('search','开启搜索')]:
            r = d[k]
            funnel += f"<p>{label}　{r['final']} 局进入首战 → {r['second']} 局进入第二战 → {r['wins']} 局通关</p>"
    return f"""<!doctype html><html lang=zh-CN><meta charset=utf-8>
    <meta name=viewport content="width=device-width,initial-scale=1">
    <meta http-equiv=refresh content=60><title>F10 高难度评测</title>
    <style>body{{max-width:950px;margin:5vh auto;padding:0 16px;font:16px/1.65 system-ui;color:#183f36}}
    table{{width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;border-collapse:collapse}}
    td,th{{padding:9px;text-align:right;border-bottom:1px solid #ddd}}thead,tr:last-child{{background:#edf5ee}}
    div{{overflow:auto}}small{{color:#526c64}}</style>
    <small>铁甲战士　/　F10 第 400 轮　/　γ = 1</small>
    <h1>专项训练前的通关率</h1><p>{status}　已汇总 {sum(d['n'] for d in data.values()):,} / 11,000 对</p>
    <div><table><thead><tr><th>难度</th><th>F8.5 历史</th><th>F10 直接出牌</th><th>F10 搜索</th>
    <th>差值（百分点）</th><th>翻赢 / 翻输</th><th>截断（直接 / 搜索）</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div><h2>A10 双 Boss</h2>{funnel}
    <p>同档两组共用开局。只在第三幕 Boss 战中、首选概率低于 90% 且次选概率高于 0.01% 时搜索。比较前两个动作，每个动作模拟四种随机结果，最多向前八步。A10 两战均可触发。</p>
    <small>每档计划 1,000 对，按各档共同完成的批次更新。2,500 步截断计负。F8.5 为旧模拟器下每档 1,000 局的无搜索成绩。输入检查 {sum(d['checked'] for d in data.values()):,} 次。页面每分钟刷新。</small></html>"""


if __name__ == "__main__":
    while True:
        source = root/"summary.json"
        data = json.loads(source.read_text()) if source.exists() else {}
        complete = len(data)==11 and all(d["n"]==1000 for d in data.values())
        active = subprocess.run(["tmux","has-session","-t","=f10-limit"],capture_output=True).returncode==0
        status = "已完成" if complete else "评测中，阶段结果" if active else "评测中断"
        tmp = page.with_suffix(".tmp")
        tmp.write_text(render(data,status))
        tmp.replace(page)
        if complete or not active:
            break
        time.sleep(15)
