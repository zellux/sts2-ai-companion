"""Read-only F5 report site. Run with system Python, Markdown and beautifulsoup4."""
import argparse
import gzip
import ipaddress
import json
import re
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import markdown
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
ATLAS = "/target/f5_atlas/"
EXP = "/experiments/terminal_10m/"
BOSS = "/experiments/it12_boss_distill/"
LIVE = "/target/terminal_10m_f5/index.html"
WIKI = "/docs/tutorial-rl-from-scratch.html"
REPORT = EXP + "f5_analysis.md"
# Never expose arbitrary working tree files, even under target/ or experiments/.
ROUTES = {
    **{ATLAS + file: file for file in ("index.html", "mechanisms.html", "cards.html", "cards.pdf", "synergies.html", "synergies.csv")},
    EXP+"f5_player.md": "玩家攻略与 F5 对照", EXP+"f5_player.json": "玩家攻略实验数据",
    EXP+"f5_player.html": "玩家攻略对照",
    EXP+"f5_scan.md": "配对筛查方法与结果",
    REPORT: "F5 研究报告", EXP+"f5_boss_ablation.md": "Boss 信息消融实验",
    BOSS+"README.md": "Boss 搜索与蒸馏", BOSS+"paired_533.md": "搜索与贪心策略配对测试",
    EXP+"floor_curriculum.md": "F–F5 训练记录", EXP+"adaptive_curve.md": "实验 A–C",
    EXP+"branch_sampling.md": "实验 D", EXP+"success_replay.md": "实验 E",
    LIVE: "F5 实时训练",
    WIKI: "训练 Wiki",
    **{"/docs/refs/" + f: f for f in ("index.html", "refs.css", "refs.js")},
    EXP+"it11_comparison.json": "F5 与迭代 11 配对评估",
    "/docs/training.html": "训练快照",
    **{EXP+"f5_"+name+".json": name for name in (
        "analysis", "boss_ablation", "combat_pair", "gameplay", "mechanism_pairs",
        "mechanisms", "preference_audit", "preference_controls", "preference_pair", "representation")},
}
CSS = """
*{box-sizing:border-box}body{margin:0;font:16px/1.7 system-ui,sans-serif;background:#f4f7f9;color:#17334a}
main,nav div{max-width:900px;margin:auto;padding:18px}nav{background:#102d41;color:white}
nav a{color:#b6f2e4;text-decoration:none}nav b{margin-right:18px}h1,h2,h3{line-height:1.35}
h1{font-size:clamp(24px,4vw,34px)}h2{margin-top:1.6em;font-size:22px}a{color:#046c69}
article{overflow-wrap:anywhere}article p,li{max-width:78ch}table{font-size:14px;border-collapse:collapse;background:white}
td,th{padding:8px 10px;border-bottom:1px solid #dde6eb;text-align:left;min-width:94px}th{background:#deeeef}
.scroll,pre{overflow-x:auto;overflow-wrap:normal}pre{background:#102d41;color:white;padding:12px;border-radius:8px}
summary{color:#075957;cursor:pointer;font-weight:600}details,.link{background:white;border:1px solid #dce4ea;border-radius:12px;padding:14px 16px}
.link{display:block;margin:10px 0;text-decoration:none;font-size:18px;font-weight:650}
.link small{display:block;font-size:14px;font-weight:400;color:#526778}.link:after{content:"›";float:right;margin-top:-2em}
.link:hover{border-color:#097069}small{color:#516574}img{max-width:100%}
"""


def page(title, body):
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>{CSS}</style><nav><div><b>F5</b><a href="/">报告首页</a>　<a href="{ATLAS}mechanisms.html">机制与选牌</a></div></nav>
<main>{body}</main></html>'''.encode()


def home():
    links = [
        (LIVE, "F5 实时训练看板", "训练进程直接更新，完整曲线，每 60 秒自动刷新"),
        (WIKI, "训练 Wiki · 端到端主线", "F5 训练曲线、分模块训练历史与学习笔记"),
        (WIKI+"#view-comparison", "什么时候超过手调版？", "同一批 600 个种子，分别比较楼层与通关率"),
        (EXP+"f5_player.html", "玩家攻略与 F5 · 实战对照", "删牌、选牌、第一处火堆和 Boss 状态，含同局分支结果"),
        (ATLAS+"synergies.html", "协同与冲突 · 全部组合", "16,080 个方向，筛选稳定偏好、条件冲突和反例，点按查看效果"),
        (ATLAS+"mechanisms.html", "机制与选牌", "比较初始、第 580 和 640 轮的偏好，点按卡牌查看效果"),
        (ATLAS+"index.html", "卡牌与遗物图谱", "同类聚集、近邻和卡牌 × 遗物热图"),
        (ATLAS+"cards.pdf", "卡牌图册 · PDF", "80 页，每张牌一页，约 7 MB"),
        (ATLAS+"cards.html", "卡牌图册 · 网页", "直接向下翻阅，无需运行脚本"),
        (EXP+"f5_scan.md", "协同与冲突 · 研究记录", "第 678 轮，配对筛查、同类对照与新局复核"),
        (REPORT, "F5 完整研究报告", "英文原文，含目录、实验方法和数据"),
        (REPORT+"#does-the-negative-score-imply-a-conflict", "负分意味着冲突吗？", "余烬与邪眼、燃烧与多段攻击、祭品与撕裂"),
        ("/docs/training.html", "训练快照", "查看仓库内保存的训练曲线"),
        (EXP+"f5_boss_ablation.md", "Boss 信息消融实验", "模型是否利用已知 Boss 信息"),
        (BOSS+"README.md", "Boss 搜索与蒸馏", "离线训练和测试记录"),
        (BOSS+"paired_533.md", "搜索对照实验", "第 533 轮整局配对评估"),
    ]
    body = '<h1>铁甲战士 · F5 实验报告</h1><small>A0　/　三幕　/　局域网只读</small>'
    for url, title, desc in links:
        if url == EXP+"f5_scan.md":
            body += '<h2>研究记录</h2>'
        body += f'<a class="link" href="{url}">{title}<small>{desc}</small></a>'
    return page("F5 实验报告", body)


def render_report(route, source):
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc"])
    soup = BeautifulSoup(md.convert(source), "html.parser")
    for a in soup.select("a[href]"):
        url = urljoin(route, a["href"])
        if urlsplit(url).scheme == "https":
            a["rel"] = "noreferrer"
        elif urlsplit(url).path not in ROUTES:
            a.unwrap()
    for table in soup.find_all("table"):
        table.wrap(soup.new_tag("div", attrs={"class": "scroll"}))
    return page(ROUTES[route], f'<details><summary>章节目录</summary>{md.toc}</details><article lang="en">{soup}</article>')


def compact_live_page(page):
    """Keep exact per-round inputs for trends, but omit unused training diagnostics."""
    prefix, marker, rest = page.partition("const data = ")
    encoded, end, suffix = rest.partition(";\n")
    if not marker or not end or "if (data.fields" not in suffix:
        return page
    chart = json.loads(encoded)
    rows = chart.get("training", [])
    if chart["config"]["arm"] != "F5" or not rows:
        return page

    # All rounds feed the plots. Only the first and last 20 can appear in the table.
    fields = ("round size target hits first_wins boss_arrivals boss_passes wins "
              "median_reached median_cleared mean_cleared entropy explained_variance "
              "policy_kl early_stop optimizer_steps planned_steps").split()
    details = "games truncations optimized_transitions transitions actor_loss value_loss".split()
    heads = "head_explained_variance head_weights head_valid_steps head_value_loss".split()
    chart["training"] = [
        [row.get(k) for k in fields + (details if i == 0 or i >= len(rows) - 20 else [])]
        for i, row in enumerate(rows)
    ]
    chart["fields"] = fields + details
    chart["heads"] = {k: rows[-1].get(k) for k in heads}
    packed = json.dumps(chart, separators=(",", ":")).replace("<", r"\u003c")
    return prefix + marker + packed + end + suffix


@lru_cache(maxsize=48)
def content(route, mtime):
    if route == "/":
        data = home()
        mime = "text/html"
    else:
        path = ROOT / route[1:]
        data = path.read_bytes()
        mime = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
                ".csv": "text/csv; charset=utf-8", ".pdf": "application/pdf", ".json": "application/json"}.get(path.suffix, "text/html")
        if route == LIVE:
            # Use the trainer's atomically replaced dashboard without serving its state or logs.
            page = compact_live_page(data.decode())
            page = re.sub(r'<div><a href="curve.json">.*?</div>',
                          '<div><a href="/">报告首页</a> · <a href="/docs/training.html">历史快照</a></div>', page)
            data = page.encode()
        elif route in (WIKI, "/docs/refs/index.html"):
            # The optional private game export stays outside the LAN allowlist.
            data = re.sub(rb'<script src="(?:refs/)?local.js"></script>', b"", data)
        elif path.suffix == ".md":
            data = render_report(route, data.decode())
        elif path.suffix == ".json":
            data = json.dumps(json.loads(data), indent=2, ensure_ascii=False).encode()
    return mime, data, gzip.compress(data, compresslevel=3) if mime != "application/pdf" else None


class Handler(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        route = urlsplit(self.path).path
        if route != "/" and route not in ROUTES:
            return self.send_error(404)
        path = ROOT / route[1:]
        if route != "/" and (not path.is_file() or path.resolve() != path):
            return self.send_error(404)
        mime, data, zipped = content(route, 0 if route == "/" else path.stat().st_mtime_ns)
        compress = zipped and "gzip" in self.headers.get("Accept-Encoding", "")
        if compress:
            data = zipped
        total = len(data)
        span = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if mime == "application/pdf" and span:
            start = int(span[1])
            end = min(int(span[2] or total-1), total-1)
            if start > end:
                return self.send_error(416)
            data = data[start:end+1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        else:
            self.send_response(200)
        if mime == "application/pdf":
            self.send_header("Accept-Ranges", "bytes")
        if compress:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", mime + ("; charset=utf-8" if mime == "text/html" else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "private, no-cache")
        self.send_header("Vary", "Accept-Encoding")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)


class Reports(ThreadingHTTPServer):
    def verify_request(self, request, client_address):
        return ipaddress.ip_address(client_address[0]) in self.lan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface", type=ipaddress.IPv4Interface)
    parser.add_argument("--port", type=int, default=8877)
    args = parser.parse_args()
    if not args.interface.network.is_private:
        parser.error("use a private LAN interface with its subnet prefix")
    with Reports((str(args.interface.ip), args.port), Handler) as server:
        server.lan = args.interface.network
        server.serve_forever()
