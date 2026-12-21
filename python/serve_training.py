"""Serve the F-series dashboard and its allowlisted local training reports."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address, ip_network
from pathlib import Path
from html import escape

from training_snapshot import ROOT, live_data


routes = {"/": "index.html", "/index.html": "index.html", "/curve.json": "curve.json", "/state.json": "state.json"}

class Dashboard(BaseHTTPRequestHandler):
    timeout = 10
    def do_GET(self):
        ip = ip_address(self.client_address[0])
        if not (ip.is_loopback or (self.server.lan and ip in self.server.lan)):
            return self.send_error(403)
        path = self.path.partition("?")[0]
        arm = next((a for a in ("f6","f7") if path.startswith("/"+a+"/")), None)
        root = ROOT / "target" / ("terminal_10m_" + (arm or "f5"))
        route = path[len(arm)+1:] if arm else path
        name = "health.log" if arm and route == "/health.log" else routes.get(route)
        if arm and route == "/mechanics.html":
            name = "mechanics.html"
        if path in ("/history", "/history/"):
            root, name = ROOT / "docs", "training.html"
        if path == "/history/data.json":
            name = "progress.json"
        if not name:
            return self.send_error(404)
        try:
            body = json.dumps(live_data()).encode() if name == "progress.json" else (root/name).read_bytes()
        except (OSError, ValueError, KeyError):
            return self.send_error(503)
        html = name.endswith(".html")
        checks = root / ("health.log" if arm else "progress-30min.log")
        if name == "index.html":
            nav = '<a href="/history/">F 系列全景</a> · <a href="/">F5</a> · <a href="/f6/">F6 历史</a> · <a href="/f7/">F7 正式训练</a>'
            if arm:
                nav += f' · <a href="/{arm}/health.log">巡检记录</a> · <a href="/{arm}/mechanics.html">Kusarigama 机制评测</a>'
                nav += ('<p>F7 接续 F6 R210，本地从 R1 统计，共 790 轮。</p>' if arm == 'f7' else '<p>F6 从 F5 R1800 初始化，已在 R210 暂停。</p>')
            body = body.replace(b'</style>', b'</style>'+nav.encode(), 1)
        if name == "index.html" and checks.exists():
            lines = checks.read_text().splitlines()
            if lines:
                extra = '<aside style="padding:10px 16px;background:#e3efe9;border-radius:10px;margin-bottom:16px;color:#165b52"><strong>'+(arm.upper()+' · 每 25 分钟巡检' if arm else 'F5 · 历史记录')+'</strong><br>'+escape(lines[-1])+'</aside>'
                body = body.replace(b'<div class="kpis"', extra.encode()+b'<div class="kpis"', 1)
        self.send_response(200)
        self.send_header("Content-Type", ("text/html" if html else "text/plain" if name=="health.log" else "application/json")+"; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)
    do_HEAD = do_GET

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--lan", type=ip_network, help="optional trusted IPv4 subnet")
    args = parser.parse_args()
    with ThreadingHTTPServer(("0.0.0.0" if args.lan else "127.0.0.1", args.port), Dashboard) as server:
        server.lan = args.lan
        server.serve_forever()
