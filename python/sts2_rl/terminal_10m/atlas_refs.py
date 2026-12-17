"""Bundle the shared reference renderer. Embed private assets only under the ignored target directory."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "docs" / "refs"


def with_refs(template, out, digest):
    overlay = out / "f5-local.js"
    scripts = ""
    if overlay.exists():
        if out.resolve().is_relative_to(HERE.parents[2] / "target"):
            payload = overlay.read_text().replace("<", r"\u003c")
            scripts = f"<script>{payload}</script>"
        else:
            scripts = '<script src="f5-local.js"></script>'
    audit = HERE.parents[2] / "experiments/terminal_10m/f5_preference_audit.json"
    if audit.exists():
        results = json.loads(audit.read_text())
        if results["checkpoint"] == digest:
            scripts += f"<script>window.preferenceAudit={json.dumps(results)}</script>"
    for path in (REFS / "refs.js", HERE / "atlas_refs.js"):
        scripts += f"<script>{path.read_text()}</script>"
    css = (REFS / "refs.css").read_text()
    css += (HERE / "atlas_refs.css").read_text()
    return template.replace("<style>", f"<style>{css}</style>\n<style>", 1).replace(
        "<script>", scripts + "<script>", 1)


def mobile_cards(out, data, means):
    """Render the same correlations without scripts, hover, or external files."""
    from html import escape

    overlay = out / "f5-local.js"
    if not overlay.exists() or not out.resolve().is_relative_to(HERE.parents[2] / "target"):
        return
    items = json.loads(overlay.read_text().removeprefix("window.STSLocal=").strip().removesuffix(";"))
    view = data["views"]["card"]["latent-580"]
    cards = data["cards"]
    types = {"Skill": "技能", "Power": "能力", "Attack": "攻击"}

    def entry(key, caption):
        item = items[key]
        img = f'<img alt="" src="{escape(item["image"])}">' if item.get("image") else ""
        return (f'<section>{img}<div><small>{caption}</small><br>'
                f'<b>{escape(item["zh"]["name"])}</b> · {escape(item["en"]["name"])}</div></section>'
                f'<p>{escape(item["zh"]["effect"])}</p>')

    page = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F5 卡牌与遗物 · 手机版</title><style>
body{margin:auto;max-width:520px;background:#eef2f6;color:#183246;font:16px/1.5 system-ui,sans-serif}
article{padding:18px;background:white;margin:10px;border-radius:14px;break-inside:avoid}
section{display:flex;gap:12px;align-items:center}img{width:88px;height:66px;object-fit:contain;border-radius:6px}
section:first-of-type img{width:40%;height:auto}b{font-size:19px}small{color:#087463;font-weight:600}
p{white-space:pre-line;margin:8px 0 12px}h3{color:#486079;font-size:14px;border-top:1px solid #dae2ea;padding-top:10px;margin:10px 0}
footer{font-size:12px;color:#506579}@page{size:400px 850px;margin:0}
@media print{article{margin:0;break-after:page}body{background:white}}
</style>''']
    for n, i in enumerate(sorted(range(len(cards)), key=lambda i: cards[i]["kind"] != "Anger"), 1):
        card = cards[i]
        cost = "X" if card["is_x_cost"] else card["cost"]
        page.append(f'<article><small>F5 · 第 580 轮　　{n} / {len(cards)}</small>')
        page.append(entry(card["kind"], f'{cost} 费 · {types[card["card_type"]]}'))
        page.append('<h3>表示最接近的三张牌 · 余弦相似度</h3>')
        for j, score in zip(view["nn"][i][:3], view["cosine"][i][:3]):
            key = cards[j]["kind"]
            item = items[key]
            thumb = f'<img style="width:54px;height:36px" alt="" src="{escape(item["image"])}">' if item.get("image") else ""
            page.append(f'<section>{thumb}{escape(item["zh"]["name"])}　{score:.3f}</section>')
        page.append('<h3>遗物相对分数 · 按绝对值取前两件</h3>')
        for j in abs(means[i]).argsort()[-2:][::-1]:
            page.append(entry(data["relics"][j]["kind"], f'{means[i, j]:+.2f}'))
        page.append('<footer>仅替换遗物身份，未模拟升级等效果。四局面分数已扣除牌和遗物的平均偏好，负值不代表搭配有害。</footer></article>')
    (out / "cards.html").write_text("\n".join(page) + "</html>")
