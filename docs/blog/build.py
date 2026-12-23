"""Build two reading editions from the single article in research.html."""
import argparse
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
OUT = DOCS.parent / "target" / "blog"
MILESTONES = (HERE / "milestones.css").read_text()
REPO_URL = "https://github.com/zellux/sts2-ai-companion"
HEADING = re.compile(r'<h2 id="([^"]+)">(.+?)</h2>')


def read_local(body):
    path = DOCS / "refs/local.js"
    if not path.exists():
        return {}
    catalog, _ = json.JSONDecoder().raw_decode(path.read_text().split("=", 1)[1].strip())
    return {k: catalog[k] for k in sorted(set(re.findall(r'data-sts="([^"]+)"', body))) if k in catalog}


def illustration(key, label, effect, art, steps=""):
    src = art.get(key, {}).get("image", "")
    image = (f'<img src="{src}" alt="{label}" width="64" height="64" '
             'style="width:64px;height:64px;object-fit:contain;float:left;margin:0 15px 6px 0">'
             if src.startswith("data:image/") else "")
    return (f'<section class="exhibit" style="margin:22px 0;padding:16px;background:#f2f5ee;'
            f'border-left:3px solid #347361;color:#224b42;font-size:15px;line-height:1.7">'
            f'{image}<strong style="font-size:16px">{label}</strong><br>{effect}'
            f'<div style="clear:both"></div>{steps}</section>')


def illustrate(body, art, static):
    nib = illustration("PenNib", "钢笔尖", "每打出第 10 张攻击牌，这张牌的伤害翻倍。", art,
        '<div style="margin-top:10px;padding-top:10px;border-top:1px solid #cddad1">'
        '计数 8　下张攻击正常，<strong>再下一张翻倍</strong><br>'
        '计数 9　<strong>下张攻击翻倍</strong>，随后重新计数</div>')
    inserts = [
        ("PenNib", nib),
        ("Akabeko", illustration("Akabeko", "赤牛", "每场战斗的第一次攻击，每段额外造成 8 点伤害。双重打击有两段，能多打 16 点。", art)),
    ]
    if static:
        inserts.extend([
            ("FlameBarrier", illustration("FlameBarrier", "火焰屏障", "获得 12 点格挡。这回合每受到一次攻击，向攻击者反弹 4 点伤害。", art)),
            ("BurningPact", illustration("BurningPact", "燃烧契约", "消耗一张手牌，抽两张牌。", art)),
            ("Bash", illustration("Bash", "痛击", "造成 8 点伤害并给予 2 层易伤。易伤使敌人受到的攻击伤害增加 50%。", art)),
            ("TwinStrike", illustration("TwinStrike", "双重打击", "连续攻击两次，每次造成 5 点伤害。", art)),
        ])
    for key, block in inserts:
        pos = body.find(f'data-sts="{key}"')
        if pos >= 0:
            end = body.index("</p>", pos) + 4
            body = body[:end] + block + body[end:]
    if 'id="story-position"' in body:
        pos = body.index('</p>', body.index('id="story-position"')) + 4
        # Keep the damage calculation readable when the interactive lab is absent.
        example = illustration("PenNib", "钢笔尖 · 敌人剩 68 点血",
            '计数 8　闪电霹雳 → 重锤<br><strong>4 + 48 × 2 = 100</strong>'
            '<br>计数 9　重锤 → 闪电霹雳<br><strong>32 × 2 + 4 = 68</strong>', art)
        body = body[:pos] + example + body[pos:]
    return body


def single(body, art):
    body = re.sub('<figure id="logit-lab">.*?</figure>', '', body, flags=re.S)
    body = illustrate(body, art, True)
    # Inline the typography and keep table cells wrappable in a narrow editor.
    styles = {
        'h1': 'font-size:26px;line-height:1.45;margin:10px 0 28px',
        'h2': 'font-size:21px;line-height:1.55;margin:44px 0 18px;padding-top:16px;border-top:2px solid #206351;color:#164f44',
        'h3': 'font-size:18px;line-height:1.55;color:#216353;margin:32px 0 12px',
        'h4': 'font-size:17px;line-height:1.6;margin:25px 0 10px',
        'p': 'margin:0 0 1.2em;line-height:1.9;overflow-wrap:anywhere',
        'table': 'border-collapse:collapse;width:100%;font-size:13px;line-height:1.55;margin:20px 0',
        'td': 'padding:8px 3px;border-bottom:1px solid #dce6e0;text-align:center',
        'th': 'padding:8px 3px;background:#edf4f0;color:#215849;text-align:center',
        'a': 'color:#186c5e;text-decoration:underline',
    }
    body = re.sub(r'<span data-sts="[^"]+">([^<]+)</span>', r'<strong style="color:#206351">\1</strong>', body)
    body = re.sub(r'<(\w+)([^>]*)>',lambda m: f'<{m[1]}{m[2]} style="{styles[m[1]]}">' if m[1] in styles else m[0],body)
    # Keep compact stacked results in clients that strip stylesheets.
    for name, rules in re.findall(r'^\.(ms-[a-z]+|milestones)\{([^}]+)\}', MILESTONES, re.M):
        body = body.replace(f'class="{name}"', f'style="{rules}"')
    body = body.replace('<div class="kicker">','<div style="font-size:13px;color:#637770">')
    return ('<section id="story" style="max-width:660px;margin:auto;padding:24px 16px 64px;'
            'font:16px/1.9 system-ui,sans-serif;color:#283632;background:white">'+body+'</section>')


def web(body, source, art):
    body = illustrate(body, art, False)
    # Keep the overview in the reader navigation without renumbering chapter excerpts.
    nav = ['<a href="#story-results"><span>00</span>目前的结果</a>']
    for i, (key, title) in enumerate(HEADING.findall(body), 1):
        nav.append(f'<a href="#{key}"><span>{i:02}</span>{title.split("　",1)[-1]}</a>')
    data = re.search('<script type="application/json" id="order-data">.*?</script>',source,re.S)[0]
    lab = source[source.index('function setupLab()'):source.index("for(const a of document.querySelectorAll('a[data-route]'))")]
    overlay = json.dumps(art,ensure_ascii=False).replace('<',r'\u003c')
    return f'''<style>{(DOCS / "refs/refs.css").read_text()}
{(HERE / "reader.css").read_text()}
{MILESTONES}</style>
<header><div><button id="menu" aria-controls="contents" aria-expanded="false">☰　目录</button>
<a class="brand" href="#story">杀戮尖塔 2　<span>强化学习</span></a>
<span id="where"></span>
<a class="repo" href="{REPO_URL}" aria-label="在 GitHub 查看项目源码" title="在 GitHub 查看项目源码">
{(HERE / "mark-github.svg").read_text()}</a></div><i id="progress"></i></header>
<div id="shade" hidden></div>
<main><nav id="contents" aria-label="章节导航"><a class="home" href="#story">从《杀戮尖塔》学强化学习</a>
{''.join(nav)}
<button id="mode" hidden>分章阅读</button></nav>
<article id="story">{body}</article></main>
{data}
<script>window.STSLocal={overlay};</script>
<script>{(DOCS / "refs/refs.js").read_text()}</script>
<script>const byId=id=>document.getElementById(id);
{lab}
{(HERE / "reader.js").read_text()}</script>'''


def build(private=False, first=1, last=None):
    source = (DOCS / "research.html").read_text()
    story = source.split('<article id="story">',1)[1].split('</article>',1)[0]
    story = re.sub('<ol class="chapters".*?</ol>', '', story, flags=re.S)
    story = story.split('<!-- end of reading editions -->', 1)[0]
    story = re.sub(r'<details><summary>测试记录与复现方法</summary>.*?</details>', '', story, flags=re.S)
    story = re.sub(r'<a href="(?!https://)[^"]*"[^>]*>(.*?)</a>',r'\1',story,flags=re.S)
    headings = list(HEADING.finditer(story))
    last = last or len(headings)
    if not 1 <= first <= last <= len(headings):
        raise ValueError("Invalid chapter range")
    art = read_local(story) if private else {}
    title = re.search('<h1>(.*?)</h1>',story)[1]
    prefix = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
              '<meta name="viewport" content="width=device-width,initial-scale=1">'
              f'<title>{html.escape(title)}</title></head><body style="margin:0">')
    pages = {}
    if first == 1 and last == len(headings):
        pages["index.html"] = web(story,source,art)
        story = story.replace('</h1>', f'</h1><p><a href="{REPO_URL}">在 GitHub 查看项目源码</a></p>', 1)
        name = "single.html"
    else:
        name = f"single-{first}-{last}.html"
        end = headings[last].start() if last < len(headings) else len(story)
        intro = story[:headings[0].start()] if first == 1 else f'<h1>{title}</h1>'
        story = intro + story[headings[first-1].start():end]
    pages[name] = single(story,art)
    folder = OUT / ("private" if private else "public")
    folder.mkdir(exist_ok=True,parents=True)
    for name, content in pages.items():
        path = folder / name
        page_prefix = prefix if name == 'index.html' else prefix.replace('</title>', ' · 单页版</title>')
        path.write_text(page_prefix+content+'</body></html>')
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-art',action='store_true',help='Private preview only')
    parser.add_argument('--chapters',nargs=2,type=int,metavar=('FIRST','LAST'))
    args = parser.parse_args()
    build(args.local_art,*(args.chapters or []))
