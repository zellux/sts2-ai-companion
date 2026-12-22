"""The Spire Coach window. Drawing never calls the model or sends a command."""
import tkinter as tk
from tkinter.font import Font
from math import sin

BG, PANEL, EDGE = "#10161f", "#192330", "#2b3949"
INK, DIM, MINT, GOLD, RED = "#f4f5ef", "#a0b2c6", "#70e4c2", "#f5ce88", "#ff9489"


class Control(tk.Label):
    def __init__(self, parent, command):
        super().__init__(parent, bd=0, highlightthickness=1, highlightcolor=GOLD,
                         font=("PingFang SC", -13, "bold"), pady=6)
        self.command = command
        self.enabled = False
        self.bind("<Enter>", lambda _: self.configure(bg=EDGE) if self.enabled else None)
        self.bind("<Leave>", lambda _: self.configure(bg=self.base))
        self.bind("<Button-1>", self.press)
        self.bind("<ButtonRelease-1>", self.release)
        self.bind("<KeyRelease-Return>", lambda _: self.command() if self.enabled else None)
        self.bind("<KeyRelease-space>", lambda _: self.command() if self.enabled else None)

    def press(self, _):
        self.pressed = self.cget("text") if self.enabled else None

    def release(self, event):
        if (self.enabled and getattr(self, "pressed", None) == self.cget("text")
                and 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height()):
            self.command()
        self.pressed = None

    def set(self, text, enabled=True, active=False, stop=False):
        self.enabled = bool(enabled)
        if not self.enabled:
            self.pressed = None
        self.base = "#552c33" if stop else "#194039" if active else PANEL
        fg = RED if stop else MINT if active else INK if enabled else "#738599"
        self.configure(text=text, fg=fg, bg=self.base, highlightbackground=self.base,
                       cursor="hand2" if enabled else "", takefocus=int(self.enabled))


class Panel:
    def __init__(self, root, icon, language, arm, demo=False):
        self.root, self.demo = root, demo
        self.compact = self.pinned = False
        self.fonts = {}
        root.configure(bg=BG)
        root.geometry("354x610-10+70")
        root.minsize(312, 340)
        root.iconphoto(True, icon)
        self.badge = icon.subsample(14)
        header = tk.Frame(root, bg=BG)
        header.pack(fill="x", padx=13, pady=(10, 6))
        tk.Label(header, image=self.badge, bg=BG).pack(side="left")
        self.brand = tk.Label(header, bg=BG, fg=INK, font=("PingFang SC", -16, "bold"))
        self.brand.pack(side="left", padx=4)
        self.lang = Control(header, language)
        self.pin = Control(header, self.pin_window)
        self.size = Control(header, self.resize)
        for button in (self.lang, self.size, self.pin):
            button.pack(side="right", padx=2, ipadx=6)
        self.footer = tk.Label(root, bg=BG, fg=DIM, font=("PingFang SC", -11))
        self.footer.pack(side="bottom", pady=(6, 10))
        controls = tk.Frame(root, bg=BG)
        controls.pack(side="bottom", fill="x", padx=14, pady=(6, 0))
        self.battle = Control(controls, arm)
        self.run = Control(controls, lambda: arm(True))
        controls.columnconfigure((0, 1), weight=1, uniform="buttons")
        self.battle.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.run.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self.c = tk.Canvas(root, bg=BG, highlightthickness=0, yscrollincrement=1)
        self.c.pack(fill="both", expand=True)
        self.thumb = tk.Frame(self.c, bg="#587185")
        self.c.configure(yscrollcommand=self.scroll_position)
        self.c.bind("<Configure>", lambda _: self.draw())
        root.bind("<MouseWheel>", lambda e: self.c.yview_scroll(-e.delta * 5, "units"))
        for key, delta in (("Up", -30), ("Down", 30), ("Prior", -150), ("Next", 150)):
            root.bind("<" + key + ">", lambda _, d=delta: self.c.yview_scroll(d, "units"))
        root.bind("<Escape>", lambda _: arm() if self.auto.matches(self.state) else None)
        self.state = None

    def scroll_position(self, first, last):
        start, end = float(first), float(last)
        if end - start >= .999:
            self.thumb.place_forget()
        else:
            self.thumb.place(relx=1, x=-5, rely=start, width=3, relheight=end-start)

    def pin_window(self):
        self.pinned = not self.pinned
        self.root.attributes("-topmost", self.pinned)
        self.draw()

    def resize(self):
        self.compact = not self.compact
        if self.compact:
            self.previous = self.root.winfo_height()
        self.root.minsize(312, 248 if self.compact else 340)
        self.root.geometry(f"{self.root.winfo_width()}x{294 if self.compact else self.previous}")
        self.c.yview_moveto(0)
        self.draw()

    def update(self, state, decision, auto, ui, zh, labels, ms):
        if self.state is not state:
            self.c.yview_moveto(0)
        self.state, self.decision, self.auto = state, decision, auto
        self.ui, self.zh, self.labels, self.ms = ui, zh, labels, ms
        self.root.title(ui["title"] + (" · DEMO" if self.demo else ""))
        self.draw()

    def tr(self, en, zh):
        return zh if self.zh else en

    def text(self, x, y, value, size=13, color=INK, bold=False, anchor="nw", width=0):
        key = size, bold
        if key not in self.fonts:
            self.fonts[key] = Font(family="PingFang SC", size=-size,
                                   weight="bold" if bold else "normal")
        item = self.c.create_text(x, y, text=value, fill=color, font=self.fonts[key],
                                  anchor=anchor, width=width,
                                  justify="center" if anchor == "n" else "left")
        return self.c.bbox(item)[3]

    def box(self, x, y, right, bottom, color=PANEL, radius=12):
        r = radius
        return self.c.create_polygon(x+r,y, right-r,y, right,y, right,y+r, right,bottom-r,
                                     right,bottom, right-r,bottom, x+r,bottom, x,bottom,
                                     x,bottom-r, x,y+r, x,y, smooth=True, outline="", fill=color)

    def landscape(self, y):
        """Layered ridges and a beacon in the waiting screen."""
        c, w = self.c, self.w
        for i in range(150):
            t = sin(i / 150 * 3.14159) ** 2
            color = "#%02x%02x%02x" % (16+int(17*t), 22+int(48*t), 31+int(49*t))
            c.create_line(0, y+i, w, y+i, fill=color)
        for i in range(33):
            x, h = i*79 % w, y+12+i*23 % 65
            c.create_oval(x, h, x+1, h+1, outline=DIM if i%4 else GOLD)
        x = w//2
        c.create_oval(x-39,y+28,x+39,y+106, fill="#e9c88d", outline="")
        for i, color in enumerate(("#315561", "#203947", "#142331", BG)):
            points = [0,y+151]
            for j in range(25):
                height = 82 + i*15 + int(10*sin(j*1.3+i)+7*sin(j*.6+i))
                points.extend((w*j/24,y+height))
            c.create_polygon(*points,w,y+151,fill=color,outline="")
            if i == 0:
                for sign, fill in ((-1, "#142430"), (1, "#23505a")):
                    c.create_polygon(x,y+15,x+sign*10,y+59,x+sign*7,y+57,
                                     x+sign*21,y+89,x+sign*17,y+85,x+sign*52,y+130,
                                     x,y+130,fill=fill,outline="")
                c.create_polygon(x,y+4,x+2,y+12,x+8,y+14,x+2,y+16,x,y+24,
                                 x-2,y+16,x-8,y+14,x-2,y+12,fill=GOLD,outline="")
                for h in (55, 70, 85):
                    c.create_line(x-2,y+h,x-2,y+h+5,fill=GOLD,width=2)

    def draw(self):
        if self.state is None:
            return
        s, d, a, ui, tr = self.state, self.decision, self.auto, self.ui, self.tr
        w = self.w = max(310, self.c.winfo_width())
        self.c.delete("all")
        self.brand.configure(text=ui["title"])
        self.lang.set("EN" if self.zh else "中文")
        self.pin.set(tr("Pin", "置顶"), active=self.pinned)
        self.size.set(tr("Full", "展开") if self.compact else tr("Mini", "精简"), active=self.compact)
        ready = d and s.get("token") and not self.demo
        self.battle.set(tr("Stop battle", "停止战斗托管") if a.battle else tr("Auto battle", "托管本场战斗"),
                        a.battle or (ready and s.get("battle") and s["status"] == "play" and not a.session),
                        stop=a.battle)
        self.run.set(ui["stop_run"] if a.session else tr("Auto run", "托管整局"),
                     a.session or (ready and s.get("session") and not a.battle), stop=a.session)
        mode = tr("Advice only", "仅建议")
        if a.session or a.battle:
            mode = tr("Auto · Esc to stop", "托管中 · Esc 停止")
        if self.demo:
            mode = tr("Demo · Offline", "演示 · 未连接")
        self.footer.configure(text=mode + "   /   " + ui["footer"], fg=GOLD if a.session or a.battle or self.demo else DIM)
        if d:
            y = self.advice()
        else:
            status = s["status"]
            y = 15
            if not self.compact and status != "busy":
                y = max(10, (self.c.winfo_height()-300)//2)
                self.landscape(y)
                y += 158
            if status == "manual":
                color = MINT
            else:
                color = GOLD if status in ("busy", "offline", "idle") else RED
            y = self.text(w/2, y, ui[status], 18, color, True, "n", w-40)
            hint = ui["scope"]
            if status == "manual" and s.get("screen") == "StartRun":
                hint = tr("Connected. Complete the timeline unlock in the game to continue.",
                          "游戏已连接。请在游戏内完成时间线解锁，再返回主菜单。")
            if status == "offline" and not self.compact:
                hint = tr("Launch STS2 in Steam with the Spire Coach mod enabled. Advice appears automatically.",
                          "在 Steam 中启动游戏并启用 Spire Coach 模组。连接后会自动显示建议。")
            y = self.text(w/2, y+10, hint, 13, DIM, False, "n", w-62)
        self.c.configure(scrollregion=(0, 0, w, max(y+12, self.c.winfo_height())))

    def advice(self):
        w, s, d, tr = self.w, self.state, self.decision, self.tr
        play = s["status"] == "play"
        top, prob = d.ranking[0]
        changed = top != d.prior
        context, detail = self.labels["context"]
        self.c.create_oval(17, 10, 24, 17, fill=MINT, outline="")
        self.text(32, 4, context, 13, DIM, True)
        self.text(w-16, 4, f"{self.ms} ms" if not self.demo else "DEMO", 12, DIM, anchor="ne")
        y = 32
        if play and not self.compact:
            player = s["player"]
            block = player["block"]
            incoming = self.labels["incoming"]
            gap = max(0, incoming-block)
            stats = [(tr("HP", "生命"), player["hp"], RED),
                     (tr("Energy", "能量"), s["energy"], GOLD),
                     (tr("Block", "格挡"), block, "#93caff"),
                     (tr("Incoming", "来袭"), incoming, INK),
                     (tr("Gap", "缺口"), gap, RED if gap else MINT)]
            for j, (title, value, color) in enumerate(stats):
                x = 12+(w-24)*(j+.5)/5
                self.text(x, y, title, 11, DIM, anchor="n")
                self.text(x, y+16, value, 19, color, True, "n")
            y += 51
        elif not play:
            y = self.text(16, y, detail, 13, GOLD, width=w-32)+12
        heading = tr("NEXT MOVE", "推荐行动")
        if changed:
            heading = tr("SEARCH OVERRIDE", "搜索改选")
        self.text(28, y+11, "◆  "+heading, 12, MINT, True)
        if d.branches:
            self.text(w-28, y+10, f"{prob:.1%}", 14, MINT, True, "ne")
        move, _, target = self.labels[top].partition(" → ")
        bottom = self.text(28, y+31, move, 18 if self.compact else 21, INK, True, width=w-56)
        if target:
            bottom = self.text(28, bottom+2, "→  "+target, 14, INK, width=w-56)
        if d.branches:
            bottom = self.text(28, bottom+5, tr("Policy preference · not win rate", "模型偏好 · 非胜率"), 11, MINT)
        self.c.tag_lower(self.box(14, y, w-14, bottom+13, "#173832"))
        y = bottom+24
        if self.compact:
            return y-10
        if len(d.line)>1 or d.clears_board:
            title = tr("Projected clear", "推演可清场") if d.clears_board else tr("Projected line", "推演路线")
            y = self.text(18, y, title+"  ·  "+self.labels["line"], 13, GOLD, True, width=w-36)+10
        if changed and d.prior not in dict(d.ranking):
            y = self.text(18, y, tr("Initial pick  ·  ", "原首选  ·  ")+self.labels[d.prior],
                          12, GOLD, width=w-36)+9
        if d.branches:
            info = (tr(f"{d.branches} states  ·  depth {d.depth}", f"搜索 {d.branches} 个局面  ·  深度 {d.depth}")
                    if d.depth else tr(f"{d.branches} pair comparisons", f"候选比较 {d.branches} 次"))
            y = self.text(18, y, info, 12, DIM)+12
        for rank,(idx,p) in enumerate(d.ranking[1:],2):
            self.text(18, y, f"0{rank}", 12, DIM, True)
            self.text(w-18, y, f"{p:.1%}", 13, DIM, True, "ne")
            if changed and idx == d.prior:
                y = self.text(47, y, tr("Initial pick", "原首选"), 12, GOLD, True)+2
            y = self.text(47, y, self.labels[idx], 13, INK, width=w-124)+6
            self.c.create_line(47,y,w-18,y,fill=EDGE,width=3)
            if p:
                self.c.create_line(47,y,47+(w-65)*p,y,fill="#79b6c7",width=3)
            y += 13
        if play:
            y = self.text(18, y+3, tr("ENEMY INTENTS", "敌方意图"), 12, DIM, True)+7
            for e in s["enemies"]:
                hits = []
                for i in e["intents"]:
                    if i.get("attack"):
                        hit,n = i["attack"]
                        hits.append(f"{hit} × {n}" if n>1 else str(hit))
                    else:
                        hits.append(i.get("kind","—"))
                name = f"#{e['id']}  {e['kind']}  ·  {e['hp']} HP"
                left = self.text(18, y, name, 13, width=w*.60)
                right = self.text(w-18, y, " + ".join(hits) or "—", 13, GOLD, True, "ne", w*.26)
                y = max(left,right)+7
            piles = [(tr("Draw","抽牌堆"), "draw_count"), (tr("Discard","弃牌堆"), "discard_count"),
                     (tr("Exhaust","消耗堆"), "exhaust_count")]
            y = self.text(18, y+4, "    ·    ".join(f"{k} {s[v]}" for k,v in piles if v in s), 12, DIM)
        elif s.get("screen") == "StartRun":
            self.landscape(y+10)
            y = self.text(w/2, y+170, tr("Auto run stops after one run.", "整局托管仅限一局，结束后自动停止。"),
                          13, DIM, anchor="n", width=w-48)
        return y
