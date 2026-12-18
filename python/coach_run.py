"""Rules for visible game choices with no combat policy equivalent."""

MENU = {
    "solo": ("Single player", "单人模式"), "resume": ("Continue saved run", "继续游戏"),
    "standard": ("Standard run", "标准模式"), "ironclad": ("Ironclad", "铁甲战士"),
    "a0": ("Set ascension to 0", "选择进阶 0"), "embark": ("Embark", "出发"),
}
LABELS = {
    "reward": ("Collect", "领取"), "proceed": ("Proceed", "继续"), "skip": ("Skip", "跳过"),
    "shop": ("Enter shop", "进入商店"), "leave_shop": ("Leave shop", "离开商店"),
    "buy": ("Buy", "购买"), "relic": ("Take relic", "选择遗物"), "chest": ("Open chest", "打开宝箱"),
    "confirm": ("Confirm", "确认"), "dialogue": ("Continue", "继续对话"),
    "bundle": ("Take bundle", "选择卡组"), "camp": ("Camp", "营地"),
    "travel": ("Travel", "前往"), "choose": ("Choose", "选择"), "event": ("Event", "事件"),
}
NAMES = {
    "GoldReward": ("gold", "金币"), "CardReward": ("Card reward", "卡牌奖励"),
    "PotionReward": ("Potion", "药水"), "RelicReward": ("Relic", "遗物"),
    "Monster": ("Monster", "怪物"), "Elite": ("Elite", "精英"), "Boss": ("Boss", "首领"),
    "RestSite": ("Rest site", "休息处"), "Shop": ("Shop", "商店"), "Unknown": ("Unknown", "未知"),
    "Treasure": ("Treasure", "宝箱"), "REST": ("Rest", "休息"), "SMITH": ("Smith", "升级"),
    "NMerchantCardRemoval": ("Remove a card", "移除卡牌"),
}


def describe_run(state, index, zh):
    a = state["actions"][index]
    t, k = a["type"], a["kind"]
    if state["screen"] == "StartRun":
        return (("Main menu", "主菜单")[zh], MENU[t][zh], ("Ironclad · A0", "铁甲战士 · A0")[zh],
                ("One run only", "仅托管一局")[zh], "")
    label = LABELS[t][zh]
    name = NAMES[k][zh] if k in NAMES else a["label"]
    if k == "GoldReward":
        name = f"{a['label']} {name}"
    if t in ("reward", "event", "choose", "travel", "camp", "buy"):
        label += f" · {name}"
    if t == "buy":
        label += f" ({a['cost']})"
    if zh:
        return (f"第 {state['act']} 幕 · 第 {state['floor']} 层", label,
                f"生命 {state['hp']} · 金币 {state['gold']}", "规则建议", "")
    return (f"Act {state['act']} · Floor {state['floor']}", label,
            f"HP {state['hp']} · Gold {state['gold']}", "Rule-based advice", "")


class RunPolicy:
    def __init__(self):
        self.visited_shop = None

    def choose(self, state):
        if state["screen"] == "StartRun":
            if len(state["actions"]) != 1 or state["actions"][0]["type"] not in MENU:
                raise ValueError("Unsupported menu action")
            return 0
        room = (state.get("session"), state["act"], state["floor"])
        if state["screen"] == "NMerchantInventory":
            self.visited_shop = room
        health = state["hp"] / max(1, state["max_hp"])

        def score(a):
            t, k = a["type"], a["kind"]
            if t == "reward":
                return {"GoldReward": 110, "RelicReward": 105, "PotionReward": 100}.get(k, 95)
            if t == "shop":
                return 0 if room == self.visited_shop else 80
            if t == "buy":
                return {"NMerchantRelic": 90, "NMerchantCardRemoval": 75,
                        "NMerchantCard": 65 if len(state["deck"]) < 16 else 5,
                        "NMerchantPotion": 6}.get(k, 0) - a["cost"] / 100
            if t == "camp":
                if "REST" in k.upper() or "HEAL" in k.upper():
                    return 95 if health < .6 else 35
                return 85 if "SMITH" in k.upper() else 50
            if t == "travel":
                return {"RestSite": 95 if health < .7 else 65, "Shop": 85 if state["gold"] >= 150 else 30,
                        "Treasure": 100, "Elite": 38 if health > .8 else 5, "Monster": 60,
                        "Unknown": 55}.get(k, 50)
            if t == "choose":
                if "Transform" in state["screen"] or state["screen"] == "NDeckCardSelectScreen":
                    return 90 if k in ("StrikeIronclad", "DefendIronclad") else 40
                if k in ("Inflame", "ShrugItOff", "PommelStrike", "Uppercut", "Whirlwind",
                         "Offering", "DemonForm", "Impervious", "Immolate", "BattleTrance"):
                    return 85
                if "Reward" in state["screen"] and len(state["deck"]) >= 20:
                    return 4
                return 35 if k in ("StrikeIronclad", "DefendIronclad") else 60
            return {"confirm": 120, "relic": 90, "chest": 85, "bundle": 80, "event": 70,
                    "dialogue": 45, "leave_shop": 20, "proceed": 15, "skip": 10}.get(t, -1)

        return max(range(len(state["actions"])), key=lambda i: score(state["actions"][i]))
