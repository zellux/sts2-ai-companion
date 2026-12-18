"""Bilingual descriptions of visible run choices."""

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
    "Treasure": ("Treasure", "宝箱"), "HEAL": ("Rest", "休息"), "REST": ("Rest", "休息"), "SMITH": ("Smith", "升级"),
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
                f"生命 {state['hp']} · 金币 {state['gold']}", "", "")
    return (f"Act {state['act']} · Floor {state['floor']}", label,
            f"HP {state['hp']} · Gold {state['gold']}", "", "")
