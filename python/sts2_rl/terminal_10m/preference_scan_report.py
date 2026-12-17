"""Summarize paired F5 interventions. Run after preference_scan with and without --fresh."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, t

OUT = Path("target/f5_atlas")


def catalog():
    data = json.loads((OUT / 'contexts.json').read_text())
    return [data['cards'][i] for i in data['pickable']] + data['relics']


def summarize(tag):
    data = np.load(OUT / (tag + ".npz"))
    names = data["names"].tolist()
    mask = data["valid"]
    n = mask.sum(0)
    denom = np.maximum(n, 1)
    scores = data["scores"].astype(float)
    assert np.isfinite(scores).all() and scores[..., 0].max() <= 1.00001
    delta = (scores[:, 1:] - scores[:, :1]) * [100, 1, 100]
    def mean(x):
        return (mask * x).sum(0) / denom

    p, odds, greedy = map(mean, np.moveaxis(delta, -1, 0))
    se = np.sqrt(mean((delta[..., 0] - p)**2) / np.maximum(n-1, 1))
    df = np.maximum(n-1, 1)
    ci = t.ppf(.975, df) * se
    use = np.arange(len(names))[:, None] != np.arange(80)
    q = np.ones_like(p)
    prob = 2*t.sf(abs(p) / np.maximum(se, 1e-12), df)
    q[use] = false_discovery_control(prob[use])
    gained = (mask & (delta[..., 2] > 0)).sum(0)
    lost = (mask & (delta[..., 2] < 0)).sum(0)
    base = mean(scores[:, :1, :, 0]) * 100
    assert np.allclose(greedy, (gained-lost)*100/denom)
    # Compare to other eligible interventions on the same seed and offer.
    items = catalog()
    assert names == [x["kind"] for x in items]
    classes = np.array([x.get("card_type", "Relic") for x in items])
    residual = np.zeros_like(p)
    for group in set(classes):
        idx = (classes == group) & np.array([not x.endswith("Egg") for x in names])
        valid = mask[:, idx]
        diff = delta[..., 0][:, idx]
        count = valid.sum(1, keepdims=True) - 1
        peers = ((diff*valid).sum(1, keepdims=True)-diff) / np.maximum(count, 1)
        assert np.all((count > 0) | ~valid)
        residual[idx] = ((diff-peers)*valid).sum(0)/denom[idx]
    return names, dict(residual=residual, n=n, base=base, change=p, low=p-ci, high=p+ci, q=q,
                       greedy=greedy, gained=gained, lost=lost, log_odds=odds)


def screen():
    names, a = summarize("scan-678")
    old, b = summarize("scan-640")
    fresh, c = summarize("fresh-678")
    assert names == old == fresh
    sign = np.sign(a["change"])
    first = ((a["n"] >= 80) & (abs(a["change"]) >= 3) &
             (a["greedy"]*sign >= 2) & (a["q"] <= .05))
    strong = first.copy()
    for other in (b, c):
        strong &= (other["n"] >= 80) & (other["change"]*sign >= 1) & (other["greedy"]*sign > 0)
    return names, a, b, c, first, strong


def mechanics(items):
    """Selected direct and conditional interactions, independent of model scores."""
    rules = {}
    cards = {x["kind"] for x in items[:80]}

    def link(left, right, reason, sign=1):
        for x in left.split():
            for y in right.split():
                assert x in names and y in cards, (x, y)
                if x == y:
                    continue
                for pair in [(x, y), (y, x)] if x in cards else [(x, y)]:
                    rules.setdefault(pair, []).append((sign, reason))

    names = {x['kind'] for x in items}
    def by_type(kind):
        return " ".join(x["kind"] for x in items[:80] if x["card_type"] == kind)

    strength = ("Inflame SetupStrike DemonForm Brand FightMe Dominate Rupture Vajra "
                "Brimstone RedSkull SparklingRouge ReptileTrinket Shuriken SlingOfCourage")
    multi = "TwinStrike Thrash SwordBoomerang FiendFire Conflagration FightMe Whirlwind Spite Dismantle TearAsunder"
    link(strength, multi, "力量可逐段增伤，取决于力量生效时点和实际攻击段数。")
    link(strength, "ExpectAFight", "力量提高这张牌的格挡。")
    strikes = "AshenStrike PerfectedStrike PommelStrike SetupStrike TwinStrike"
    link("StrikeDummy", strikes, "打击木偶直接提高带「打击」的牌的伤害。")
    link("PerfectedStrike Hellraiser", strikes, "增加打击牌数量，支持完美打击计数或地狱狂徒自动出牌。")
    exhaust = "Cinder Brand TrueGrit BurningPact SecondWind FiendFire Stoke Havoc Thrash"
    link(exhaust, "DarkEmbrace FeelNoPain EvilEye AshenStrike PactsEnd", "消耗可触发收益或累积消耗牌堆。")
    link("CharonsAshes JossPaper", exhaust, "消耗手牌可触发遗物伤害或累积抽牌计数。")
    link("Cinder Brand TrueGrit BurningPact SecondWind FiendFire Stoke", "DrumOfBattle", "战鼓被消耗可回能，随机消耗时不能保证命中。")
    hp = "Bloodletting Brand BloodWall Breakthrough CrimsonMantle Offering Hemokinesis Inferno"
    link(hp, "Rupture Inferno Spite TearAsunder", "自己回合内失去生命，满足触发条件或增加攻击次数。")
    link("SelfFormingClay DemonTongue", hp, "失血能换取下回合格挡，或触发首次失血回复。")
    link("TungstenRod", "Rupture Spite TearAsunder Inferno", "若原本只失去 1 点生命，减至零可能丢失失血触发。", -1)
    link("TungstenRod", "Bloodletting Brand BloodWall Breakthrough CrimsonMantle Offering Hemokinesis", "可降低自伤代价，但可能影响失血流。")
    vuln = "Taunt Tremble Thunderclap Uppercut Dominate"
    link(vuln, "Bully Colossus Dismantle MoltenFist Cruelty Vicious Dominate", "施加或累积易伤可支持相关效果。")
    link("PaperPhrog", vuln, "易伤时的增伤幅度更高。")
    link("BagOfMarbles", "Bully Colossus Dismantle MoltenFist Cruelty Dominate", "开局自带易伤窗口。")
    block = "BloodWall Armaments Impervious Taunt IronWave ShrugItOff FlameBarrier TrueGrit EvilEye SecondWind ExpectAFight CrimsonMantle FeelNoPain Rage Colossus"
    link("Barricade BodySlam Juggernaut ParryingShield", block, "格挡可保留、转化为伤害或帮助达到格挡门槛。")
    link("Anchor HornCleat CaptainsWheel SturdyClamp Barricade", "BodySlam", "已有格挡能增加全身撞击的伤害。")
    link("Orichalcum", "IronWave Armaments Colossus Rage FeelNoPain", "若回合结束时仅有 1–5 点格挡，会失去原可获得的 6 点格挡。", -1)
    link("BattleTrance", "Offering ShrugItOff BurningPact PommelStrike DrumOfBattle Pillage DarkEmbrace Vicious", "战斗专注之后本回合无法再抽牌，调整顺序可避免部分损失。", -1)
    link("CloakClasp", "FiendFire", "消耗所有手牌可能减少回合结束时的格挡。", -1)
    link("ArtOfWar RippleBasin", by_type("Attack"), "该回合打出攻击牌会放弃不攻击奖励。", -1)
    link("FiendFire", "EvilEye", "若邪眼还在手中会被一并消耗，需另行抽到才能利用这次触发。", -1)
    link("Headbutt", "Havoc Cascade Rampage", "回收指定牌可安排牌堆顶或加快暴走复用。")
    link("ChemicalX", "Cascade Whirlwind", "增加 X 牌的结算量。")
    link("GamePiece MummifiedHand Permafrost", by_type("Power"), "打出能力牌可触发遗物，部分仅首次生效。")
    link("LetterOpener TuningFork", by_type("Skill"), "打出技能牌可累积遗物触发次数。")
    link("IntimidatingHelmet", " ".join(x["kind"] for x in items[:80] if x["cost"] >= 2), "实际耗能至少为 2 时提供格挡。")
    for kind, egg in zip(("Power", "Skill", "Attack"), ("FrozenEgg", "ToxicEgg", "MoltenEgg")):
        link(egg, by_type(kind), "获得时直接升级，本测试同步升级所有符合条件的候选。")
    return rules


def main():
    names, a, b, c, first, strong = screen()
    rules = mechanics(catalog())
    sign = np.sign(a["change"])
    specific = strong & (sign*a["residual"] >= 2)
    for other in (b, c):
        specific &= sign*other["residual"] >= 1

    local = (OUT/"f5-local.js").read_text()
    refs = json.loads(local.split("=", 1)[1].strip().removesuffix(";"))
    rows = []
    counts = {}
    examples = {}
    for i, source in enumerate(names):
        for j, target in enumerate(names[:80]):
            if i == j:
                continue
            egg = source.endswith("Egg")
            tier = ("egg" if egg else "specific" if specific[i,j] else "broad") if strong[i,j] else (
                "screen" if first[i,j] else "other")
            notes = sorted(set(rules.get((source, target), [])))
            label = {(): "", (1,): "协同", (-1,): "条件冲突", (-1,1): "双向影响"}[tuple(sorted({r for r,_ in notes}))]
            row = dict(source=source, target=target, owned=refs[source]["zh"]["name"],
                       offer=refs[target]["zh"]["name"], tier=tier, mechanism=label,
                       note=" ".join(note for _,note in notes))
            for prefix, run in [("", a), ("old_", b), ("fresh_", c)]:
                for key, values in run.items():
                    x = values[i,j].item()
                    row[prefix+key] = (None if egg and key == "residual" else
                                       float(f"{x:.5g}") if isinstance(x, float) else x)
            rows.append(row)
            group = "card" if i < 80 else "relic"
            direction = "up" if sign[i,j] > 0 else "down"
            if strong[i,j]:
                key = f"{group}_{tier}_{direction}"
                counts[key] = counts.get(key, 0)+1
                if specific[i,j] and label:
                    print(source, target, label, round(row['change'],2), round(row['fresh_change'],2))
            if (source, target) in [("StrikeDummy","Headbutt"), ("StrikeDummy","TwinStrike"),
                                    ("Cinder","EvilEye"), ("Inflame","TwinStrike"), ("Offering","Rupture"),
                                    ("CharonsAshes","Cinder"), ("FightMe","Inferno")]:
                examples[source+"_"+target] = {k:v for k,v in row.items() if k not in ("owned","offer","mechanism","note")}
    assert len(rows) == 16080
    with (OUT/"synergies.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    stats = dict(pairs=len(rows), screening=int(first.sum()), replicated=int(strong.sum()), counts=counts,
                 examples=examples)
    print(counts)
    for tag in ("scan-678", "scan-640", "fresh-678"):
        data = np.load(OUT/(tag+".npz"))
        i, j = names.index("StrikeDummy"), names.index("Headbutt")
        strikes = [k for k, x in enumerate(names[:80]) if x.endswith("Strike")]
        keep = data["valid"][:,i,j] & ~np.isin(data["grid"][:,j], strikes).any(1)
        scores = data["scores"]
        effect = (scores[keep,i+1,j,0]-scores[keep,0,j,0]).mean()
        stats[tag] = dict(sha256=str(data["digest"]), seeds=len(data["seeds"]),
                          headbutt_no_strike_n=int(keep.sum()), headbutt_no_strike_pp=float(effect*100))
    Path("experiments/terminal_10m/f5_scan.json").write_text(json.dumps(stats, indent=2)+"\n")
    keys = "source target tier mechanism note n base change low high greedy gained lost residual old_change fresh_change log_odds q".split()
    compact = [[r[k] for k in keys] for r in rows]
    html = Path(__file__).with_name("synergies.html").read_text()
    html = html.replace("/*DATA*/", json.dumps(compact, ensure_ascii=False, separators=(",",":")))
    (OUT/"synergies.html").write_text(html.replace("/*LOCAL*/", local))


if __name__ == "__main__":
    main()
