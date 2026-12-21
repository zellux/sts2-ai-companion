(() => {
  const entries = {
    "Aggression": { type: "game", kind: "card", cardType: "Power", cost: 1, rarity: "Rare",
      zh: { cat: "卡牌", title: "好勇斗狠（Aggression）", desc: "每回合开始时，从弃牌堆随机拿回1张攻击牌并升级。", upgrade: "获得固有" },
      en: { cat: "Card", title: "Aggression", desc: "At turn start, return a random Attack from your discard pile to your hand and upgrade it.", upgrade: "Gains Innate" } },
    "AshenStrike": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "灰烬打击（Ashen Strike）", desc: "造成6点伤害，消耗堆每有1张牌再加3点。", upgrade: "每张消耗牌的额外伤害 3 → 4" },
      en: { cat: "Card", title: "Ashen Strike", desc: "Deal 6 damage plus 3 per card in your Exhaust pile.", upgrade: "Bonus damage per Exhausted card 3 → 4" } },
    "Brand": { type: "game", kind: "card", cardType: "Skill", cost: 0, rarity: "Rare",
      zh: { cat: "卡牌", title: "烙印（Brand）", desc: "失去1点生命，消耗1张手牌，获得1点力量。", upgrade: "力量 1 → 2" },
      en: { cat: "Card", title: "Brand", desc: "Lose 1 HP, Exhaust a card from your hand and gain 1 Strength.", upgrade: "Strength 1 → 2" } },
    "Break": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Ancient",
      zh: { cat: "卡牌", title: "破击（Break）", desc: "造成20点伤害，施加5层易伤。", upgrade: "伤害 20 → 30，易伤 5 → 7" },
      en: { cat: "Card", title: "Break", desc: "Deal 20 damage and apply 5 Vulnerable.", upgrade: "Damage 20 → 30, Vulnerable 5 → 7" } },
    "Bully": { type: "game", kind: "card", cardType: "Attack", cost: 0, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "欺凌（Bully）", desc: "造成4点伤害，目标每有1层易伤再加2点。", upgrade: "每层易伤的额外伤害 2 → 3" },
      en: { cat: "Card", title: "Bully", desc: "Deal 4 damage plus 2 per stack of Vulnerable on the target.", upgrade: "Bonus damage per Vulnerable 2 → 3" } },
    "Cinder": { type: "game", kind: "card", cardType: "Attack", cost: 2, rarity: "Common",
      zh: { cat: "卡牌", title: "余烬（Cinder）", desc: "造成18点伤害，随机消耗1张手牌。", upgrade: "伤害 18 → 24" },
      en: { cat: "Card", title: "Cinder", desc: "Deal 18 damage and Exhaust a random card from your hand.", upgrade: "Damage 18 → 24" } },
    "Colossus": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "巨像（Colossus）", desc: "获得4点格挡。本回合受到易伤敌人的伤害减半。", upgrade: "格挡 4 → 7" },
      en: { cat: "Card", title: "Colossus", desc: "Gain 4 Block. Take half damage from Vulnerable enemies this turn.", upgrade: "Block 4 → 7" } },
    "DarkEmbrace": { type: "game", kind: "card", cardType: "Power", cost: 2, rarity: "Rare",
      zh: { cat: "卡牌", title: "黑暗之拥（Dark Embrace）", desc: "每当你消耗1张牌，抽1张牌。", upgrade: "费用 2 → 1" },
      en: { cat: "Card", title: "Dark Embrace", desc: "Draw a card whenever you Exhaust a card.", upgrade: "Cost 2 → 1" } },
    "Dominate": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Rare",
      zh: { cat: "卡牌", title: "主宰（Dominate）", desc: "施加1层易伤，再获得等同于目标易伤层数的力量。消耗。", upgrade: "施加易伤 1 → 2" },
      en: { cat: "Card", title: "Dominate", desc: "Apply 1 Vulnerable, then gain Strength equal to the target’s Vulnerable. Exhaust.", upgrade: "Vulnerable applied 1 → 2" } },
    "EvilEye": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "邪眼（Evil Eye）", desc: "获得8点格挡。若本回合消耗过牌，再获得一次。", upgrade: "每次格挡 8 → 11" },
      en: { cat: "Card", title: "Evil Eye", desc: "Gain 8 Block. Repeat if a card was Exhausted this turn.", upgrade: "Block per activation 8 → 11" } },
    "ExpectAFight": { type: "game", kind: "card", cardType: "Skill", cost: 3, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "跃跃欲试（Expect a Fight）", desc: "获得15点格挡，每有1点正力量再加5点。", upgrade: "基础格挡 15 → 16，每点力量加成 5 → 8" },
      en: { cat: "Card", title: "Expect a Fight", desc: "Gain 15 Block plus 5 per point of positive Strength.", upgrade: "Base Block 15 → 16, Block per Strength 5 → 8" } },
    "Feed": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Rare",
      zh: { cat: "卡牌", title: "狂宴（Feed）", desc: "造成10点伤害。斩杀时，最大生命值增加3点。消耗。", upgrade: "伤害 10 → 12，斩杀增加的生命上限 3 → 4" },
      en: { cat: "Card", title: "Feed", desc: "Deal 10 damage. On Fatal, gain 3 max HP. Exhaust.", upgrade: "Damage 10 → 12, max HP on Fatal 3 → 4" } },
    "ForgottenRitual": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "被遗忘的仪式（Forgotten Ritual）", desc: "获得3点能量。消耗。", upgrade: "能量 3 → 4" },
      en: { cat: "Card", title: "Forgotten Ritual", desc: "Gain 3 Energy. Exhaust.", upgrade: "Energy 3 → 4" } },
    "Havoc": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "破灭（Havoc）", desc: "打出抽牌堆顶的牌，并将其消耗。", upgrade: "费用 1 → 0" },
      en: { cat: "Card", title: "Havoc", desc: "Play the top card of your draw pile and Exhaust it.", upgrade: "Cost 1 → 0" } },
    "HowlFromBeyond": { type: "game", kind: "card", cardType: "Attack", cost: 3, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "彼岸咆哮（Howl from Beyond）", desc: "对所有敌人造成18点伤害。回合结束时，若此牌在消耗堆中，自动打出。", upgrade: "群体伤害 18 → 24" },
      en: { cat: "Card", title: "Howl from Beyond", desc: "Deal 18 damage to all enemies. At turn end, play this card from the Exhaust pile if present.", upgrade: "Area damage 18 → 24" } },
    "InfernalBlade": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "地狱之刃（Infernal Blade）", desc: "将1张随机攻击牌加入手牌，本回合其费用为0。消耗。", upgrade: "费用 1 → 0" },
      en: { cat: "Card", title: "Infernal Blade", desc: "Add a random Attack to your hand. It costs 0 this turn. Exhaust.", upgrade: "Cost 1 → 0" } },
    "Juggling": { type: "game", kind: "card", cardType: "Power", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "杂耍（Juggling）", desc: "每回合打出第3张攻击牌时，将其复制品加入手牌。", upgrade: "获得固有" },
      en: { cat: "Card", title: "Juggling", desc: "When you play your third Attack each turn, add a copy to your hand.", upgrade: "Gains Innate" } },
    "Mangle": { type: "game", kind: "card", cardType: "Attack", cost: 3, rarity: "Rare",
      zh: { cat: "卡牌", title: "凌虐（Mangle）", desc: "造成20点伤害。目标本回合失去10点力量。", upgrade: "伤害 20 → 26，降低力量 10 → 15" },
      en: { cat: "Card", title: "Mangle", desc: "Deal 20 damage. The target loses 10 Strength this turn.", upgrade: "Damage 20 → 26, Strength loss 10 → 15" } },
    "MoltenFist": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "熔融之拳（Molten Fist）", desc: "造成10点伤害，目标的易伤层数翻倍。消耗。", upgrade: "伤害 10 → 14" },
      en: { cat: "Card", title: "Molten Fist", desc: "Deal 10 damage and double the target’s Vulnerable. Exhaust.", upgrade: "Damage 10 → 14" } },
    "NotYet": { type: "game", kind: "card", cardType: "Skill", cost: 2, rarity: "Rare",
      zh: { cat: "卡牌", title: "时候未到（Not Yet）", desc: "回复10点生命。消耗。", upgrade: "回复生命 10 → 13" },
      en: { cat: "Card", title: "Not Yet", desc: "Heal 10 HP. Exhaust.", upgrade: "Healing 10 → 13" } },
    "Offering": { type: "game", kind: "card", cardType: "Skill", cost: 0, rarity: "Rare",
      zh: { cat: "卡牌", title: "祭品（Offering）", desc: "失去6点生命，获得2点能量，抽3张牌。消耗。", upgrade: "抽牌 3 → 5" },
      en: { cat: "Card", title: "Offering", desc: "Lose 6 HP, gain 2 Energy and draw 3 cards. Exhaust.", upgrade: "Cards drawn 3 → 5" } },
    "OneTwoPunch": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Rare",
      zh: { cat: "卡牌", title: "连环拳（One-Two Punch）", desc: "本回合下一张攻击牌额外打出一次。", upgrade: "可重复打出的攻击牌数 1 → 2" },
      en: { cat: "Card", title: "One-Two Punch", desc: "Play your next Attack this turn twice.", upgrade: "Attacks repeated 1 → 2" } },
    "PactsEnd": { type: "game", kind: "card", cardType: "Attack", cost: 0, rarity: "Rare",
      zh: { cat: "卡牌", title: "契约终结（Pact’s End）", desc: "消耗堆至少有3张牌时才能打出。对所有敌人造成18点伤害。", upgrade: "群体伤害 18 → 24" },
      en: { cat: "Card", title: "Pact’s End", desc: "Requires at least 3 cards in your Exhaust pile. Deal 18 damage to all enemies.", upgrade: "Area damage 18 → 24" } },
    "PerfectedStrike": { type: "game", kind: "card", cardType: "Attack", cost: 2, rarity: "Common",
      zh: { cat: "卡牌", title: "完美打击（Perfected Strike）", desc: "造成6点伤害，战斗中每有1张打击牌再加2点。", upgrade: "每张打击牌的额外伤害 2 → 3" },
      en: { cat: "Card", title: "Perfected Strike", desc: "Deal 6 damage plus 2 for each Strike card across all combat piles.", upgrade: "Bonus damage per Strike 2 → 3" } },
    "Pillage": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "劫掠（Pillage）", desc: "造成6点伤害。持续抽牌，直到抽到非攻击牌或手牌已满。", upgrade: "伤害 6 → 9" },
      en: { cat: "Card", title: "Pillage", desc: "Deal 6 damage. Draw until you draw a non-Attack or your hand is full.", upgrade: "Damage 6 → 9" } },
    "Pyre": { type: "game", kind: "card", cardType: "Power", cost: 2, rarity: "Rare",
      zh: { cat: "卡牌", title: "薪火之源（Pyre）", desc: "能量上限增加1点。", upgrade: "能量上限增量 1 → 2" },
      en: { cat: "Card", title: "Pyre", desc: "Increase maximum Energy by 1.", upgrade: "Max Energy bonus 1 → 2" } },
    "Rage": { type: "game", kind: "card", cardType: "Skill", cost: 0, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "狂怒（Rage）", desc: "本回合每打出1张攻击牌，获得3点格挡。", upgrade: "每张攻击牌提供的格挡 3 → 5" },
      en: { cat: "Card", title: "Rage", desc: "Gain 3 Block whenever you play an Attack this turn.", upgrade: "Block per Attack 3 → 5" } },
    "SecondWind": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "重振精神（Second Wind）", desc: "消耗手中所有非攻击牌，每消耗1张获得5点格挡。", upgrade: "每张牌提供的格挡 5 → 7" },
      en: { cat: "Card", title: "Second Wind", desc: "Exhaust all non-Attacks in your hand. Gain 5 Block for each.", upgrade: "Block per card 5 → 7" } },
    "Stoke": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Rare",
      zh: { cat: "卡牌", title: "添柴（Stoke）", desc: "消耗所有手牌，再将等量随机牌加入手牌。", upgrade: "生成的牌全部升级" },
      en: { cat: "Card", title: "Stoke", desc: "Exhaust your hand and add that many random cards to it.", upgrade: "All generated cards are upgraded" } },
    "Stomp": { type: "game", kind: "card", cardType: "Attack", cost: 3, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "踩踏（Stomp）", desc: "对所有敌人造成12点伤害。本回合每打出1张攻击牌，此牌费用降低1点。", upgrade: "群体伤害 12 → 15" },
      en: { cat: "Card", title: "Stomp", desc: "Deal 12 damage to all enemies. Costs 1 less for each Attack played this turn.", upgrade: "Area damage 12 → 15" } },
    "Taunt": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "挑衅（Taunt）", desc: "获得6点格挡，施加1层易伤。", upgrade: "格挡 6 → 7，易伤 1 → 2" },
      en: { cat: "Card", title: "Taunt", desc: "Gain 6 Block and apply 1 Vulnerable.", upgrade: "Block 6 → 7, Vulnerable 1 → 2" } },
    "TearAsunder": { type: "game", kind: "card", cardType: "Attack", cost: 2, rarity: "Rare",
      zh: { cat: "卡牌", title: "扯碎（Tear Asunder）", desc: "造成5点伤害。本场战斗每失去过一次生命，额外攻击一次。", upgrade: "每次伤害 5 → 7" },
      en: { cat: "Card", title: "Tear Asunder", desc: "Deal 5 damage. Hit once more for each time you lost HP this combat.", upgrade: "Damage per hit 5 → 7" } },
    "Thrash": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Rare",
      zh: { cat: "卡牌", title: "痛殴（Thrash）", desc: "造成两次4点伤害。随机消耗手中1张攻击牌，将其伤害加到此牌上。", upgrade: "每次伤害 4 → 6" },
      en: { cat: "Card", title: "Thrash", desc: "Deal 4 damage twice. Exhaust a random Attack from your hand and add its damage to this card.", upgrade: "Damage per hit 4 → 6" } },
    "Tremble": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "战栗（Tremble）", desc: "施加3层易伤。消耗。", upgrade: "易伤 3 → 4" },
      en: { cat: "Card", title: "Tremble", desc: "Apply 3 Vulnerable. Exhaust.", upgrade: "Vulnerable 3 → 4" } },
    "Unmovable": { type: "game", kind: "card", cardType: "Power", cost: 2, rarity: "Rare",
      zh: { cat: "卡牌", title: "坚定不移（Unmovable）", desc: "每回合首次通过出牌获得的格挡翻倍。", upgrade: "费用 2 → 1" },
      en: { cat: "Card", title: "Unmovable", desc: "Double the first Block gain from playing a card each turn.", upgrade: "Cost 2 → 1" } },
    "Unrelenting": { type: "game", kind: "card", cardType: "Attack", cost: 2, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "无情猛攻（Unrelenting）", desc: "造成14点伤害。下一张攻击牌费用为0。", upgrade: "伤害 14 → 20" },
      en: { cat: "Card", title: "Unrelenting", desc: "Deal 14 damage. Your next Attack costs 0.", upgrade: "Damage 14 → 20" } },
    "Vicious": { type: "game", kind: "card", cardType: "Power", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "凶恶（Vicious）", desc: "每当你施加易伤时，抽1张牌。", upgrade: "每次抽牌 1 → 2" },
      en: { cat: "Card", title: "Vicious", desc: "Draw a card whenever you apply Vulnerable.", upgrade: "Cards per trigger 1 → 2" } },
    "BagOfMarbles": { type: "game", kind: "relic",
      zh: { cat: "遗物", title: "弹珠袋（Bag of Marbles）", desc: "战斗开始时，给予所有敌人 1 层易伤。" },
      en: { cat: "Relic", title: "Bag of Marbles", desc: "Apply 1 Vulnerable to all enemies at the start of combat." } },
    "RedSkull": { type: "game", kind: "relic",
      zh: { cat: "遗物", title: "红头骨（Red Skull）", desc: "生命不超过上限的一半时，额外获得 3 点力量。" },
      en: { cat: "Relic", title: "Red Skull", desc: "Gain 3 Strength while at or below half HP." } },
    "Anchor": { type: "game", kind: "relic",
      zh: { cat: "遗物", title: "锚（Anchor）", desc: "战斗开始时获得 10 点格挡。" },
      en: { cat: "Relic", title: "Anchor", desc: "Gain 10 Block at the start of combat." } },
    "Dismantle": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "拆卸（Dismantle）", desc: "造成 8 点伤害。如果目标有易伤，则攻击两次。", upgrade: "每次伤害 8 → 10" },
      en: { cat: "Card", title: "Dismantle", desc: "Deal 8 damage. Hit twice against a Vulnerable target.", upgrade: "Damage per hit 8 → 10" } },
    "Hemokinesis": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "御血术（Hemokinesis）", desc: "失去 2 点生命，造成 15 点伤害。", upgrade: "伤害 15 → 20" },
      en: { cat: "Card", title: "Hemokinesis", desc: "Lose 2 HP and deal 15 damage.", upgrade: "Damage 15 → 20" } },
    "SetupStrike": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "预备打击（Setup Strike）", desc: "造成 7 点伤害。本回合获得 3 点力量。", upgrade: "伤害 7 → 9，临时力量 3 → 4" },
      en: { cat: "Card", title: "Setup Strike", desc: "Deal 7 damage. Gain 3 Strength this turn.", upgrade: "Damage 7 → 9, temporary Strength 3 → 4" } },
    "Bludgeon": { type: "game", kind: "card", cardType: "Attack", cost: 3, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "重锤（Bludgeon）", desc: "造成 32 点伤害。", upgrade: "伤害 32 → 42" },
      en: { cat: "Card", title: "Bludgeon", desc: "Deal 32 damage.", upgrade: "Damage 32 → 42" } },
    "FiendFire": { type: "game", kind: "card", cardType: "Attack", cost: 2, rarity: "Rare",
      zh: { cat: "卡牌", title: "恶魔之焰（Fiend Fire）", desc: "消耗手中所有其他牌。每消耗一张牌，造成 7 点伤害。消耗。", upgrade: "每次伤害 7 → 10" },
      en: { cat: "Card", title: "Fiend Fire", desc: "Exhaust the rest of your hand. Deal 7 damage per card exhausted. Exhaust.", upgrade: "Damage per hit 7 → 10" } },
    "DrumOfBattle": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "战鼓（Drum of Battle）", desc: "抽 2 张牌。这张牌被消耗时获得 2 点能量。", upgrade: "被消耗时获得的能量 2 → 3" },
      en: { cat: "Card", title: "Drum of Battle", desc: "Draw 2 cards. When this card is exhausted, gain 2 energy.", upgrade: "Energy when Exhausted 2 → 3" } },
    "Wound": { type: "game", kind: "card", cardType: "Status", cost: null,
      zh: { cat: "卡牌", title: "伤口（Wound）", desc: "状态牌。不能被打出。" },
      en: { cat: "Card", title: "Wound", desc: "Unplayable Status card." } },
    "Bloodletting+": { type: "game", kind: "card", cardType: "Skill", cost: 0, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "放血+（Bloodletting+）", desc: "失去 3 点生命，获得 3 点能量。" },
      en: { cat: "Card", title: "Bloodletting+", desc: "Lose 3 HP and gain 3 energy." } },
    "DrumOfBattle+": { type: "game", kind: "card", cardType: "Skill", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "战鼓+（Drum of Battle+）", desc: "抽 2 张牌。这张牌被消耗时获得 3 点能量。" },
      en: { cat: "Card", title: "Drum of Battle+", desc: "Draw 2 cards. When this card is exhausted, gain 3 energy." } },
    "Anger+": { type: "game", kind: "card", cardType: "Attack", cost: 0, rarity: "Common",
      zh: { cat: "卡牌", title: "愤怒+（Anger+）", desc: "造成 8 点伤害。将这张牌的一张复制品放入弃牌堆。" },
      en: { cat: "Card", title: "Anger+", desc: "Deal 8 damage. Add a copy of this card to your discard pile." } },
    "TwinStrike+": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "双重打击+（Twin Strike+）", desc: "造成 7 点伤害两次。" },
      en: { cat: "Card", title: "Twin Strike+", desc: "Deal 7 damage twice." } },
    "BodySlam+": { type: "game", kind: "card", cardType: "Attack", cost: 0, rarity: "Common",
      zh: { cat: "卡牌", title: "全身撞击+（Body Slam+）", desc: "消耗 0 点能量。造成等同于当前格挡值的伤害。" },
      en: { cat: "Card", title: "Body Slam+", desc: "Costs 0 energy. Deal damage equal to your Block." } },
    "Spite": { type: "game", kind: "card", cardType: "Attack", cost: 0, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "怨恨（Spite）", desc: "造成 5 点伤害。如果本回合失去过生命，则改为造成两次 5 点伤害。", upgrade: "失去生命后的攻击次数 2 → 3" },
      en: { cat: "Card", title: "Spite", desc: "Deal 5 damage. Hit twice if you lost HP this turn.", upgrade: "Hits after losing HP 2 → 3" } },
    "BloodWall": { type: "game", kind: "card", cardType: "Skill", cost: 2, rarity: "Common",
      zh: { cat: "卡牌", title: "血墙（Blood Wall）", desc: "失去 2 点生命，获得 16 点格挡。", upgrade: "格挡 16 → 20" },
      en: { cat: "Card", title: "Blood Wall", desc: "Lose 2 HP and gain 16 Block.", upgrade: "Block 16 → 20" } },
    "SwordBoomerang": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "飞剑回旋镖（Sword Boomerang）", desc: "造成 3 次 3 点伤害，每次随机选择一名敌人。", upgrade: "攻击次数 3 → 4" },
      en: { cat: "Card", title: "Sword Boomerang", desc: "Deal 3 damage 3 times, choosing a random enemy for each hit.", upgrade: "Hits 3 → 4" } },
    "PenNib": { type: "game", kind: "relic",
      zh: { cat: "遗物", title: "钢笔尖（Pen Nib）", desc: "每打出 10 张攻击牌，第 10 张攻击牌造成双倍伤害。计数跨战斗保留。" },
      en: { cat: "Relic", title: "Pen Nib", desc: "Every tenth Attack deals double damage. The count persists across combats." } },
    "OrnamentalFan": { type: "game", kind: "relic",
      zh: { cat: "遗物", title: "精致折扇（Ornamental Fan）", desc: "在一回合内每打出 3 张攻击牌，获得 4 点格挡。" },
      en: { cat: "Relic", title: "Ornamental Fan", desc: "Gain 4 Block for every 3 Attacks played in a turn." } },
    "BattleTrance": { type: "game", kind: "card", cardType: "Skill", cost: 0, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "战斗专注（Battle Trance）", desc: "抽 3 张牌。本回合不能再抽牌。", upgrade: "抽牌 3 → 4" },
      en: { cat: "Card", title: "Battle Trance", desc: "Draw 3 cards. You cannot draw more cards this turn.", upgrade: "Cards drawn 3 → 4" } },
    "Vajra": { type: "game", kind: "relic",
      zh: { cat: "遗物", title: "金刚杵（Vajra）", desc: "每场战斗开始时获得 1 点力量。" },
      en: { cat: "Relic", title: "Vajra", desc: "Gain 1 Strength at the start of combat." } },
    "OldCoin": { type: "game", kind: "relic",
      zh: { cat: "遗物", title: "古钱币（Old Coin）", desc: "获得时，得到 300 金币。" },
      en: { cat: "Relic", title: "Old Coin", desc: "Gain 300 gold on pickup." } },
    "StrikeDummy": { type: "game", kind: "relic",
      zh: { cat: "遗物", title: "打击木偶（Strike Dummy）", desc: "带有打击标签的牌额外造成 3 点伤害。" },
      en: { cat: "Relic", title: "Strike Dummy", desc: "Cards with the Strike tag deal 3 extra damage." } },
    "Kusarigama": { type: "game", kind: "relic",
      zh: { cat: "遗物", title: "锁镰（Kusarigama）", desc: "每回合每打出 3 张攻击牌，对随机敌人造成 6 点伤害。" },
      en: { cat: "Relic", title: "Kusarigama", desc: "Every third Attack played in a turn deals 6 damage to a random enemy." } },
    "Rupture": { type: "game", kind: "card", cardType: "Power", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "撕裂（Rupture）", desc: "在你的回合内，每次失去生命时获得 1 点力量。", upgrade: "每次获得的力量 1 → 2" },
      en: { cat: "Card", title: "Rupture", desc: "Gain 1 Strength each time you lose HP during your turn.", upgrade: "Strength per trigger 1 → 2" } },
    "Bloodletting": { type: "game", kind: "card", cardType: "Skill", cost: 0, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "放血（Bloodletting）", desc: "失去 3 点生命，获得 2 点能量。", upgrade: "能量 2 → 3" },
      en: { cat: "Card", title: "Bloodletting", desc: "Lose 3 HP and gain 2 energy.", upgrade: "Energy 2 → 3" } },
    "Shrink": { type: "game",
      zh: { cat: "STS2 机制", title: "缩小（Shrink）", desc: "Shrinker Beetle 施加的负面状态，使玩家所有攻击牌伤害大幅降低（约 −30%）。", tactic: "战术要点：拖越久越刮痧，常需卖血优先集火击杀 Shrinker Beetle。" },
      en: { cat: "STS2 Mechanic", title: "Shrink", desc: "Debuff applied by Shrinker Beetle that reduces player attack damage by ~30%.", tactic: "Tactic: Burst down Shrinker Beetle early rather than stalling under Shrink." } },
    "Slippery": { type: "game",
      zh: { cat: "STS2 机制", title: "滑溜（Slippery）", desc: "Inklet 等敌人持有的防护 Buff：下一次受到的攻击伤害被强制封顶为 1 点，随后消耗层数。", tactic: "战术要点：先用 1 费 Strike 破盾，千万别把高伤 Bash 直接砸在滑溜上。" },
      en: { cat: "STS2 Mechanic", title: "Slippery", desc: "Defensive buff (e.g. Inklet) capping the next incoming attack hit to 1 damage before expiring.", tactic: "Tactic: Break Slippery with a cheap Strike before landing heavy hits like Bash." } },
    "Constrict": { type: "game",
      zh: { cat: "STS2 机制", title: "紧缠（Constrict）", desc: "回合结束时对玩家造成等同于层数的伤害（可被当前格挡抵消）。", tactic: "战术要点：算本回合净入伤时必须把 Constrict 计入。" },
      en: { cat: "STS2 Mechanic", title: "Constrict", desc: "Deals end-of-turn damage to the player equal to its stack count (blockable).", tactic: "Tactic: Add Constrict stacks into incoming damage when calculating needed Block." } },
    "Artifact": { type: "game",
      zh: { cat: "STS2 机制", title: "人工制品（Artifact）", desc: "抵消下一次施加到该目标身上的负面效果（如易伤、虚弱），并消耗 1 层。", tactic: "战术要点：目标有 Artifact 时，Bash 的易伤会被抵消。" },
      en: { cat: "STS2 Mechanic", title: "Artifact", desc: "Negates the next debuff (such as Vulnerable or Weak) applied to the creature.", tactic: "Tactic: Bash's Vulnerable gets blocked by Artifact; our encoder zeroes applies_vulnerable." } },
    "Vulnerable": { type: "game",
      zh: { cat: "STS2 机制", title: "易伤（Vulnerable）", desc: "目标受到的攻击伤害提高 50%（配遗物 Paper Phrog 提高至 75%）。", tactic: "战术要点：同回合应先挂易伤再倾泻高伤攻击。" },
      en: { cat: "STS2 Mechanic", title: "Vulnerable", desc: "Target takes +50% more attack damage (+75% with Paper Phrog).", tactic: "Tactic: Sequence Bash/Taunt before heavy attacks in the same turn." } },
    "Weak": { type: "game",
      zh: { cat: "STS2 机制", title: "虚弱（Weak）", desc: "目标造成的攻击伤害降低 25%（向下取整）。", tactic: "战术要点：面对多段攻击 Boss 时能省下大量血量。" },
      en: { cat: "STS2 Mechanic", title: "Weak", desc: "Reduces attack damage dealt by 25% (rounded down).", tactic: "Tactic: High defensive value against multi-hit Elites and Bosses." } },
    "Frail": { type: "game",
      zh: { cat: "STS2 机制", title: "脆弱（Frail）", desc: "玩家从卡牌获得的格挡降低 25%（基础防御 5 → 3）。", tactic: "战术要点：脆弱时盲目打基础防御效率极低。" },
      en: { cat: "STS2 Mechanic", title: "Frail", desc: "Reduces Block gained from cards by 25% (basic Defend drops 5 → 3).", tactic: "Tactic: Prefer offense or relic block over basic Defends while Frail." } },
    "Tangled": { type: "game",
      zh: { cat: "STS2 机制", title: "缠结（Tangled）", desc: "STS2 负面状态，使手牌中攻击牌的能量消耗临时 +1（常由藤蔓蹒跚者施加）。", tactic: "战术要点：引擎实时更新 energy_cost，模型无需硬背规则。" },
      en: { cat: "STS2 Mechanic", title: "Tangled", desc: "STS2 debuff that temporarily increases the energy cost of Attacks in hand by +1.", tactic: "Tactic: Handled automatically via live engine energy_cost." } },
    "Minion": { type: "game",
      zh: { cat: "STS2 机制", title: "爪牙 / 幻象（Minion / Illusion）", desc: "Fogmog 等怪物召唤出的随从；击杀本体后随从会直接逃离结束战斗。", tactic: "战术要点：显式编码 Minion/Illusion 帮助模型集火本体。" },
      en: { cat: "STS2 Mechanic", title: "Minion / Illusion", desc: "Summoned adds (e.g. Fogmog) that flee once the main summoner dies.", tactic: "Tactic: Encoding Minion/Illusion lets the agent focus-fire the true boss." } },
    "Status::Decision": { type: "game",
      zh: { cat: "STS2 机制", title: "选牌弹窗（Decision / Choice）", desc: "Armaments、TrueGrit、LiquidMemories 等触发的战斗内选牌界面。", tactic: "工程处理：拆成单步 choose_pick / choose_done，共用 64 槽打分头。" },
      en: { cat: "STS2 Mechanic", title: "Choice Prompt (Status::Decision)", desc: "Mid-combat card-selection prompts triggered by Armaments, True Grit, or Liquid Memories.", tactic: "Engineering: Decomposed into single-step choose_pick / choose_done inside the same 64-slot head." } },
    "card_preview": { type: "game",
      zh: { cat: "引擎机制", title: "实时卡牌预览（card_preview）", desc: "调用游戏内核实时计算悬停目标时的动态伤害、格挡、抽牌与自伤。", tactic: "工程价值：自动覆盖全身撞击、纸蛙易伤等 85 张牌，告别手写卡表。" },
      en: { cat: "Engine API", title: "Live Card Preview (card_preview)", desc: "Queries the engine's exact hover-preview numbers (damage, block, draw, energy, hp_loss) for a specific target.", tactic: "Engineering: Covers all 85 Ironclad cards dynamically with zero hardcoded stat tables." } },
    "BurningBlood": { type: "game",
      zh: { cat: "遗物", title: "燃烧之血（Burning Blood）", desc: "铁甲战士初始遗物：每场战斗胜利后回复 6 点生命。", tactic: "战术要点：战损 ≤ 6 血等于无伤，开局常值得卖 4 血抢节奏。" },
      en: { cat: "Relic", title: "Burning Blood", desc: "Ironclad starter relic: heals 6 HP at the end of every victorious combat.", tactic: "Tactic: Taking ≤6 damage is effectively free, encouraging aggressive Turn-1 tempo." } },
    "PaperPhrog": { type: "game",
      zh: { cat: "遗物", title: "纸蛙（Paper Phrog）", desc: "铁甲战士罕见遗物：敌人易伤时承受攻击伤害从 +50% 升至 +75%。", tactic: "战术要点：配 Taunt+/Bash 可让 GiantRock+ 单发打 42 血！" },
      en: { cat: "Relic", title: "Paper Phrog", desc: "Uncommon Ironclad relic: Vulnerable enemies take +75% attack damage instead of +50%.", tactic: "Tactic: Amplifies GiantRock+ to 42 single-hit damage on Vulnerable Bosses." } },
    "HornCleat": { type: "game",
      zh: { cat: "遗物", title: "船夹板（Horn Cleat）", desc: "罕见遗物：第 2 回合开始时自动获得 14 点格挡。", tactic: "战术要点：第 2 回合可安心全费开能力牌或爆发输出。" },
      en: { cat: "Relic", title: "Horn Cleat", desc: "Uncommon relic: automatically grants 14 Block at the start of Turn 2.", tactic: "Tactic: Frees all Turn-2 energy for Powers (like Inferno+) or kills." } },
    "PrimalForce+": { type: "game", cardType: "Skill", cost: 0, rarity: "Rare",
      zh: { cat: "卡牌", title: "原始力量+（Primal Force+）", desc: "STS2 铁甲战士稀有技能（0 费）：将手牌所有攻击牌转化为 24 伤的巨石+。", tactic: "实盘高光：Stage 2 PPO 自己学出第 1 回合 3 连巨石秒杀同族小队随从。" },
      en: { cat: "Card", title: "Primal Force+", desc: "0-cost upgraded Rare Ironclad Skill: transforms all Attacks in hand into 24-dmg GiantRock+.", tactic: "Replay highlight: Stage 2 PPO discovered Turn-1 3× GiantRock+ burst on its own." } },
    "GiantRock+": { type: "game", cardType: "Attack", cost: 1, rarity: "Token",
      zh: { cat: "卡牌", title: "巨石+（Giant Rock+）", desc: "由 Primal Force+ 变出的 1 费强力攻击牌，基础 24 点伤害。", tactic: "实盘高光：LiquidMemories 捞回 0 费白嫖的绝佳目标。" },
      en: { cat: "Card", title: "Giant Rock+", desc: "1-cost 24-damage Attack created by Primal Force+.", tactic: "Replay highlight: Prime target to fetch back for 0 cost via Liquid Memories." } },
    "LiquidMemories": { type: "game",
      zh: { cat: "药水", title: "液态记忆（Liquid Memories）", desc: "稀有药水：从弃牌堆选 1 张牌放回手牌，且本回合费用变为 0。", tactic: "战术要点：弃牌堆为空时喝等于白白浪费！" },
      en: { cat: "Potion", title: "Liquid Memories", desc: "Rare potion: choose a card from your discard pile and return it to hand costing 0 this turn.", tactic: "Tactic: Useless if discard is empty — spend energy first, then fetch your strongest attack." } },
    "FirePotion": { type: "game",
      zh: { cat: "药水", title: "火焰药水（Fire Potion）", desc: "普通药水：对单个敌人直接造成 20 点伤害。", tactic: "战术要点：精英/Boss 战抢杀关键小弟利器。" },
      en: { cat: "Potion", title: "Fire Potion", desc: "Common potion: deals 20 direct damage to a target enemy.", tactic: "Tactic: Great for securing early kills on dangerous Elite/Boss adds." } },
    "Armaments": { type: "game", cardType: "Skill", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "武装（Armaments）", desc: "获得 5 点格挡，升级 1 张手牌。", upgrade: "升级全部手牌", tactic: "实盘高光：PPO 精准选了 StoneArmor 升级而非基础打击。" },
      en: { cat: "Card", title: "Armaments", desc: "Gain 5 Block. Upgrade a card in your hand.", upgrade: "Upgrade every card in hand", tactic: "Replay highlight: PPO upgraded StoneArmor instead of a basic Strike." } },
    "StoneArmor": { type: "game", cardType: "Power", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "岩石铠甲（Stone Armor）", desc: "获得 4 层覆甲。", upgrade: "覆甲 4 → 6" },
      en: { cat: "Card", title: "Stone Armor", desc: "Gain 4 Plating.", upgrade: "Plating 4 → 6" } },
    "StrikeIronclad": { type: "game", cardType: "Attack", cost: 1, rarity: "Basic",
      zh: { stats: "1 费 · 升级后 9 伤害", cat: "卡牌", title: "打击（Strike）", desc: "造成 6 点伤害。", upgrade: "伤害 6 → 9", tactic: "战术要点：中后期效率最低，是商店优先删除的目标。" },
      en: { stats: "1 energy · Upgraded: 9 damage", cat: "Card", title: "Strike", desc: "Deal 6 damage.", upgrade: "Damage 6 → 9", tactic: "Tactic: Lowest mid/late-game value — top priority for shop removal." } },
    "DefendIronclad": { type: "game", cardType: "Skill", cost: 1, rarity: "Basic",
      zh: { stats: "1 费 · 升级后 8 格挡", cat: "卡牌", title: "防御（Defend）", desc: "获得 5 点格挡。", upgrade: "格挡 5 → 8" },
      en: { stats: "1 energy · Upgraded: 8 Block", cat: "Card", title: "Defend", desc: "Gain 5 Block.", upgrade: "Block 5 → 8" } },
    "Bash": { type: "game", cardType: "Attack", cost: 2, rarity: "Basic",
      zh: { stats: "2 费 · 升级后 10 伤害、3 层易伤", cat: "卡牌", title: "痛击（Bash）", desc: "造成 8 点伤害，施加 2 层易伤。", upgrade: "伤害 8 → 10，易伤 2 → 3", tactic: "战术要点：同回合应先打痛击再接攻击牌放大输出。" },
      en: { stats: "2 energy · Upgraded: 10 damage, 3 Vulnerable", cat: "Card", title: "Bash", desc: "Deal 8 damage. Apply 2 Vulnerable.", upgrade: "Damage 8 → 10, Vulnerable 2 → 3", tactic: "Tactic: Sequence Bash before Strikes to amplify follow-up damage." } },
    "TrueGrit": { type: "game", cardType: "Skill", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "坚毅（True Grit）", desc: "获得 7 点格挡，随机消耗 1 张手牌。", upgrade: "格挡 7 → 9，可自选消耗的牌", tactic: "战术要点：升级后能精准烧掉状态牌和多余打击，并联动无惧疼痛。" },
      en: { cat: "Card", title: "True Grit", desc: "Gain 7 Block. Exhaust a random card from your hand.", upgrade: "Block 7 → 9, choose the card to Exhaust", tactic: "Tactic: Cleanses Status cards and triggers Exhaust synergies like Feel No Pain." } },
    "IronWave": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "铁斩波（Iron Wave）", desc: "获得 5 点格挡，造成 5 点伤害。", upgrade: "格挡和伤害均从 5 提高到 7" },
      en: { cat: "Card", title: "Iron Wave", desc: "Gain 5 Block. Deal 5 damage.", upgrade: "Block and damage each increase from 5 to 7" } },
    "Headbutt": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "头槌（Headbutt）", desc: "造成 9 点伤害。选择弃牌堆中的 1 张牌放回抽牌堆顶。", upgrade: "伤害 9 → 12" },
      en: { cat: "Card", title: "Headbutt", desc: "Deal 9 damage. Put a card from your discard pile on top of your draw pile.", upgrade: "Damage 9 → 12" } },
    "Cascade": { type: "game", cardType: "Skill", cost: "X", rarity: "Rare",
      zh: { cat: "卡牌", title: "倾泻（Cascade）", desc: "消耗剩余能量，从抽牌堆顶打出等量的牌。", upgrade: "打出牌数 X → X + 1" },
      en: { cat: "Card", title: "Cascade", desc: "Spend all remaining Energy. Play that many cards from the top of your draw pile.", upgrade: "Cards played X → X + 1" } },
    "BurningPact": { type: "game", cardType: "Skill", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "燃烧契约（Burning Pact）", desc: "消耗 1 张手牌，抽 2 张牌。", upgrade: "抽牌 2 → 3", tactic: "战术要点：集精简牌库与过牌于一体的高价值铁甲战士核心过渡牌。" },
      en: { cat: "Card", title: "Burning Pact", desc: "Exhaust a card from your hand. Draw 2 cards.", upgrade: "Cards drawn 2 → 3", tactic: "Tactic: Combines deck thinning with strong card draw." } },
    "ShrugItOff": { type: "game", cardType: "Skill", cost: 1, rarity: "Common",
      zh: { stats: "1 费 · 升级后 11 格挡", cat: "卡牌", title: "耸肩无视（Shrug It Off）", desc: "获得 8 点格挡，抽 1 张牌。", upgrade: "格挡 8 → 11" },
      en: { stats: "1 energy · Upgraded: 11 Block", cat: "Card", title: "Shrug It Off", desc: "Gain 8 Block. Draw a card.", upgrade: "Block 8 → 11" } },
    "PommelStrike": { type: "game", cardType: "Attack", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "剑柄打击（Pommel Strike）", desc: "造成 9 点伤害，抽 1 张牌。", upgrade: "伤害 9 → 10，抽牌 1 → 2" },
      en: { cat: "Card", title: "Pommel Strike", desc: "Deal 9 damage. Draw a card.", upgrade: "Damage 9 → 10, cards drawn 1 → 2" } },
    "Hellraiser": { type: "game", kind: "card", cardType: "Power", cost: 2, rarity: "Rare",
      zh: { cat: "卡牌", title: "地狱狂徒（Hellraiser）", desc: "抽到打击类牌时，自动打出。", upgrade: "费用 2 → 1" },
      en: { cat: "Card", title: "Hellraiser", desc: "Whenever you draw a Strike card, play it automatically.", upgrade: "Cost 2 → 1" } },
    "Conflagration": { type: "game", kind: "card", cardType: "Attack", cost: 1, rarity: "Rare",
      zh: { cat: "卡牌", title: "焚烧（Conflagration）", desc: "对所有敌人造成 4 次 2 点伤害。", upgrade: "攻击次数 4 → 5" },
      en: { cat: "Card", title: "Conflagration", desc: "Deal 2 damage to all enemies 4 times.", upgrade: "Hits 4 → 5" } },
    "Stampede": { type: "game", kind: "card", cardType: "Power", cost: 2, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "惊逃（Stampede）", desc: "回合结束时，自动打出手中随机 1 张可打出的攻击牌。", upgrade: "费用 2 → 1" },
      en: { cat: "Card", title: "Stampede", desc: "At turn end, play a random playable Attack from your hand.", upgrade: "Cost 2 → 1" } },
    "Inflame": { type: "game", cardType: "Power", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "燃烧（Inflame）", desc: "获得 2 点力量。", upgrade: "力量 2 → 3" },
      en: { cat: "Card", title: "Inflame", desc: "Gain 2 Strength.", upgrade: "Strength 2 → 3" } },
    "FeelNoPain": { type: "game", cardType: "Power", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "无惧疼痛（Feel No Pain）", desc: "每消耗 1 张牌，获得 3 点格挡。", upgrade: "每张牌提供的格挡 3 → 4" },
      en: { cat: "Card", title: "Feel No Pain", desc: "Gain 3 Block whenever you Exhaust a card.", upgrade: "Block per card 3 → 4" } },
    "Corruption": { type: "game", cardType: "Power", cost: 3, rarity: "Ancient",
      zh: { cat: "卡牌", title: "腐化（Corruption）", desc: "技能牌费用变为 0，打出后消耗。", upgrade: "费用 3 → 2", tactic: "战术要点：配合无惧疼痛与黑暗之拥，是铁甲战士最强的后期爆发引擎之一。" },
      en: { cat: "Card", title: "Corruption", desc: "Skills cost 0. Exhaust them when played.", upgrade: "Cost 3 → 2", tactic: "Tactic: Combined with Feel No Pain / Dark Embrace, powers massive late-game turns." } },
    "PrimalForce": { type: "game", cardType: "Skill", cost: 0, rarity: "Rare",
      zh: { cat: "卡牌", title: "原始力量（Primal Force）", desc: "将手中所有攻击牌变为巨石，每张造成 20 点伤害。", upgrade: "改为生成巨石+，伤害 20 → 24" },
      en: { cat: "Card", title: "Primal Force", desc: "Transform all Attacks in hand into Giant Rocks that deal 20 damage each.", upgrade: "Creates Giant Rock+ instead, damage 20 → 24" } },
    "FlameBarrier": { type: "game", cardType: "Skill", cost: 2, rarity: "Uncommon",
      zh: { stats: "2 费 · 升级后 16 格挡、6 反伤", cat: "卡牌", title: "火焰屏障（Flame Barrier）", desc: "获得 12 点格挡。下回合开始前，每次受到攻击时对攻击者造成 4 点伤害。", upgrade: "格挡 12 → 16，反伤 4 → 6", tactic: "战术要点：面对多段攻击或高频 Boss（如无厌沙虫）兼具高额格挡与反伤爆发。" },
      en: { stats: "2 energy · Upgraded: 16 Block, 6 return damage", cat: "Card", title: "Flame Barrier", desc: "Gain 12 Block. Until your next turn, deal 4 damage to each attacker whenever attacked.", upgrade: "Block 12 → 16, retaliation 4 → 6", tactic: "Tactic: Huge defensive + counter-damage value against multi-hit enemies and Act 2 Bosses." } },
    "Anger": { type: "game", cardType: "Attack", cost: 0, rarity: "Common",
      zh: { stats: "0 费 · 升级后 8 伤害", cat: "卡牌", title: "愤怒（Anger）", desc: "造成 6 点伤害。将一张复制品放入弃牌堆。", upgrade: "伤害 6 → 8", tactic: "前期白嫖伤害，但复制会稀释牌组；迭代 8 的干预实验发现中后期移除全部 Anger 反而让幕 2 Boss 胜率掉约 6%。" },
      en: { stats: "0 energy · Upgraded: 8 damage", cat: "Card", title: "Anger", desc: "Deal 6 damage. Add a copy to your discard pile.", upgrade: "Damage 6 → 8", tactic: "Free early damage, but the copies dilute the deck; It-08 interventions found removing all Anger lowered the Act 2 Boss win rate by about 6%." } },
    "Barricade": { type: "game", cardType: "Power", cost: 3, rarity: "Rare",
      zh: { stats: "3 费 · 升级后 2 费", cat: "卡牌", title: "壁垒（Barricade）", desc: "回合开始时不再失去格挡。", upgrade: "费用 3 → 2", tactic: "需要大量格挡牌配合才有价值；迭代 8 的测试中直接塞进牌组对幕 2 Boss 反而是负收益。" },
      en: { stats: "3 energy · Upgraded: 2 energy", cat: "Card", title: "Barricade", desc: "Keep your Block at the start of your turn.", upgrade: "Cost 3 → 2", tactic: "Only pays off with heavy Block support; in It-08 tests adding it to the deck hurt Act 2 Boss win rate." } },
    "Breakthrough": { type: "game", cardType: "Attack", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "突破（Breakthrough）", desc: "失去 1 点生命，对所有敌人造成 9 点伤害。", upgrade: "群体伤害 9 → 13", tactic: "性价比很高的群攻，对多敌人走廊战尤其好用。" },
      en: { cat: "Card", title: "Breakthrough", desc: "Lose 1 HP. Deal 9 damage to all enemies.", upgrade: "Area damage 9 → 13", tactic: "Very efficient area damage, especially good in multi-enemy hallway fights." } },
    "DemonForm": { type: "game", cardType: "Power", cost: 3, rarity: "Rare",
      zh: { cat: "卡牌", title: "恶魔形态（Demon Form）", desc: "每回合开始时获得 3 点力量。", upgrade: "每回合力量 3 → 4", tactic: "慢热核心：短的走廊战里打出它反而亏血，但长的 Boss 战收益巨大。迭代 8 实测在幕 2 Boss 加入它胜率 +15%，而 It-07 宏观模型此前从不拿它。" },
      en: { cat: "Card", title: "Demon Form", desc: "Gain 3 Strength at turn start.", upgrade: "Strength per turn 3 → 4", tactic: "Slow scaling engine: costs HP in short hallway fights but pays off hugely in long Boss fights. In It-08 it added +15% win rate at the Act 2 Boss, yet the It-07 macro model never picked it." } },
    "FightMe": { type: "game", cardType: "Attack", cost: 2, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "与我一战！（Fight Me!）", desc: "造成两次 5 点伤害。你获得 3 点力量，目标获得 1 点力量。", upgrade: "每次伤害 5 → 6，自身力量 3 → 4", tactic: "伤害 + 永久力量的组合，代价是敌人也变强一点，适合能快速收尾的战斗。" },
      en: { cat: "Card", title: "Fight Me!", desc: "Deal 5 damage twice. Gain 3 Strength. The target gains 1 Strength.", upgrade: "Damage per hit 5 → 6, own Strength 3 → 4", tactic: "Damage plus permanent Strength, at the cost of buffing the enemy a little; best when you can finish the fight quickly." } },
    "Thunderclap": { type: "game", cardType: "Attack", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "闪电霹雳（Thunderclap）", desc: "对所有敌人造成 4 点伤害并施加 1 层易伤。", upgrade: "群体伤害 4 → 7", tactic: "低费群体易伤，给后续攻击放大伤害。" },
      en: { cat: "Card", title: "Thunderclap", desc: "Deal 4 damage and apply 1 Vulnerable to all enemies.", upgrade: "Area damage 4 → 7", tactic: "Cheap area Vulnerable that amplifies every follow-up attack." } },
    "TwinStrike": { type: "game", cardType: "Attack", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "双重打击（Twin Strike）", desc: "造成两次 5 点伤害。", upgrade: "每次伤害 5 → 7", tactic: "多段伤害，吃力量加成翻倍。" },
      en: { cat: "Card", title: "Twin Strike", desc: "Deal 5 damage twice.", upgrade: "Damage per hit 5 → 7", tactic: "Two hits, so Strength bonuses count twice." } },
    "Uppercut": { type: "game", cardType: "Attack", cost: 2, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "上勾拳（Uppercut）", desc: "造成 13 点伤害，施加 1 层虚弱和 1 层易伤。", upgrade: "虚弱和易伤均从 1 层提高到 2 层", tactic: "一张牌同时削弱敌人攻击、放大自己伤害。" },
      en: { cat: "Card", title: "Uppercut", desc: "Deal 13 damage. Apply 1 Weak and 1 Vulnerable.", upgrade: "Weak and Vulnerable each increase from 1 to 2", tactic: "One card both softens the enemy's attacks and amplifies yours." } },
    "Juggernaut": { type: "game", cardType: "Power", cost: 2, rarity: "Rare",
      zh: { cat: "卡牌", title: "势不可当（Juggernaut）", desc: "每次获得格挡时，对随机一名敌人造成 6 点伤害。", upgrade: "每次伤害 6 → 8", tactic: "战术要点：单步策略容易低估其慢热价值，但叠加两张后配合格挡牌能几回合融化 300+ 血 Boss！" },
      en: { cat: "Card", title: "Juggernaut", desc: "Whenever you gain Block, deal 6 damage to a random enemy.", upgrade: "Damage per trigger 6 → 8", tactic: "Tactic: Single-step policies undervalue slow setup turns, while multi-turn search spots double-Juggernaut kills." } },
    "Impervious": { type: "game", cardType: "Skill", cost: 2, rarity: "Rare",
      zh: { cat: "卡牌", title: "岿然不动（Impervious）", desc: "获得 30 点格挡。消耗。", upgrade: "格挡 30 → 40", tactic: "战术要点：铁甲战士最硬的一次性救命大盾，配合势不可当还能同步触发高伤。" },
      en: { cat: "Card", title: "Impervious", desc: "Gain 30 Block. Exhaust.", upgrade: "Block 30 → 40", tactic: "Tactic: Ironclad's premier emergency burst-block card." } },
    "Akabeko": { type: "game",
      zh: { cat: "遗物", title: "赤牛（Akabeko）", desc: "普通遗物：每场战斗打出的第一张攻击牌额外造成 8 点伤害。", tactic: "战术要点：配多段攻击（如旋风斩）可将每段都放大 +8 伤！" },
      en: { cat: "Relic", title: "Akabeko", desc: "Common relic: your first Attack each combat deals +8 extra damage.", tactic: "Tactic: Multiplies enormously with multi-hit attacks like Whirlwind." } },
    "LeadPaperweight": { type: "game",
      zh: { cat: "遗物", title: "铅制镇纸（Lead Paperweight）", desc: "先古之民遗物：拾取时从 2 张无色牌中选择 1 张加入牌组。" },
      en: { cat: "Relic", title: "Lead Paperweight", desc: "Ancient relic: on pickup, choose 1 of 2 colorless cards to add to your deck." } },
    "LetterOpener": { type: "game",
      zh: { cat: "遗物", title: "开信刀（Letter Opener）", desc: "罕见遗物：单回合每打出 3 张技能牌，对全体敌人造成 5 点伤害。" },
      en: { cat: "Relic", title: "Letter Opener", desc: "Uncommon relic: every 3 Skills played in a turn deals 5 damage to ALL enemies." } },
    "EnergyPotion": { type: "game",
      zh: { cat: "药水", title: "能量药水（Energy Potion）", desc: "普通药水：本回合立刻获得 2 点能量。", tactic: "战术要点：留给精英或 Boss 关键启动回合，能直接翻盘。" },
      en: { cat: "Potion", title: "Energy Potion", desc: "Common potion: gain 2 Energy this turn.", tactic: "Tactic: Hold for Elite/Boss setup turns to unlock high-cost Powers or lethal." } },
    "LuckyTonic": { type: "game",
      zh: { cat: "药水", title: "幸运补剂（Lucky Tonic）", desc: "稀有药水：获得 1 层缓冲（阻止下一次受到的生命值损失），适合留给精英与 Boss。" },
      en: { cat: "Potion", title: "Lucky Tonic", desc: "Rare potion: gain 1 Buffer (prevents the next HP loss), best held for Elites and Bosses." } },
    "Strength": { type: "game",
      zh: { cat: "战斗状态", title: "力量（Strength）", desc: "每层使所有攻击牌的每次命中额外增加 1 点伤害（多段攻击按段数翻倍收益）。" },
      en: { cat: "Combat Power", title: "Strength", desc: "Increases attack damage by 1 per stack on every hit (scales multiplicatively with multi-hits)." } },
    "CEREMONIAL_BEAST_BOSS": { type: "game",
      zh: { cat: "第一幕 Boss", title: "仪式兽（Ceremonial Beast）", desc: "第一幕密林的三大 Boss 之一，高血量与持续压迫考验攻防转换。" },
      en: { cat: "Act 1 Boss", title: "Ceremonial Beast", desc: "One of Act 1 Overgrowth's three Boss encounters, testing sustained block and damage pacing." } },
    "THE_INSATIABLE_BOSS": { type: "game",
      zh: { cat: "二幕 Boss", title: "无厌沙虫（The Insatiable）", desc: "第二幕巢穴 Boss（320+ 血）：通过「液化地面」施加沙坑倒计时并洗入 6 张狂乱逃离，倒计时归零直接秒杀。" },
      en: { cat: "Act 2 Boss", title: "The Insatiable", desc: "Act 2 Hive Boss (320+ HP): applies Sandpit countdown and shuffles 6 Frantic Escapes; hitting 0 force-kills." } },
    "KAISER_CRAB_BOSS": { type: "game",
      zh: { cat: "二幕 Boss", title: "帝皇蟹（Kaiser Crab）", desc: "第二幕巢穴双钳 Boss（左右钳合计 400+ 血）：带后方攻击与蟹之怒，先杀一只另一只会立刻大幅叠力量与 99 格挡。" },
      en: { cat: "Act 2 Boss", title: "Kaiser Crab", desc: "Act 2 Hive twin-arm Boss (400+ combined HP) featuring Back Attack and Crab Rage (+6 Str & 99 Block when one arm dies)." } },
    "KNOWLEDGE_DEMON_BOSS": { type: "game",
      zh: { cat: "二幕 Boss", title: "知识恶魔（Knowledge Demon）", desc: "第二幕巢穴 Boss（379+ 血），高压输出与负面抉择考验成型卡组的持续成长能力。" },
      en: { cat: "Act 2 Boss", title: "Knowledge Demon", desc: "Act 2 Hive Boss (379+ HP) demanding real mid-game scaling and upgrades." } },
    "AEONGLASS_BOSS": { type: "game",
      zh: { cat: "三幕 Boss", title: "永世沙漏（Aeonglass）", desc: "第三幕荣耀终极 Boss 之一：超高血量与持续压迫，极其考验后期精简卡组与多回合成长爆发。" },
      en: { cat: "Act 3 Boss", title: "Aeonglass", desc: "Act 3 Glory final Boss with massive HP and relentless late-game scaling pressure." } },
    "TEST_SUBJECT_BOSS": { type: "game",
      zh: { cat: "三幕 Boss", title: "实验体（Test Subject）", desc: "第三幕荣耀多阶段 Boss：带「适者生存」多阶段复活机制，必须具备稳定续航与高爆发才能打穿。" },
      en: { cat: "Act 3 Boss", title: "Test Subject", desc: "Multi-phase Act 3 Glory final Boss featuring Adaptable revival phases requiring sustained scaling." } },
    "QUEEN_BOSS": { type: "game",
      zh: { cat: "三幕 Boss", title: "女王（Queen）", desc: "第三幕荣耀终极 Boss 之一：高额伤害与护卫联动，是 It-04 之后三幕攻坚的头号拦路虎之一。" },
      en: { cat: "Act 3 Boss", title: "Queen", desc: "Act 3 Glory final Boss combining heavy bursts and minion coordination." } },
    "OVICOPTER_NORMAL": { type: "game",
      zh: { cat: "二幕敌人", title: "直飞产卵虫（Ovicopter）", desc: "第二幕巢穴召唤型普通怪：会不断产卵召唤新敌人（也是 It-01 抓出 Rust 终局意图崩溃的功臣）。" },
      en: { cat: "Act 2 Enemy", title: "Ovicopter", desc: "Act 2 Hive summoning enemy that spawns adds mid-fight (exposed our Iteration 1 bridge terminal-intent bug)." } },
    "CUBEX_CONSTRUCT_NORMAL": { type: "game",
      zh: { cat: "一幕敌人", title: "方柱构装体（Cubex Construct）", desc: "第一幕密林普通怪：周期蓄力后爆发高伤，需提前规划护甲或抢杀。" },
      en: { cat: "Act 1 Enemy", title: "Cubex Construct", desc: "Act 1 Overgrowth enemy that cycles charge-up turns into heavy bursts." } },
    "BOWLBUGS_NORMAL": { type: "game",
      zh: { cat: "二幕敌人", title: "盛碗虫群（Bowlbug Swarm）", desc: "第二幕巢穴多怪普通遭遇：高频率联合攻击，是 Stage 6 进二幕后最常阵亡的拦截点之一。" },
      en: { cat: "Act 2 Enemy", title: "Bowlbug Swarm", desc: "Multi-enemy Act 2 Hive hallway fight that punishes under-upgraded Act 1 decks." } },
    "ENTOMANCER_ELITE": { type: "game",
      zh: { cat: "二幕精英", title: "蜂群术士（Entomancer）", desc: "第二幕巢穴精英战，高伤害与召唤压迫极大。" },
      en: { cat: "Act 2 Elite", title: "Entomancer", desc: "Act 2 Hive Elite encounter with heavy scaling and swarm pressure." } },
    "PHROG_PARASITE_ELITE": { type: "game",
      zh: { cat: "一幕精英", title: "异蛙寄生虫（Phrog Parasite）", desc: "第一幕密林精英怪，测试前中期爆发与持续格挡能力。" },
      en: { cat: "Act 1 Elite", title: "Phrog Parasite", desc: "Act 1 Overgrowth Elite encounter testing frontloaded damage and sustain." } },
    "BYGONE_EFFIGY_ELITE": { type: "game",
      zh: { cat: "一幕精英", title: "旧日雕像（Bygone Effigy）", desc: "第一幕密林精英怪，拥有强力蓄力攻击，适合留药或爆发速杀。" },
      en: { cat: "Act 1 Elite", title: "Bygone Effigy", desc: "Act 1 Overgrowth Elite encounter with heavy strikes rewarding burst damage." } },
    "Sandpit": { type: "game",
      zh: { cat: "二幕 Boss 机制", title: "沙坑（Sandpit）", desc: "二幕巢穴 Boss「无厌沙虫」通过「液化地面」施加的专属倒计时：每到敌方回合开始就 −1；归零时无视一切保命效果直接强制斩杀玩家！", tactic: "战术要点：必须打出洗进牌库的「狂乱逃离」把倒计时 +1，或在归零前击杀无厌沙虫。" },
      en: { cat: "Act 2 Boss Mechanic", title: "Sandpit", desc: "The Insatiable's countdown buff: ticks down by 1 every enemy turn; at 0 it force-kills the player (bypassing death prevention).", tactic: "Tactic: Play Frantic Escape to raise the counter by +1, or burst the Boss before countdown hits 0." } },
    "FranticEscape": { type: "game", cardType: "Status", cost: 1,
      zh: { stats: "初始 1 费", cat: "Boss 状态牌", title: "狂乱逃离（Frantic Escape）", desc: "「无厌沙虫」洗进牌库的 6 张状态牌（初始 1 费）：打出后让「沙坑」倒计时 +1，同时本场战斗中每打一次费用再 +1。", tactic: "战术要点：普通状态牌往往不打，但这张不打会直接暴毙——AI 若不认识它就会误判为废牌！" },
      en: { stats: "Starts at 1 energy", cat: "Boss Status Card", title: "Frantic Escape", desc: "Status card (starts at 1 cost, +1 cost each play) shuffled in by The Insatiable; playing it raises Sandpit's countdown by +1.", tactic: "Tactic: Unlike normal status cards, skipping Frantic Escape means instant death when Sandpit hits 0." } },
    "CrabRage": { type: "game",
      zh: { cat: "二幕 Boss 机制", title: "蟹之怒（Crab Rage）", desc: "二幕 Boss「帝皇蟹」左右双钳共同持有的机制：任一蟹钳被击杀时，存活的另一只立刻获得 +6 力量与 99 点格挡！", tactic: "战术要点：切忌只盯着一只钳子盲目击杀后毫无防备；要留足爆发或控双钳血线。" },
      en: { cat: "Act 2 Boss Mechanic", title: "Crab Rage", desc: "Held by both Kaiser Crab arms (Crusher & Rocket): when one arm dies, the surviving arm instantly gains +6 Strength and 99 Block.", tactic: "Tactic: Plan around the 99-Block +6 Strength spike before killing the first arm." } },
    "BackAttack": { type: "game",
      zh: { cat: "二幕 Boss 机制", title: "后方攻击（BackAttack Left / Right）", desc: "「帝皇蟹」左钳与右钳配合「遭到包围（Surrounded）」使用的夹击标记：背对你的一侧攻击会造成额外伤害。", tactic: "战术要点：打哪一侧就会转向面对那一侧——面对高额意图时必须先出攻击牌转身挡住背刺。" },
      en: { cat: "Act 2 Boss Mechanic", title: "Back Attack Left / Right", desc: "Paired with Surrounded on Kaiser Crab's Crusher (left) and Rocket (right): whichever arm is behind you deals bonus back-attack damage.", tactic: "Tactic: Attacking an arm turns you to face it — face the heavier incoming attack before ending turn." } },
    "Reattach": { type: "game",
      zh: { cat: "二幕机制", title: "接续（Reattach）", desc: "残杀千足虫（Decimillipede）各节持有的 25 点复活机制：单节被打死后不会退场，变为不可选中并在下一动回血 25 复活；只有全部虫节同时死亡才算胜利。", tactic: "战术要点：需要修血/AOE 同步收割，否则反复复活会拖垮血量。" },
      en: { cat: "Act 2 Mechanic", title: "Reattach", desc: "Decimillipede segment revive (25): a killed segment becomes untargetable and heals 25 HP unless every other segment dies too.", tactic: "Tactic: Spread damage or use AoE to finish segments together instead of looping single kills." } },
    "WitheringPresence": { type: "game",
      zh: { cat: "三幕 Boss 机制", title: "凋萎存在（Withering Presence）", desc: "三幕荣耀 Boss「永世沙漏（Aeonglass）」的 6 牌计数器：玩家每打 1 张牌计数 −1，归零时往手牌塞入 1 张「凋萎（Wither）」状态牌并重置为 6。", tactic: "战术要点：类似时间吞噬者机制，优先打高价值大牌，少用低质量 0/1 费牌空刷计数。" },
      en: { cat: "Act 3 Boss Mechanic", title: "Withering Presence", desc: "Aeonglass's 6-card counter: every card you play decrements it; at 0 it adds a Wither status card to your hand and resets to 6.", tactic: "Tactic: Favor high-impact plays over low-value spam to avoid clogging hand with Wither." } },
    "Adaptable": { type: "game",
      zh: { cat: "三幕 Boss 机制", title: "适者生存（Adaptable）", desc: "三幕 Boss「实验体（Test Subject）」的三阶段复活机制：前两次被击杀时会进入不可选中的复活态并切入更强形态（终态失去适者生存并获得宿敌）。", tactic: "战术要点：打死第一条命别把药水和一次性爆发交空，后面还有两条更猛的命！" },
      en: { cat: "Act 3 Boss Mechanic", title: "Adaptable", desc: "Test Subject's 3-form revive: dying triggers an untargetable respawn into its next stronger form (final form replaces Adaptable with Nemesis).", tactic: "Tactic: Pace potions and Exhaust bursts across all three phases instead of blowing everything on Form 1." } },
    "Plating": { type: "game",
      zh: { cat: "通用状态", title: "覆甲（Plating）", desc: "回合结束时获得等同于层数的格挡，下一回合开始时层数 −1。铁甲战士可由「岩石铠甲」/「钢铁之心」获得，二三幕重甲怪也自带高额覆甲。", tactic: "战术要点：面对高覆甲怪应优先挂易伤或等层数衰减，玩家自身的覆甲则是极强的持续减伤。" },
      en: { cat: "Combat Power", title: "Plating", desc: "Grants Block equal to stacks at end of turn, then loses 1 stack next turn. Gained by Ironclad (e.g. Stone Armor / Heart of Iron) and armored Act 2/3 enemies.", tactic: "Tactic: Respect enemy end-of-turn Plating when planning lethal; high player Plating stabilizes multi-turn fights." } },
    "Inferno": { type: "game", kind: "card", cardType: "Power", cost: 1, rarity: "Uncommon",
      zh: { cat: "红卡核心能力", title: "狱火（Inferno）", desc: "每回合开始时失去 1 点生命。在你的回合内，每次失去生命时对所有敌人造成 6 点伤害。", upgrade: "每次群体伤害 6 → 9", tactic: "战术要点：配合放血/祭品等自残牌可打出成吨群体伤害，但低血量时要注意自伤斩杀线。" },
      en: { cat: "Ironclad Power", title: "Inferno", desc: "Lose 1 HP at turn start. Whenever you lose HP on your turn, deal 6 damage to all enemies.", upgrade: "Area damage per trigger 6 → 9", tactic: "Tactic: Synergizes explosively with self-damage cards (Offering/Bloodletting), but watch low-HP self-lethal." } },
    "CrimsonMantle": { type: "game", cardType: "Power", cost: 1, rarity: "Rare",
      zh: { cat: "红卡核心能力", title: "绯红披风（Crimson Mantle）", desc: "每回合开始时，失去 1 点生命，获得 7 点格挡。", upgrade: "每回合格挡 7 → 10", tactic: "战术要点：卖 1 点血换稳定格挡，配合「狱火」或「燃烧之血」回复收益极高。" },
      en: { cat: "Ironclad Power", title: "Crimson Mantle", desc: "At turn start, lose 1 HP and gain 7 Block.", upgrade: "Block per turn 7 → 10", tactic: "Tactic: Pairs naturally with Inferno triggers and Burning Blood sustain in long Boss fights." } },
    "Cruelty": { type: "game", cardType: "Power", cost: 1, rarity: "Uncommon",
      zh: { cat: "红卡核心能力", title: "残酷（Cruelty）", desc: "你的攻击对易伤目标的伤害加成额外提高 25 个百分点。", upgrade: "易伤增幅 25% → 50%", tactic: "战术要点：开出后，挂易伤（痛击/上勾拳）的优先级比平时高得多。" },
      en: { cat: "Ironclad Power", title: "Cruelty", desc: "Increase the Vulnerable damage bonus for your attacks by 25 percentage points.", upgrade: "Vulnerable bonus 25% → 50%", tactic: "Tactic: Once Cruelty is active, keeping Vulnerable applied becomes top priority." } },
    "Inferno+": { type: "game", cardType: "Power", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "狱火+（Inferno+）", desc: "每回合开始时失去 1 点生命。在你的回合内，每次失去生命时对所有敌人造成 9 点伤害。" },
      en: { cat: "Card", title: "Inferno+", desc: "Lose 1 HP at turn start. Whenever you lose HP on your turn, deal 9 damage to all enemies." } },
    "Taunt+": { type: "game", cardType: "Skill", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "挑衅+（Taunt+）", desc: "获得 7 点格挡，施加 2 层易伤。" },
      en: { cat: "Card", title: "Taunt+", desc: "Gain 7 Block. Apply 2 Vulnerable." } },
    "BodySlam": { type: "game", cardType: "Attack", cost: 1, rarity: "Common",
      zh: { cat: "卡牌", title: "全身撞击（Body Slam）", desc: "造成等同于当前格挡值的伤害。", upgrade: "费用 1 → 0" },
      en: { cat: "Card", title: "Body Slam", desc: "Deal damage equal to your Block.", upgrade: "Cost 1 → 0" } },
    "Rampage": { type: "game", cardType: "Attack", cost: 1, rarity: "Uncommon",
      zh: { cat: "卡牌", title: "暴走（Rampage）", desc: "造成 10 点伤害。本场战斗中，每次打出此牌后，其伤害增加 5 点。", upgrade: "每次打出后增加的伤害 5 → 10" },
      en: { cat: "Card", title: "Rampage", desc: "Deal 10 damage. Increase this card’s damage by 5 for the rest of combat each time it is played.", upgrade: "Damage added per play 5 → 10" } },
    "Whirlwind": { type: "game", cardType: "Attack", cost: "X", rarity: "Uncommon",
      zh: { cat: "卡牌", title: "旋风斩（Whirlwind）", desc: "消耗剩余能量。每消耗 1 点，对所有敌人造成一次 5 点伤害。", upgrade: "每次伤害 5 → 8" },
      en: { cat: "Card", title: "Whirlwind", desc: "Spend all remaining Energy. Deal 5 damage to all enemies once per Energy spent.", upgrade: "Damage per hit 5 → 8" } },
    "Slimed": { type: "game", cardType: "Status", cost: 1,
      zh: { cat: "状态牌", title: "黏液（Slimed）", desc: "抽 1 张牌。消耗。" },
      en: { cat: "Status Card", title: "Slimed", desc: "Draw 1 card. Exhaust." } },
    "Dazed": { type: "game", cardType: "Status", cost: null,
      zh: { cat: "状态牌", title: "晕眩（Dazed）", desc: "不可打出（Unplayable）且虚无（Ethereal）的状态牌，回合结束自动消耗。" },
      en: { cat: "Status Card", title: "Dazed", desc: "Unplayable, Ethereal Status card that clogs hand size until auto-exhausting at end of turn." } },
    "Shrinker Beetle": { type: "game",
      zh: { cat: "敌人", title: "缩小甲虫（Shrinker Beetle）", desc: "第一幕 Overgrowth 怪物，会施加 Shrink 减伤；密林爬虫战里必须优先集火秒杀。" },
      en: { cat: "Enemy", title: "Shrinker Beetle", desc: "Act 1 Overgrowth enemy that inflicts Shrink (-30% attack dmg); top focus-fire priority." } },
    "Cubex Construct": { type: "game",
      zh: { cat: "敌人", title: "方柱构装体（Cubex Construct）", desc: "第一幕密林普通怪，拖久威胁极大；Stage 1 手写 REINFORCE 的固定体检场景。" },
      en: { cat: "Enemy", title: "Cubex Construct", desc: "Act 1 normal enemy that punishes slow play; used as Stage 1's REINFORCE sanity benchmark." } },
    "OVERGROWTH_CRAWLERS": { type: "game",
      zh: { cat: "遭遇", title: "密林爬虫（Overgrowth Crawlers）", desc: "Shrinker Beetle + Fuzzy Wurm Crawler 双怪战；随机 0% / 启发式 0%，PPO 拿到 100%。" },
      en: { cat: "Encounter", title: "Overgrowth Crawlers", desc: "Hard duo fight (Shrinker Beetle + Fuzzy Wurm Crawler). Random 0%, Heuristic 0%, PPO 100%." } },
    "THE_KIN_BOSS": { type: "game",
      zh: { cat: "第一幕 Boss", title: "同族小队（The Kin）", desc: "190 血主怪同族神官 + 两只 ~59 血同族信徒的三怪 Boss 战，极度考验第 1–2 回合爆发减员。" },
      en: { cat: "Act 1 Boss", title: "The Kin", desc: "3-enemy Act 1 Boss (190-HP Kin Priest + two ~59-HP Followers) testing burst and potion timing." } },
    "BYRDONIS_ELITE": { type: "game",
      zh: { cat: "未见精英", title: "多尼斯异鸟（Byrdonis）", desc: "训练期间从未见过的第一幕精英；Stage 2 PPO 靠通用特征泛化拿到 93%–98% 胜率。" },
      en: { cat: "Unseen Elite", title: "Byrdonis (Held-out Elite)", desc: "Act 1 Elite excluded from training; Stage 2 PPO generalizes zero-shot to 93%–98% win rate." } },
    "VANTOM_BOSS": { type: "game",
      zh: { cat: "未见 Boss", title: "墨影幻灵（Vantom）", desc: "训练期间从未见过的第一幕 Boss；Stage 2 PPO 零样本拿到 68%–75% 胜率（启发式 56.7%）。" },
      en: { cat: "Unseen Boss", title: "Vantom (Held-out Boss)", desc: "Act 1 Boss excluded from training; Stage 2 PPO achieves 68%–75% zero-shot vs 56.7% Heuristic." } },
  };
  // Crisp inline SVG category logos inspired by Slay the Spire icons
  const KIND_SVG = {
    card: `<svg class="kind-icon" viewBox="0 0 16 16" fill="none" aria-hidden="true"><rect x="3" y="1.5" width="10" height="13" rx="1.8" stroke="currentColor" stroke-width="1.5" fill="currentColor" fill-opacity="0.14"/><path d="M5.6 10.4L10.4 5.6M8.2 5.4H10.6V7.8" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
    relic: `<svg class="kind-icon" viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="8" cy="3" r="1.4" stroke="currentColor" stroke-width="1.3"/><path d="M8 4.4L13 8.8L8 14.2L3 8.8L8 4.4Z" stroke="currentColor" stroke-width="1.5" fill="currentColor" fill-opacity="0.16" stroke-linejoin="round"/><circle cx="8" cy="9.1" r="1.3" fill="currentColor"/></svg>`,
    potion: `<svg class="kind-icon" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M6.2 2H9.8M6.8 2V5.1L3.7 10.6C3.1 11.7 3.9 13.5 5.2 13.5H10.8C12.1 13.5 12.9 11.7 12.3 10.6L9.2 5.1V2" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/><path d="M4.8 9.8H11.2L12 11.3C12.2 12 11.7 13 10.8 13H5.2C4.3 13 3.8 12 4 11.3L4.8 9.8Z" fill="currentColor" fill-opacity="0.35"/></svg>`,
    boss: `<svg class="kind-icon" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M3.2 3.2L5 5.4C5.8 4.9 6.8 4.6 8 4.6C9.2 4.6 10.2 4.9 11 5.4L12.8 3.2L12.6 6.8C13.2 7.6 13.5 8.5 13.5 9.4C13.5 11.8 11.2 13.6 8 13.6C4.8 13.6 2.5 11.8 2.5 9.4C2.5 8.5 2.8 7.6 3.4 6.8L3.2 3.2Z" stroke="currentColor" stroke-width="1.4" fill="currentColor" fill-opacity="0.14" stroke-linejoin="round"/><circle cx="6.2" cy="9.2" r="1.05" fill="currentColor"/><circle cx="9.8" cy="9.2" r="1.05" fill="currentColor"/><path d="M6.6 11.7H9.4" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/></svg>`,
    power: `<svg class="kind-icon" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M8 1.8L13.2 4.8V11.2L8 14.2L2.8 11.2V4.8L8 1.8Z" stroke="currentColor" stroke-width="1.4" fill="currentColor" fill-opacity="0.14" stroke-linejoin="round"/><path d="M8.6 4.7L5.9 8.5H8.2L7.4 11.5L10.2 7.6H7.9L8.6 4.7Z" fill="currentColor"/></svg>`,
    rl: `<svg class="kind-icon" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M2.2 12.2L5.6 8.5L8.6 10.2L13.5 4.2" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/><circle cx="13.5" cy="4.2" r="1.4" fill="currentColor"/><circle cx="5.6" cy="8.5" r="1.2" fill="currentColor"/></svg>`,
  };

  const ENGINE_KEYS = new Set(["Status::Decision", "card_preview"]);

  function getTermKind(key, raw) {
    if (!raw) return "power";
    if (raw.kind) return raw.kind;
    if (raw.type === "rl") return "rl";
    const cat = (raw.zh && raw.zh.cat) || "";
    if (cat.includes("遗物")) return "relic";
    if (cat.includes("药水")) return "potion";
    if (cat.includes("牌") || cat.includes("红卡")) return "card";
    if (cat.includes("Boss") || cat.includes("精英") || cat.includes("敌人") || cat.includes("遭遇") || cat.includes("二幕机制")) return "boss";
    return "power";
  }

  function isGameEntityPill(key, raw) {
    return Boolean(raw && raw.type === "game" && !ENGINE_KEYS.has(key));
  }

  function getPillLabel(key, raw, lang) {
    const entry = raw[lang] || raw.zh;
    if (lang === "en") return entry.title.replace(/\s*\([^)]*\)\s*/g, "").trim();
    // In Chinese mode, show pure Chinese name on the pill (bilingual stays in the hover tooltip!)
    const t = entry.title;
    const zhParen = t.match(/（([^）]+)）/);
    if (/^[\u4e00-\u9fff]/.test(t)) return t.split("（")[0].trim();
    if (zhParen && /[\u4e00-\u9fff]/.test(zhParen[1])) return zhParen[1].trim();
    return t.split("（")[0].trim();
  }

  // Expose the same catalog to the offline exporter.
  if (typeof document === "undefined") {
    module.exports = Object.entries(entries).map(([key, raw]) => [key, getTermKind(key, raw)]);
    return;
  }

  const local = window.STSLocal || {};
  // Register private relics before dynamic tables choose their fallback labels.
  for (const [key, item] of Object.entries(local)) {
    if (item.kind !== "relic" || Object.hasOwn(entries, key)) continue;
    entries[key] = {
      type: "game", kind: "relic",
      zh: { cat: "遗物", title: item.zh.name, desc: item.zh.effect },
      en: { cat: "Relic", title: item.en.name, desc: item.en.effect }
    };
  }
  const tip = document.createElement("aside");
  tip.id = "sts-ref-tip";
  tip.setAttribute("role", "tooltip");
  tip.hidden = true;
  document.body.append(tip);
  let active;

  function language(el) {
    const lang = el.closest("[data-lang], [lang]")?.dataset.lang ||
      el.closest("[lang]")?.lang || "en";
    return lang.startsWith("zh") ? "zh" : "en";
  }

  function thumbnail(key) {
    const src = local[key]?.image;
    return src ? `<img class="sts-thumb" alt="" src="${src}">` : "";
  }

  function label(key, lang) {
    return local[key]?.[lang]?.name || getPillLabel(key, entries[key], lang);
  }

  function hide() {
    active?.removeAttribute("aria-describedby");
    active = null;
    tip.hidden = true;
  }

  const zhLabels = {
    Attack: "攻击牌", Skill: "技能牌", Power: "能力牌", Status: "状态牌",
    Basic: "基础", Common: "普通", Uncommon: "罕见", Rare: "稀有", Ancient: "古神", Token: "衍生"
  };

  function show(el) {
    hide();
    active = el;
    const key = el.dataset.sts;
    const lang = language(el);
    const { cardType, cost, rarity } = entries[key];
    const entry = entries[key][lang];
    const zh = lang === "zh";
    const game = local[key]?.[lang];
    tip.dataset.kind = el.dataset.kind;
    tip.innerHTML = thumbnail(key) || KIND_SVG[el.dataset.kind];
    function line(tag, text) {
      const node = document.createElement(tag);
      node.textContent = text;
      tip.append(node);
    }
    if (cardType) {
      const labels = [cardType, rarity].filter(Boolean).map(v => zh ? zhLabels[v] : v);
      if (key.endsWith("+")) labels.push(zh ? "已升级" : "Upgraded");
      line("small", labels.join(" · "));
      const price = cost === null ? (zh ? "不可打出" : "Unplayable")
        : zh ? cost + " 费" : "Cost " + cost;
      line("b", price);
    } else if (el.dataset.kind === "relic") {
      line("small", zh ? "遗物" : "Relic");
    } else {
      line("small", entry.cat);
    }
    line("strong", entry.title);
    line("p", cardType ? entry.desc : game?.effect || entry.desc);
    if (entry.upgrade) {
      const row = document.createElement("div");
      row.className = "sts-upgrade";
      const label = document.createElement("span");
      label.textContent = zh ? "升级后" : "Upgrade";
      row.append(label, entry.upgrade);
      tip.append(row);
    }
    if (game?.effect && entry.stats) line("div", entry.stats);
    if (game?.moves?.length) line("div", (lang === "zh" ? "招式 · " : "Moves · ") + game.moves.join(" / "));
    if (entry.tactic) line("footer", entry.tactic);
    tip.hidden = false;
    el.setAttribute("aria-describedby", tip.id);
    const r = el.getBoundingClientRect();
    const x = r.left + (r.width - tip.offsetWidth) / 2;
    const above = r.top - tip.offsetHeight - 9;
    const y = above >= 8 ? above : r.bottom + 9;
    tip.style.left = Math.max(8, Math.min(x, innerWidth - tip.offsetWidth - 8)) + "px";
    tip.style.top = Math.max(8, Math.min(y, innerHeight - tip.offsetHeight - 8)) + "px";
  }

  function decorate(el) {
    const key = el.dataset.sts;
    if (el.closest(".hover-hint") || el.hasAttribute("data-keep-label")) return;
    el.classList.add("game-pill");
    el.innerHTML = KIND_SVG[el.dataset.kind] + '<span class="pill-lbl"></span>';
    el.lastChild.textContent = label(key, language(el));
  }

  function bind(el, key) {
    if (!Object.hasOwn(entries, key)) return;
    el.dataset.sts = key;
    el.dataset.kind = getTermKind(key, entries[key]);
    el.tabIndex = 0;
    decorate(el);
    el.addEventListener("mouseenter", () => show(el));
    el.addEventListener("focus", () => show(el));
    el.addEventListener("mouseleave", hide);
    el.addEventListener("blur", hide);
    el.addEventListener("click", () => show(el));
  }

  function mount(root = document) {
    root.querySelectorAll("[data-sts]").forEach(el => {
      if (!el.hasAttribute("data-kind")) bind(el, el.dataset.sts);
    });
  }

  function refresh() {
    hide();
    document.querySelectorAll("[data-sts][data-kind]").forEach(decorate);
  }

  document.addEventListener("click", e => { if (!active?.contains(e.target)) hide(); }, true);
  document.addEventListener("keydown", e => {
    if (active && e.key === "Escape") {
      e.preventDefault(); // Keep a focused search input from clearing and rebuilding the grid.
      hide();
    }
  });
  window.addEventListener("resize", hide);
  window.addEventListener("scroll", e => { if (e.target !== tip) hide(); }, true);
  window.STSRefs = { entries, KIND_SVG, getTermKind, isGameEntityPill, bind, mount, refresh, thumbnail, label };
  mount();
})();
