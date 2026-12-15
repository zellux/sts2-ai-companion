using STS2Companion.Core.Protocol;

namespace STS2Companion.Core.Encoding;

public sealed class EncodedObservation
{
    public required float[] GlobalFeats { get; init; }       // [global_dim]
    public required float[] EnemyFeats { get; init; }        // [max_enemies * enemy_dim]
    public required bool[] EnemyMask { get; init; }          // [max_enemies]
    public required long[] HandCardIds { get; init; }        // [max_hand]
    public required float[] HandFeats { get; init; }         // [max_hand * hand_feat_dim]
    public required bool[] HandMask { get; init; }           // [max_hand]
    public required float[] PileCounts { get; init; }        // [3 * num_cards]
    public required long[] RelicIds { get; init; }           // [max_relics]
    public required long[] PotionIds { get; init; }          // [max_potions]
    public required long[] ActionCardIds { get; init; }      // [max_actions]
    public required long[] ActionPotionIds { get; init; }    // [max_actions]
    public required float[] ActionFeats { get; init; }       // [max_actions * action_feat_dim]
    public required bool[] ActionMask { get; init; }         // [max_actions]
}

/// <summary>
/// Deterministic C# mirror of python/sts2_rl/stage2/encoder.py.
/// Preserves exact IEEE-754 double intermediate arithmetic -> float32 storage for bit-level parity.
/// </summary>
public sealed class Stage2Encoder
{
    public Stage2Protocol Protocol { get; }

    public int NumCards { get; }
    public int NumRelics { get; }
    public int NumPotions { get; }
    public int NumPowers { get; }
    public int NumIntents { get; }
    public int NumCardTypes { get; }
    public int NumTargetTypes { get; }
    public int NumPrompts { get; }
    public int NumKeywords { get; }

    public int MaxEnemies => Protocol.MaxEnemies;
    public int MaxHand => Protocol.MaxHand;
    public int MaxRelics => Protocol.MaxRelics;
    public int MaxPotions => Protocol.MaxPotions;
    public int MaxActions => Protocol.MaxActions;

    public int GlobalDim { get; }
    public int EnemyDim { get; }
    public int HandFeatDim { get; }
    public int ActionFeatDim { get; }

    public Stage2Encoder(Stage2Protocol protocol)
    {
        Protocol = protocol;
        NumCards = protocol.CardToIdx.Count;
        NumRelics = protocol.RelicToIdx.Count;
        NumPotions = protocol.PotionToIdx.Count;
        NumPowers = protocol.PowerToIdx.Count;
        NumIntents = protocol.IntentToIdx.Count;
        NumCardTypes = protocol.CardTypeToIdx.Count;
        NumTargetTypes = protocol.TargetTypeToIdx.Count;
        NumPrompts = protocol.PromptTextToIdx.Count;
        NumKeywords = protocol.KeywordToIdx.Count;

        GlobalDim = 18 + NumPowers + 4 + NumPrompts;
        EnemyDim = 8 + NumIntents + NumPowers;
        HandFeatDim = 13 + NumCardTypes + NumTargetTypes + NumKeywords;
        ActionFeatDim = 5 + 8 + 9 + 4 + NumCardTypes + NumTargetTypes + NumKeywords + 12;
    }

    private static Dictionary<string, int> BuildPowersMap(List<PowerEntry>? powers)
    {
        var map = new Dictionary<string, int>(StringComparer.Ordinal);
        if (powers is null) return map;
        foreach (var p in powers)
        {
            map[p.Name] = map.TryGetValue(p.Name, out var prev) ? prev + p.Amount : p.Amount;
        }
        return map;
    }

    private static (int dmgSum, int hitsSum, int total) EnemyIncomingAttack(EnemyDto enemy)
    {
        if (enemy.Hp <= 0 || enemy.Intents is null)
            return (0, 0, 0);
        int dmgSum = 0, hitsSum = 0, total = 0;
        foreach (var intent in enemy.Intents)
        {
            if (intent.Attack is { Length: >= 2 })
            {
                int dmg = intent.Attack[0];
                int hits = intent.Attack[1];
                dmgSum += dmg;
                hitsSum += hits;
                total += dmg * hits;
            }
        }
        return (dmgSum, hitsSum, total);
    }

    private void FillPowers(float[] buffer, int offset, Dictionary<string, int> powers)
    {
        double scale = Protocol.PowerScale;
        var pMap = Protocol.PowerToIdx;
        foreach (var kv in powers)
        {
            int idx = pMap.TryGetValue(kv.Key, out var found) ? found : 0;
            buffer[offset + idx] = (float)(buffer[offset + idx] + ((double)kv.Value / scale));
        }
        for (int i = 0; i < NumPowers; i++)
        {
            float v = buffer[offset + i];
            if (v < -5.0f) buffer[offset + i] = -5.0f;
            else if (v > 5.0f) buffer[offset + i] = 5.0f;
        }
    }

    private int FillCardMeta(float[] buffer, int offset, CardDto card, CardPreviewDto? preview)
    {
        var p = Protocol;
        double cost = Math.Max(0.0, (double)card.Cost);
        buffer[offset + 0] = (float)Math.Min(2.0, cost / p.EnergyScale);
        buffer[offset + 1] = card.IsXCost ? 1.0f : 0.0f;
        buffer[offset + 2] = card.Upgraded > 0 ? 1.0f : 0.0f;
        buffer[offset + 3] = card.GainsBlock ? 1.0f : 0.0f;
        buffer[offset + 4] = (float)((double)(preview?.Damage ?? 0) / p.DamageScale);
        buffer[offset + 5] = (float)((double)(preview?.Block ?? 0) / p.BlockScale);
        buffer[offset + 6] = (float)((double)(preview?.Cards ?? 0) / 5.0);
        buffer[offset + 7] = (float)((double)(preview?.Energy ?? 0) / p.EnergyScale);
        buffer[offset + 8] = (float)((double)(preview?.Repeat ?? 1) / p.HitsScale);
        buffer[offset + 9] = (float)((double)(preview?.HpLoss ?? 0) / 20.0);
        buffer[offset + 10] = (float)((double)(preview?.Vulnerable ?? 0) / 5.0);
        buffer[offset + 11] = (float)((double)(preview?.Weak ?? 0) / 5.0);
        buffer[offset + 12] = (float)((double)(preview?.Strength ?? 0) / 5.0);

        int off = offset + 13;
        int ctIdx = p.CardTypeToIdx.TryGetValue(card.CardType ?? "__UNKNOWN__", out var ct) ? ct : 0;
        buffer[off + ctIdx] = 1.0f;
        off += NumCardTypes;

        int ttIdx = p.TargetTypeToIdx.TryGetValue(card.TargetType ?? "__UNKNOWN__", out var tt) ? tt : 0;
        buffer[off + ttIdx] = 1.0f;
        off += NumTargetTypes;

        if (card.Keywords is not null)
        {
            foreach (var kw in card.Keywords)
            {
                if (p.KeywordToIdx.TryGetValue(kw, out var kIdx))
                    buffer[off + kIdx] = 1.0f;
            }
        }
        return off + NumKeywords;
    }

    public EncodedObservation Encode(CombatSnapshot state, bool validate = true)
    {
        if (validate)
            Protocol.Validate(state);

        var p = Protocol;
        var player = state.Player;
        var playerPowers = BuildPowersMap(player.Powers);

        var enemies = state.Enemies.OrderBy(e => e.Id).ToList();
        var enemyById = new Dictionary<int, (EnemyDto enemy, Dictionary<string, int> powers, int totalAtk)>();

        int totalIncoming = 0;
        int aliveCount = 0;
        foreach (var e in enemies)
        {
            var ep = BuildPowersMap(e.Powers);
            var (_, _, totAtk) = EnemyIncomingAttack(e);
            if (e.Hp > 0)
            {
                aliveCount++;
                totalIncoming += totAtk;
            }
            enemyById[e.Id] = (e, ep, totAtk);
        }

        int constrict = playerPowers.TryGetValue("Constrict", out var cAmt) ? cAmt : 0;
        int totalIncomingAll = totalIncoming + Math.Max(0, constrict);
        int playerBlock = player.Block;
        int unblockedIncoming = Math.Max(0, totalIncomingAll - playerBlock);

        // 1. Global features
        var globalFeats = new float[GlobalDim];
        double pHp = player.Hp;
        double pMaxHp = Math.Max(1.0, (double)player.MaxHp);
        double energy = state.Energy;
        double maxEnergy = state.MaxEnergy;
        var hand = state.Hand;
        var potions = state.Potions ?? [];
        string room = string.IsNullOrEmpty(state.Room) ? "Monster" : state.Room;

        globalFeats[0] = (float)((double)state.Round / p.RoundScale);
        globalFeats[1] = (float)(pHp / p.HpScale);
        globalFeats[2] = (float)(pMaxHp / p.HpScale);
        globalFeats[3] = (float)(pHp / pMaxHp);
        globalFeats[4] = (float)((double)playerBlock / p.BlockScale);
        globalFeats[5] = (float)(energy / p.EnergyScale);
        globalFeats[6] = (float)(maxEnergy / p.EnergyScale);
        globalFeats[7] = (float)((double)state.DrawCount / p.PileScale);
        globalFeats[8] = (float)((double)state.DiscardCount / p.PileScale);
        globalFeats[9] = (float)((double)state.ExhaustCount / p.PileScale);
        globalFeats[10] = (float)((double)hand.Count / 10.0);
        globalFeats[11] = (float)((double)aliveCount / (double)MaxEnemies);
        globalFeats[12] = (float)((double)potions.Count / (double)MaxPotions);
        globalFeats[13] = (float)((double)totalIncomingAll / p.DamageScale);
        globalFeats[14] = (float)((double)unblockedIncoming / p.DamageScale);
        globalFeats[15] = room == "Monster" ? 1.0f : 0.0f;
        globalFeats[16] = room == "Elite" ? 1.0f : 0.0f;
        globalFeats[17] = room == "Boss" ? 1.0f : 0.0f;

        int gOff = 18;
        FillPowers(globalFeats, gOff, playerPowers);
        gOff += NumPowers;

        var dec = state.Decision;
        if (dec is not null)
        {
            globalFeats[gOff + 0] = 1.0f;
            globalFeats[gOff + 1] = (float)((double)dec.Min / 5.0);
            globalFeats[gOff + 2] = (float)((double)dec.Max / 5.0);
            globalFeats[gOff + 3] = (float)((double)dec.PickedCount / 5.0);
            int ptIdx = p.PromptTextToIdx.TryGetValue(dec.PromptText ?? "__NONE__", out var pt) ? pt : 0;
            globalFeats[gOff + 4 + ptIdx] = 1.0f;
        }
        else
        {
            globalFeats[gOff + 4 + 0] = 1.0f;
        }

        // 2. Enemies set
        var enemyFeats = new float[MaxEnemies * EnemyDim];
        var enemyMask = new bool[MaxEnemies];
        int enemyLimit = Math.Min(enemies.Count, MaxEnemies);
        for (int slotI = 0; slotI < enemyLimit; slotI++)
        {
            var e = enemies[slotI];
            double eHp = e.Hp;
            double eMax = Math.Max(1.0, (double)e.MaxHp);
            bool alive = eHp > 0;
            enemyMask[slotI] = alive;
            int rowOff = slotI * EnemyDim;
            var (dmgHit, hits, totAtk) = EnemyIncomingAttack(e);

            enemyFeats[rowOff + 0] = alive ? 1.0f : 0.0f;
            enemyFeats[rowOff + 1] = (float)(eHp / p.EnemyHpScale);
            enemyFeats[rowOff + 2] = (float)(eMax / p.EnemyHpScale);
            enemyFeats[rowOff + 3] = (float)(eHp / eMax);
            enemyFeats[rowOff + 4] = (float)((double)e.Block / p.BlockScale);
            enemyFeats[rowOff + 5] = (float)((double)dmgHit / p.DamageScale);
            enemyFeats[rowOff + 6] = (float)((double)hits / p.HitsScale);
            enemyFeats[rowOff + 7] = (float)((double)totAtk / p.DamageScale);

            if (alive && e.Intents is not null)
            {
                foreach (var intent in e.Intents)
                {
                    int iIdx = p.IntentToIdx.TryGetValue(intent.Kind ?? "__UNKNOWN__", out var ii) ? ii : 0;
                    enemyFeats[rowOff + 8 + iIdx] = 1.0f;
                }
            }
            var ep = enemyById[e.Id].powers;
            FillPowers(enemyFeats, rowOff + 8 + NumIntents, ep);
        }

        // 3. Hand set
        var handCardIds = new long[MaxHand];
        var handFeats = new float[MaxHand * HandFeatDim];
        var handMask = new bool[MaxHand];
        int handLimit = Math.Min(hand.Count, MaxHand);
        for (int hI = 0; hI < handLimit; hI++)
        {
            var card = hand[hI];
            handMask[hI] = true;
            handCardIds[hI] = p.CardToIdx.TryGetValue(card.Kind, out var cIdx) ? cIdx : 1;
            FillCardMeta(handFeats, hI * HandFeatDim, card, card.Preview);
        }

        // 4. Pile multisets (draw, discard, exhaust) — strictly unordered
        var pileCounts = new float[3 * NumCards];
        List<string>?[] piles = [state.DrawPile, state.DiscardPile, state.ExhaustPile];
        for (int pI = 0; pI < 3; pI++)
        {
            var pile = piles[pI];
            if (pile is { Count: > 0 })
            {
                double inv = 1.0 / Math.Max(1.0, (double)pile.Count);
                int baseOff = pI * NumCards;
                foreach (var ck in pile)
                {
                    int cIdx = p.CardToIdx.TryGetValue(ck, out var found) ? found : 1;
                    pileCounts[baseOff + cIdx] = (float)(pileCounts[baseOff + cIdx] + inv);
                }
            }
        }

        // 5. Relics & Potions sets
        var relicIds = new long[MaxRelics];
        var relics = state.Relics;
        if (relics is not null)
        {
            int rLimit = Math.Min(relics.Count, MaxRelics);
            for (int rI = 0; rI < rLimit; rI++)
            {
                relicIds[rI] = p.RelicToIdx.TryGetValue(relics[rI], out var rIdx) ? rIdx : 1;
            }
        }

        var potionIds = new long[MaxPotions];
        int potLimit = Math.Min(potions.Count, MaxPotions);
        for (int potI = 0; potI < potLimit; potI++)
        {
            potionIds[potI] = p.PotionToIdx.TryGetValue(potions[potI].Kind, out var potIdx) ? potIdx : 1;
        }

        // 6. Candidate actions
        var actionCardIds = new long[MaxActions];
        var actionPotionIds = new long[MaxActions];
        var actionFeats = new float[MaxActions * ActionFeatDim];
        var actionMask = new bool[MaxActions];

        for (int aIdx = 0; aIdx < state.Actions.Count; aIdx++)
        {
            var act = state.Actions[aIdx];
            actionMask[aIdx] = true;
            int rowOff = aIdx * ActionFeatDim;
            string atype = act.Type;

            if (atype == "end")
            {
                actionFeats[rowOff + 2] = 1.0f;
                actionFeats[rowOff + 8] = (float)(energy / p.EnergyScale);
                continue;
            }

            if (atype == "choose_done")
            {
                actionFeats[rowOff + 4] = 1.0f;
                continue;
            }

            if (atype == "choose_pick")
            {
                actionFeats[rowOff + 3] = 1.0f;
                var card = act.Card!;
                actionCardIds[aIdx] = p.CardToIdx.TryGetValue(card.Kind, out var cIdx) ? cIdx : 1;
                double cost = Math.Max(0.0, (double)card.Cost);
                actionFeats[rowOff + 6] = (float)Math.Min(2.0, cost / p.EnergyScale);
                actionFeats[rowOff + 9] = card.IsXCost ? 1.0f : 0.0f;
                actionFeats[rowOff + 10] = card.Upgraded > 0 ? 1.0f : 0.0f;
                actionFeats[rowOff + 11] = card.GainsBlock ? 1.0f : 0.0f;
                FillPreviewAndTypes(actionFeats, rowOff, card, card.Preview, null, null, 0, unblockedIncoming, energy);
                continue;
            }

            if (atype == "potion")
            {
                actionFeats[rowOff + 1] = 1.0f;
                actionFeats[rowOff + 5] = (float)((double)(act.Slot ?? 0) / (double)MaxPotions);
                actionPotionIds[aIdx] = p.PotionToIdx.TryGetValue(act.PotionKind ?? "__UNKNOWN__", out var potIdx) ? potIdx : 1;
                if (act.Target.HasValue && enemyById.TryGetValue(act.Target.Value, out var tEntry))
                {
                    actionFeats[rowOff + 12] = 1.0f;
                    FillTargetSummary(actionFeats, rowOff + ActionFeatDim - 12, tEntry.enemy, tEntry.powers, tEntry.totalAtk);
                }
                continue;
            }

            // atype == "play"
            actionFeats[rowOff + 0] = 1.0f;
            int slot = act.Slot ?? 0;
            var playCard = hand[slot];
            actionCardIds[aIdx] = p.CardToIdx.TryGetValue(playCard.Kind, out var pcIdx) ? pcIdx : 1;
            double playCost = Math.Max(0.0, (double)playCard.Cost);
            double effCost = playCard.IsXCost ? energy : playCost;

            EnemyDto? tEnemy = null;
            Dictionary<string, int>? tPowers = null;
            int tAtk = 0;
            if (act.Target.HasValue && enemyById.TryGetValue(act.Target.Value, out var te))
            {
                tEnemy = te.enemy;
                tPowers = te.powers;
                tAtk = te.totalAtk;
            }

            actionFeats[rowOff + 5] = (float)((double)slot / 10.0);
            actionFeats[rowOff + 6] = (float)Math.Min(2.0, effCost / p.EnergyScale);
            actionFeats[rowOff + 7] = (float)Math.Min(2.0, effCost / Math.Max(1.0, energy));
            actionFeats[rowOff + 8] = (float)(Math.Max(0.0, energy - effCost) / p.EnergyScale);
            actionFeats[rowOff + 9] = playCard.IsXCost ? 1.0f : 0.0f;
            actionFeats[rowOff + 10] = playCard.Upgraded > 0 ? 1.0f : 0.0f;
            actionFeats[rowOff + 11] = playCard.GainsBlock ? 1.0f : 0.0f;
            actionFeats[rowOff + 12] = tEnemy is not null ? 1.0f : 0.0f;

            var prev = act.Preview ?? playCard.Preview;
            FillPreviewAndTypes(actionFeats, rowOff, playCard, prev, tEnemy, tPowers, tAtk, unblockedIncoming, energy);
        }

        return new EncodedObservation
        {
            GlobalFeats = globalFeats,
            EnemyFeats = enemyFeats,
            EnemyMask = enemyMask,
            HandCardIds = handCardIds,
            HandFeats = handFeats,
            HandMask = handMask,
            PileCounts = pileCounts,
            RelicIds = relicIds,
            PotionIds = potionIds,
            ActionCardIds = actionCardIds,
            ActionPotionIds = actionPotionIds,
            ActionFeats = actionFeats,
            ActionMask = actionMask,
        };
    }

    private void FillPreviewAndTypes(
        float[] buffer,
        int rowOff,
        CardDto card,
        CardPreviewDto? prev,
        EnemyDto? tEnemy,
        Dictionary<string, int>? tPowers,
        int tAtk,
        int unblockedIncoming,
        double energy)
    {
        var p = Protocol;
        double dmg = prev?.Damage ?? 0;
        double blk = prev?.Block ?? 0;
        double rep = Math.Max(1.0, (double)(prev?.Repeat ?? 1));
        if (card.IsXCost && dmg > 0.0)
            rep = Math.Max(rep, energy);

        int off = rowOff + 13;
        buffer[off + 0] = (float)(dmg / p.DamageScale);
        buffer[off + 1] = (float)(blk / p.BlockScale);
        buffer[off + 2] = (float)((double)(prev?.Cards ?? 0) / 5.0);
        buffer[off + 3] = (float)((double)(prev?.Energy ?? 0) / p.EnergyScale);
        buffer[off + 4] = (float)(rep / p.HitsScale);
        buffer[off + 5] = (float)((double)(prev?.HpLoss ?? 0) / 20.0);
        buffer[off + 6] = (float)((double)(prev?.Vulnerable ?? 0) / 5.0);
        buffer[off + 7] = (float)((double)(prev?.Weak ?? 0) / 5.0);
        buffer[off + 8] = (float)((double)(prev?.Strength ?? 0) / 5.0);

        // Derived combat semantics using engine preview
        off = rowOff + 22;
        double totalDmg = dmg * rep;
        double hpDmg;
        float isLethal;
        if (tEnemy is not null && tPowers is not null)
        {
            if (tPowers.TryGetValue("Slippery", out var slip) && slip > 0 && dmg > 1.0)
                totalDmg = 1.0 + dmg * Math.Max(0.0, rep - 1.0);
            double tHp = tEnemy.Hp;
            double tBlk = tEnemy.Block;
            hpDmg = Math.Max(0.0, totalDmg - tBlk);
            isLethal = (tHp > 0.0 && hpDmg >= tHp) ? 1.0f : 0.0f;
        }
        else
        {
            hpDmg = totalDmg;
            isLethal = 0.0f;
        }
        double usefulBlk = Math.Min(blk, (double)Math.Max(0, unblockedIncoming));
        buffer[off + 0] = (float)(totalDmg / p.DamageScale);
        buffer[off + 1] = (float)(hpDmg / p.DamageScale);
        buffer[off + 2] = isLethal;
        buffer[off + 3] = (float)(usefulBlk / p.BlockScale);

        off = rowOff + 26;
        int ctIdx = p.CardTypeToIdx.TryGetValue(card.CardType ?? "__UNKNOWN__", out var ct) ? ct : 0;
        buffer[off + ctIdx] = 1.0f;
        off += NumCardTypes;

        int ttIdx = p.TargetTypeToIdx.TryGetValue(card.TargetType ?? "__UNKNOWN__", out var tt) ? tt : 0;
        buffer[off + ttIdx] = 1.0f;
        off += NumTargetTypes;

        if (card.Keywords is not null)
        {
            foreach (var kw in card.Keywords)
            {
                if (p.KeywordToIdx.TryGetValue(kw, out var kIdx))
                    buffer[off + kIdx] = 1.0f;
            }
        }
        off += NumKeywords;

        if (tEnemy is not null && tPowers is not null)
            FillTargetSummary(buffer, off, tEnemy, tPowers, tAtk);
    }

    private void FillTargetSummary(
        float[] buffer,
        int off,
        EnemyDto tEnemy,
        Dictionary<string, int> tPowers,
        int tAtk)
    {
        var p = Protocol;
        double tHp = tEnemy.Hp;
        double tMax = Math.Max(1.0, (double)tEnemy.MaxHp);
        buffer[off + 0] = tHp > 0.0 ? 1.0f : 0.0f;
        buffer[off + 1] = (float)(tHp / p.EnemyHpScale);
        buffer[off + 2] = (float)(tHp / tMax);
        buffer[off + 3] = (float)((double)tEnemy.Block / p.BlockScale);
        buffer[off + 4] = tAtk > 0 ? 1.0f : 0.0f;
        buffer[off + 5] = (float)((double)tAtk / p.DamageScale);
        buffer[off + 6] = (float)Math.Min(5.0, (double)GetPower(tPowers, "Vulnerable") / 5.0);
        buffer[off + 7] = (float)Math.Min(5.0, (double)GetPower(tPowers, "Weak") / 5.0);
        buffer[off + 8] = (float)Math.Min(5.0, (double)GetPower(tPowers, "Artifact") / 5.0);
        buffer[off + 9] = (float)Math.Min(5.0, (double)GetPower(tPowers, "Slippery") / 5.0);
        buffer[off + 10] = GetPower(tPowers, "Minion") > 0 ? 1.0f : 0.0f;
        buffer[off + 11] = (float)Math.Max(-5.0, Math.Min(5.0, (double)GetPower(tPowers, "Strength") / 10.0));
    }

    private static int GetPower(Dictionary<string, int> powers, string name)
        => powers.TryGetValue(name, out var v) ? v : 0;
}
