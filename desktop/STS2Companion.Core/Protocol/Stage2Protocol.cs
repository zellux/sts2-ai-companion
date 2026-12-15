using System.Text.Json;

namespace STS2Companion.Core.Protocol;

public sealed class ProtocolValidationException : Exception
{
    public string Code { get; }

    public ProtocolValidationException(string code, string message) : base(message)
    {
        Code = code;
    }
}

public sealed class Stage2Protocol
{
    public string ProtocolVersion { get; }
    public string Stage { get; }
    public string GameVersion { get; }
    public int MaxEnemies { get; }
    public int MaxHand { get; }
    public int MaxRelics { get; }
    public int MaxPotions { get; }
    public int MaxActions { get; }
    public int MaxSteps { get; }

    public IReadOnlyDictionary<string, int> CardToIdx { get; }
    public IReadOnlyDictionary<string, int> RelicToIdx { get; }
    public IReadOnlyDictionary<string, int> PotionToIdx { get; }
    public IReadOnlyDictionary<string, int> PowerToIdx { get; }
    public IReadOnlyDictionary<string, int> IntentToIdx { get; }
    public IReadOnlyDictionary<string, int> CardTypeToIdx { get; }
    public IReadOnlyDictionary<string, int> TargetTypeToIdx { get; }
    public IReadOnlyDictionary<string, int> PromptTextToIdx { get; }
    public IReadOnlyDictionary<string, int> KeywordToIdx { get; }

    public double HpScale { get; }
    public double EnemyHpScale { get; }
    public double BlockScale { get; }
    public double DamageScale { get; }
    public double EnergyScale { get; }
    public double RoundScale { get; }
    public double PileScale { get; }
    public double PowerScale { get; }
    public double HitsScale { get; }

    private static readonly HashSet<string> ValidActionTypes = new(StringComparer.Ordinal)
    {
        "play", "potion", "end", "choose_pick", "choose_done"
    };

    private Stage2Protocol(JsonElement root)
    {
        ProtocolVersion = root.GetProperty("protocol_version").GetString() ?? "";
        Stage = root.GetProperty("stage").GetString() ?? "";
        GameVersion = root.GetProperty("game_version").GetString() ?? "";

        var lim = root.GetProperty("limits");
        MaxEnemies = lim.GetProperty("max_enemies").GetInt32();
        MaxHand = lim.GetProperty("max_hand").GetInt32();
        MaxRelics = lim.GetProperty("max_relics").GetInt32();
        MaxPotions = lim.GetProperty("max_potions").GetInt32();
        MaxActions = lim.GetProperty("max_actions").GetInt32();
        MaxSteps = lim.GetProperty("max_steps").GetInt32();

        var vocab = root.GetProperty("vocab");
        CardToIdx = BuildIndex(vocab.GetProperty("cards"));
        RelicToIdx = BuildIndex(vocab.GetProperty("relics"));
        PotionToIdx = BuildIndex(vocab.GetProperty("potions"));
        PowerToIdx = BuildIndex(vocab.GetProperty("powers"));
        IntentToIdx = BuildIndex(vocab.GetProperty("intents"));
        CardTypeToIdx = BuildIndex(vocab.GetProperty("card_types"));
        TargetTypeToIdx = BuildIndex(vocab.GetProperty("target_types"));
        PromptTextToIdx = BuildIndex(vocab.GetProperty("prompt_texts"));
        KeywordToIdx = BuildIndex(vocab.GetProperty("keywords"));

        var norm = root.GetProperty("normalization");
        HpScale = norm.GetProperty("hp_scale").GetDouble();
        EnemyHpScale = norm.GetProperty("enemy_hp_scale").GetDouble();
        BlockScale = norm.GetProperty("block_scale").GetDouble();
        DamageScale = norm.GetProperty("damage_scale").GetDouble();
        EnergyScale = norm.GetProperty("energy_scale").GetDouble();
        RoundScale = norm.GetProperty("round_scale").GetDouble();
        PileScale = norm.GetProperty("pile_scale").GetDouble();
        PowerScale = norm.GetProperty("power_scale").GetDouble();
        HitsScale = norm.GetProperty("hits_scale").GetDouble();
    }

    public static Stage2Protocol Load(string path)
    {
        using var fs = File.OpenRead(path);
        using var doc = JsonDocument.Parse(fs);
        return new Stage2Protocol(doc.RootElement);
    }

    private static Dictionary<string, int> BuildIndex(JsonElement arr)
    {
        var dict = new Dictionary<string, int>(StringComparer.Ordinal);
        int i = 0;
        foreach (var item in arr.EnumerateArray())
        {
            var s = item.GetString() ?? "";
            dict[s] = i++;
        }
        return dict;
    }

    /// <summary>
    /// Strictly validates a Stage 2 snapshot. Never silently truncates candidates or accepts version drift.
    /// </summary>
    public void Validate(CombatSnapshot state)
    {
        if (!string.Equals(state.ProtocolVersion, ProtocolVersion, StringComparison.Ordinal))
            throw new ProtocolValidationException("protocol_mismatch",
                $"Protocol mismatch: got '{state.ProtocolVersion}', expected '{ProtocolVersion}'.");

        if (!string.Equals(state.GameVersion, GameVersion, StringComparison.Ordinal))
            throw new ProtocolValidationException("game_version_mismatch",
                $"Game version mismatch: got '{state.GameVersion}', expected '{GameVersion}'.");

        if (state.Enemies.Count > MaxEnemies)
            throw new ProtocolValidationException("enemies_overflow",
                $"Enemies overflow: {state.Enemies.Count} > {MaxEnemies}.");

        if (state.Hand.Count > MaxHand)
            throw new ProtocolValidationException("hand_overflow",
                $"Hand overflow: {state.Hand.Count} > {MaxHand}.");

        if (state.Status is "play" or "decision")
        {
            if (state.Actions.Count == 0)
                throw new ProtocolValidationException("empty_actions",
                    $"Non-terminal snapshot ({state.Status}) has empty actions.");

            if (state.Actions.Count > MaxActions)
                throw new ProtocolValidationException("actions_overflow",
                    $"Actions overflow: {state.Actions.Count} > {MaxActions} (never silently truncated).");

            for (int i = 0; i < state.Actions.Count; i++)
            {
                var act = state.Actions[i];
                if (!ValidActionTypes.Contains(act.Type))
                    throw new ProtocolValidationException("unsupported_action",
                        $"Unsupported action type '{act.Type}' at index {i}.");
                if (act.Type == "play" && (!act.Slot.HasValue || act.Slot.Value < 0 || act.Slot.Value >= state.Hand.Count))
                    throw new ProtocolValidationException("invalid_play_slot",
                        $"Play action at {i} references out-of-range hand slot {act.Slot}.");
                if (act.Type == "choose_pick" && act.Card is null)
                    throw new ProtocolValidationException("missing_decision_card",
                        $"choose_pick action at {i} missing card payload.");
            }
        }
        else if (state.Status is "won" or "lost" or "unsupported")
        {
            if (state.Actions.Count > 0)
                throw new ProtocolValidationException("terminal_with_actions",
                    $"Terminal snapshot ({state.Status}) must have empty actions.");
        }
        else
        {
            throw new ProtocolValidationException("unknown_status", $"Unknown snapshot status '{state.Status}'.");
        }
    }
}
