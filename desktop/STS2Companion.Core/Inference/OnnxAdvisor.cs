using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using STS2Companion.Core.Encoding;
using STS2Companion.Core.Protocol;

namespace STS2Companion.Core.Inference;

public sealed record ActionRecommendation(
    [property: JsonPropertyName("action_index")] int ActionIndex,
    [property: JsonPropertyName("action_type")] string ActionType,
    [property: JsonPropertyName("label")] string Label,
    [property: JsonPropertyName("target_label")] string? TargetLabel,
    [property: JsonPropertyName("preference")] float Preference,
    [property: JsonPropertyName("logit")] float Logit
);

public sealed record AdviceResult(
    long SnapshotId,
    string Status,
    string Encounter,
    string Room,
    int Round,
    int PlayerHp,
    int PlayerMaxHp,
    int PlayerBlock,
    int Energy,
    int MaxEnergy,
    float StateValue,
    bool IsNearTie,
    double EncodeMs,
    double InferenceMs,
    double TotalMs,
    IReadOnlyList<ActionRecommendation> Top3,
    float[] AllLogits,
    float[] AllProbs,
    string? WarningReason = null
);

public sealed class OnnxAdvisor : IDisposable
{
    public Stage2Protocol Protocol { get; }
    public Stage2Encoder Encoder { get; }
    public string ExpectedSha256 { get; }
    public string ActualSha256 { get; }
    public string ModelPath { get; }

    private readonly InferenceSession _session;
    private readonly object _inferLock = new();

    public OnnxAdvisor(string protocolPath, string modelPackageDir, int warmupRuns = 10)
    {
        Protocol = Stage2Protocol.Load(protocolPath);
        Encoder = new Stage2Encoder(Protocol);

        string manifestPath = Path.Combine(modelPackageDir, "manifest.json");
        using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        var root = doc.RootElement;
        string onnxFile = root.GetProperty("onnx_file").GetString() ?? "model.onnx";
        ExpectedSha256 = root.GetProperty("onnx_sha256").GetString() ?? "";
        ModelPath = Path.Combine(modelPackageDir, onnxFile);

        ActualSha256 = ComputeSha256Hex(ModelPath);
        if (!string.IsNullOrEmpty(ExpectedSha256) &&
            !string.Equals(ActualSha256, ExpectedSha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException(
                $"ONNX SHA-256 mismatch: expected {ExpectedSha256}, got {ActualSha256}.");
        }

        using var opts = new SessionOptions
        {
            IntraOpNumThreads = 1,
            InterOpNumThreads = 1,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        };
        _session = new InferenceSession(ModelPath, opts);

        if (warmupRuns > 0)
            Warmup(warmupRuns);
    }

    private static string ComputeSha256Hex(string path)
    {
        using var sha = SHA256.Create();
        using var fs = File.OpenRead(path);
        return Convert.ToHexString(sha.ComputeHash(fs)).ToLowerInvariant();
    }

    private void Warmup(int runs)
    {
        var dummy = new EncodedObservation
        {
            GlobalFeats = new float[Encoder.GlobalDim],
            EnemyFeats = new float[Encoder.MaxEnemies * Encoder.EnemyDim],
            EnemyMask = new bool[Encoder.MaxEnemies],
            HandCardIds = new long[Encoder.MaxHand],
            HandFeats = new float[Encoder.MaxHand * Encoder.HandFeatDim],
            HandMask = new bool[Encoder.MaxHand],
            PileCounts = new float[3 * Encoder.NumCards],
            RelicIds = new long[Encoder.MaxRelics],
            PotionIds = new long[Encoder.MaxPotions],
            ActionCardIds = new long[Encoder.MaxActions],
            ActionPotionIds = new long[Encoder.MaxActions],
            ActionFeats = new float[Encoder.MaxActions * Encoder.ActionFeatDim],
            ActionMask = new bool[Encoder.MaxActions],
        };
        dummy.ActionMask[0] = true;
        for (int i = 0; i < runs; i++)
            RunOnnx(dummy);
    }

    public (float[] logits, float[] probs, float value) RunOnnx(EncodedObservation obs)
    {
        var inputs = new List<NamedOnnxValue>(13)
        {
            NamedOnnxValue.CreateFromTensor("global_feats", new DenseTensor<float>(obs.GlobalFeats, [1, Encoder.GlobalDim])),
            NamedOnnxValue.CreateFromTensor("enemy_feats", new DenseTensor<float>(obs.EnemyFeats, [1, Encoder.MaxEnemies, Encoder.EnemyDim])),
            NamedOnnxValue.CreateFromTensor("enemy_mask", new DenseTensor<bool>(obs.EnemyMask, [1, Encoder.MaxEnemies])),
            NamedOnnxValue.CreateFromTensor("hand_card_ids", new DenseTensor<long>(obs.HandCardIds, [1, Encoder.MaxHand])),
            NamedOnnxValue.CreateFromTensor("hand_feats", new DenseTensor<float>(obs.HandFeats, [1, Encoder.MaxHand, Encoder.HandFeatDim])),
            NamedOnnxValue.CreateFromTensor("hand_mask", new DenseTensor<bool>(obs.HandMask, [1, Encoder.MaxHand])),
            NamedOnnxValue.CreateFromTensor("pile_counts", new DenseTensor<float>(obs.PileCounts, [1, 3, Encoder.NumCards])),
            NamedOnnxValue.CreateFromTensor("relic_ids", new DenseTensor<long>(obs.RelicIds, [1, Encoder.MaxRelics])),
            NamedOnnxValue.CreateFromTensor("potion_ids", new DenseTensor<long>(obs.PotionIds, [1, Encoder.MaxPotions])),
            NamedOnnxValue.CreateFromTensor("action_card_ids", new DenseTensor<long>(obs.ActionCardIds, [1, Encoder.MaxActions])),
            NamedOnnxValue.CreateFromTensor("action_potion_ids", new DenseTensor<long>(obs.ActionPotionIds, [1, Encoder.MaxActions])),
            NamedOnnxValue.CreateFromTensor("action_feats", new DenseTensor<float>(obs.ActionFeats, [1, Encoder.MaxActions, Encoder.ActionFeatDim])),
            NamedOnnxValue.CreateFromTensor("action_mask", new DenseTensor<bool>(obs.ActionMask, [1, Encoder.MaxActions])),
        };

        lock (_inferLock)
        {
            using var results = _session.Run(inputs);
            var list = results.ToList();
            var logits = list[0].AsEnumerable<float>().ToArray();
            var probs = list[1].AsEnumerable<float>().ToArray();
            var val = list[2].AsEnumerable<float>().First();
            return (logits, probs, val);
        }
    }

    public AdviceResult Advise(CombatSnapshot state)
    {
        var totalSw = Stopwatch.StartNew();
        Protocol.Validate(state);

        if (state.Status is not ("play" or "decision"))
        {
            totalSw.Stop();
            return new AdviceResult(
                SnapshotId: state.SnapshotId,
                Status: state.Status,
                Encounter: state.Encounter,
                Room: state.Room,
                Round: state.Round,
                PlayerHp: state.Player.Hp,
                PlayerMaxHp: state.Player.MaxHp,
                PlayerBlock: state.Player.Block,
                Energy: state.Energy,
                MaxEnergy: state.MaxEnergy,
                StateValue: 0f,
                IsNearTie: false,
                EncodeMs: 0,
                InferenceMs: 0,
                TotalMs: totalSw.Elapsed.TotalMilliseconds,
                Top3: [],
                AllLogits: [],
                AllProbs: []
            );
        }

        var encSw = Stopwatch.StartNew();
        var obs = Encoder.Encode(state, validate: false);
        encSw.Stop();

        var infSw = Stopwatch.StartNew();
        var (logits, probs, val) = RunOnnx(obs);
        infSw.Stop();
        totalSw.Stop();

        var enemyById = state.Enemies.ToDictionary(e => e.Id);
        var validIndices = new List<int>(state.Actions.Count);
        for (int i = 0; i < state.Actions.Count; i++)
        {
            if (obs.ActionMask[i]) validIndices.Add(i);
        }

        // Stable sort descending by probability (matches Python's Timsort stability)
        var ranked = validIndices
            .OrderByDescending(i => probs[i])
            .ThenBy(i => i)
            .ToList();

        bool isNearTie = ranked.Count >= 2 && MathF.Abs(probs[ranked[0]] - probs[ranked[1]]) < 1e-3f;

        var top3 = new List<ActionRecommendation>(Math.Min(3, ranked.Count));
        foreach (int idx in ranked.Take(3))
        {
            var act = state.Actions[idx];
            var (label, targetLabel) = FormatActionLabel(act, state, enemyById);
            top3.Add(new ActionRecommendation(
                ActionIndex: idx,
                ActionType: act.Type,
                Label: label,
                TargetLabel: targetLabel,
                Preference: probs[idx],
                Logit: logits[idx]
            ));
        }

        return new AdviceResult(
            SnapshotId: state.SnapshotId,
            Status: state.Status,
            Encounter: state.Encounter,
            Room: state.Room,
            Round: state.Round,
            PlayerHp: state.Player.Hp,
            PlayerMaxHp: state.Player.MaxHp,
            PlayerBlock: state.Player.Block,
            Energy: state.Energy,
            MaxEnergy: state.MaxEnergy,
            StateValue: val,
            IsNearTie: isNearTie,
            EncodeMs: encSw.Elapsed.TotalMilliseconds,
            InferenceMs: infSw.Elapsed.TotalMilliseconds,
            TotalMs: totalSw.Elapsed.TotalMilliseconds,
            Top3: top3,
            AllLogits: logits,
            AllProbs: probs
        );
    }

    private static (string label, string? targetLabel) FormatActionLabel(
        ActionDto act,
        CombatSnapshot state,
        Dictionary<int, EnemyDto> enemyById)
    {
        string? targetLabel = null;
        if (act.Target.HasValue && enemyById.TryGetValue(act.Target.Value, out var enemy))
        {
            targetLabel = $"{enemy.Kind} (#{enemy.Id}, {enemy.Hp}/{enemy.MaxHp} HP)";
        }

        return act.Type switch
        {
            "end" => ("End Turn", null),
            "choose_done" => ("Confirm Selection", null),
            "choose_pick" => (
                $"Pick {act.Card!.Kind}{(act.Card.Upgraded > 0 ? "+" : "")}",
                state.Decision?.PromptText
            ),
            "potion" => (
                $"Use Potion: {act.PotionKind ?? "Unknown"}",
                targetLabel ?? (act.Target == 0 ? "Self" : null)
            ),
            "play" => (
                FormatPlayCard(state.Hand[act.Slot!.Value], act.Slot.Value, act.Preview),
                targetLabel
            ),
            _ => (act.Type, targetLabel)
        };
    }

    private static string FormatPlayCard(CardDto card, int slot, CardPreviewDto? preview)
    {
        string plus = card.Upgraded > 0 ? "+" : "";
        string costStr = card.IsXCost ? "X" : card.Cost.ToString();
        var prev = preview ?? card.Preview;
        var hints = new List<string>();
        if (prev is not null)
        {
            if (prev.Damage > 0)
                hints.Add(prev.Repeat > 1 ? $"{prev.Damage}x{prev.Repeat} dmg" : $"{prev.Damage} dmg");
            if (prev.Block > 0)
                hints.Add($"{prev.Block} blk");
        }
        string hintSuffix = hints.Count > 0 ? $" [{string.Join(", ", hints)}]" : "";
        return $"[{slot}] {card.Kind}{plus} ({costStr}E){hintSuffix}";
    }

    public void Dispose()
    {
        _session.Dispose();
    }
}
