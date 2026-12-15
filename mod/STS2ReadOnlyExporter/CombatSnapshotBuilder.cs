using STS2Companion.Core.Protocol;

namespace STS2ReadOnlyExporter;

/// <summary>
/// Strictly read-only abstraction over STS2's live C#/Godot combat state.
/// Implementations MUST NEVER mutate game state, execute cards/potions, or read hidden RNG / draw order.
/// </summary>
public interface ICombatReflectionAdapter
{
    string GameVersion { get; }
    bool IsMultiplayer { get; }
    string CharacterId { get; }
    string CombatId { get; }
    string EncounterId { get; }
    string RoomType { get; }
    int Round { get; }
    int Energy { get; }
    int MaxEnergy { get; }
    bool IsAtStableDecisionPoint { get; }
    string CombatStatus { get; } // "play" | "decision" | "won" | "lost" | "unsupported"

    PlayerDto ReadPlayer();
    IReadOnlyList<EnemyDto> ReadEnemies();
    IReadOnlyList<CardDto> ReadHand();

    /// <summary>Returns visible card kinds in each pile; builder sorts them to guarantee zero hidden-order leakage.</summary>
    IReadOnlyList<string> ReadDrawPileKinds();
    IReadOnlyList<string> ReadDiscardPileKinds();
    IReadOnlyList<string> ReadExhaustPileKinds();
    IReadOnlyList<string> ReadRelicKinds();
    IReadOnlyList<PotionDto> ReadPotions();
    DecisionDto? ReadActiveDecision();
    IReadOnlyList<ActionDto> ReadLegalActions();
}

/// <summary>
/// Builds strictly normalized, leak-free combat-v1 snapshots from a read-only adapter.
/// </summary>
public sealed class CombatSnapshotBuilder
{
    private readonly GameVersionGuard _guard = new();
    private long _nextSnapshotId;

    public void ResetCombatSequence() => Interlocked.Exchange(ref _nextSnapshotId, 0);

    public CombatSnapshot Build(ICombatReflectionAdapter adapter)
    {
        long snapId = Interlocked.Increment(ref _nextSnapshotId) - 1;
        var legalActions = adapter.ReadLegalActions().ToList();
        var check = _guard.Check(
            adapter.GameVersion,
            adapter.IsMultiplayer,
            adapter.CharacterId,
            legalActions.Count
        );

        // Sort unordered piles alphabetically so hidden draw order is never exposed to the model.
        var drawPile = adapter.ReadDrawPileKinds().OrderBy(x => x, StringComparer.Ordinal).ToList();
        var discardPile = adapter.ReadDiscardPileKinds().OrderBy(x => x, StringComparer.Ordinal).ToList();
        var exhaustPile = adapter.ReadExhaustPileKinds().OrderBy(x => x, StringComparer.Ordinal).ToList();
        var enemies = adapter.ReadEnemies().OrderBy(e => e.Id).ToList();

        string status = check.IsSupported ? adapter.CombatStatus : "unsupported";
        var exportedActions = status is "play" or "decision" ? legalActions : [];

        return new CombatSnapshot
        {
            ProtocolVersion = GameVersionGuard.ExpectedProtocolVersion,
            GameVersion = adapter.GameVersion,
            SnapshotId = snapId,
            CombatId = adapter.CombatId,
            Status = status,
            Encounter = adapter.EncounterId,
            Room = adapter.RoomType,
            Round = adapter.Round,
            Energy = adapter.Energy,
            MaxEnergy = adapter.MaxEnergy,
            Player = adapter.ReadPlayer(),
            Enemies = enemies,
            Hand = adapter.ReadHand().ToList(),
            DrawCount = drawPile.Count,
            DiscardCount = discardPile.Count,
            ExhaustCount = exhaustPile.Count,
            DrawPile = drawPile,
            DiscardPile = discardPile,
            ExhaustPile = exhaustPile,
            Relics = adapter.ReadRelicKinds().ToList(),
            Potions = adapter.ReadPotions().ToList(),
            Decision = adapter.ReadActiveDecision(),
            Actions = exportedActions,
        };
    }
}
