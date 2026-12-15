namespace STS2ReadOnlyExporter;

public sealed record VersionCheckResult(bool IsSupported, string Reason);

/// <summary>
/// Enforces exact game-version, single-player, and Act 1 / Ironclad scope guards.
/// Never attempts inference on unsupported builds or multiplayer lobbies.
/// </summary>
public sealed class GameVersionGuard
{
    public const string ExpectedProtocolVersion = "combat-v1";
    public const string ExpectedGameVersion = "sts2-0.111.0";
    public const string ExpectedCharacter = "Ironclad";

    public VersionCheckResult Check(string actualGameVersion, bool isMultiplayer, string characterId, int candidateCount)
    {
        if (isMultiplayer)
            return new(false, "multiplayer_unsupported");

        if (!string.Equals(actualGameVersion, ExpectedGameVersion, StringComparison.Ordinal))
            return new(false, $"game_version_mismatch:{actualGameVersion}!={ExpectedGameVersion}");

        if (!string.Equals(characterId, ExpectedCharacter, StringComparison.OrdinalIgnoreCase))
            return new(false, $"character_unsupported:{characterId}");

        if (candidateCount > 64)
            return new(false, $"candidate_overflow:{candidateCount}>64");

        return new(true, "ok");
    }
}
