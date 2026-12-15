using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using STS2Companion.Core.Inference;
using STS2Companion.Core.Protocol;

namespace STS2Companion.Core.Transport;

public enum AdvisorUiState
{
    WaitingForGame,
    ConnectedIdle,
    ActiveAdvice,
    ClearedStale,
    CombatEnded,
    PausedUnsupported,
}

public sealed record AdvisorUpdate(
    AdvisorUiState UiState,
    string StatusMessage,
    AdviceResult? Advice,
    double EndToEndMs,
    DateTimeOffset Timestamp
);

public sealed record PipeAckResponse(
    [property: JsonPropertyName("status")] string Status,
    [property: JsonPropertyName("snapshot_id")] long? SnapshotId,
    [property: JsonPropertyName("reason")] string? Reason,
    [property: JsonPropertyName("latency_ms")] double LatencyMs,
    [property: JsonPropertyName("is_near_tie")] bool IsNearTie,
    [property: JsonPropertyName("top3")] IReadOnlyList<ActionRecommendation> Top3
);

/// <summary>
/// Loopback NDJSON TCP server (127.0.0.1:47221) receiving read-only snapshots from the STS2 Mod.
/// Immediately clears stale recommendations on disconnect, combat switch, player action, or error.
/// </summary>
public sealed class SnapshotPipeServer : IAsyncDisposable
{
    private readonly OnnxAdvisor _advisor;
    private readonly int _port;
    private readonly TcpListener _listener;
    private readonly CancellationTokenSource _cts = new();
    private Task? _acceptLoop;

    private string? _activeCombatKey;
    private long _lastSnapshotId = -1;

    public event Action<AdvisorUpdate>? OnUpdate;

    public int Port => _port;

    public SnapshotPipeServer(OnnxAdvisor advisor, int port = 47221)
    {
        _advisor = advisor;
        _port = port;
        _listener = new TcpListener(IPAddress.Loopback, port);
    }

    public void Start()
    {
        _listener.Start();
        Emit(new AdvisorUpdate(
            AdvisorUiState.WaitingForGame,
            $"Listening on 127.0.0.1:{_port} (read-only loopback)",
            null,
            0,
            DateTimeOffset.UtcNow
        ));
        _acceptLoop = Task.Run(() => AcceptLoopAsync(_cts.Token));
    }

    private async Task AcceptLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            TcpClient client;
            try
            {
                client = await _listener.AcceptTcpClientAsync(ct);
            }
            catch (OperationCanceledException)
            {
                break;
            }
            catch (ObjectDisposedException)
            {
                break;
            }
            catch (Exception ex)
            {
                Emit(new AdvisorUpdate(AdvisorUiState.WaitingForGame, $"Accept error: {ex.Message}", null, 0, DateTimeOffset.UtcNow));
                continue;
            }

            // Handle one active game connection at a time cleanly; reconnects replace immediately.
            await HandleClientAsync(client, ct);
        }
    }

    private async Task HandleClientAsync(TcpClient client, CancellationToken ct)
    {
        using (client)
        {
            client.NoDelay = true;
            Emit(new AdvisorUpdate(
                AdvisorUiState.ConnectedIdle,
                "Mod connected — awaiting stable decision snapshot",
                null,
                0,
                DateTimeOffset.UtcNow
            ));

            using var stream = client.GetStream();
            using var reader = new StreamReader(stream, System.Text.Encoding.UTF8, false, 65536, leaveOpen: true);
            using var writer = new StreamWriter(stream, new UTF8Encoding(false), 16384, leaveOpen: true) { AutoFlush = true };

            try
            {
                while (!ct.IsCancellationRequested)
                {
                    var line = await reader.ReadLineAsync(ct);
                    if (line is null)
                        break; // Client disconnected cleanly
                    if (string.IsNullOrWhiteSpace(line))
                        continue;

                    var ack = ProcessLine(line);
                    var ackJson = JsonSerializer.Serialize(ack);
                    await writer.WriteLineAsync(ackJson);
                }
            }
            catch (OperationCanceledException)
            {
            }
            catch (IOException)
            {
                // Abrupt socket disconnect
            }
            finally
            {
                _activeCombatKey = null;
                _lastSnapshotId = -1;
                // Immediately clear stale recommendations on disconnect!
                Emit(new AdvisorUpdate(
                    AdvisorUiState.WaitingForGame,
                    "Mod disconnected — stale advice cleared. Waiting to reconnect...",
                    null,
                    0,
                    DateTimeOffset.UtcNow
                ));
            }
        }
    }

    public PipeAckResponse ProcessLine(string jsonLine)
    {
        var e2eSw = Stopwatch.StartNew();
        PipeEnvelope? env;
        try
        {
            env = JsonSerializer.Deserialize<PipeEnvelope>(jsonLine, CombatSnapshot.JsonOptions);
        }
        catch (Exception ex)
        {
            e2eSw.Stop();
            Emit(new AdvisorUpdate(
                AdvisorUiState.PausedUnsupported,
                $"Paused: malformed JSON ({ex.Message})",
                null,
                e2eSw.Elapsed.TotalMilliseconds,
                DateTimeOffset.UtcNow
            ));
            return new PipeAckResponse("paused", null, "malformed_json", e2eSw.Elapsed.TotalMilliseconds, false, []);
        }

        if (env is null)
        {
            e2eSw.Stop();
            return new PipeAckResponse("paused", null, "empty_envelope", e2eSw.Elapsed.TotalMilliseconds, false, []);
        }

        if (string.Equals(env.Event, "clear", StringComparison.Ordinal))
        {
            e2eSw.Stop();
            string reason = env.Reason ?? "player_acted";
            Emit(new AdvisorUpdate(
                AdvisorUiState.ClearedStale,
                $"Advice cleared ({reason})",
                null,
                e2eSw.Elapsed.TotalMilliseconds,
                DateTimeOffset.UtcNow
            ));
            return new PipeAckResponse("cleared", null, reason, e2eSw.Elapsed.TotalMilliseconds, false, []);
        }

        if (!string.Equals(env.Event, "snapshot", StringComparison.Ordinal) || env.Payload is null)
        {
            e2eSw.Stop();
            Emit(new AdvisorUpdate(
                AdvisorUiState.PausedUnsupported,
                $"Paused: unsupported event '{env.Event}'",
                null,
                e2eSw.Elapsed.TotalMilliseconds,
                DateTimeOffset.UtcNow
            ));
            return new PipeAckResponse("paused", null, "unsupported_event", e2eSw.Elapsed.TotalMilliseconds, false, []);
        }

        var snap = env.Payload;
        string combatKey = snap.CombatId ?? $"{snap.Encounter}:{snap.Room}";
        if (_activeCombatKey is not null && _activeCombatKey != combatKey)
        {
            // Combat switched: clear stale state before scoring new combat
            _lastSnapshotId = -1;
            Emit(new AdvisorUpdate(
                AdvisorUiState.ClearedStale,
                $"Combat switched ({_activeCombatKey} -> {combatKey}) — cleared stale advice",
                null,
                0,
                DateTimeOffset.UtcNow
            ));
        }
        _activeCombatKey = combatKey;
        _lastSnapshotId = snap.SnapshotId;

        try
        {
            var result = _advisor.Advise(snap);
            e2eSw.Stop();
            double e2eMs = e2eSw.Elapsed.TotalMilliseconds;

            if (result.Status is "won" or "lost")
            {
                _activeCombatKey = null;
                Emit(new AdvisorUpdate(
                    AdvisorUiState.CombatEnded,
                    $"Combat ended ({result.Status}) — advice cleared",
                    result,
                    e2eMs,
                    DateTimeOffset.UtcNow
                ));
                return new PipeAckResponse(result.Status, snap.SnapshotId, "combat_terminal", e2eMs, false, []);
            }

            if (result.Status == "unsupported")
            {
                Emit(new AdvisorUpdate(
                    AdvisorUiState.PausedUnsupported,
                    "Paused: unsupported combat mechanic flagged by Mod",
                    result,
                    e2eMs,
                    DateTimeOffset.UtcNow
                ));
                return new PipeAckResponse("paused", snap.SnapshotId, "unsupported_mechanic", e2eMs, false, []);
            }

            Emit(new AdvisorUpdate(
                AdvisorUiState.ActiveAdvice,
                result.IsNearTie
                    ? $"Snap #{snap.SnapshotId} · Near-tie detected (top choices within 0.1%)"
                    : $"Snap #{snap.SnapshotId} · {snap.Encounter} ({snap.Room})",
                result,
                e2eMs,
                DateTimeOffset.UtcNow
            ));
            return new PipeAckResponse("ok", snap.SnapshotId, null, e2eMs, result.IsNearTie, result.Top3);
        }
        catch (ProtocolValidationException vex)
        {
            e2eSw.Stop();
            Emit(new AdvisorUpdate(
                AdvisorUiState.PausedUnsupported,
                $"Paused [{vex.Code}]: {vex.Message}",
                null,
                e2eSw.Elapsed.TotalMilliseconds,
                DateTimeOffset.UtcNow
            ));
            return new PipeAckResponse("paused", snap.SnapshotId, vex.Code, e2eSw.Elapsed.TotalMilliseconds, false, []);
        }
    }

    private void Emit(AdvisorUpdate update) => OnUpdate?.Invoke(update);

    public async ValueTask DisposeAsync()
    {
        _cts.Cancel();
        _listener.Stop();
        if (_acceptLoop is not null)
        {
            try { await _acceptLoop; } catch { }
        }
        _cts.Dispose();
    }
}
