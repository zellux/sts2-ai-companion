using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading.Channels;
using STS2Companion.Core.Protocol;

namespace STS2ReadOnlyExporter;

/// <summary>
/// Non-blocking loopback NDJSON client (127.0.0.1:47221) designed to run safely inside the game process.
/// Never blocks the game's render/update thread; automatically reconnects if the desktop Companion restarts.
/// </summary>
public sealed class LoopbackPublisher : IAsyncDisposable
{
    private readonly string _host;
    private readonly int _port;
    private readonly Channel<string> _outbound = Channel.CreateBounded<string>(new BoundedChannelOptions(8)
    {
        FullMode = BoundedChannelFullMode.DropOldest,
        SingleReader = true,
        SingleWriter = false,
    });
    private readonly CancellationTokenSource _cts = new();
    private readonly Task _worker;

    public bool IsConnected { get; private set; }

    public LoopbackPublisher(string host = "127.0.0.1", int port = 47221)
    {
        _host = host;
        _port = port;
        _worker = Task.Run(() => SenderLoopAsync(_cts.Token));
    }

    /// <summary>Enqueues a read-only combat snapshot without blocking the caller.</summary>
    public void PublishSnapshot(CombatSnapshot snapshot)
    {
        var env = new PipeEnvelope { Event = "snapshot", Payload = snapshot };
        string line = JsonSerializer.Serialize(env, CombatSnapshot.JsonOptions);
        _outbound.Writer.TryWrite(line);
    }

    /// <summary>Immediately signals the desktop Companion to clear stale recommendations.</summary>
    public void PublishClear(string reason = "player_acted")
    {
        var env = new PipeEnvelope { Event = "clear", Reason = reason };
        string line = JsonSerializer.Serialize(env, CombatSnapshot.JsonOptions);
        _outbound.Writer.TryWrite(line);
    }

    private async Task SenderLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            TcpClient? client = null;
            try
            {
                client = new TcpClient { NoDelay = true };
                await client.ConnectAsync(_host, _port, ct);
                IsConnected = true;

                using var stream = client.GetStream();
                using var writer = new StreamWriter(stream, new UTF8Encoding(false), 16384, leaveOpen: true) { AutoFlush = true };
                using var reader = new StreamReader(stream, Encoding.UTF8, false, 8192, leaveOpen: true);

                await foreach (var line in _outbound.Reader.ReadAllAsync(ct))
                {
                    await writer.WriteLineAsync(line);
                    // Read single-line ACK to keep TCP flow healthy; drop silently if server closes.
                    var ack = await reader.ReadLineAsync(ct);
                    if (ack is null)
                        break;
                }
            }
            catch (OperationCanceledException)
            {
                break;
            }
            catch
            {
                IsConnected = false;
                try { await Task.Delay(500, ct); } catch (OperationCanceledException) { break; }
            }
            finally
            {
                IsConnected = false;
                client?.Dispose();
            }
        }
    }

    public async ValueTask DisposeAsync()
    {
        _cts.Cancel();
        _outbound.Writer.TryComplete();
        try { await _worker; } catch { }
        _cts.Dispose();
    }
}
