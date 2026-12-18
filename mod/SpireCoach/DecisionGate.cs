using System.Net.Sockets;
using System.Text.Json;

namespace SpireCoach;

// A reply names one currently legal action, never a card or target supplied by the client.
internal sealed class DecisionGate
{
    private string? previous;
    private string? token;
    private ulong lastTick;
    private ulong readyAt;
    private readonly byte[] buffer = new byte[512];

    public string? Update(Socket socket, string? state, List<Func<bool>> moves, ulong now)
    {
        if (state == null || state != previous || now - lastTick > 500)
        {
            previous = state;
            token = state == null ? null : Guid.NewGuid().ToString("N");
            readyAt = now + 400;
        }
        lastTick = now;
        for (int n = 0; n < 8 && socket.Available > 0; n++)
        {
            int size = socket.Receive(buffer);
            if (token == null || now < readyAt) continue;
            try
            {
                using var json = JsonDocument.Parse(buffer.AsMemory(0, size));
                var cmd = json.RootElement;
                if (cmd.ValueKind != JsonValueKind.Object ||
                    !cmd.TryGetProperty("token", out var key) || key.ValueKind != JsonValueKind.String ||
                    key.GetString() != token ||
                    !cmd.TryGetProperty("index", out var idx) || idx.ValueKind != JsonValueKind.Number ||
                    !idx.TryGetInt32(out int index) || index < 0 || index >= moves.Count ||
                    !cmd.TryGetProperty("time", out var stamp) || stamp.ValueKind != JsonValueKind.Number ||
                    !stamp.TryGetInt64(out var sent) ||
                    DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() - sent is < 0 or > 300) continue;

                token = null;
                var accepted = moves[index]();
                Godot.GD.Print($"[SpireCoach] action {index} accepted={accepted}");
                break;
            }
            catch (JsonException) { /* Discard malformed replies. */ }
        }
        return token;
    }
}
