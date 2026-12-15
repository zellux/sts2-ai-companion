using System.Text.Json;
using System.Text.Json.Serialization;

namespace STS2Companion.Core.Protocol;

public sealed record PowerEntry(string Name, int Amount);

public sealed class PowerEntryConverter : JsonConverter<PowerEntry>
{
    public override PowerEntry Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.StartArray)
        {
            reader.Read();
            var name = reader.GetString() ?? "__UNKNOWN__";
            reader.Read();
            var amount = reader.GetInt32();
            reader.Read(); // EndArray
            if (reader.TokenType != JsonTokenType.EndArray)
                throw new JsonException("Expected EndArray for PowerEntry tuple.");
            return new PowerEntry(name, amount);
        }

        if (reader.TokenType == JsonTokenType.StartObject)
        {
            string name = "__UNKNOWN__";
            int amount = 0;
            while (reader.Read() && reader.TokenType != JsonTokenType.EndObject)
            {
                if (reader.TokenType != JsonTokenType.PropertyName) continue;
                var prop = reader.GetString();
                reader.Read();
                if (prop == "name") name = reader.GetString() ?? "__UNKNOWN__";
                else if (prop == "amount") amount = reader.GetInt32();
            }
            return new PowerEntry(name, amount);
        }

        throw new JsonException($"Unexpected token {reader.TokenType} for PowerEntry.");
    }

    public override void Write(Utf8JsonWriter writer, PowerEntry value, JsonSerializerOptions options)
    {
        writer.WriteStartArray();
        writer.WriteStringValue(value.Name);
        writer.WriteNumberValue(value.Amount);
        writer.WriteEndArray();
    }
}

public sealed class CardPreviewDto
{
    [JsonPropertyName("damage")] public int Damage { get; set; }
    [JsonPropertyName("block")] public int Block { get; set; }
    [JsonPropertyName("cards")] public int Cards { get; set; }
    [JsonPropertyName("energy")] public int Energy { get; set; }
    [JsonPropertyName("repeat")] public int Repeat { get; set; } = 1;
    [JsonPropertyName("hp_loss")] public int HpLoss { get; set; }
    [JsonPropertyName("vulnerable")] public int Vulnerable { get; set; }
    [JsonPropertyName("weak")] public int Weak { get; set; }
    [JsonPropertyName("strength")] public int Strength { get; set; }
}

public sealed class CardDto
{
    [JsonPropertyName("id")] public int Id { get; set; }
    [JsonPropertyName("kind")] public string Kind { get; set; } = "__UNKNOWN__";
    [JsonPropertyName("card_type")] public string CardType { get; set; } = "__UNKNOWN__";
    [JsonPropertyName("target_type")] public string TargetType { get; set; } = "__UNKNOWN__";
    [JsonPropertyName("cost")] public int Cost { get; set; }
    [JsonPropertyName("is_x_cost")] public bool IsXCost { get; set; }
    [JsonPropertyName("upgraded")] public int Upgraded { get; set; }
    [JsonPropertyName("gains_block")] public bool GainsBlock { get; set; }
    [JsonPropertyName("keywords")] public List<string>? Keywords { get; set; }
    [JsonPropertyName("preview")] public CardPreviewDto? Preview { get; set; }
}

public sealed class IntentDto
{
    [JsonPropertyName("kind")] public string Kind { get; set; } = "__UNKNOWN__";
    [JsonPropertyName("attack")] public int[]? Attack { get; set; }
}

public sealed class PlayerDto
{
    [JsonPropertyName("id")] public int Id { get; set; }
    [JsonPropertyName("hp")] public int Hp { get; set; }
    [JsonPropertyName("max_hp")] public int MaxHp { get; set; }
    [JsonPropertyName("block")] public int Block { get; set; }
    [JsonPropertyName("powers")] public List<PowerEntry>? Powers { get; set; }
}

public sealed class EnemyDto
{
    [JsonPropertyName("id")] public int Id { get; set; }
    [JsonPropertyName("kind")] public string Kind { get; set; } = string.Empty;
    [JsonPropertyName("hp")] public int Hp { get; set; }
    [JsonPropertyName("max_hp")] public int MaxHp { get; set; }
    [JsonPropertyName("block")] public int Block { get; set; }
    [JsonPropertyName("intents")] public List<IntentDto>? Intents { get; set; }
    [JsonPropertyName("powers")] public List<PowerEntry>? Powers { get; set; }
}

public sealed class PotionDto
{
    [JsonPropertyName("slot")] public int Slot { get; set; }
    [JsonPropertyName("kind")] public string Kind { get; set; } = "__UNKNOWN__";
    [JsonPropertyName("usage")] public string Usage { get; set; } = string.Empty;
}

public sealed class DecisionDto
{
    [JsonPropertyName("min")] public int Min { get; set; }
    [JsonPropertyName("max")] public int Max { get; set; }
    [JsonPropertyName("picked_count")] public int PickedCount { get; set; }
    [JsonPropertyName("options_count")] public int OptionsCount { get; set; }
    [JsonPropertyName("prompt_source")] public string PromptSource { get; set; } = string.Empty;
    [JsonPropertyName("prompt_text")] public string PromptText { get; set; } = "__NONE__";
}

public sealed class ActionDto
{
    [JsonPropertyName("type")] public string Type { get; set; } = string.Empty;
    [JsonPropertyName("slot")] public int? Slot { get; set; }
    [JsonPropertyName("card_id")] public int? CardId { get; set; }
    [JsonPropertyName("target")] public int? Target { get; set; }
    [JsonPropertyName("potion_kind")] public string? PotionKind { get; set; }
    [JsonPropertyName("card")] public CardDto? Card { get; set; }
    [JsonPropertyName("preview")] public CardPreviewDto? Preview { get; set; }
}

public sealed class CombatSnapshot
{
    [JsonPropertyName("protocol_version")] public string ProtocolVersion { get; set; } = string.Empty;
    [JsonPropertyName("game_version")] public string GameVersion { get; set; } = string.Empty;
    [JsonPropertyName("snapshot_id")] public long SnapshotId { get; set; }
    [JsonPropertyName("combat_id")] public string? CombatId { get; set; }
    [JsonPropertyName("status")] public string Status { get; set; } = string.Empty;
    [JsonPropertyName("encounter")] public string Encounter { get; set; } = string.Empty;
    [JsonPropertyName("room")] public string Room { get; set; } = "Monster";
    [JsonPropertyName("round")] public int Round { get; set; }
    [JsonPropertyName("energy")] public int Energy { get; set; }
    [JsonPropertyName("max_energy")] public int MaxEnergy { get; set; } = 3;
    [JsonPropertyName("player")] public PlayerDto Player { get; set; } = new();
    [JsonPropertyName("enemies")] public List<EnemyDto> Enemies { get; set; } = new();
    [JsonPropertyName("hand")] public List<CardDto> Hand { get; set; } = new();
    [JsonPropertyName("draw_count")] public int DrawCount { get; set; }
    [JsonPropertyName("discard_count")] public int DiscardCount { get; set; }
    [JsonPropertyName("exhaust_count")] public int ExhaustCount { get; set; }
    [JsonPropertyName("draw_pile")] public List<string>? DrawPile { get; set; }
    [JsonPropertyName("discard_pile")] public List<string>? DiscardPile { get; set; }
    [JsonPropertyName("exhaust_pile")] public List<string>? ExhaustPile { get; set; }
    [JsonPropertyName("deck")] public List<string>? Deck { get; set; }
    [JsonPropertyName("relics")] public List<string>? Relics { get; set; }
    [JsonPropertyName("potions")] public List<PotionDto>? Potions { get; set; }
    [JsonPropertyName("decision")] public DecisionDto? Decision { get; set; }
    [JsonPropertyName("actions")] public List<ActionDto> Actions { get; set; } = new();

    public static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = false,
        Converters = { new PowerEntryConverter() },
    };
}

public sealed class PipeEnvelope
{
    [JsonPropertyName("event")] public string Event { get; set; } = string.Empty;
    [JsonPropertyName("reason")] public string? Reason { get; set; }
    [JsonPropertyName("payload")] public CombatSnapshot? Payload { get; set; }
}
