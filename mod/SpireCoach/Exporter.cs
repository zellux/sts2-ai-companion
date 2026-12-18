using System.Net;
using System.Net.Sockets;
using System.Text.Json;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Runs;

namespace SpireCoach;

[ModInitializer(nameof(Start))]
public static class Exporter
{
    private static readonly IPEndPoint Destination = new(IPAddress.Loopback, 47222);
    private static readonly Socket Sender = new(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp)
        { Blocking = false };
    private static ulong next;
    private static string? version;
    private static string? error;

    public static void Start()
    {
        using var info = JsonDocument.Parse(File.ReadAllText(
            Path.Combine(Path.GetDirectoryName(typeof(CardModel).Assembly.Location)!, "..", "release_info.json")));
        version = info.RootElement.GetProperty("version").GetString();
        ((SceneTree)Engine.GetMainLoop()).ProcessFrame += Tick;
        GD.Print($"[SpireCoach] listening to frames on {version}");
    }

    private static void Tick()
    {
        var now = Time.GetTicksMsec();
        if (now < next) return;
        next = now + 80;
        try
        {
            object snapshot;
            try { snapshot = Capture(); }
            catch (Exception ex)
            {
                if (error != ex.Message) GD.PrintErr($"[SpireCoach] {ex}");
                error = ex.Message;
                snapshot = new { status = "error", reason = ex.GetType().Name };
                next = now + 500;
            }
            Sender.SendTo(JsonSerializer.SerializeToUtf8Bytes(new {
                version, time = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(), snapshot
            }), Destination);
        }
        catch (SocketException) { /* Drop a frame instead of blocking the game. */ }
        catch (Exception ex)
        {
            next = now + 1000;
            if (error != ex.Message) GD.PrintErr($"[SpireCoach] {ex}");
            error = ex.Message;
        }
    }

    private static object[] Powers(Creature c) => c.Powers.Where(p => p.IsVisible)
        .Select(p => new object[]{p.GetType().Name.Replace("Power", ""), p.Amount}).ToArray();

    private static object Card(CardModel c, int id)
    {
        int Value(string key, int fallback = 0) =>
            c.DynamicVars.TryGetValue(key, out var v) ? v.IntValue : fallback;
        return new {
            id, kind = c.GetType().Name, label = c.Title, card_type = c.Type.ToString(),
            cost = c.EnergyCost.GetWithModifiers(CostModifiers.All), is_x_cost = c.EnergyCost.CostsX,
            upgraded = c.CurrentUpgradeLevel, gains_block = Value("Block") > 0,
            keywords = c.Keywords.Select(k => k.ToString()), target_type = c.TargetType.ToString(),
            preview = new { damage = Value("Damage"), block = Value("Block"), cards = Value("Cards"),
                repeat = Value("Repeat", 1), vulnerable = Value("VulnerablePower"),
                weak = Value("WeakPower"), strength = Value("StrengthPower") }
        };
    }

    private static object Capture()
    {
        if (version != "v0.111.1") return new {status = "version"};
        var cm = CombatManager.Instance;
        var rm = RunManager.Instance;
        if (!cm.IsInProgress || cm.IsOverOrEnding) return new {status = "idle"};
        var state = cm.DebugOnlyGetState();
        var run = rm.DebugOnlyGetState();
        if (state == null || run == null || rm.NetService.Type != NetGameType.Singleplayer ||
            state.Players.Count != 1 || run.AscensionLevel != 0 || run.CurrentActIndex != 0 ||
            state.Players[0].Character.GetType().Name != "Ironclad") return new {status = "unsupported"};
        var p = state.Players[0];
        var pc = p.PlayerCombatState;
        var me = p.Creature;
        var targets = state.HittableEnemies.ToArray();
        if (pc == null || targets.Length == 0 || cm.IsStarting || cm.IsPaused || cm.PlayerActionsDisabled ||
            cm.EndingPlayerTurnPhaseOne || cm.EndingPlayerTurnPhaseTwo || !cm.IsPartOfPlayerTurn(p) ||
            cm.IsPlayerReadyToEndTurn(p) || rm.ActionExecutor.IsRunning || cm.IsExecutingCardOrPotionEffect(p) ||
            NPlayerHand.Instance?.IsInCardSelection != false) return new {status = "busy"};

        var hand = pc.Hand.Cards;
        var actions = new List<object>();
        for (int i = 0; i < hand.Count; i++)
        {
            var card = hand[i];
            if (!card.CanPlay()) continue;
            if (card.TargetType == TargetType.AnyEnemy)
            {
                for (int j = 0; j < targets.Length; j++)
                    if (card.IsValidTarget(targets[j]))
                        actions.Add(new {type = "play", slot = i, card_id = i, target = j + 1});
            }
            else if (card.IsValidTarget(null))
                actions.Add(new {type = "play", slot = i, card_id = i, target = (int?)null});
        }
        actions.Add(new {type = "end"});
        static string[] Pile(CardPile pile) => pile.Cards.Select(c => c.GetType().Name).Order().ToArray();
        return new {
            status = "play", room = state.Encounter?.RoomType.ToString(), round = state.RoundNumber,
            energy = pc.Energy, max_energy = pc.MaxEnergy,
            player = new {hp = me.CurrentHp, max_hp = me.MaxHp, block = me.Block, powers = Powers(me)},
            hand = hand.Select(Card).ToArray(), actions,
            relics = p.Relics.Select(r => r.GetType().Name),
            potions = p.Potions.Select(b => new {kind = b.GetType().Name}),
            draw_count = pc.DrawPile.Cards.Count, discard_count = pc.DiscardPile.Cards.Count,
            exhaust_count = pc.ExhaustPile.Cards.Count,
            draw_pile = Pile(pc.DrawPile), discard_pile = Pile(pc.DiscardPile), exhaust_pile = Pile(pc.ExhaustPile),
            enemies = targets.Select((e, i) => new {
                id = i + 1, kind = e.Name, hp = e.CurrentHp, max_hp = e.MaxHp, block = e.Block,
                powers = Powers(e), intents = e.Monster!.NextMove.Intents.Select(intent => new {
                    kind = intent.IntentType.ToString(),
                    attack = intent is AttackIntent a ? new[]{a.GetSingleDamage(new[]{me}, e), a.Repeats} : null
                })
            })
        };
    }
}
