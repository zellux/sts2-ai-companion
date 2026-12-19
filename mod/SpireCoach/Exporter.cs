using System.IO.Compression;
using System.Net;
using System.Net.Sockets;
using System.Text.Json;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.Multiplayer;

namespace SpireCoach;

[ModInitializer(nameof(Start))]
public static class Exporter
{
    private static readonly IPEndPoint Destination = new(IPAddress.Loopback, 47222);
    private static readonly Socket Sender = new(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp)
        { Blocking = false };
    private static readonly DecisionGate Gate = new();
    private static CombatState? combat;
    private static string? battle;
    private static RunState? activeRun;
    private static StartRun? launch;
    private static string? session;
    private static ulong next;
    private static bool returning;
    private static string? version;
    private static string? error;

    public static void Start()
    {
        using var info = JsonDocument.Parse(File.ReadAllText(
            Path.Combine(Path.GetDirectoryName(typeof(CardModel).Assembly.Location)!, "..", "release_info.json")));
        version = info.RootElement.GetProperty("version").GetString();
        Sender.Connect(Destination);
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
            var moves = new List<Func<bool>>();
            try { snapshot = Capture(moves); }
            catch (Exception ex)
            {
                if (error != ex.Message) GD.PrintErr($"[SpireCoach] {ex}");
                error = ex.Message;
                moves.Clear();
                snapshot = new { status = "error", reason = ex.GetType().Name };
                next = now + 500;
            }
            var data = JsonSerializer.SerializeToElement(snapshot);
            var token = Gate.Update(Sender, moves.Count == 0 ? null : session + battle + data.GetRawText(), moves, now);
            var packet = JsonSerializer.SerializeToUtf8Bytes(new {
                version, time = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(), snapshot = data, session, battle, token
            });
            if (packet.Length > 8000)
            {
                using var buffer = new MemoryStream();
                using (var zip = new GZipStream(buffer, CompressionLevel.Fastest))
                    zip.Write(packet);
                packet = buffer.ToArray();
            }
            Sender.Send(packet);
        }
        catch (SocketException) { /* Drop a frame instead of blocking the game. */ }
        catch (Exception ex)
        {
            next = now + 1000;
            if (error != ex.Message) GD.PrintErr($"[SpireCoach] {ex}");
            error = ex.Message;
        }
    }

    private static string PowerKind(string name) =>
        name.EndsWith("Power", StringComparison.Ordinal) ? name[..^5] : name;

    private static object[] Powers(Creature c) => c.Powers.Where(p => p.IsVisible)
        .Select(p => new object[]{PowerKind(p.GetType().Name), p.Amount}).ToArray();

    // Assign opaque IDs only to visible cards. Moving a card between slots keeps its identity.
    private sealed record CardIdentity(int Value);
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<CardModel, CardIdentity> CardIds = new();
    private static int nextCardId;
    private static int CardId(CardModel card) => CardIds.GetValue(card, _ => new(++nextCardId)).Value;

    // Query the game's display API on a copy. Never leave a hovered target on the real card.
    private static Dictionary<string, int> Preview(CardModel card, CardPreviewMode mode, Creature? target)
    {
        var vars = card.DynamicVars.Clone(card);
        vars.ClearPreview();
        card.UpdateDynamicVarPreview(mode, target, vars);
        return vars.ToDictionary(pair => pair.Key, pair => (int)pair.Value.PreviewValue);
    }

    internal static object Card(CardModel c) => new {
        id = CardId(c), kind = c.GetType().Name, label = c.Title, card_type = c.Type.ToString(),
        cost = c.EnergyCost.GetWithModifiers(CostModifiers.All), is_x_cost = c.EnergyCost.CostsX,
        upgraded = c.CurrentUpgradeLevel, gains_block = c.GainsBlock,
        keywords = c.Keywords.Select(k => k.ToString()), target_type = c.TargetType.ToString(),
        preview_vars = Preview(c, CardPreviewMode.Normal, null)
    };

    private static object Capture(List<Func<bool>> moves)
    {
        if (version != "v0.111.1") return new {status = "version"};
        var cm = CombatManager.Instance;
        var rm = RunManager.Instance;
        var run = rm.DebugOnlyGetState();
        // Ordinary clients disarm on finished. Only the explicit series client
        // can request a return after the game has displayed its own result.
        if (!rm.IsCleaningUp && run != null && run.GameMode == GameMode.Standard &&
            rm.NetService?.Type == NetGameType.Singleplayer && run.Players.Count == 1 &&
            run.AscensionLevel == 0 && run.Players[0].Character.GetType().Name == "Ironclad" &&
            NOverlayStack.Instance?.Peek() is NGameOverScreen end && end.IsVisibleInTree() &&
            NModalContainer.Instance?.OpenModal == null && NGame.Instance is {} game)
        {
            battle = null;
            launch = null;
            session ??= Guid.NewGuid().ToString("N");
            if (returning) return new {status = "finished"};
            var won = rm.History?.Win ?? run.CurrentRoom?.IsVictoryRoom ?? false;
            var resultId = end.GetInstanceId().ToString();
            var nextButton = end.GetNodeOrNull<NClickableControl>("%ContinueButton");
            var menuButton = end.GetNodeOrNull<NClickableControl>("%MainMenuButton");
            if (nextButton is {IsEnabled:true} || menuButton is {IsEnabled:true})
            {
                moves.Add(() => {
                    returning = true;
                    GD.Print($"[SpireCoach] series result={resultId} won={won}");
                    _ = game.ReturnToMainMenuAfterRun();
                    return true;
                });
            }
            return new {status = "finished", screen = "GameOver", won, result_id = resultId,
                floor = run.TotalFloor, act = run.CurrentActIndex + 1,
                actions = new[] {new {type = "return_menu"}}};
        }
        returning = false;
        if (run == null || !rm.IsInProgress || rm.IsCleaningUp || run.IsGameOver)
        {
            combat = null;
            battle = null;
            activeRun = null;
            if (run?.IsGameOver == true || rm.IsCleaningUp)
            {
                // Keep the run identity until the result screen finishes animating.
                launch = null;
                return new {status = "finished"};
            }
            launch ??= new StartRun();
            session = launch.Id;
            return launch.Read(moves);
        }
        if (!ReferenceEquals(activeRun, run))
        {
            activeRun = run;
            session = launch?.Loading == true ? launch.Id : Guid.NewGuid().ToString("N");
            launch = null;
        }
        if (rm.NetService == null || run.Players.Count == 0) return new {status = "busy"};
        if (run.GameMode != GameMode.Standard || rm.NetService.Type != NetGameType.Singleplayer || run.Players.Count != 1 ||
            run.AscensionLevel != 0 || run.Players[0].Character.GetType().Name != "Ironclad")
            return new {status="unsupported"};
        var state = cm.IsInProgress && !cm.IsOverOrEnding ? cm.DebugOnlyGetState() : null;
        if (state == null)
        {
            combat = null;
            battle = null;
        }
        var screen = new RunDecisions(run, moves).Read(state);
        if (screen != null) return screen;
        if (state == null || state.Players.Count != 1) return new {status="busy"};
        if (!ReferenceEquals(combat, state))
        {
            combat = state;
            battle = Guid.NewGuid().ToString("N");
        }
        var p = state.Players[0];
        var pc = p.PlayerCombatState;
        var me = p.Creature;
        var targets = state.HittableEnemies.ToArray();
        if (rm.ActionQueueSynchronizer.CombatState != ActionSynchronizerCombatState.PlayPhase ||
            pc == null || cm.IsStarting || cm.IsPaused || cm.PlayerActionsDisabled ||
            cm.EndingPlayerTurnPhaseOne || cm.EndingPlayerTurnPhaseTwo || !cm.IsPartOfPlayerTurn(p) ||
            cm.IsPlayerReadyToEndTurn(p) || rm.ActionExecutor.IsRunning || cm.IsExecutingCardOrPotionEffect(p) ||
            NPlayerHand.Instance?.IsInCardSelection != false || NCombatRoom.Instance?.Ui?.EndTurnButton == null) return new {status = "busy"};

        // A downed Test Subject respawns on the enemy turn. There are no
        // hittable targets, but self cards and ending the turn remain legal.
        if (targets.Length == 0 && (state.Enemies.Count == 0 ||
            NCombatRoom.Instance.Ui.EndTurnButton.IsEnabled != true))
            return new {status = "busy"};

        if (NPlayerHand.Instance.InCardPlay || NPlayerHand.Instance.CurrentMode != NPlayerHand.Mode.Play ||
            NOverlayStack.Instance?.ScreenCount > 0 || NModalContainer.Instance?.OpenModal != null)
            return new {status = "manual"};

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
                    {
                        var target = targets[j];
                        actions.Add(new {type = "play", slot = i, card_id = CardId(card), target = j + 1,
                            preview_vars = Preview(card, CardPreviewMode.MultiCreatureTargeting, target)});
                        moves.Add(() => card.TryManualPlay(target));
                    }
            }
            else if (card.IsValidTarget(null))
            {
                actions.Add(new {type = "play", slot = i, card_id = CardId(card), target = (int?)null,
                    preview_vars = Preview(card, CardPreviewMode.MultiCreatureTargeting, null)});
                moves.Add(() => card.TryManualPlay(null));
            }
        }
        foreach (var potion in p.Potions)
        {
            if (potion.IsQueued || potion.Usage is not (PotionUsage.CombatOnly or PotionUsage.AnyTime)) continue;
            void Offer(Creature? target, int? id)
            {
                if (!potion.IsValidTarget(target)) return;
                actions.Add(new {type="potion", slot=p.GetPotionSlotIndex(potion), target=id,
                    potion_kind=potion.GetType().Name, label=potion.Title.GetFormattedText()});
                moves.Add(() => { potion.EnqueueManualUse(target); return true; });
            }
            if (potion.TargetType == TargetType.AnyEnemy)
                for (int j = 0; j < targets.Length; j++) Offer(targets[j], j + 1);
            else if (potion.IsValidTarget(null)) Offer(null, null);
            else Offer(me, null);
        }
        actions.Add(new {type = "end"});
        moves.Add(() => {
            NCombatRoom.Instance.Ui.EndTurnButton.CallReleaseLogic();
            return true;
        });
        return View(run, state, actions);
    }

    internal static object View(RunState run, CombatState state, List<object> actions)
    {
        var p = state.Players[0];
        var pc = p.PlayerCombatState!;
        var me = p.Creature;
        var targets = state.HittableEnemies.ToArray();
        static string[] Pile(CardPile pile) => pile.Cards.Select(c => c.GetType().Name).Order().ToArray();
        return new {
            status = "play", run = RunFeatures.Snapshot(run), phase_verified = true, act = run.CurrentActIndex + 1, floor = run.TotalFloor, room = state.Encounter?.RoomType.ToString(), round = state.RoundNumber,
            energy = pc.Energy, max_energy = pc.MaxEnergy,
            player = new {hp = me.CurrentHp, max_hp = me.MaxHp, block = me.Block, powers = Powers(me)},
            lost_hp_this_turn = CombatManager.Instance.History.Entries.OfType<DamageReceivedEntry>()
                .Any(entry => entry.Receiver == me && entry.HappenedThisTurn(state) && entry.Result.UnblockedDamage > 0),
            hand = pc.Hand.Cards.Select(Card).ToArray(), actions,
            relics = p.Relics.Select(r => r.GetType().Name),
            potions = p.Potions.Select(b => new {kind = b.GetType().Name, slot = p.GetPotionSlotIndex(b)}),
            draw_count = pc.DrawPile.Cards.Count, discard_count = pc.DiscardPile.Cards.Count,
            exhaust_count = pc.ExhaustPile.Cards.Count,
            draw_pile = Pile(pc.DrawPile), discard_pile = Pile(pc.DiscardPile), exhaust_pile = Pile(pc.ExhaustPile),
            enemies = targets.Select((e, i) => new {
                id = i + 1, kind = e.Name, monster_id = e.Monster!.Id.Entry, hp = e.CurrentHp, max_hp = e.MaxHp, block = e.Block,
                powers = Powers(e), intents = e.Monster!.NextMove.Intents.Select(intent => new {
                    kind = intent.IntentType.ToString(),
                    attack = intent is AttackIntent a ? new[]{a.GetSingleDamage(new[]{me}, e), a.Repeats} : null
                })
            })
        };
    }
}
