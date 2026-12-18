using Godot;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Ftue;
using MegaCrit.Sts2.Core.Nodes.Screens.Capstones;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;

namespace SpireCoach;

// Only controls on the foreground game screen are eligible. The client cannot
// supply a node path or method name. All callbacks are rebuilt on every frame.
internal sealed class RunDecisions(RunState run, List<Func<bool>> moves)
{
    private readonly Player player = run.Players[0];
    private readonly List<object> choices = new();
    private static bool Visible(CanvasItem n) =>
        !n.IsQueuedForDeletion() && n.IsVisibleInTree() && n.Modulate.A > 0.1f;

    private static IEnumerable<T> VisibleChildren<T>(Node root) where T : CanvasItem
    {
        foreach (var child in root.GetChildren())
        {
            if (child is CanvasItem item && !Visible(item)) continue;
            if (child is T typed) yield return typed;
            foreach (var nested in VisibleChildren<T>(child)) yield return nested;
        }
    }

    private void Add(Node node, string type, string kind, string label, Action execute, int cost = 0)
    {
        if (choices.Count >= 100) return;
        choices.Add(new {type, kind, label, cost, id = node.GetInstanceId().ToString()});
        moves.Add(() => {
            GD.Print($"[SpireCoach] {type} {kind}");
            execute();
            return true;
        });
    }

    private void Button(NClickableControl b, string type, string? kind = null, string? label = null)
    {
        if (b.IsEnabled && Visible(b))
            Add(b, type, kind ?? b.GetType().Name, label ?? kind ?? type, b.ForceClick);
    }

    private void Cards(Node root)
    {
        foreach (var h in VisibleChildren<NCardHolder>(root))
        {
            if (h.CardModel is not {} card || h.Hitbox?.IsEnabled != true ||
                h.GetType().Name.StartsWith("NPreview") || !h.HasConnections(NCardHolder.SignalName.Pressed))
                continue;
            Add(h, "choose", card.GetType().Name, card.Title,
                () => h.EmitSignal(NCardHolder.SignalName.Pressed, h));
        }
    }

    private void Shop(NMerchantInventory shop)
    {
        foreach (var slot in shop.GetAllSlots())
        {
            if (!Visible(slot) || slot.Entry is not {IsStocked:true, EnoughGold:true} entry ||
                slot.Hitbox?.IsEnabled != true || (slot is NMerchantPotion && !player.HasOpenPotionSlots))
                continue;
            var kind = slot.GetType().Name;
            string label = entry switch {
                MerchantCardEntry c => c.CreationResult?.Card?.Title ?? kind,
                MerchantRelicEntry r => r.Model?.Title.GetFormattedText() ?? kind,
                MerchantPotionEntry p => p.Model?.Title.GetFormattedText() ?? kind,
                _ => kind
            };
            Add(slot, "buy", kind, label, () => _ = entry.OnTryPurchaseWrapper(shop.Inventory, false), entry.Cost);
        }
        foreach (var b in VisibleChildren<NClickableControl>(shop))
            if (b.GetType().Name == "NBackButton") Button(b, "leave_shop");
    }

    private void Options(Node root, bool selection)
    {
        foreach (var b in VisibleChildren<NClickableControl>(root).Where(b => b.IsEnabled))
        {
            switch (b)
            {
                case NRewardButton r when r.Reward is {} reward:
                    if (reward is PotionReward && !player.HasOpenPotionSlots) break;
                    Button(b, "reward", reward.GetType().Name,
                        reward is GoldReward gold ? gold.Amount.ToString() : reward.GetType().Name);
                    break;
                case NProceedButton proceed:
                    Button(b, proceed.IsSkip ? "skip" : "proceed");
                    break;
                case NEventOptionButton e when e.Option is {IsLocked:false} opt:
                    if (opt.WillKillPlayer?.Invoke(player) != true)
                        Button(b, opt.IsProceed ? "proceed" : "event", opt.TextKey ?? "Event",
                            opt.Title?.GetFormattedText());
                    break;
                case NRestSiteButton rest when rest.Option is {IsEnabled:true} option:
                    Button(b, "camp", option.OptionId);
                    break;
                case NConfirmButton when selection:
                    Button(b, "confirm");
                    break;
                default:
                    switch (b.GetType().Name)
                    {
                        case "NAncientDialogueHitbox": Button(b, "dialogue"); break;
                        case "NTreasureButton": Button(b, "chest"); break;
                        case "NTreasureRoomRelicHolder":
                        case "NRelicBasicHolder" when selection: Button(b, "relic"); break;
                        case "NCardRewardAlternativeButton":
                        case "NChoiceSelectionSkipButton": Button(b, "skip"); break;
                    }
                    break;
            }
        }
        if (selection)
        {
            foreach (var bundle in VisibleChildren<NCardBundle>(root))
                Add(bundle, "bundle", "Bundle", "Bundle", () => bundle.EmitSignal(NCardBundle.SignalName.Clicked, bundle));
            Cards(root);
        }
    }

    public object? Read(bool inCombat)
    {
        var scene = NRun.Instance;
        if (scene == null) return new {status="busy"};
        var modal = NModalContainer.Instance?.OpenModal;
        var overlay = NOverlayStack.Instance?.Peek() as Node;
        var map = NMapScreen.Instance;
        Node? root;
        // Never confirm account, settings, disconnect or abandon-run dialogs.
        if (modal is NFtue tutorial && modal is not NAcceptTutorialsFtue)
        {
            root = tutorial;
            foreach (var button in VisibleChildren<NFtueConfirmButton>(root))
                Button(button, "confirm");
            if (choices.Count == 0) return new {status="manual", screen=root.GetType().Name};
        }
        else if (modal != null)
            return new {status="manual", screen=modal.GetType().Name};
        else if (NCapstoneContainer.Instance?.InUse == true ||
                 NGame.Instance?.InspectCardScreen?.Visible == true ||
                 NGame.Instance?.InspectRelicScreen?.Visible == true ||
                 NGame.Instance?.FeedbackScreen?.Visible == true)
            return new {status="manual", screen="UserOverlay"};
        else if (map?.IsOpen == true)
        {
            if (!map.IsTravelEnabled || map.IsTraveling) return new {status="busy"};
            root = map;
            foreach (var point in VisibleChildren<NMapPoint>(map))
                if (point.State == MapPointState.Travelable)
                    Add(point, "travel", point.Point.PointType.ToString(), point.Point.coord.ToString(),
                        () => map.OnMapPointSelectedLocally(point));
        }
        else if (overlay != null)
        {
            root = overlay;
            var name = root.GetType().Name;
            bool selection = root.GetType().Namespace?.EndsWith(".CardSelection") == true ||
                name is "NChooseARelicSelection" or "NTreasureRoomRelicCollection";
            if (root is NRewardsScreen || selection) Options(root, selection);
            else return new {status="manual", screen=name};
        }
        else if (inCombat)
        {
            if (NPlayerHand.Instance is not {IsInCardSelection:true} hand) return null;
            root = hand;
            Options(root, true);
        }
        else if (scene.MerchantRoom is {} merchant && Visible(merchant))
        {
            root = merchant;
            if (merchant.Inventory?.IsOpen == true)
            {
                root = merchant.Inventory;
                Shop(merchant.Inventory);
            }
            else
            {
                if (merchant.ProceedButton.IsEnabled) Add(root, "shop", "open", "shop", merchant.OpenInventory);
                Button(merchant.ProceedButton, "proceed");
            }
        }
        else
        {
            root = (Node?)scene.EventRoom ?? (Node?)scene.RestSiteRoom ?? (Node?)scene.TreasureRoom ?? scene.CombatRoom;
            if (root == null) return new {status="busy"};
            Options(root, false);
        }
        return new {
            status = choices.Count > 0 ? "run" : "busy",
            screen = root.GetType().Name, act = run.CurrentActIndex + 1, floor = run.TotalFloor,
            hp = player.Creature.CurrentHp, max_hp = player.Creature.MaxHp, gold = player.Gold,
            deck = player.Deck.Cards.Select(c => c.GetType().Name).ToArray(), actions = choices,
            controls = choices.Count > 0 ? null : VisibleChildren<NClickableControl>(root)
                .Where(b => b.IsEnabled).Select(b => b.GetType().Name).Distinct().Take(15).ToArray()
        };
    }
}
