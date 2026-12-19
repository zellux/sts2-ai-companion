using Godot;
using MegaCrit.Sts2.Core.Models;
using System.Reflection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Nodes.Relics;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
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
    // v0.111.1 exposes no public CardModel accessor for this reward.
    private static readonly FieldInfo? SpecialCard = typeof(SpecialCardReward)
        .GetField("_card", BindingFlags.NonPublic | BindingFlags.Instance);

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

    private void Add(Node node, string type, string kind, string label, Action execute, int cost = 0, object? features = null)
    {
        if (choices.Count >= 100) return;
        choices.Add(new {type, kind, label, cost, features, id = node.GetInstanceId().ToString()});
        moves.Add(() => {
            GD.Print($"[SpireCoach] {type} {kind}");
            execute();
            return true;
        });
    }

    private void Button(NClickableControl b, string type, string? kind = null, string? label = null, object? features = null)
    {
        if (b.IsEnabled && Visible(b))
            Add(b, type, kind ?? b.GetType().Name, label ?? kind ?? type, b.ForceClick, features: features);
    }

    private static bool GridDisabled(NCardHolder holder)
    {
        for (Node? n = holder.GetParent(); n != null; n = n.GetParent())
            if (n is NCardGrid grid)
                return grid.FocusBehaviorRecursive == Control.FocusBehaviorRecursiveEnum.Disabled;
        return false;
    }

    private void Cards(Node root)
    {
        foreach (var h in VisibleChildren<NCardHolder>(root))
        {
            if (GridDisabled(h) || h.CardModel is not {} card || h.Hitbox?.IsEnabled != true ||
                h.GetType().Name.StartsWith("NPreview") || !h.HasConnections(NCardHolder.SignalName.Pressed))
                continue;
            // A highlighted grid card toggles off on the next press. Its holder
            // stays enabled, so omit it to expose the remaining multi-pick choices.
            if (h is NGridCardHolder && h.CardNode?.CardHighlight?.Material is ShaderMaterial glow &&
                glow.GetShaderParameter("width").AsSingle() > 0.001f)
                continue;
            Add(h, "choose", card.GetType().Name, card.Title,
                () => h.EmitSignal(NCardHolder.SignalName.Pressed, h), features: new {card = root is NPlayerHand ? Exporter.Card(card) : RunFeatures.Card(card)});
        }
    }

    private void Shop(NMerchantInventory shop, bool fake = false)
    {
        // Training indices are per inventory category, before filtering for affordability.
        if (shop.Inventory is not {} inventory) return;
        var cards = inventory.CardEntries.ToList();
        var relics = inventory.RelicEntries.ToList();
        var potions = inventory.PotionEntries.ToList();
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
            if (fake)
            {
                if (entry is MerchantRelicEntry { Model: {} item })
                    Add(slot, "event", $"FAKE_MERCHANT.pages.INITIAL.options.{item.Id.Entry}", label,
                        () => _ = entry.OnTryPurchaseWrapper(shop.Inventory, false), entry.Cost,
                        new {ancient = false, event_id = "FakeMerchant",
                             offer = new {Price = entry.Cost, get_relic = item.GetType().Name}});
                continue;
            }
            Add(slot, "buy", kind, label, () => _ = entry.OnTryPurchaseWrapper(shop.Inventory, false), entry.Cost,
                entry switch {
                    MerchantCardEntry c when c.CreationResult?.Card is {} card =>
                        new {index = cards.IndexOf(c), card = RunFeatures.Card(card), on_sale = c.IsOnSale},
                    MerchantRelicEntry r => new {index = relics.IndexOf(r), kind = r.Model?.GetType().Name},
                    MerchantPotionEntry p => new {index = potions.IndexOf(p), kind = p.Model?.GetType().Name},
                    _ => null
                });
        }
        foreach (var b in VisibleChildren<NClickableControl>(shop))
            if (b.GetType().Name == "NBackButton")
            {
                if (fake)
                    Button(b, "event", "FAKE_MERCHANT.pages.INITIAL.options.LEAVE",
                        features: new {ancient = false, event_id = "FakeMerchant", offer = new {}});
                else Button(b, "leave_shop");
            }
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
                        reward is GoldReward gold ? gold.Amount.ToString() : reward.GetType().Name,
                        reward switch {
                            SpecialCardReward special when SpecialCard?.GetValue(special) is CardModel returned =>
                                new {card = RunFeatures.Card(returned)},
                            PotionReward p => new {kind = p.Potion?.GetType().Name},
                            RelicReward relic => new {kind = relic.Relic?.GetType().Name},
                            _ => null
                        });
                    break;
                case NProceedButton proceed:
                    Button(b, proceed.IsSkip ? "skip" : "proceed");
                    break;
                case NEventOptionButton e when e.Option is {IsLocked:false} opt:
                    if (opt.WillKillPlayer?.Invoke(player) != true)
                        Button(b, opt.IsProceed ? "proceed" : "event", opt.TextKey ?? "Event",
                            opt.Title?.GetFormattedText(), EventOffers.Read(e.Event, player,
                                opt.TextKey ?? "Event", e.Event?.CurrentOptions.ToList().IndexOf(opt) ?? -1, opt.Relic));
                    break;
                case NRestSiteButton rest when rest.Option is {IsEnabled:true} option:
                    Button(b, "camp", option.OptionId, features: new {
                        heal_amount = option is HealRestSiteOption ? (int)HealRestSiteOption.GetHealAmount(player) : 0
                    });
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
                        case "NRelicBasicHolder" when selection:
                            var relic = VisibleChildren<NRelic>(b).FirstOrDefault()?.Model;
                            Button(b, "relic", features: new {relic_kind = relic?.GetType().Name});
                            break;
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

    public object? Read(CombatState? combat)
    {
        var scene = NRun.Instance;
        if (scene == null) return new {status="busy"};
        var modal = NModalContainer.Instance?.OpenModal;
        var overlay = NOverlayStack.Instance?.Peek() as Node;
        var map = NMapScreen.Instance;
        Node? root;
        // One-time tutorials, account prompts and menu confirmations stay manual.
        if (modal != null)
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
                        () => map.OnMapPointSelectedLocally(point), features: RunFeatures.Route(point.Point));
        }
        else if (overlay != null)
        {
            root = overlay;
            var name = root.GetType().Name;
            bool selection = root.GetType().Namespace?.EndsWith(".CardSelection") == true ||
                name is "NChooseARelicSelection" or "NTreasureRoomRelicCollection";
            // These previews cover an enabled, still-visible grid. Only the
            // foreground button is actionable until the selection is committed.
            if (name == "NDeckUpgradeSelectScreen")
            {
                // OnCardClicked disables the grid but its holders still accept
                // signals. A single smith and a multi-upgrade use separate previews.
                var single = root.GetNodeOrNull<Control>("%UpgradeSinglePreviewContainer");
                var multi = root.GetNodeOrNull<Control>("%UpgradeMultiPreviewContainer");
                if (single == null || multi == null || (single.Visible && multi.Visible))
                    return new {status="manual", screen=name};
                if (single.Visible || multi.Visible)
                {
                    var active = single.Visible ? single : multi;
                    if (active.GetNodeOrNull<NConfirmButton>("Confirm") is {} confirm)
                        Button(confirm, "confirm");
                }
                else Cards(root);
            }
            else if (name is "NDeckCardSelectScreen" or "NDeckTransformSelectScreen" &&
                root.GetNodeOrNull<Control>("%PreviewContainer") is {} preview && Visible(preview))
            {
                foreach (var button in VisibleChildren<NConfirmButton>(preview))
                    Button(button, "confirm");
            }
            else if (root is NRewardsScreen || selection) Options(root, selection);
            else return new {status="manual", screen=name};
        }
        else if (combat != null)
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
            if (scene.EventRoom != null &&
                VisibleChildren<NFakeMerchantInventory>(root).FirstOrDefault(x => x.IsOpen) is {} fake)
                Shop(fake, fake: true);
            else Options(root, false);
        }
        return new {
            status = choices.Count > 0 ? "run" : "busy",
            screen = root.GetType().Name, act = run.CurrentActIndex + 1, floor = run.TotalFloor,
            hp = player.Creature.CurrentHp, max_hp = player.Creature.MaxHp, gold = player.Gold,
            run = RunFeatures.Snapshot(run), actions = choices,
            combat_view = root is NPlayerHand && combat != null ? Exporter.View(run, combat, new()) : null,
            controls = choices.Count > 0 ? null : VisibleChildren<NClickableControl>(root)
                .Where(b => b.IsEnabled).Select(b => b.GetType().Name).Distinct().Take(15).ToArray()
        };
    }
}
