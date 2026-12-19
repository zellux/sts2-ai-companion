using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace SpireCoach;

internal static class RunFeatures
{
    internal static object Card(CardModel card) => new {
        kind = card.GetType().Name, card_type = card.Type.ToString(),
        cost = card.EnergyCost.GetWithModifiers(CostModifiers.All),
        is_x_cost = card.EnergyCost.CostsX, upgraded = card.CurrentUpgradeLevel,
        upgradable = card.IsUpgradable
    };

    internal static object Snapshot(RunState run)
    {
        var player = run.Players[0];
        return new {
            act_index = run.CurrentActIndex, act_floor = run.ActFloor, total_floor = run.TotalFloor,
            boss_id = run.Act.BossEncounter?.Id.Entry,
            hp = player.Creature.CurrentHp, max_hp = player.Creature.MaxHp, gold = player.Gold,
            max_energy = player.MaxEnergy, potion_slots = player.PotionSlots.Count,
            deck = player.Deck.Cards.Select(Card),
            relic_display = player.Relics.Select(r => new object?[] {
                r.ShowCounter ? r.DisplayAmount : null, r.Status.ToString(), r.IsMelted
            }),
            relics = player.Relics.Select(r => new {kind = r.GetType().Name}),
            potions = player.Potions.Select(p => new {kind = p.GetType().Name, slot = player.GetPotionSlotIndex(p)})
        };
    }

    // Match the training bridge's breadth-first count of distinct visible descendants.
    internal static object Route(MapPoint start, bool expand = true)
    {
        var seen = new HashSet<MapPoint> {start};
        var queue = new Queue<(MapPoint, int)>();
        queue.Enqueue((start, 0));
        var counts = new Dictionary<string, int>();
        var distance = new Dictionary<string, int>();
        while (queue.TryDequeue(out var item))
        {
            var (point, depth) = item;
            if (depth == 4) continue;
            foreach (var child in point.Children)
            {
                if (!seen.Add(child)) continue;
                var kind = child.PointType.ToString();
                counts[kind] = counts.GetValueOrDefault(kind) + 1;
                distance.TryAdd(kind, depth + 1);
                queue.Enqueue((child, depth + 1));
            }
        }
        return new {
            type = "choose_node", point_type = start.PointType.ToString(),
            children = expand ? start.Children.Select(child => Route(child, false)).ToArray() : null,
            col = start.coord.col, row = start.coord.row,
            lookahead = new {
                monsters_4 = counts.GetValueOrDefault("Monster"), elites_4 = counts.GetValueOrDefault("Elite"),
                rests_4 = counts.GetValueOrDefault("RestSite"), shops_4 = counts.GetValueOrDefault("Shop"),
                unknowns_4 = counts.GetValueOrDefault("Unknown"), dist_rest = distance.GetValueOrDefault("RestSite", 9),
                dist_elite = distance.GetValueOrDefault("Elite", 9), dist_shop = distance.GetValueOrDefault("Shop", 9)
            }
        };
    }
}
