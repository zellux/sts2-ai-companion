using System.Collections;
using System.Reflection;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;

namespace SpireCoach;

// The v0.111.1 event UI formats several choices into localized strings. Read
// only the backing values already displayed on this button, never a lazy RNG getter.
internal static class EventOffers
{
    private static object? Field(object model, string name) =>
        model.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model);

    private static string? Text(object value) =>
        value.GetType().GetProperty("StringValue")?.GetValue(value) as string;

    public static object Read(EventModel? model, Player player, string key, int index, RelicModel? relic)
    {
        var id = model?.GetType().Name;
        var offer = new Dictionary<string, object?>();
        if (model != null && model is not AncientEventModel)
        {
            string leaf = key.Split('.').Last();
            foreach (var (name, value) in model.DynamicVars)
                if (name is "Damage" or "Gold" or "Heal" or "HpLoss" or "UncoverFutureCost" or
                    "SoloGold" or "JoinForcesGold" or "SmallChestGold" or "LargeChestGold" or
                    "DecipherMaxHpLoss" or "Setting1Hp" or "Setting2Hp" or "Setting3Hp")
                    offer[name] = (int)value.BaseValue;
            switch (id)
            {
                case "RelicTrader" when leaf is "TOP" or "MIDDLE" or "BOTTOM":
                    int row = leaf == "TOP" ? 0 : leaf == "MIDDLE" ? 1 : 2;
                    foreach (var (field, role) in new[] {("_ownedRelics", "give_relic"), ("_newRelics", "get_relic")})
                        if (Field(model, field) is IReadOnlyList<RelicModel> list && row < list.Count)
                            offer[role] = list[row].GetType().Name;
                    break;
                case "WelcomeToWongos" when leaf == "FEATURED_ITEM":
                    offer["get_relic"] = Field(model, "_featuredItem")?.GetType().Name;
                    break;
                case "DollRoom" when !key.Contains(".pages."):
                    offer["get_relic"] = relic?.GetType().Name ?? new[] {"DaughterOfTheWind", "MrStruggles", "BingBong"}
                        .FirstOrDefault(name => ModelDb.AllRelics.Any(r => r.GetType().Name == name && r.Title.GetRawText() == key));
                    break;
                case "StoneOfAllTime" when leaf == "LIFT":
                    offer["give_potion"] = Field(model, "_drinkAndLiftPotion")?.GetType().Name;
                    break;
                case "TheFutureOfPotions":
                    if (player.Potions.ElementAtOrDefault(index) is {} potion && Field(model, "_cardTypes") is IDictionary types)
                    {
                        offer["give_potion"] = potion.GetType().Name;
                        offer["card_type"] = types[potion]?.ToString();
                    }
                    break;
                case "RanwidTheElder" when leaf == "POTION":
                    offer["give_potion"] = player.Potions.FirstOrDefault(p =>
                        p.Title.GetFormattedText() == Text(model.DynamicVars["Potion"]))?.GetType().Name;
                    break;
                case "RanwidTheElder" when leaf == "RELIC":
                    offer["give_relic"] = player.Relics.FirstOrDefault(r =>
                        r.Title.GetFormattedText() == Text(model.DynamicVars["Relic"]))?.GetType().Name;
                    break;
                case "SlipperyBridge" when leaf == "OVERCOME":
                    offer["give_card"] = Field(model, "_randomCardToLose")?.GetType().Name;
                    break;
            }
        }
        return new {ancient = model is AncientEventModel, relic_kind = relic?.GetType().Name,
                    event_id = id, offer, second = id == "WarHistorianRepy" && model?.CurrentOptions.Count == 1};
    }
}
