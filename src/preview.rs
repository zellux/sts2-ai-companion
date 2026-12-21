//! Both engines supply target-aware DynamicVar values. Only this module translates
//! display variables and visible hit conditions into the model's preview schema.
use super::{CardKind, Value, card_by_name, json};

pub fn summarize(
    vars: impl IntoIterator<Item = (String, i64)>,
    in_hand: Option<CardKind>,
    hand_size: usize,
    exhausted: usize,
    vulnerable_target: bool,
    lost_hp: bool,
) -> Value {
    let (mut damage, mut block, mut cards, mut energy, mut repeat) = (0, 0, 0, 0, 1);
    let (mut hp_loss, mut vulnerable, mut weak, mut strength) = (0, 0, 0, 0);
    for (key, n) in vars {
        let field = match key.as_str() {
            "Damage" | "CalculatedDamage" => &mut damage,
            "Block" | "CalculatedBlock" => &mut block,
            "Cards" => &mut cards,
            "Energy" => &mut energy,
            "Repeat" | "CalculatedHits" => &mut repeat,
            "HpLoss" => &mut hp_loss,
            "VulnerablePower" => &mut vulnerable,
            "WeakPower" => &mut weak,
            "StrengthPower" => &mut strength,
            _ => continue,
        };
        *field = (*field).max(n);
    }
    match in_hand {
        Some(CardKind::TwinStrike | CardKind::Thrash) => repeat = 2,
        Some(CardKind::Dismantle) if vulnerable_target => repeat = 2,
        Some(CardKind::Spite) if !lost_hp => repeat = 1,
        Some(CardKind::FiendFire) => {
            // The played card leaves hand before the other cards exhaust.
            let hits = hand_size.saturating_sub(1);
            if hits == 0 {
                damage = 0;
            }
            repeat = hits.max(1) as i64;
        }
        Some(CardKind::PactsEnd) => {
            if (exhausted as i64) < cards {
                damage = 0;
            }
            cards = 0; // Exhaust threshold, not a draw.
        }
        _ => {}
    }
    json!({
        "damage": damage, "block": block, "cards": cards, "energy": energy,
        "repeat": repeat, "hp_loss": hp_loss, "vulnerable": vulnerable,
        "weak": weak, "strength": strength,
    })
}

// Stateless batch, one request per stable live decision.
pub fn live(req: &Value) -> Result<Value, String> {
    let hand = req["hand_size"].as_u64().ok_or("missing hand size")? as usize;
    let exhausted = req["exhaust_count"].as_u64().ok_or("missing exhaust count")? as usize;
    let lost = req["lost_hp_this_turn"].as_bool().ok_or("missing HP history")?;
    let mut previews = Vec::new();
    for row in req["rows"].as_array().ok_or("missing preview rows")? {
        let kind = row["kind"].as_str().ok_or("missing card kind")?;
        let target = row["vulnerable_target"].as_bool().ok_or("missing target status")?;
        let vars = row["vars"].as_object().ok_or("missing dynamic variables")?;
        let values = vars.iter().map(|(key, value)| {
            value.as_i64().map(|n| (key.clone(), n)).ok_or("invalid display value")
        }).collect::<Result<Vec<_>, _>>()?;
        previews.push(summarize(values, card_by_name(kind), hand, exhausted, target, lost));
    }
    Ok(json!({"previews": previews}))
}
