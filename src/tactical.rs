//! Offline only. Enumerate player decisions on a small fixed hand without
//! advancing the enemy phase or modifying either live bridge session.
use super::*;

pub(super) fn tree(req: &Value) -> Result<Value, String> {
    let hp = req["enemy_hp"].as_array().ok_or("missing enemy HP")?;
    let encounter = match hp.len() {
        1 => "NIBBITS_WEAK",
        2 => "NIBBITS_NORMAL",
        _ => return Err("expected one or two targets".into()),
    };
    let mut deck = req["hand"].as_array().ok_or("missing hand")?.clone();
    let hand = deck.len();
    if !(1..=10).contains(&hand) {
        return Err("invalid hand size".into());
    }
    deck.extend_from_slice(req["draw"].as_array().ok_or("missing draw")?);
    let end_draw = deck.len();
    // Pile membership is cached inside each engine card. Deal into the
    // right piles first, then only reorder cards within their own pile.
    let lost = req["lost_hp_this_turn"] == true;
    let setup = match (hand, end_draw - hand, &req["discard"], lost) {
        (5 | 7, 1, d, false) if *d == json!(["Wound"]) && deck[hand] == "Wound" => {
            Some("PommelStrike")
        }
        (4, 4, d, false) if *d == json!([]) => Some("DefendIronclad"),
        (3, 0, d, true) if *d == json!([]) => Some("Bloodletting"),
        (1..=7, 0, d, false) if *d == json!([]) => None,
        _ => return Err("unsupported tactical piles".into()),
    };
    if let Some(name) = setup {
        deck.push(json!(name));
    }
    let nib = match req["pen_nib"].as_i64() {
        Some(n @ 0..=9) => Some(n as i32),
        None if req["pen_nib"].is_null() => None,
        _ => return Err("invalid Pen Nib counter".into()),
    };
    let (mut cfg, _) = combat_config(&json!({"seed":1,"encounter":encounter,"deck":deck,
        "hp":req["hp"].as_u64().filter(|h| (1..=77).contains(h)).ok_or("invalid hp")? + if lost {3} else {0},
        "max_energy":req["energy"],"no_relic":true}))?;
    if let Some(count) = nib {
        let mut nib = OwnedRelic::from(RelicKind::PenNib);
        if let sts2_core::content::relics::RelicData::PenNib(data) = &mut nib.data {
            data.attacks_played = count;
        }
        cfg.relics = vec![nib];
    }
    if hand > 5 {
        cfg.relics.push(RelicKind::BagOfPreparation.into());
    }
    let mut c = Combat::new(cfg.clone());
    for _ in 0..512 {
        if c.state()
            .player
            .hand
            .iter()
            .all(|id| (id.0 as usize) < hand || id.0 as usize == end_draw)
            && (setup.is_none() || c.state().player.hand.contains(&CardId(end_draw as u32)))
        {
            break;
        }
        cfg.rng = c.state().rng.clone();
        c = Combat::new(cfg.clone());
    }
    if c.state().enemies.len() != hp.len() || c.state().cards.len() != deck.len() {
        return Err("unexpected tactical setup".into());
    }
    if let Some(name) = setup {
        let card = CardId(end_draw as u32);
        let target = (name == "PommelStrike").then_some(c.state().enemies[0]);
        c.edit(|s| s.player.draw.sort_by_key(|id| id.0));
        c.apply(Action::PlayCard { card, target })
            .map_err(|e| format!("{e:?}"))?;
        if target.is_some() {
            // The draw leaves the setup card in discard. Give that slot
            // the same unplayable Wound model as the draw pile.
            c.edit(|s| {
                let wound = s.card(CardId(hand as u32)).clone();
                let slot = &mut s.cards[end_draw];
                slot.kind = wound.kind;
                slot.keywords = wound.keywords;
                slot.energy_cost = wound.energy_cost;
                slot.data = wound.data;
            });
        }
    }
    c.edit(|s| {
        s.player.energy = s.player.max_energy;
        s.creatures[s.player.creature.0 as usize].block = 0;
        s.player.hand.sort_by_key(|id| id.0);
        if !s.player.hand.iter().map(|id| id.0).eq(0..hand as u32)
            || !s
                .player
                .draw
                .iter()
                .map(|id| id.0)
                .eq(hand as u32..end_draw as u32)
        {
            return Err("could not deal tactical piles".to_string());
        }
        for (&id, value) in s.enemies.iter().zip(hp) {
            let enemy = &mut s.creatures[id.0 as usize];
            enemy.hp = value
                .as_i64()
                .filter(|n| (1..=1000).contains(n))
                .ok_or("invalid enemy HP")? as i32;
            enemy.max_hp = enemy.max_hp.max(enemy.hp);
        }
        Ok::<_, String>(())
    })?;
    visit(&c, 0, &mut 2048)
}

fn visit(c: &Combat, depth: u64, budget: &mut usize) -> Result<Value, String> {
    if depth > 20 || *budget == 0 {
        return Err("incomplete tactical tree".into());
    }
    *budget -= 1;
    let mut obs = observe_combat(c, "TACTICAL", "Monster", depth)?;
    if obs["status"] == "unsupported" {
        return Err(obs["unsupported_reason"].to_string());
    }
    let mut children = Vec::new();
    for action in c.legal_actions() {
        if matches!(action, Action::EndTurn) {
            children.push(Value::Null);
        } else {
            let mut next = c.clone();
            next.apply(action).map_err(|e| format!("{e:?}"))?;
            children.push(visit(&next, depth + 1, budget)?);
        }
    }
    obs["children"] = Value::Array(children);
    Ok(obs)
}
