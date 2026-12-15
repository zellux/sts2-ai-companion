//! One local JSON line per decision. The engine owns all rules and hidden state.
use serde_json::{Value, json};
use std::io::{self, BufRead};
use sts2_core::{
    Action, Character, Combat, CombatConfig, Status,
    content::encounters::Encounter,
    run::rooms::{EncounterInfo, OVERGROWTH},
};

const PROTOCOL_VERSION: &str = "combat-v1";
const GAME_VERSION: &str = "sts2-0.111.0";

struct Session {
    combat: Combat,
    encounter: &'static EncounterInfo,
    snapshot_id: u64,
}

fn resolve_encounter(req: &Value) -> Result<&'static EncounterInfo, String> {
    if let Some(id) = req["encounter"].as_str() {
        return OVERGROWTH
            .encounters
            .iter()
            .find(|e| e.id == id)
            .ok_or_else(|| format!("unknown Overgrowth encounter: {id}"));
    }
    let index = req["encounter"]
        .as_u64()
        .and_then(|i| OVERGROWTH.encounters.get(i as usize))
        .ok_or_else(|| {
            format!(
                "expected Overgrowth encounter index 0..{} or encounter id string",
                OVERGROWTH.encounters.len()
            )
        })?;
    Ok(index)
}

fn start(req: &Value) -> Result<Session, String> {
    let seed = req["seed"].as_u64().ok_or("expected unsigned seed")?;
    let entry = resolve_encounter(req)?;
    let encounter = Encounter::from_entry(entry.id).ok_or("unsupported encounter")?;
    let mut cfg = CombatConfig::new(Character::Ironclad, &format!("W1S{seed}"), 0)
        .map_err(|e| format!("{e:?}"))?
        .with_encounter(encounter);
    if let Some(hp) = req.get("hp") {
        cfg.player_hp = hp
            .as_i64()
            .filter(|&n| (1..=i64::from(cfg.player_max_hp)).contains(&n))
            .ok_or("invalid hp")? as i32;
    }
    if let Some(deck) = req.get("deck") {
        let names = deck
            .as_array()
            .filter(|v| (1..=20).contains(&v.len()))
            .ok_or("expected 1..20 starter card names")?;
        cfg.deck = names
            .iter()
            .map(|i| {
                i.as_str()
                    .and_then(|name| cfg.deck.iter().find(|d| format!("{:?}", d.kind) == name))
                    .copied()
                    .ok_or("unknown starter card")
            })
            .collect::<Result<_, _>>()?;
    }
    if req["no_relic"] == true {
        cfg.relics.clear();
    }
    Ok(Session {
        combat: Combat::new(cfg),
        encounter: entry,
        snapshot_id: 0,
    })
}

fn observe(sess: &Session) -> Result<Value, String> {
    let c = &sess.combat;
    let s = c.state();
    let p = &s.player;
    let status = match c.status() {
        Status::PlayerTurn => "play",
        Status::Won => "won",
        Status::Lost => "lost",
        other => return Err(format!("unsupported phase: {other:?}")),
    };
    let creature = |id| {
        let x = s.creature(id);
        let powers: Vec<_> = x
            .powers
            .iter()
            .map(|v| json!([format!("{:?}", v.kind), v.amount]))
            .collect();
        json!({"id":id.0,"hp":x.hp,"max_hp":x.max_hp,"block":x.block,"powers":powers})
    };
    let enemies: Vec<_> = s
        .enemies
        .iter()
        .map(|&id| {
            let mut v = creature(id);
            v["kind"] = json!(s.creature(id).monster.as_ref().map(|m| m.kind.name()));
            let intents: Vec<_> = s
                .intents(id)
                .iter()
                .map(|i| {
                    json!({"kind":format!("{:?}",i.kind),
            "attack":i.attack.map(|a|[i64::from(a.damage),i64::from(a.hits)])})
                })
                .collect();
            v["intents"] = json!(intents);
            v
        })
        .collect();
    let hand: Vec<_> = p
        .hand
        .iter()
        .map(|&id| {
            let card = s.card(id);
            json!({
                "id": id.0,
                "kind": format!("{:?}", card.kind),
                "card_type": format!("{:?}", card.card_type()),
                "cost": c.energy_cost(id),
                "upgraded": card.upgrade_level,
            })
        })
        .collect();
    let relics: Vec<_> = p.relics.iter().map(|r| format!("{:?}", r.kind)).collect();
    let mut deck: Vec<_> = s.deck.iter().map(|d| format!("{:?}", d.kind)).collect();
    deck.sort();
    // Sorted multisets expose visible pile composition without leaking hidden draw order.
    let mut draw_pile: Vec<_> = p
        .draw
        .iter()
        .map(|&id| format!("{:?}", s.card(id).kind))
        .collect();
    draw_pile.sort();
    let mut discard_pile: Vec<_> = p
        .discard
        .iter()
        .map(|&id| format!("{:?}", s.card(id).kind))
        .collect();
    discard_pile.sort();
    let mut exhaust_pile: Vec<_> = p
        .exhaust
        .iter()
        .map(|&id| format!("{:?}", s.card(id).kind))
        .collect();
    exhaust_pile.sort();

    let mut actions = vec![];
    if status == "play" {
        for action in c.legal_actions() {
            actions.push(match action {
                Action::EndTurn => json!({"type":"end"}),
                Action::PlayCard { card, target } => {
                    let slot = p
                        .hand
                        .iter()
                        .position(|&id| id == card)
                        .ok_or("missing card")?;
                    json!({
                        "type": "play",
                        "slot": slot,
                        "card_id": card.0,
                        "target": target.map(|id| id.0),
                    })
                }
                _ => return Err(format!("unsupported action: {action:?}")),
            });
        }
        if actions.is_empty() {
            return Err("no legal action".into());
        }
    }
    Ok(json!({
        "protocol_version": PROTOCOL_VERSION,
        "game_version": GAME_VERSION,
        "snapshot_id": sess.snapshot_id,
        "encounter": sess.encounter.id,
        "room": format!("{:?}", sess.encounter.room),
        "status": status,
        "round": s.round,
        "player": creature(p.creature),
        "energy": p.energy,
        "max_energy": p.max_energy,
        "enemies": enemies,
        "hand": hand,
        "deck": deck,
        "relics": relics,
        "draw_count": p.draw.len(),
        "discard_count": p.discard.len(),
        "exhaust_count": p.exhaust.len(),
        "draw_pile": draw_pile,
        "discard_pile": discard_pile,
        "exhaust_pile": exhaust_pile,
        "actions": actions,
    }))
}

fn respond(game: &mut Option<Session>, line: &str) -> Result<Value, String> {
    let req: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    match req["op"].as_str() {
        Some("list_encounters") => {
            let list: Vec<_> = OVERGROWTH
                .encounters
                .iter()
                .enumerate()
                .map(|(idx, e)| {
                    json!({
                        "index": idx,
                        "id": e.id,
                        "room": format!("{:?}", e.room),
                        "is_weak": e.is_weak,
                        "supported": Encounter::from_entry(e.id).is_some(),
                    })
                })
                .collect();
            return Ok(json!({"encounters": list}));
        }
        Some("reset") => {
            *game = Some(start(&req)?);
        }
        Some("step") => {
            let sess = game.as_mut().ok_or("reset first")?;
            if sess.combat.status() != Status::PlayerTurn {
                return Err("reset required".into());
            }
            let actions = sess.combat.legal_actions();
            let a = req["index"]
                .as_u64()
                .and_then(|n| actions.get(n as usize))
                .ok_or("illegal action index")?;
            sess.combat.apply(a.clone()).map_err(|e| format!("{e:?}"))?;
            sess.snapshot_id += 1;
        }
        _ => return Err("expected list_encounters, reset, or step".into()),
    }
    observe(game.as_ref().ok_or("reset first")?)
}

fn main() {
    let mut game = None;
    for line in io::stdin().lock().lines().map_while(Result::ok) {
        let result = respond(&mut game, &line).unwrap_or_else(|e| json!({"error":e}));
        println!("{result}");
    }
}
