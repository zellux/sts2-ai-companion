//! One local JSON line per decision. The engine owns all rules and hidden state.
//! Supports both Stage 1 (starter Ironclad normal combats) and Stage 2 (full Ironclad card/relic/
//! potion pools, upgrades, Elites/Bosses, UsePotion, and Decision/ChooseCards prompts).
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{self, BufRead};
use std::sync::OnceLock;
use sts2_core::{
    Action, Character, Combat, CombatConfig, Status,
    combat::{BeltPotion, CardId, CombatState, CreatureId, DeckCard, Decision, DecisionRequest, PromptSource},
    content::{
        cards::{CardKeyword, CardKind, PreviewMode, Var},
        encounters::Encounter,
        potions::PotionKind,
        powers::PowerKind,
        relics::{OwnedRelic, RelicKind},
    },
    run::{
        RoomType,
        potions::potion_options,
        relic_bag::SHARED_RELIC_POOL,
        rooms::{EncounterInfo, EncounterRoom, OVERGROWTH},
    },
};

const PROTOCOL_VERSION: &str = "combat-v1";
const GAME_VERSION: &str = "sts2-0.111.0";

struct Session {
    combat: Combat,
    encounter: &'static EncounterInfo,
    snapshot_id: u64,
}

fn card_by_name(name: &str) -> Option<CardKind> {
    static MAP: OnceLock<HashMap<String, CardKind>> = OnceLock::new();
    let m = MAP.get_or_init(|| {
        let mut h = HashMap::new();
        for k in CardKind::ALL {
            h.insert(format!("{k:?}"), k);
            h.insert(k.id().to_string(), k);
        }
        h
    });
    m.get(name).copied()
}

fn relic_by_name(name: &str) -> Option<RelicKind> {
    static MAP: OnceLock<HashMap<String, RelicKind>> = OnceLock::new();
    let m = MAP.get_or_init(|| {
        let mut h = HashMap::new();
        for k in RelicKind::ALL {
            h.insert(format!("{k:?}"), k);
            h.insert(k.id().to_string(), k);
        }
        h
    });
    m.get(name).copied()
}

fn potion_by_name(name: &str) -> Option<PotionKind> {
    static MAP: OnceLock<HashMap<String, PotionKind>> = OnceLock::new();
    let m = MAP.get_or_init(|| {
        let mut h = HashMap::new();
        for k in PotionKind::ALL {
            h.insert(format!("{k:?}"), k);
            h.insert(k.id().to_string(), k);
        }
        h
    });
    m.get(name).copied()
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

fn parse_deck_card(item: &Value) -> Result<DeckCard, String> {
    if let Some(raw) = item.as_str() {
        let (base, upg) = if let Some(stripped) = raw.strip_suffix('+') {
            (stripped, 1u8)
        } else {
            (raw, 0u8)
        };
        let kind = card_by_name(base).ok_or_else(|| format!("unknown card: {base}"))?;
        return Ok(if upg > 0 {
            DeckCard::upgraded(kind)
        } else {
            DeckCard::new(kind)
        });
    }
    if let Some(obj) = item.as_object() {
        let name = obj
            .get("kind")
            .and_then(|v| v.as_str())
            .ok_or("deck object missing kind")?;
        let upg = obj
            .get("upgraded")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            .min(10) as u8;
        let kind = card_by_name(name).ok_or_else(|| format!("unknown card: {name}"))?;
        return Ok(DeckCard {
            kind,
            upgrade_level: upg,
            enchantment: None,
            counter: 0,
        });
    }
    Err("expected card string or {kind, upgraded}".into())
}

fn start(req: &Value) -> Result<Session, String> {
    let seed = req["seed"].as_u64().ok_or("expected unsigned seed")?;
    let entry = resolve_encounter(req)?;
    let encounter = Encounter::from_entry(entry.id).ok_or("unsupported encounter")?;
    let mut cfg = CombatConfig::new(Character::Ironclad, &format!("W1S{seed}"), 0)
        .map_err(|e| format!("{e:?}"))?
        .with_encounter(encounter);
    cfg.room_type = match entry.room {
        EncounterRoom::Monster => RoomType::Monster,
        EncounterRoom::Elite => RoomType::Elite,
        EncounterRoom::Boss => RoomType::Boss,
    };
    if let Some(max_hp) = req.get("max_hp") {
        let mhp = max_hp
            .as_i64()
            .filter(|&n| (10..=200).contains(&n))
            .ok_or("invalid max_hp")? as i32;
        cfg.player_max_hp = mhp;
        cfg.player_hp = cfg.player_hp.min(mhp);
    }
    if let Some(hp) = req.get("hp") {
        cfg.player_hp = hp
            .as_i64()
            .filter(|&n| (1..=i64::from(cfg.player_max_hp)).contains(&n))
            .ok_or("invalid hp")? as i32;
    }
    if let Some(max_e) = req.get("max_energy") {
        cfg.max_energy = max_e
            .as_i64()
            .filter(|&n| (1..=10).contains(&n))
            .ok_or("invalid max_energy")? as i32;
    }
    if let Some(deck) = req.get("deck") {
        let arr = deck
            .as_array()
            .filter(|v| (1..=50).contains(&v.len()))
            .ok_or("expected 1..50 cards in deck")?;
        cfg.deck = arr.iter().map(parse_deck_card).collect::<Result<_, _>>()?;
    }
    if req["no_relic"] == true {
        cfg.relics.clear();
    } else if let Some(relics) = req.get("relics") {
        let arr = relics.as_array().ok_or("expected relics array")?;
        let mut out: Vec<OwnedRelic> = Vec::with_capacity(arr.len());
        for r in arr {
            let name = r.as_str().ok_or("expected relic string")?;
            let kind = relic_by_name(name).ok_or_else(|| format!("unknown relic: {name}"))?;
            out.push(kind.into());
        }
        cfg.relics = out;
    }
    if let Some(potions) = req.get("potions") {
        let arr = potions.as_array().ok_or("expected potions array")?;
        let mut out: Vec<Option<BeltPotion>> = Vec::with_capacity(arr.len());
        for p in arr {
            if p.is_null() {
                out.push(None);
            } else {
                let name = p.as_str().ok_or("expected potion string or null")?;
                let kind = potion_by_name(name).ok_or_else(|| format!("unknown potion: {name}"))?;
                out.push(Some(BeltPotion::Ported(kind)));
            }
        }
        cfg.potion_slots = cfg.potion_slots.max(out.len());
        cfg.potions = out;
    }
    Ok(Session {
        combat: Combat::new(cfg),
        encounter: entry,
        snapshot_id: 0,
    })
}

fn preview_summary(s: &CombatState, card_id: CardId, target: Option<CreatureId>) -> Value {
    let mut damage: i64 = 0;
    let mut block: i64 = 0;
    let mut cards: i64 = 0;
    let mut energy: i64 = 0;
    let mut repeat: i64 = 1;
    let mut hp_loss: i64 = 0;
    let mut vulnerable: i64 = 0;
    let mut weak: i64 = 0;
    let mut strength: i64 = 0;

    for (var, val) in s.card_preview(card_id, target, PreviewMode::Normal) {
        let n = i64::from(val.to_int_truncating());
        match var {
            Var::Damage | Var::CalculatedDamage => damage = damage.max(n),
            Var::Block | Var::CalculatedBlock => block = block.max(n),
            Var::Cards => cards = cards.max(n),
            Var::Energy => energy = energy.max(n),
            Var::Repeat => repeat = repeat.max(n),
            Var::HpLoss => hp_loss = hp_loss.max(n),
            Var::Power(PowerKind::Vulnerable) => vulnerable = vulnerable.max(n),
            Var::Power(PowerKind::Weak) => weak = weak.max(n),
            Var::Power(PowerKind::Strength) => strength = strength.max(n),
            _ => {}
        }
    }
    json!({
        "damage": damage,
        "block": block,
        "cards": cards,
        "energy": energy,
        "repeat": repeat,
        "hp_loss": hp_loss,
        "vulnerable": vulnerable,
        "weak": weak,
        "strength": strength,
    })
}

fn keywords_json(s: &CombatState, card_id: CardId) -> Vec<&'static str> {
    let kw = s.keywords(card_id);
    let mut out = Vec::new();
    for (k, name) in [
        (CardKeyword::Exhaust, "Exhaust"),
        (CardKeyword::Ethereal, "Ethereal"),
        (CardKeyword::Innate, "Innate"),
        (CardKeyword::Unplayable, "Unplayable"),
        (CardKeyword::Retain, "Retain"),
        (CardKeyword::Sly, "Sly"),
    ] {
        if kw.contains(k) {
            out.push(name);
        }
    }
    out
}

fn card_json(c: &Combat, s: &CombatState, id: CardId) -> Value {
    let card = s.card(id);
    json!({
        "id": id.0,
        "kind": format!("{:?}", card.kind),
        "card_type": format!("{:?}", card.card_type()),
        "target_type": format!("{:?}", s.target_type(id)),
        "cost": c.energy_cost(id),
        "is_x_cost": card.energy_cost.costs_x,
        "upgraded": card.upgrade_level,
        "gains_block": card.gains_block(),
        "keywords": keywords_json(s, id),
        "preview": preview_summary(s, id, None),
    })
}

fn observe(sess: &Session) -> Result<Value, String> {
    let c = &sess.combat;
    let s = c.state();
    let p = &s.player;
    let mut unsupported_reason: Option<String> = None;
    let status = match c.status() {
        Status::PlayerTurn => "play",
        Status::Decision => "decision",
        Status::Won => "won",
        Status::Lost => "lost",
        Status::Unsupported(u) => {
            unsupported_reason = Some(format!("{u:?}"));
            "unsupported"
        }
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
    let hand: Vec<_> = p.hand.iter().map(|&id| card_json(c, s, id)).collect();
    let relics: Vec<_> = p.relics.iter().map(|r| format!("{:?}", r.kind)).collect();
    let potions: Vec<_> = p
        .potions
        .iter()
        .enumerate()
        .filter_map(|(slot, opt)| {
            opt.as_ref().map(|pot| {
                json!({
                    "slot": slot,
                    "kind": format!("{:?}", pot.kind),
                    "usage": format!("{:?}", pot.kind.usage()),
                })
            })
        })
        .collect();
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

    let decision = c.pending_decision().map(|req| match req {
        DecisionRequest::ChooseCards {
            options,
            min,
            max,
            picked,
            prompt,
        } => {
            let source_kind = match prompt.source {
                PromptSource::Card(cid) => format!("Card:{:?}", s.card(cid).kind),
                PromptSource::Potion(pk) => format!("Potion:{pk:?}"),
                PromptSource::Relic(rid) => format!("Relic:{:?}", p.relics[rid.index()].kind),
                PromptSource::Power { kind, .. } => format!("Power:{kind:?}"),
                PromptSource::Monster(_) => "Monster".into(),
            };
            json!({
                "prompt_text": format!("{:?}", prompt.text),
                "prompt_source": source_kind,
                "min": min,
                "max": max,
                "picked_count": picked.len(),
                "options_count": options.len(),
            })
        }
    });

    let mut actions = vec![];
    if status == "play" || status == "decision" {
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
                        "preview": preview_summary(s, card, target),
                    })
                }
                Action::UsePotion { slot, target } => {
                    let p_kind = p
                        .potions
                        .get(slot)
                        .and_then(|o| o.as_ref())
                        .map(|pot| format!("{:?}", pot.kind))
                        .unwrap_or_else(|| "__UNKNOWN__".into());
                    json!({
                        "type": "potion",
                        "slot": slot,
                        "potion_kind": p_kind,
                        "target": target.map(|id| id.0),
                    })
                }
                Action::Resolve(Decision::Pick(card_id)) => {
                    json!({
                        "type": "choose_pick",
                        "card_id": card_id.0,
                        "card": card_json(c, s, card_id),
                    })
                }
                Action::Resolve(Decision::Done) => json!({"type": "choose_done"}),
                other => return Err(format!("unsupported action: {other:?}")),
            });
        }
        if actions.is_empty() {
            return Err("no legal action".into());
        }
    }

    let mut out = json!({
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
        "potions": potions,
        "draw_count": p.draw.len(),
        "discard_count": p.discard.len(),
        "exhaust_count": p.exhaust.len(),
        "draw_pile": draw_pile,
        "discard_pile": discard_pile,
        "exhaust_pile": exhaust_pile,
        "decision": decision,
        "actions": actions,
    });
    if let Some(reason) = unsupported_reason {
        out["unsupported_reason"] = json!(reason);
    }
    Ok(out)
}

fn list_catalog() -> Value {
    let encounters: Vec<_> = OVERGROWTH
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

    let ironclad_cards: Vec<_> = Character::Ironclad
        .card_pool()
        .iter()
        .filter(|pc| !pc.multiplayer_only)
        .filter_map(|pc| {
            let kind = CardKind::from_id(pc.id)?;
            Some(json!({
                "id": pc.id,
                "kind": format!("{kind:?}"),
                "rarity": format!("{:?}", pc.rarity),
                "card_type": format!("{:?}", kind.card_type()),
                "cost": kind.cost(),
                "is_x_cost": kind.has_energy_cost_x(),
            }))
        })
        .collect();

    let relics: Vec<_> = Character::Ironclad
        .relic_pool()
        .iter()
        .chain(SHARED_RELIC_POOL.iter())
        .filter_map(|&(id, rarity)| {
            let kind = RelicKind::from_id(id)?;
            Some(json!({
                "id": id,
                "kind": format!("{kind:?}"),
                "rarity": format!("{rarity:?}"),
            }))
        })
        .collect();

    let potions: Vec<_> = potion_options(Character::Ironclad)
        .into_iter()
        .filter_map(|(id, rarity)| {
            let kind = PotionKind::from_id(id)?;
            Some(json!({
                "id": id,
                "kind": format!("{kind:?}"),
                "rarity": format!("{rarity:?}"),
                "usage": format!("{:?}", kind.usage()),
            }))
        })
        .collect();

    let powers: Vec<_> = PowerKind::ALL.iter().map(|p| format!("{p:?}")).collect();

    json!({
        "encounters": encounters,
        "ironclad_cards": ironclad_cards,
        "relics": relics,
        "potions": potions,
        "powers_count": powers.len(),
    })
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
        Some("list_catalog") => return Ok(list_catalog()),
        Some("reset") => {
            *game = Some(start(&req)?);
        }
        Some("step") => {
            let sess = game.as_mut().ok_or("reset first")?;
            if !matches!(sess.combat.status(), Status::PlayerTurn | Status::Decision) {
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
        _ => return Err("expected list_encounters, list_catalog, reset, or step".into()),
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
