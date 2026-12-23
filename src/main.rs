//! One local JSON line per decision. The engine owns all rules and hidden state.
//! Supports both Stage 1 (starter Ironclad normal combats) and Stage 2 (full Ironclad card/relic/
//! potion pools, upgrades, Elites/Bosses, UsePotion, and Decision/ChooseCards prompts).
mod features;
mod preview;
#[cfg(feature = "tactical")]
mod tactical;

use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{self, BufRead};
use std::sync::OnceLock;
use sts2_core::{
    Action, Character, Combat, CombatConfig, Status,
    combat::{BeltPotion, CardId, CombatState, CreatureId, DeckCard, Decision, DecisionRequest, HistoryTag, PromptSource},
    content::{
        afflictions::AfflictionKind,
        ancients::AncientOption,
        cards::{CardKeyword, CardKind, PreviewMode},
        encounters::Encounter,
        potions::PotionKind,
        powers::{PowerData, PowerKind},
        relics::{OwnedRelic, RelicKind},
    },
    run::{
        Act1, ActMap, CardAlternative, MapCoord, MapPointType, RestOptionKind, Reward, Room,
        RoomType, Run, RunAction, RunCard, RunDecision, RunState, SelectPurpose, UnlockState,
        potions::potion_options,
        relic_bag::SHARED_RELIC_POOL,
        rooms::{ALL_ACTS, EncounterInfo, EncounterRoom, OVERGROWTH},
        shop,
    },
};

use sts2_core::{
    Rng,
    rng::{PlayerRngSet, RunRngSet, RunRngType},
    shuffle::unstable_shuffle,
};

const PROTOCOL_VERSION: &str = "combat-v1";
const RUN_PROTOCOL_VERSION: &str = "run-v1";
const GAME_VERSION: &str = "sts2-0.111.0";

struct Session {
    combat: Combat,
    encounter: &'static EncounterInfo,
    snapshot_id: u64,
}

struct RunSession {
    run: Run,
    snapshot_id: u64,
    /// `run_reset {"swap_potions": true}`: also list `swap_potion` actions (see `swap_actions`).
    swap: bool,
}

/// Public draw count since the last shuffle in this action, if it shuffled.
fn draws_since_shuffle(combat: &Combat, start: usize) -> Option<usize> {
    use sts2_core::combat::Event;
    let mut draws = None;
    for event in combat.events().iter().skip(start) {
        match event {
            Event::Shuffled => draws = Some(0),
            Event::CardDrawn(_) => {
                if let Some(n) = &mut draws { *n += 1; }
            }
            _ => {}
        }
    }
    draws
}

fn branch_display(obs: &mut Value, branch: &Combat, run: &RunState) {
    let cs = branch.state();
    let visible: Vec<_> = cs.player.relics.iter().map(|r| {
        let data = cs.relic_data(r.id);
        json!([r.kind.counter(data, Some(cs)), format!("{:?}", r.kind.status(data, Some(cs), run)), r.melted])
    }).collect();
    obs["relic_display"] = json!(visible);
}

struct SearchArena {
    from_run: bool,
    branches: Vec<Option<Combat>>,
    encounter_id: String,
    room_str: String,
}

struct BridgeState {
    combat: Option<Session>,
    run: Option<RunSession>,
    arena: Option<SearchArena>,
    /// Saved copies of the run (macro search forks): slot name -> (run, snapshot id).
    run_slots: HashMap<String, (Run, u64, bool)>,
    /// Lockstep macro-search rollouts: independent copies of a saved run, stepped in one request.
    run_branches: Vec<RunSession>,
    /// Model-input encoder (Rust port of the Python Stage2Encoder), loaded by `features_init`.
    combat_proto: Option<features::CombatProtocol>,
    /// Raw little-endian feature rows written right after the JSON line (its "bin" field = length).
    bin_out: Vec<u8>,
}

/// Fair macro-search fork: replace everything the player cannot know about the future with fresh
/// randomness. Kept: `UpFront` (map layout) and everything already visible (deck, relics, gold,
/// the current act's map and Boss). Reseeded: every other run stream (combat, `?` rooms, treasure,
/// niche), the player's reward / shop / transform streams, the order of the not-yet-visited events,
/// hallway and Elite encounters of this and later acts, and the order of both relic bags.
fn reseed_hidden(s: &mut RunState, seed: u64) {
    let mut fresh = RunRngSet::new(&format!("RESEED{seed}"));
    fresh[RunRngType::UpFront].clone_from(&s.rng[RunRngType::UpFront]);
    let base = fresh.seed();
    s.rng = fresh;
    s.player_rng = PlayerRngSet::for_slot(base, 0);
    let mut r = Rng::named(base, "reseed_tails");
    let cur = s.act_index;
    for (i, set) in s.acts.iter_mut().enumerate() {
        if i < cur {
            continue;
        }
        let (ev, nm, el) = if i == cur {
            (set.events_visited, set.normal_encounters_visited, set.elite_encounters_visited)
        } else {
            (0, 0, 0)
        };
        if ev < set.events.len() {
            unstable_shuffle(&mut set.events[ev..], &mut r);
        }
        if nm < set.normal_encounters.len() {
            // The opening weak encounters are guaranteed by the act, even after a fork.
            let weak_left = set.act.weak_encounters.saturating_sub(nm);
            let (weak, regular) = set.normal_encounters[nm..].split_at_mut(weak_left);
            unstable_shuffle(weak, &mut r);
            unstable_shuffle(regular, &mut r);
        }
        if el < set.elite_encounters.len() {
            unstable_shuffle(&mut set.elite_encounters[el..], &mut r);
        }
    }
    for (_, d) in s.shared_relic_bag.deques.iter_mut() {
        unstable_shuffle(&mut d[..], &mut r);
    }
    for (_, d) in s.player_relic_bag.deques.iter_mut() {
        unstable_shuffle(&mut d[..], &mut r);
    }
}

#[test]
fn reseed_preserves_hallway_pools_and_visited_prefixes() {
    for act1 in [Act1::Overgrowth, Act1::Underdocks] {
        let run = Run::new(Character::Ironclad, "WEAKPOOL", 0, UnlockState::all(), act1).unwrap();
        let initial = run.state();
        for (cur, act) in initial.acts.iter().enumerate() {
            let boundary = act.act.weak_encounters;
            for visited in [0, 1, boundary, boundary + 1, act.normal_encounters.len()] {
                let mut state = initial.clone();
                state.act_index = cur;
                state.acts[cur].normal_encounters_visited = visited;
                reseed_hidden(&mut state, 42);
                assert_eq!(&state.acts[..cur], &initial.acts[..cur]);
                assert_eq!(state.acts[cur].normal_encounters_visited, visited);
                assert_eq!(
                    &state.acts[cur].normal_encounters[..visited],
                    &act.normal_encounters[..visited]
                );
                for set in &state.acts[cur..] {
                    for (i, encounter) in set.normal_encounters.iter().enumerate() {
                        assert_eq!(encounter.is_weak, i < set.act.weak_encounters);
                    }
                }
            }
        }
    }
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
        for act in ALL_ACTS {
            if let Some(e) = act.encounters.iter().find(|e| e.id == id) {
                return Ok(e);
            }
        }
        return Err(format!("unknown encounter: {id}"));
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
    let (cfg, encounter) = combat_config(req)?;
    Ok(Session { combat: Combat::new(cfg), encounter, snapshot_id: 0 })
}

fn combat_config(req: &Value) -> Result<(CombatConfig, &'static EncounterInfo), String> {
    let seed = req["seed"].as_u64().ok_or("expected unsigned seed")?;
    let entry = resolve_encounter(req)?;
    let encounter = Encounter::from_entry(entry.id).ok_or("unsupported encounter")?;
    let mut cfg = CombatConfig::new(Character::Ironclad, &format!("W1S{seed}"), 0)
        .map_err(|e| format!("{e:?}"))?
        .with_encounter(encounter);
    cfg.record_events = req["trace_damage"] == true;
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
    Ok((cfg, entry))
}

fn preview_summary(
    s: &CombatState,
    card_id: CardId,
    target: Option<CreatureId>,
    mode: PreviewMode,
) -> Value {
    let in_hand = s.in_progress && s.player.hand.contains(&card_id);
    let vars = if s.in_progress {
        s.card_preview(card_id, target, mode)
    } else {
        Vec::new()
    };
    preview::summarize(
        vars.into_iter().map(|(key, value)| (key.to_string(), i64::from(value.to_int_truncating()))),
        in_hand.then(|| s.card(card_id).kind),
        s.player.hand.len(),
        s.player.exhaust.len(),
        target.is_some_and(|id| s.creature(id).has_power(PowerKind::Vulnerable)),
        s.card(card_id).kind == CardKind::Spite && s.lost_hp_this_turn(s.player.creature),
    )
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
        (CardKeyword::Eternal, "Eternal"),
    ] {
        if kw.contains(k) {
            out.push(name);
        }
    }
    out
}

// Explicit allow-list of displayable per-copy counters, never serialize
// the generic CardData debug payload or private engine identities.
fn card_counter(s: &CombatState, id: CardId) -> i64 {
    use sts2_core::content::cards::CardData;
    match &s.card(id).data {
        CardData::Rampage(d) => d.extra_damage_from_plays.into(),
        CardData::TheScythe(d) => d.current_damage.into(),
        CardData::Maul(d) => d.extra_damage_from_maul_plays.into(),
        CardData::Claw(d) => d.extra_damage_from_claw_plays.into(),
        CardData::KinglyPunch(d) => d.extra_damage.into(),
        CardData::GeneticAlgorithm(d) => d.increased_block.into(),
        CardData::Wither(d) => d.fake_upgrade_level.into(),
        CardData::Counter(n) => (*n).into(),
        _ => 0,
    }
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
        "glow": s.glows_gold(id),
        "counter": card_counter(s, id),
        "replays": card.base_replay_count,
        "exhaust_next": card.exhaust_on_next_play,
        "affliction": card.affliction.map(|a| (format!("{:?}", a.kind), a.amount)),
        "enchant": card.enchantment.map(|e| (format!("{:?}", e.kind), format!("{:?}", e.status), e.amount, e.extra_damage)),
        "bound": card.affliction.is_some_and(|a| a.kind == AfflictionKind::Bound),
        "keywords": keywords_json(s, id),
        "preview": preview_summary(s, id, None, PreviewMode::Normal),
    })
}

fn observe(sess: &Session) -> Result<Value, String> {
    observe_combat(
        &sess.combat,
        sess.encounter.id,
        &format!("{:?}", sess.encounter.room),
        sess.snapshot_id,
    )
}

/// Public card attributes only. Sort the complete tuple so even different
/// upgrades of the same card cannot encode their position in a hidden pile.
fn visible_pile(c: &Combat, pile: &[CardId]) -> Vec<(String, u8, i32, bool, u32, bool, bool, i32, i32)> {
    let s = c.state();
    let mut rows: Vec<_> = pile.iter().map(|&id| {
        let card = s.card(id);
        (
            format!("{:?}", card.kind),
            card.upgrade_level,
            c.energy_cost(id),
            card.energy_cost.costs_x,
            card.base_replay_count,
            card.exhaust_on_next_play || s.keywords(id).contains(CardKeyword::Exhaust),
            s.keywords(id).contains(CardKeyword::Retain),
            card.enchantment.map_or(0, |e| e.amount),
            card.enchantment.map_or(0, |e| e.extra_damage),
        )
    }).collect();
    rows.sort_unstable();
    rows
}

// Never enumerate the draw stack in its private order. Include only visible modifiers.
fn public_modifiers(s: &CombatState, pile: &[CardId]) -> Vec<String> {
    let mut rows = Vec::new();
    for &id in pile {
        let card = s.card(id);
        let count = card_counter(s, id);
        if count != 0 {
            rows.push(format!("{:?}:{}:counter:{count}", card.kind, card.upgrade_level));
        }
        if let Some(e) = card.enchantment {
            rows.push(format!("{:?}:{}:e:{:?}:{:?}:{}", card.kind, card.upgrade_level, e.kind, e.status, e.amount));
        }
        if let Some(a) = card.affliction {
            rows.push(format!("{:?}:{}:a:{:?}:{}", card.kind, card.upgrade_level, a.kind, a.amount));
        }
    }
    rows.sort_unstable();
    rows
}

fn observe_combat(
    c: &Combat,
    encounter_id: &str,
    room_str: &str,
    snapshot_id: u64,
) -> Result<Value, String> {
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
        let mut counters = Vec::new();
        for power in &x.powers {
            let payload = match s.power_data(power.id) {
                PowerData::Panache(d) => json!(d.cards_left),
                PowerData::Automation(d) => json!(d.cards_left),
                PowerData::Surrounded(d) => json!(format!("{:?}", d.facing)),
                PowerData::Reattach(d) => json!(d.is_reviving),
                PowerData::Swipe(d) => json!(d.stolen.map(|cid| format!("{:?}", s.card(cid).kind))),
                PowerData::HardenedShell(d) => json!(d.damage_received_this_turn),
                PowerData::TheBomb(d) => json!(d.damage.to_int_truncating()),
                PowerData::ToricToughness(d) => json!(d.block.to_int_truncating()),
                _ => continue,
            };
            counters.push(json!([format!("{:?}", power.kind), power.amount, payload]));
        }
        json!({"id":id.0,"hp":x.hp,"max_hp":x.max_hp,"block":x.block,"powers":powers,"public_counters":counters})
    };
    let enemies: Vec<_> = s
        .enemies
        .iter()
        .map(|&id| {
            let mut v = creature(id);
            v["kind"] = json!(s.creature(id).monster.as_ref().map(|m| m.kind.name()));
            v["monster_id"] = json!(s.creature(id).monster.as_ref().map(|m| m.kind.id()));
            let intents: Vec<_> = if s.in_progress && !s.creature(id).is_dead() {
                s.intents(id)
                    .iter()
                    .map(|i| {
                        json!({"kind":format!("{:?}",i.kind),
                "attack":i.attack.map(|a|[i64::from(a.damage),i64::from(a.hits)])})
                    })
                    .collect()
            } else {
                vec![]
            };
            v["intents"] = json!(intents);
            // Preserve the old power amount. The visible counter is instance data.
            for power in s.creature(id).powers.iter() {
                if power.kind == PowerKind::WitheringPresence {
                    if let PowerData::WitheringPresence(data) = s.power_data(power.id) {
                        if data.target == Some(s.player.creature) {
                            v["wither_cards_left"] = json!(data.cards_left);
                        }
                    }
                }
            }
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
                        "preview": preview_summary(s, card, target, PreviewMode::MultiCreatureTargeting),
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
        "snapshot_id": snapshot_id,
        "encounter": encounter_id,
        "room": room_str,
        "status": status,
        "round": s.round,
        "lost_hp_this_turn": s.lost_hp_this_turn(p.creature),
        "hp_loss_hits_this_combat": s.hp_loss_hits_this_combat(p.creature),
        "cards_drawn_this_combat": s.history_count(HistoryTag::CardDrawn),
        "plays_this_turn": s.history_this_turn(HistoryTag::CardPlayStarted).len(),
        "turn_plays": s.history_this_turn(HistoryTag::CardPlayStarted).iter().filter_map(|h| {
            if let sts2_core::combat::HistoryKind::CardPlayStarted(play) = &h.kind {
                let c = s.card(play.card);
                Some((format!("{:?}", c.kind), format!("{:?}", c.card_type())))
            } else { None }
        }).collect::<Vec<_>>(),
        "live_gold": p.gold,
        "turn_exhaust": s.history_this_turn(HistoryTag::CardExhausted).len(),
        "turn_discard": s.history_this_turn(HistoryTag::CardDiscarded).len(),
        "pile_modifiers": [public_modifiers(s,&p.draw),public_modifiers(s,&p.discard),public_modifiers(s,&p.exhaust)],
        "player": creature(p.creature),
        "energy": p.energy,
        "max_energy": s.max_energy(),
        "enemies": enemies,
        "hand": hand,
        "deck": deck,
        "relics": relics,
        "potions": potions,
        "draw_count": p.draw.len(),
        "discard_count": p.discard.len(),
        "exhaust_count": p.exhaust.len(),
        "pile_details": [visible_pile(c, &p.draw), visible_pile(c, &p.discard), visible_pile(c, &p.exhaust)],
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

    let all_act_encounters: Vec<_> = ALL_ACTS
        .iter()
        .flat_map(|act| {
            act.encounters.iter().map(move |e| {
                json!({
                    "act": act.id,
                    "id": e.id,
                    "room": format!("{:?}", e.room),
                    "is_weak": e.is_weak,
                    "supported": Encounter::from_entry(e.id).is_some(),
                })
            })
        })
        .collect();

    json!({
        "encounters": encounters,
        "all_act_encounters": all_act_encounters,
        "ironclad_cards": ironclad_cards,
        "relics": relics,
        "potions": potions,
        "powers_count": powers.len(),
    })
}

fn parse_character(name: Option<&str>) -> Result<Character, String> {
    match name.unwrap_or("Ironclad") {
        "Ironclad" | "IRONCLAD" => Ok(Character::Ironclad),
        "Silent" | "SILENT" => Ok(Character::Silent),
        "Defect" | "DEFECT" => Ok(Character::Defect),
        "Necrobinder" | "NECROBINDER" => Ok(Character::Necrobinder),
        "Regent" | "REGENT" => Ok(Character::Regent),
        other => Err(format!("unknown character: {other}")),
    }
}

fn parse_act1(name: Option<&str>) -> Result<Act1, String> {
    match name.unwrap_or("Overgrowth") {
        "Overgrowth" | "OVERGROWTH" => Ok(Act1::Overgrowth),
        "Underdocks" | "UNDERDOCKS" => Ok(Act1::Underdocks),
        "Random" | "RANDOM" => Ok(Act1::Random),
        other => Err(format!("unknown act1: {other}")),
    }
}

fn run_card_json(rc: RunCard) -> Value {
    let kind_opt = rc.kind();
    let kind_str = kind_opt
        .map(|k| format!("{k:?}"))
        .unwrap_or_else(|| rc.id.to_string());
    let card_type = kind_opt
        .map(|k| format!("{:?}", k.card_type()))
        .unwrap_or_else(|| "Unknown".into());
    let cost = kind_opt.map(|k| k.cost()).unwrap_or(1);
    let is_x_cost = kind_opt.map(|k| k.has_energy_cost_x()).unwrap_or(false);
    json!({
        "id": rc.id,
        "counter": rc.counter,
        "enchant": rc.enchantment.map(|e| (format!("{:?}", e.kind), format!("{:?}", e.status), e.amount, e.extra_damage)),
        "kind": kind_str,
        // Distinct from the combat field so old macro policies keep their inputs.
        "base_gains_block": kind_opt.is_some_and(|k| k.gains_block()),
        "upgraded": rc.upgrade_level,
        "upgradable": rc.is_upgradable(),
        "card_type": card_type,
        "cost": cost,
        "is_x_cost": is_x_cost,
    })
}

fn relic_kind_str(id: &str) -> String {
    RelicKind::from_id(id)
        .map(|k| format!("{k:?}"))
        .unwrap_or_else(|| id.to_string())
}

fn potion_kind_str(id: &str) -> String {
    PotionKind::from_id(id)
        .map(|k| format!("{k:?}"))
        .unwrap_or_else(|| id.to_string())
}

/// Only quantities and identities shown before the click. Never serialize EventData,
/// the relic bag, the sphere board or the random stream into a policy observation.
fn event_offer(room: &sts2_core::run::EventRoom, s: &RunState, idx: usize) -> Value {
    use sts2_core::content::events::{EventData, EventKind, EventVar};
    let opt = &room.options[idx];
    let action = opt.action.expect("legal event option");
    let mut offer = json!({});
    for (name, value) in room.vars(s) {
        if let EventVar::Number(n) = value {
            offer[name] = json!(n.to_int_truncating());
        }
    }
    let i = action.arg;
    match (&room.data, action.tag) {
        (EventData::RelicTrader { owned, new }, "TRADE") => {
            offer["give_relic"] = json!(relic_kind_str(s.relics[owned[i]].id()));
            offer["get_relic"] = json!(relic_kind_str(new[i]));
        }
        (EventData::FakeMerchant { relics }, "BUY") => {
            let (id, price) = relics[i];
            offer["get_relic"] = json!(relic_kind_str(id.expect("stocked item")));
            offer["Price"] = json!(price);
        }
        (EventData::Relic(id), "FEATURED_ITEM") => {
            offer["get_relic"] = json!(relic_kind_str(id));
        }
        (EventData::SlipperyBridge { card, .. }, "OVERCOME") => {
            offer["give_card"] = run_card_json(s.deck[*card].clone())["kind"].clone();
        }
        (EventData::EndlessConveyor { current, .. }, "GRAB") => {
            offer["dish"] = json!(current);
        }
        (EventData::FutureOfPotions { types }, "POTION") => {
            let (_, kind) = types.iter().find(|(slot, _)| *slot == i).expect("held potion");
            offer["card_type"] = json!(format!("{kind:?}"));
            offer["give_potion"] = json!(potion_kind_str(s.potions[i].expect("held potion")));
        }
        (_, "POTION") if room.kind == EventKind::RanwidTheElder => {
            offer["give_potion"] = json!(potion_kind_str(s.potions[i].expect("held potion")));
        }
        (_, "LIFT") if room.kind == EventKind::StoneOfAllTime => {
            offer["give_potion"] = json!(potion_kind_str(s.potions[i].expect("held potion")));
        }
        (_, "RELIC") if room.kind == EventKind::RanwidTheElder => {
            offer["give_relic"] = json!(relic_kind_str(s.relics[i].id()));
        }
        (_, "TAKE") if room.kind == EventKind::DollRoom => {
            let dolls = [RelicKind::DaughterOfTheWind, RelicKind::MrStruggles, RelicKind::BingBong];
            offer["get_relic"] = json!(format!("{:?}", dolls[i]));
        }
        _ => {}
    }
    json!({"type":"event_option", "index":idx, "event_id":format!("{:?}", room.kind),
           "text_key":opt.text_key, "tag":action.tag, "offer":offer})
}

fn map_node_lookahead(map: &ActMap, start: MapCoord) -> Value {
    use std::collections::{HashSet, VecDeque};
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(start);
    queue.push_back((start, 0usize));

    let mut monsters = 0usize;
    let mut elites = 0usize;
    let mut rests = 0usize;
    let mut shops = 0usize;
    let mut unknowns = 0usize;
    let mut treasures = 0usize;
    let mut dist_rest: Option<usize> = None;
    let mut dist_elite: Option<usize> = None;
    let mut dist_shop: Option<usize> = None;

    while let Some((coord, dist)) = queue.pop_front() {
        if let Some(pt) = map.point(coord) {
            if dist > 0 {
                match pt.kind {
                    MapPointType::Monster => monsters += 1,
                    MapPointType::Elite => {
                        elites += 1;
                        if dist_elite.is_none() {
                            dist_elite = Some(dist);
                        }
                    }
                    MapPointType::RestSite => {
                        rests += 1;
                        if dist_rest.is_none() {
                            dist_rest = Some(dist);
                        }
                    }
                    MapPointType::Shop => {
                        shops += 1;
                        if dist_shop.is_none() {
                            dist_shop = Some(dist);
                        }
                    }
                    MapPointType::Unknown => unknowns += 1,
                    MapPointType::Treasure => treasures += 1,
                    _ => {}
                }
            }
            if dist < 4 {
                for next in pt.children.iter() {
                    if visited.insert(next) {
                        queue.push_back((next, dist + 1));
                    }
                }
            }
        }
    }
    json!({
        "monsters_4": monsters,
        "elites_4": elites,
        "rests_4": rests,
        "shops_4": shops,
        "unknowns_4": unknowns,
        "treasures_4": treasures,
        "dist_rest": dist_rest.unwrap_or(9),
        "dist_elite": dist_elite.unwrap_or(9),
        "dist_shop": dist_shop.unwrap_or(9),
    })
}

fn accepted_run_actions(run: &Run) -> Vec<RunAction> {
    if matches!(run.pending_decision(), RunDecision::Combat(_)) {
        return run.legal_actions();
    }
    let legal = run.legal_actions();
    let accepted: Vec<RunAction> = legal.into_iter().filter(|a| run.accepts(a)).collect();
    accepted
}

/// A run action as the bridge lists it: an engine action, or a potion swap (discard the potion in
/// belt slot `slot`, then claim / buy a potion the full belt could not take). Swaps are only listed
/// when the session was reset with `swap_potions`, always after every engine action, so the indices
/// of the engine actions are the same with and without them.
#[derive(Clone, Debug)]
enum BridgeAction {
    Run(RunAction),
    Swap { slot: usize, then: RunAction },
}

fn bridge_run_actions(sess: &RunSession) -> Vec<BridgeAction> {
    let mut out: Vec<BridgeAction> = accepted_run_actions(&sess.run).into_iter().map(BridgeAction::Run).collect();
    if sess.swap {
        out.extend(swap_actions(&sess.run));
    }
    out
}

/// Potion rewards / shop potions that are not accepted now (full belt) but are after discarding one
/// held potion: one `Swap` per (held slot, potion), checked on a copy of the run.
fn swap_actions(run: &Run) -> Vec<BridgeAction> {
    let targets: Vec<RunAction> = match run.pending_decision() {
        RunDecision::Rewards(rewards) => rewards
            .iter()
            .enumerate()
            .filter(|(_, r)| matches!(r, Reward::Potion(_)))
            .map(|(i, _)| RunAction::ClaimReward(i))
            .collect(),
        RunDecision::Shop(sh) => (0..sh.potions.len()).map(RunAction::BuyPotion).collect(),
        _ => return Vec::new(),
    };
    if targets.is_empty() {
        return Vec::new();
    }
    let now = accepted_run_actions(run);
    let discards = run.discard_actions();
    let mut out = Vec::new();
    for t in targets {
        if now.contains(&t) {
            continue;
        }
        for d in &discards {
            let RunAction::DiscardPotion(slot) = *d else { continue };
            let mut r = run.clone();
            if r.apply(d.clone()).is_ok() && accepted_run_actions(&r).contains(&t) {
                out.push(BridgeAction::Swap { slot, then: t.clone() });
            }
        }
    }
    out
}

fn apply_bridge_action(run: &mut Run, a: BridgeAction) -> Result<(), String> {
    match a {
        BridgeAction::Run(x) => run.apply(x).map(|_| ()).map_err(|e| format!("{e:?}")),
        BridgeAction::Swap { slot, then } => {
            // Both steps on a copy, so a failure leaves the run unchanged.
            let mut r = run.clone();
            r.apply(RunAction::DiscardPotion(slot)).map_err(|e| format!("{e:?}"))?;
            r.apply(then).map_err(|e| format!("{e:?}"))?;
            *run = r;
            Ok(())
        }
    }
}

fn describe_bridge_action(run: &Run, s: &RunState, act: &BridgeAction) -> Value {
    match act {
        BridgeAction::Run(a) => describe_run_action(run, s, a),
        BridgeAction::Swap { slot, then } => {
            let mut v = describe_run_action(run, s, then);
            let via = v["type"].clone();
            let pid = s.potions.get(*slot).and_then(|o| *o).unwrap_or("UNKNOWN");
            v["type"] = json!("swap_potion");
            v["via"] = via;
            v["discard_slot"] = json!(slot);
            v["discard_id"] = json!(pid);
            v["discard_kind"] = json!(potion_kind_str(pid));
            v
        }
    }
}

fn describe_run_action(run: &Run, s: &RunState, act: &RunAction) -> Value {
    match act {
        RunAction::AncientOption(idx) => {
            let (rid, rkind) = match run.pending_decision() {
                RunDecision::Ancient(room) => match room.options.get(*idx) {
                    Some(AncientOption::Relic { id, .. }) => ((*id).to_string(), relic_kind_str(id)),
                    _ => ("UNKNOWN".into(), "UNKNOWN".into()),
                },
                _ => ("UNKNOWN".into(), "UNKNOWN".into()),
            };
            json!({"type": "ancient_option", "index": idx, "relic_id": rid, "relic_kind": rkind})
        }
        RunAction::EventOption(idx) => {
            let RunDecision::Event(room) = run.pending_decision() else {
                unreachable!("event option outside an event")
            };
            event_offer(room, s, *idx)
        }
        RunAction::ChooseNode(coord) => {
            let pt_kind = s
                .map
                .point(*coord)
                .map(|p| format!("{:?}", p.kind))
                .unwrap_or_else(|| "Unknown".into());
            json!({
                "type": "choose_node",
                "col": coord.col,
                "row": coord.row,
                "point_type": pt_kind,
                "lookahead": map_node_lookahead(&s.map, *coord),
            })
        }
        RunAction::ClaimReward(r_idx) => {
            if let RunDecision::Rewards(rewards) = run.pending_decision() {
                match rewards.get(*r_idx) {
                    Some(Reward::Gold(g)) => json!({"type": "claim_reward", "reward_index": r_idx, "reward_kind": "gold", "gold": g}),
                    Some(Reward::Potion(id)) => json!({"type": "claim_reward", "reward_index": r_idx, "reward_kind": "potion", "id": id, "kind": potion_kind_str(id)}),
                    Some(Reward::Relic(id)) => json!({"type": "claim_reward", "reward_index": r_idx, "reward_kind": "relic", "id": id, "kind": relic_kind_str(id)}),
                    Some(Reward::WaxRelic(id)) => json!({"type": "claim_reward", "reward_index": r_idx, "reward_kind": "wax_relic", "id": id, "kind": relic_kind_str(id)}),
                    Some(Reward::SpecialCard(rc)) => json!({"type": "claim_reward", "reward_index": r_idx, "reward_kind": "special_card", "card": run_card_json(*rc)}),
                    _ => json!({"type": "claim_reward", "reward_index": r_idx, "reward_kind": "other"}),
                }
            } else {
                json!({"type": "claim_reward", "reward_index": r_idx, "reward_kind": "other"})
            }
        }
        RunAction::PickCard { reward, card } => {
            let card_val = if let RunDecision::Rewards(rewards) = run.pending_decision() {
                if let Some(Reward::Card(cr)) = rewards.get(*reward) {
                    cr.cards.get(*card).map(|rc| run_card_json(*rc)).unwrap_or(Value::Null)
                } else {
                    Value::Null
                }
            } else {
                Value::Null
            };
            json!({"type": "pick_card", "reward_index": reward, "card_index": card, "card": card_val})
        }
        RunAction::SkipReward(r_idx) => {
            let rk = if let RunDecision::Rewards(rewards) = run.pending_decision() {
                match rewards.get(*r_idx) {
                    Some(Reward::Card(_)) => "card",
                    Some(Reward::Potion(_)) => "potion",
                    Some(Reward::Relic(_) | Reward::WaxRelic(_)) => "relic",
                    Some(Reward::Gold(_)) => "gold",
                    _ => "other",
                }
            } else {
                "other"
            };
            let mut v = json!({"type": "skip_reward", "reward_index": r_idx, "reward_kind": rk});
            // The skipped potion's id (not read by any encoder; diagnostics of full-belt skips).
            if let RunDecision::Rewards(rewards) = run.pending_decision() {
                if let Some(Reward::Potion(id)) = rewards.get(*r_idx) {
                    v["id"] = json!(id);
                    v["kind"] = json!(potion_kind_str(id));
                }
            }
            v
        }
        RunAction::CardAlternative { reward, alternative } => {
            let alt_kind = match run.card_reward_alternatives(*reward).get(*alternative) {
                Some(CardAlternative::Reroll) => "reroll",
                Some(CardAlternative::Skip) => "skip",
                Some(CardAlternative::Relic { option, .. }) => option,
                None => "other",
            };
            json!({"type": "card_alternative", "reward_index": reward, "alt_index": alternative, "alt_kind": alt_kind})
        }
        RunAction::RestOption(idx) => {
            let (kind_id, heal_amt) = match run.pending_decision() {
                RunDecision::RestSite(opts) => match opts.get(*idx) {
                    Some(o) => {
                        let heal = if o.kind == RestOptionKind::Heal {
                            s.rest_option_vars(o.kind)
                                .into_iter()
                                .find(|(k, _)| *k == "Heal")
                                .map(|(_, v)| v.to_int_truncating())
                                .unwrap_or(0)
                        } else {
                            0
                        };
                        (o.kind.id().to_string(), heal)
                    }
                    None => ("UNKNOWN".into(), 0),
                },
                _ => ("UNKNOWN".into(), 0),
            };
            json!({"type": "rest_option", "index": idx, "kind": kind_id, "heal_amount": heal_amt})
        }
        RunAction::UsePotion(slot) => {
            let pid = s.potions.get(*slot).and_then(|o| *o).unwrap_or("UNKNOWN");
            json!({"type": "use_potion", "slot": slot, "id": pid, "kind": potion_kind_str(pid)})
        }
        RunAction::SelectCard(idx) => {
            let (purpose, card_val) = match run.pending_decision() {
                RunDecision::CardSelect(sel) => {
                    let cards = sel.cards(&s.deck);
                    let purp = match sel.purpose {
                        SelectPurpose::Smith | SelectPurpose::Upgrade => "upgrade",
                        SelectPurpose::Remove { .. } | SelectPurpose::ShopRemoval { .. } | SelectPurpose::Cook => "remove",
                        SelectPurpose::AddToDeck | SelectPurpose::AddToDeckUpTo | SelectPurpose::ChooseACard { .. } => "add",
                        SelectPurpose::TransformRandom | SelectPurpose::TransformRandomUpgraded => "transform",
                        SelectPurpose::Enchant { .. } | SelectPurpose::EnchantUpTo { .. } => "enchant",
                        SelectPurpose::Clone => "clone",
                        _ => "other",
                    };
                    (purp, cards.get(*idx).map(|rc| run_card_json(*rc)).unwrap_or(Value::Null))
                }
                _ => ("other", Value::Null),
            };
            json!({"type": "select_card", "index": idx, "purpose": purpose, "card": card_val})
        }
        RunAction::DeselectCard(idx) => json!({"type": "deselect_card", "index": idx}),
        RunAction::ConfirmSelect => json!({"type": "confirm_select"}),
        RunAction::CancelSelect => json!({"type": "cancel_select"}),
        RunAction::TakeRelic => {
            let rid = match run.pending_decision() {
                RunDecision::Treasure(Some(id)) => id,
                _ => "UNKNOWN",
            };
            json!({"type": "take_relic", "relic_id": rid, "relic_kind": relic_kind_str(rid)})
        }
        RunAction::BuyCard(idx) => {
            if let RunDecision::Shop(sh) = run.pending_decision() {
                if let Some(sc) = sh.cards.get(*idx) {
                    let p = shop::price(s, sc.base_cost);
                    return json!({
                        "type": "buy_card",
                        "index": idx,
                        "price": p,
                        "on_sale": sc.on_sale,
                        "card": sc.card.map(run_card_json).unwrap_or(Value::Null),
                    });
                }
            }
            json!({"type": "buy_card", "index": idx, "price": 0})
        }
        RunAction::BuyRelic(idx) => {
            if let RunDecision::Shop(sh) = run.pending_decision() {
                if let Some(sr) = sh.relics.get(*idx) {
                    let p = shop::price(s, sr.base_cost);
                    let id = sr.id.unwrap_or("UNKNOWN");
                    return json!({
                        "type": "buy_relic",
                        "index": idx,
                        "price": p,
                        "id": id,
                        "kind": relic_kind_str(id),
                    });
                }
            }
            json!({"type": "buy_relic", "index": idx, "price": 0})
        }
        RunAction::BuyPotion(idx) => {
            if let RunDecision::Shop(sh) = run.pending_decision() {
                if let Some(sp) = sh.potions.get(*idx) {
                    let p = shop::price(s, sp.base_cost);
                    let id = sp.id.unwrap_or("UNKNOWN");
                    return json!({
                        "type": "buy_potion",
                        "index": idx,
                        "price": p,
                        "id": id,
                        "kind": potion_kind_str(id),
                    });
                }
            }
            json!({"type": "buy_potion", "index": idx, "price": 0})
        }
        RunAction::RemoveCard => {
            let p = if let RunDecision::Shop(sh) = run.pending_decision() {
                shop::price(s, sh.removal_base_cost)
            } else {
                75
            };
            json!({"type": "remove_card", "price": p})
        }
        RunAction::SelectBundle(idx) => {
            let cards = if let RunDecision::Bundles(bs) = run.pending_decision() {
                bs.get(*idx)
                    .map(|b| b.iter().map(|rc| run_card_json(*rc)).collect::<Vec<_>>())
                    .unwrap_or_default()
            } else {
                vec![]
            };
            json!({"type": "select_bundle", "index": idx, "cards": cards})
        }
        RunAction::Proceed => json!({"type": "proceed"}),
        other => json!({"type": "other", "debug": format!("{other:?}")}),
    }
}

/// The `combat` observation of a run that is in combat (same as observe_run's "combat" field).
fn run_combat_obs(sess: &RunSession) -> Result<Option<Value>, String> {
    let s = sess.run.state();
    if let RunDecision::Combat(combat) = sess.run.pending_decision() {
        let (enc_id, room_str) = match s.room {
            Room::Combat { room_type, encounter } => (encounter, room_type.name()),
            _ => ("UNKNOWN_ENCOUNTER", "Monster"),
        };
        return observe_combat(combat, enc_id, room_str, sess.snapshot_id).map(Some);
    }
    Ok(None)
}

fn observe_run(sess: &RunSession) -> Result<Value, String> {
    let run = &sess.run;
    let s = run.state();
    let dec = run.pending_decision();
    let phase = match &dec {
        RunDecision::Ancient(_) => "ancient",
        RunDecision::Event(_) => "event",
        RunDecision::Map(_) => "map",
        RunDecision::Combat(_) => "combat",
        RunDecision::Rewards(_) => "rewards",
        RunDecision::CardSelect(_) => "card_select",
        RunDecision::Bundles(_) => "bundles",
        RunDecision::RestSite(_) => "rest_site",
        RunDecision::Treasure(_) => "treasure",
        RunDecision::Shop(_) => "shop",
        RunDecision::Unsupported(_) => "unsupported",
        RunDecision::Stopped(_) => "stopped",
        RunDecision::GameOver => "game_over",
        RunDecision::Victory => "victory",
    };

    let deck: Vec<Value> = s.deck.iter().map(|&rc| run_card_json(rc)).collect();
    let relics: Vec<Value> = s
        .relics
        .iter()
        .map(|r| json!({"id": r.kind.id(), "kind": format!("{:?}", r.kind)}))
        .collect();
    let live_pots = run.potions();
    let potions: Vec<Value> = live_pots
        .iter()
        .enumerate()
        .filter_map(|(slot, opt)| {
            opt.map(|id| json!({"slot": slot, "id": id, "kind": potion_kind_str(id)}))
        })
        .collect();

    let has_second_boss = s.map.second_boss().is_some();
    let on_second_boss = s
        .map
        .second_boss()
        .is_some_and(|p| s.coord() == Some(p.coord));
    let public_boss_id = if on_second_boss {
        s.act().second_boss.map_or(s.act().boss.id, |b| b.id)
    } else {
        s.act().boss.id
    };

    let mut out = json!({
        "protocol_version": RUN_PROTOCOL_VERSION,
        "game_version": GAME_VERSION,
        "snapshot_id": sess.snapshot_id,
        "phase": phase,
        "character": format!("{:?}", s.character),
        "ascension": s.ascension,
        "act_index": s.act_index,
        "act_id": s.act().act.id,
        "boss_id": public_boss_id,
        "boss_encounters_visited": s.act().boss_encounters_visited,
        "has_second_boss": has_second_boss,
        "on_second_boss": on_second_boss,
        "act_floor": s.act_floor,
        "total_floor": s.total_floor(),
        "hp": s.hp,
        "max_hp": s.max_hp,
        "gold": s.gold,
        "max_energy": s.max_energy,
        "potion_slots": live_pots.len(),
        "potions_held": potions.len(),
        "deck": deck,
        "relics": relics,
        "potions": potions,
    });

    // Use the simulator's display API, never serialize private relic fields.
    let display = |kind: RelicKind, data: &sts2_core::content::relics::RelicData,
                   combat: Option<&CombatState>, melted: bool| {
        json!([kind.counter(data, combat), format!("{:?}", kind.status(data, combat, s)), melted])
    };
    let visible: Vec<_> = if let Some(c) = run.combat() {
        let cs = c.state();
        cs.player.relics.iter().map(|r| display(r.kind, cs.relic_data(r.id), Some(cs), r.melted)).collect()
    } else {
        s.relics.iter().map(|r| display(r.kind, &r.data, None, r.melted)).collect()
    };
    out["relic_display"] = json!(visible);
    if !matches!(dec, RunDecision::Combat(_)) {
        let mut coat = Vec::new();
        for r in &s.relics {
            if let sts2_core::content::relics::RelicData::FurCoat(d) = &r.data {
                if d.coords_set && d.fur_coat_act_index == s.act_index as i32 {
                    for i in 0..d.len() {
                        coat.push(MapCoord { col: d.cols[i] as usize, row: d.rows[i] as usize });
                    }
                }
            }
        }
        out["public_map"] = json!(s.map.points().iter().map(|p| {
            let edges: Vec<_> = p.children.iter().map(|q| (q.col,q.row)).collect();
            (p.coord.col,p.coord.row,format!("{:?}",p.kind),edges,
                s.visited.contains(&p.coord),s.spoils_quest==Some(p.coord),coat.contains(&p.coord))
        }).collect::<Vec<_>>());
        out["removals"] = json!(s.card_shop_removals_used);
    }
    if let RunDecision::CardSelect(sel) = &dec {
        let cards = sel.cards(&s.deck);
        let detail = match sel.purpose {
            SelectPurpose::Enchant {kind,amount} | SelectPurpose::EnchantUpTo {kind,amount} =>
                json!([format!("{kind:?}"),amount]),
            SelectPurpose::Remove {damage} => json!(["damage",damage]),
            SelectPurpose::ShopRemoval {cost,..} => json!(["cost",cost]),
            SelectPurpose::Cook => json!("cook"),
            SelectPurpose::ChooseACard {extra} => json!(extra),
            SelectPurpose::Relic {relic} | SelectPurpose::RelicUpTo {relic} => json!(s.relics[relic].kind.id()),
            _ => Value::Null,
        };
        out["selection"] = json!({"prompt":format!("{:?}",sel.prompt(s)),"detail":detail,
            "min":sel.min(),"max":sel.count,"picked":sel.picked.iter().map(|&i| (i,run_card_json(cards[i]))).collect::<Vec<_>>()});
    }

    if let RunDecision::Combat(combat) = dec {
        let (enc_id, room_str) = match s.room {
            Room::Combat { room_type, encounter } => (encounter, room_type.name()),
            _ => ("UNKNOWN_ENCOUNTER", "Monster"),
        };
        out["combat"] = observe_combat(combat, enc_id, room_str, sess.snapshot_id)?;
    } else if !matches!(dec, RunDecision::GameOver | RunDecision::Victory | RunDecision::Stopped(_)) {
        let actions: Vec<Value> = bridge_run_actions(sess)
            .iter()
            .map(|a| describe_bridge_action(run, s, a))
            .collect();
        out["actions"] = json!(actions);
    } else {
        out["actions"] = json!([]);
    }

    Ok(out)
}

fn respond(state: &mut BridgeState, line: &str) -> Result<Value, String> {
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
            Ok(json!({"encounters": list}))
        }
        Some("live_previews") => preview::live(&req),
        Some("relic_catalog") => Ok(json!(RelicKind::ALL.iter().map(|k| {
            let vars: serde_json::Map<String, Value> = k.canonical_vars().iter()
                .filter_map(|v| Some((v.name.to_string(), json!(v.value?.to_int_truncating()))))
                .collect();
            json!({"id": k.id(), "kind": format!("{k:?}"), "vars": vars})
        }).collect::<Vec<_>>())),
        Some("list_catalog") => Ok(list_catalog()),
        Some("strike_kinds") => Ok(json!({"kinds": CardKind::ALL.iter().filter(|k| k.is_strike())
            .map(|k| format!("{k:?}")).collect::<Vec<_>>()})),
        #[cfg(feature = "tactical")]
        Some("tactical_tree") => tactical::tree(&req),
        Some("reset") => {
            state.combat = Some(start(&req)?);
            observe(state.combat.as_ref().ok_or("reset first")?)
        }
        Some("step") => {
            let sess = state.combat.as_mut().ok_or("reset first")?;
            if !matches!(sess.combat.status(), Status::PlayerTurn | Status::Decision) {
                return Err("reset required".into());
            }
            let actions = sess.combat.legal_actions();
            let a = req["index"]
                .as_u64()
                .and_then(|n| actions.get(n as usize))
                .ok_or("illegal action index")?;
            let seen = sess.combat.events().len();
            sess.combat.apply(a.clone()).map_err(|e| format!("{e:?}"))?;
            sess.snapshot_id += 1;
            let mut result = observe(sess)?;
            // Offline labels only. Keep these out of full runs and feature encoders.
            if req["trace_damage"] == true {
                result["damage_events"] = damage_events(&sess.combat.events()[seen..]);
            }
            Ok(result)
        }
        Some("run_reset") => {
            let seed_str = if let Some(s) = req["seed"].as_str() {
                s.to_string()
            } else if let Some(n) = req["seed"].as_u64() {
                format!("RUN{n}")
            } else {
                "RUN0".to_string()
            };
            let character = parse_character(req["character"].as_str())?;
            let ascension = req["ascension"].as_u64().unwrap_or(0).min(10) as u8;
            let act1 = parse_act1(req["act1"].as_str())?;
            let run = Run::new(character, &seed_str, ascension, UnlockState::all(), act1)
                .map_err(|e| format!("{e:?}"))?;
            // Track public shuffle animations. Raw combat events never enter observations.
            let run = run.with_events();
            let swap = req["swap_potions"].as_bool().unwrap_or(false);
            state.run = Some(RunSession { run, snapshot_id: 0, swap });
            observe_run(state.run.as_ref().ok_or("run_reset failed")?)
        }
        Some("run_save") => {
            let slot = req["slot"].as_str().unwrap_or("0").to_string();
            let sess = state.run.as_ref().ok_or("run_reset first")?;
            state.run_slots.insert(slot, (sess.run.clone(), sess.snapshot_id, sess.swap));
            Ok(json!({"ok": true}))
        }
        Some("run_load") => {
            let slot = req["slot"].as_str().unwrap_or("0");
            let (run, sid, swap) = state.run_slots.get(slot).ok_or("unknown run slot")?;
            state.run = Some(RunSession { run: run.clone(), snapshot_id: *sid, swap: *swap });
            observe_run(state.run.as_ref().unwrap())
        }
        // Offline factorial evaluations only. Edit a map snapshot without rolling rewards
        // or firing acquisition hooks. Validate the entire edit before changing the deck.
        Some("run_deck_probe") => {
            let sess = state.run.as_mut().ok_or("run_reset first")?;
            let edits = req["edits"].as_array().ok_or("expected edits array")?;
            let mut deck = sess.run.state().deck.clone();
            for edit in edits {
                let id = edit["id"].as_str().ok_or("expected card id")?;
                let card = Character::Ironclad.card_pool().iter()
                    .find(|c| c.id == id && !c.multiplayer_only && CardKind::from_id(c.id).is_some())
                    .ok_or("unknown Ironclad card")?;
                if let Some(index) = edit.get("index") {
                    let i = index.as_u64().ok_or("expected deck index")? as usize;
                    *deck.get_mut(i).ok_or("invalid deck index")? = RunCard::new(card.id);
                } else {
                    deck.push(RunCard::new(card.id));
                }
            }
            sess.run.loadout_state().map_err(|_| "deck probe requires map")?.deck = deck;
            sess.snapshot_id += 1;
            observe_run(sess)
        }
        Some("run_reseed") => {
            // Only on the map (between rooms); elsewhere the caller steps on and retries.
            let seed = req["seed"].as_u64().unwrap_or(1);
            let sess = state.run.as_mut().ok_or("run_reset first")?;
            let ok = match sess.run.loadout_state() {
                Ok(s) => {
                    reseed_hidden(s, seed);
                    true
                }
                Err(_) => false,
            };
            Ok(json!({"ok": ok}))
        }
        Some("run_step") => {
            let sess = state.run.as_mut().ok_or("run_reset first")?;
            let actions = bridge_run_actions(sess);
            let idx = req["index"].as_u64().ok_or("missing index")? as usize;
            let a = actions.get(idx).ok_or("illegal run action index")?.clone();
            let trace = sess.run.combat().filter(|_| req["trace_damage"] == true)
                .map(|c| (c.events().len(), c.state().round));
            // Optional offline audit. Sample raw display variables before the play and
            // attach evidence only to its successor, including combat exits.
            let audit = match &a {
                BridgeAction::Run(RunAction::Combat(Action::PlayCard { card, target }))
                    if req["audit_play"] == true => {
                    let c = sess.run.combat().ok_or("no combat")?;
                    let s = c.state();
                    let vars: Vec<_> = s.card_preview(*card, *target, PreviewMode::MultiCreatureTargeting)
                        .into_iter().map(|(k, v)| (format!("{k:?}"), v.to_int_truncating())).collect();
                    Some((c.events().len(), s.round, json!({
                        "card_id": card.0, "target": target.map(|id| id.0), "vars": vars
                    })))
                }
                _ => None,
            };
            let seen = sess.run.combat().map(|c| c.events().len());
            apply_bridge_action(&mut sess.run, a)?;
            sess.snapshot_id += 1;
            let mut result = observe_run(sess)?;
            if let (Some(start), Some(c)) = (seen, sess.run.combat()) {
                result["combat"]["draws_since_shuffle"] = json!(draws_since_shuffle(c, start));
            }
            if let Some((seen, round, mut evidence)) = audit {
                if let Some(c) = sess.run.ended_combat().or_else(|| sess.run.combat()) {
                    if c.state().round == round {
                        let hits: Vec<_> = c.events().iter().skip(seen).filter_map(|e| match e {
                            sts2_core::combat::Event::Damage { receiver, blocked, hp_lost, .. } =>
                                Some(json!([receiver.0, blocked, hp_lost])),
                            _ => None,
                        }).collect();
                        evidence["hits"] = json!(hits);
                        if let Some(id) = evidence["target"].as_u64() {
                            if let Some(&target) = c.state().enemies.iter().find(|id2| id2.0 as u64 == id) {
                                evidence["remaining"] = json!(c.state().creature(target).hp);
                            }
                        }
                    }
                }
                result["_audit"] = evidence;
            }
            // Sum already resolved damage (including self damage) before healing can
            // obscure it in the net HP change. Only emit at a finished fight boundary.
            if req["trace_damage"] == true {
                if let Some(c) = sess.run.ended_combat() {
                    let player = c.state().player.creature;
                    let lost: i64 = c.events().iter().filter_map(|e| match e {
                        sts2_core::combat::Event::Damage { receiver, hp_lost, .. }
                            if *receiver == player => Some(i64::from(*hp_lost)),
                        _ => None,
                    }).sum();
                    result["_combat_hp_lost"] = json!(lost);
                }
            }
            if let Some((seen, round)) = trace {
                if let Some(c) = sess.run.ended_combat().or_else(|| sess.run.combat()) {
                    if c.state().round == round {
                        result["_damage"] = damage_events(&c.events()[seen..]);
                    }
                }
            }
            Ok(result)
        }
        Some("runs_fork") => {
            // Replace all rollout branches with `n` copies of the run saved in `slot`.
            let slot = req["slot"].as_str().unwrap_or("0");
            let n = req["n"].as_u64().ok_or("missing n")?.min(4096) as usize;
            let (run, sid, swap) = state.run_slots.get(slot).ok_or("unknown run slot")?;
            state.run_branches = (0..n)
                .map(|_| RunSession { run: run.clone(), snapshot_id: *sid, swap: *swap })
                .collect();
            Ok(json!({"ok": true, "n": n}))
        }
        Some("runs_step") => {
            // One command per branch: null (skip, returns null) or {"reseed"?: u64, "index"?: u64}.
            // `reseed` is applied first (same rule as run_reseed: only on the map), then `index` is
            // stepped (same rule as run_step); the branch is then observed. "reseed_ok" is added to the
            // observation when a reseed was requested.
            let cmds = req["cmds"].as_array().ok_or("missing cmds")?;
            if cmds.len() != state.run_branches.len() {
                return Err("cmds length mismatch".into());
            }
            // "fast": {"conserve_potions": bool} -> encodable combat states come back as
            // {"phase": "combat", "fast": row, "n_actions": n} plus a feature row in the binary payload.
            let fast = req.get("fast").filter(|f| f.is_object()).map(|_| ());
            let conserve = req["fast"]["conserve_potions"].as_bool().unwrap_or(false);
            if fast.is_some() && state.combat_proto.is_none() {
                return Err("features_init first".into());
            }
            let mut rows = 0usize;
            let mut out = Vec::with_capacity(cmds.len());
            for (cmd, sess) in cmds.iter().zip(state.run_branches.iter_mut()) {
                if cmd.is_null() {
                    out.push(Value::Null);
                    continue;
                }
                // Offline evaluation can vary combat RNG and the unseen draw pile
                // while retaining a full run for the continuation after combat.
                if let Some(seed) = cmd["combat_seed"].as_u64() {
                    if !sess.run.determinize_combat(seed) {
                        return Err("combat_seed requires a combat branch".into());
                    }
                }
                let mut reseed_ok = None;
                if let Some(seed) = cmd["reseed"].as_u64() {
                    reseed_ok = Some(match sess.run.loadout_state() {
                        Ok(s) => {
                            reseed_hidden(s, seed);
                            true
                        }
                        Err(_) => false,
                    });
                }
                if let Some(idx) = cmd["index"].as_u64() {
                    let actions = bridge_run_actions(sess);
                    let a = actions.get(idx as usize).ok_or("illegal run action index")?.clone();
                    apply_bridge_action(&mut sess.run, a)?;
                    sess.snapshot_id += 1;
                }
                let mut obs = Value::Null;
                if let Some(proto) = fast.and(state.combat_proto.as_ref()) {
                    if let Some(c) = run_combat_obs(sess)? {
                        if proto.can_encode(&c) {
                            let n = c["actions"].as_array().map_or(0, Vec::len);
                            proto.encode(&c, conserve).write_to(&mut state.bin_out);
                            obs = json!({"phase": "combat", "fast": rows, "n_actions": n});
                            rows += 1;
                        }
                    }
                }
                if obs.is_null() {
                    obs = observe_run(sess)?;
                }
                if let Some(ok) = reseed_ok {
                    obs["reseed_ok"] = json!(ok);
                }
                out.push(obs);
            }
            Ok(json!({"branches": out, "bin": state.bin_out.len(), "rows": rows}))
        }
        Some("features_init") => {
            let path = req["combat_protocol"].as_str().ok_or("missing combat_protocol")?;
            let proto = features::CombatProtocol::load(path)?;
            let row_bytes = proto.row_bytes();
            state.combat_proto = Some(proto);
            Ok(json!({"ok": true, "row_bytes": row_bytes}))
        }
        Some("combat_features") => {
            // Encode the active run's combat state (feature-parity checks).
            let proto = state.combat_proto.as_ref().ok_or("features_init first")?;
            let sess = state.run.as_ref().ok_or("run_reset first")?;
            let c = run_combat_obs(sess)?.ok_or("run is not in combat")?;
            if !proto.can_encode(&c) {
                return Ok(json!({"can_encode": false, "bin": 0}));
            }
            let conserve = req["conserve_potions"].as_bool().unwrap_or(false);
            proto.encode(&c, conserve).write_to(&mut state.bin_out);
            Ok(json!({"can_encode": true, "bin": state.bin_out.len()}))
        }
        Some("search_init") => {
            let source = req["source"].as_str().unwrap_or("combat");
            let (base_combat, enc_id, room_str): (&Combat, String, String) = if source == "run" {
                let rs = state.run.as_ref().ok_or("run_reset first")?;
                let c = rs.run.combat().ok_or("run is not in combat")?;
                let (e, r) = match rs.run.state().room {
                    Room::Combat { room_type, encounter } => (encounter.to_string(), room_type.name().to_string()),
                    _ => ("UNKNOWN".into(), "Monster".into()),
                };
                (c, e, r)
            } else {
                let cs = state.combat.as_ref().ok_or("reset first")?;
                (&cs.combat, cs.encounter.id.to_string(), format!("{:?}", cs.encounter.room))
            };

            let candidates: Vec<usize> = req["candidates"]
                .as_array()
                .ok_or("missing candidates")?
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect();
            let worlds = req["worlds"].as_u64().unwrap_or(4).clamp(1, 32) as usize;
            let seed_base = req["seed_base"].as_u64().unwrap_or(1);
            // Diagnostic only (never used for play/advice): keep the true hidden state (draw order, RNG)
            // to measure a clairvoyant upper bound on what search could achieve.
            let perfect = req["perfect"].as_bool().unwrap_or(false);

            let mut branches = Vec::with_capacity(candidates.len() * worlds);
            let mut snapshots = Vec::with_capacity(candidates.len() * worlds);
            let mut b_id = 0u64;
            for w in 0..worlds {
                let mut det_world = base_combat.clone();
                // Strictly fair Information-Set determinization: reseeds hidden RNG & shuffles draw pile.
                if !perfect {
                    det_world.determinize(seed_base.wrapping_add(w as u64));
                }
                let legal = det_world.legal_actions();
                for &cand_idx in &candidates {
                    let mut branch = det_world.clone();
                    if let Some(act) = legal.get(cand_idx) {
                        let start = branch.events().len();
                        if branch.apply(act.clone()).is_ok() {
                            let mut snap = observe_combat(&branch, &enc_id, &room_str, b_id)?;
                            if source == "run" {
                                snap["draws_since_shuffle"] = json!(draws_since_shuffle(&branch, start));
                                branch_display(&mut snap, &branch, state.run.as_ref().unwrap().run.state());
                            }
                            snapshots.push(snap);
                            let alive = matches!(branch.status(), Status::PlayerTurn | Status::Decision);
                            branches.push(if alive { Some(branch) } else { None });
                        } else {
                            snapshots.push(Value::Null);
                            branches.push(None);
                        }
                    } else {
                        snapshots.push(Value::Null);
                        branches.push(None);
                    }
                    b_id += 1;
                }
            }
            state.arena = Some(SearchArena { from_run: source == "run", branches, encounter_id: enc_id, room_str });
            Ok(json!({"branches": snapshots}))
        }
        Some("search_step") => {
            let arena = state.arena.as_mut().ok_or("search_init first")?;
            let act_arr = req["actions"].as_array().ok_or("missing actions")?;
            if act_arr.len() != arena.branches.len() {
                return Err("actions length mismatch".into());
            }
            let mut snapshots = Vec::with_capacity(arena.branches.len());
            for (i, slot) in arena.branches.iter_mut().enumerate() {
                if let Some(branch) = slot.as_mut() {
                    let start = branch.events().len();
                    if let Some(idx) = act_arr[i].as_u64() {
                        let legal = branch.legal_actions();
                        if let Some(act) = legal.get(idx as usize) {
                            let _ = branch.apply(act.clone());
                        }
                    }
                    let mut snap = observe_combat(branch, &arena.encounter_id, &arena.room_str, i as u64)?;
                    if arena.from_run {
                        let session = state.run.as_ref().ok_or("missing search run")?;
                        snap["draws_since_shuffle"] = json!(draws_since_shuffle(branch, start));
                        branch_display(&mut snap, branch, session.run.state());
                    }
                    let alive = matches!(branch.status(), Status::PlayerTurn | Status::Decision);
                    snapshots.push(snap);
                    if !alive {
                        *slot = None;
                    }
                } else {
                    snapshots.push(Value::Null);
                }
            }
            Ok(json!({"branches": snapshots}))
        }
        _ => Err("expected list_encounters, list_catalog, reset, step, run_reset, run_step, run_save, run_load, run_deck_probe, run_reseed, runs_fork, runs_step, features_init, combat_features, search_init, or search_step".into()),
    }
}

fn main() {
    let mut state = BridgeState {
        combat: None,
        run: None,
        arena: None,
        run_slots: HashMap::new(),
        run_branches: Vec::new(),
        combat_proto: None,
        bin_out: Vec::new(),
    };
    for line in io::stdin().lock().lines().map_while(Result::ok) {
        let result = respond(&mut state, &line).unwrap_or_else(|e| json!({"error":e}));
        println!("{result}");
        if !state.bin_out.is_empty() {
            use std::io::Write;
            let mut out = io::stdout().lock();
            out.write_all(&state.bin_out).expect("stdout");
            out.flush().expect("stdout");
            state.bin_out.clear();
        }
    }
}

fn damage_events(events: &[sts2_core::combat::Event]) -> Value {
    let mut damage = Vec::new();
    for event in events {
        if let sts2_core::combat::Event::Damage { receiver, blocked, hp_lost, .. } = event {
            damage.push(json!({
                "receiver": receiver.0, "blocked": blocked, "hp_lost": hp_lost
            }));
        }
    }
    json!(damage)
}
