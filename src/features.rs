//! Rust port of the Python `Stage2Encoder` (python/sts2_rl/stage2/encoder.py): turns a combat
//! observation (the same `Value` that `observe_combat` returns) into the fixed-shape model inputs.
//! Must stay bit-identical to the Python encoder (checked by python/sts2_rl/perf/feature_parity.py).
//! Arithmetic mirrors numpy 2 semantics: scalars are computed in f64 and rounded once to f32 on store;
//! `+=` into a float32 array adds in f32 (NEP 50 weak Python scalars).
use serde_json::Value;
use std::collections::HashMap;

pub struct CombatProtocol {
    card: HashMap<String, usize>,
    relic: HashMap<String, usize>,
    potion: HashMap<String, usize>,
    power: HashMap<String, usize>,
    intent: HashMap<String, usize>,
    card_type: HashMap<String, usize>,
    target_type: HashMap<String, usize>,
    prompt: HashMap<String, usize>,
    keyword: HashMap<String, usize>,
    pub max_enemies: usize,
    pub max_hand: usize,
    max_relics: usize,
    max_potions: usize,
    pub max_actions: usize,
    norm: HashMap<String, f64>,
    num_cards: usize,
    num_powers: usize,
    num_intents: usize,
    num_card_types: usize,
    num_target_types: usize,
    num_keywords: usize,
    global_dim: usize,
    enemy_dim: usize,
    hand_dim: usize,
    action_dim: usize,
}

fn vocab(raw: &Value, key: &str) -> Result<HashMap<String, usize>, String> {
    let arr = raw["vocab"][key].as_array().ok_or(format!("missing vocab.{key}"))?;
    // Same as Python `{k: i for i, k in enumerate(list)}`: a repeated name keeps its last index.
    let mut m = HashMap::new();
    for (i, v) in arr.iter().enumerate() {
        m.insert(v.as_str().ok_or("vocab entries must be strings")?.to_string(), i);
    }
    Ok(m)
}

impl CombatProtocol {
    pub fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let raw: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let lim = |k: &str| raw["limits"][k].as_u64().map(|x| x as usize).ok_or(format!("missing limits.{k}"));
        let mut norm = HashMap::new();
        for (k, v) in raw["normalization"].as_object().ok_or("missing normalization")? {
            norm.insert(k.clone(), v.as_f64().ok_or("normalization must be numbers")?);
        }
        let (card, power, intent) = (vocab(&raw, "cards")?, vocab(&raw, "powers")?, vocab(&raw, "intents")?);
        let (card_type, target_type, keyword) = (vocab(&raw, "card_types")?, vocab(&raw, "target_types")?, vocab(&raw, "keywords")?);
        let prompt = vocab(&raw, "prompt_texts")?;
        // Python uses len(dict), i.e. the number of distinct names.
        let (nc, np_, ni) = (card.len(), power.len(), intent.len());
        let (nct, ntt, nk, npr) = (card_type.len(), target_type.len(), keyword.len(), prompt.len());
        Ok(Self {
            relic: vocab(&raw, "relics")?,
            potion: vocab(&raw, "potions")?,
            card,
            power,
            intent,
            card_type,
            target_type,
            prompt,
            keyword,
            max_enemies: lim("max_enemies")?,
            max_hand: lim("max_hand")?,
            max_relics: lim("max_relics")?,
            max_potions: lim("max_potions")?,
            max_actions: lim("max_actions")?,
            norm,
            num_cards: nc,
            num_powers: np_,
            num_intents: ni,
            num_card_types: nct,
            num_target_types: ntt,
            num_keywords: nk,
            global_dim: 18 + np_ + 4 + npr,
            enemy_dim: 8 + ni + np_,
            hand_dim: 13 + nct + ntt + nk,
            action_dim: 5 + 8 + 9 + 4 + nct + ntt + nk + 12,
        })
    }

    fn n(&self, k: &str) -> f64 {
        self.norm[k]
    }

    /// Bytes per encoded row (all inputs, in OBS_KEYS order).
    pub fn row_bytes(&self) -> usize {
        let (e, h, a) = (self.max_enemies, self.max_hand, self.max_actions);
        4 * self.global_dim
            + 4 * e * self.enemy_dim
            + e
            + 8 * h
            + 4 * h * self.hand_dim
            + h
            + 4 * 3 * self.num_cards
            + 8 * self.max_relics
            + 8 * self.max_potions
            + 8 * a
            + 8 * a
            + 4 * a * self.action_dim
            + a
    }

    /// Python `Stage2OnnxCombatPolicy._can_encode`.
    pub fn can_encode(&self, st: &Value) -> bool {
        let len = |k: &str| st.get(k).and_then(Value::as_array).map_or(0, Vec::len);
        let na = len("actions");
        len("enemies") <= self.max_enemies && len("hand") <= self.max_hand && na > 0 && na <= self.max_actions
    }
}

// ---- Python-semantics helpers -------------------------------------------------------------------

/// `float(d.get(k, default))`.
fn getf(v: &Value, k: &str, default: f64) -> f64 {
    match v.get(k) {
        None => default,
        Some(x) => num(x),
    }
}

fn num(x: &Value) -> f64 {
    match x {
        Value::Number(n) => n.as_f64().unwrap_or(0.0),
        Value::Bool(b) => f64::from(u8::from(*b)),
        _ => 0.0,
    }
}

/// `int(x)` for JSON numbers / bools.
fn int(x: &Value) -> i64 {
    match x {
        Value::Number(n) => n.as_i64().unwrap_or_else(|| n.as_f64().unwrap_or(0.0).trunc() as i64),
        Value::Bool(b) => i64::from(*b),
        _ => 0,
    }
}

fn geti(v: &Value, k: &str, default: i64) -> i64 {
    v.get(k).map_or(default, int)
}

/// Python truthiness of `d.get(k)`.
fn truthy(x: Option<&Value>) -> bool {
    match x {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn arr<'a>(v: &'a Value, k: &str) -> &'a [Value] {
    v.get(k).and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

fn s<'a>(v: &'a Value, k: &str, default: &'a str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or(default)
}

fn idx(m: &HashMap<String, usize>, k: &str, default: usize) -> usize {
    m.get(k).copied().unwrap_or(default)
}

/// `_powers_map`: name -> summed amount (Python int, arbitrary precision; i64 is plenty here).
fn powers_map(c: &Value) -> Vec<(String, i64)> {
    let mut out: Vec<(String, i64)> = Vec::new();
    for p in arr(c, "powers") {
        let (name, amt) = (p[0].as_str().unwrap_or("").to_string(), int(&p[1]));
        if let Some(e) = out.iter_mut().find(|(n, _)| *n == name) {
            e.1 += amt;
        } else {
            out.push((name, amt));
        }
    }
    out
}

fn pget(pm: &[(String, i64)], k: &str) -> i64 {
    pm.iter().find(|(n, _)| n == k).map_or(0, |e| e.1)
}

/// `_enemy_incoming_attack`: (dmg_per_hit_sum, hits_sum, total).
fn incoming(e: &Value) -> (i64, i64, i64) {
    if geti(e, "hp", 0) <= 0 {
        return (0, 0, 0);
    }
    let (mut d, mut h, mut t) = (0, 0, 0);
    for it in arr(e, "intents") {
        if let Some(a) = it.get("attack").filter(|a| !a.is_null()) {
            let (dmg, hits) = (int(&a[0]), int(&a[1]));
            d += dmg;
            h += hits;
            t += dmg * hits;
        }
    }
    (d, h, t)
}

// ---- Encoder ------------------------------------------------------------------------------------

pub struct CombatFeatures {
    pub global: Vec<f32>,
    pub enemy: Vec<f32>,
    pub enemy_mask: Vec<u8>,
    pub hand_ids: Vec<i64>,
    pub hand: Vec<f32>,
    pub hand_mask: Vec<u8>,
    pub piles: Vec<f32>,
    pub relic_ids: Vec<i64>,
    pub potion_ids: Vec<i64>,
    pub act_card_ids: Vec<i64>,
    pub act_potion_ids: Vec<i64>,
    pub act: Vec<f32>,
    pub act_mask: Vec<u8>,
}

impl CombatFeatures {
    pub fn write_to(&self, out: &mut Vec<u8>) {
        for x in &self.global {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for x in &self.enemy {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out.extend_from_slice(&self.enemy_mask);
        for x in &self.hand_ids {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for x in &self.hand {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out.extend_from_slice(&self.hand_mask);
        for x in &self.piles {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for x in self.relic_ids.iter().chain(&self.potion_ids).chain(&self.act_card_ids).chain(&self.act_potion_ids) {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for x in &self.act {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out.extend_from_slice(&self.act_mask);
    }
}

struct Target<'a> {
    e: &'a Value,
    pw: &'a [(String, i64)],
    atk: i64,
}

impl CombatProtocol {
    fn fill_powers(&self, out: &mut [f32], pm: &[(String, i64)]) {
        let scale = self.n("power_scale");
        for (name, amt) in pm {
            let i = idx(&self.power, name, 0);
            out[i] += (*amt as f64 / scale) as f32;
        }
        for x in &mut out[..self.num_powers] {
            *x = x.clamp(-5.0, 5.0);
        }
    }

    fn fill_card_meta(&self, row: &mut [f32], card: &Value, prev: &Value) {
        let cost = getf(card, "cost", 0.0).max(0.0);
        row[0] = (2.0f64).min(cost / self.n("energy_scale")) as f32;
        row[1] = if truthy(card.get("is_x_cost")) { 1.0 } else { 0.0 };
        row[2] = if geti(card, "upgraded", 0) > 0 { 1.0 } else { 0.0 };
        row[3] = if truthy(card.get("gains_block")) { 1.0 } else { 0.0 };
        row[4] = (getf(prev, "damage", 0.0) / self.n("damage_scale")) as f32;
        row[5] = (getf(prev, "block", 0.0) / self.n("block_scale")) as f32;
        row[6] = (getf(prev, "cards", 0.0) / 5.0) as f32;
        row[7] = (getf(prev, "energy", 0.0) / self.n("energy_scale")) as f32;
        row[8] = (getf(prev, "repeat", 1.0) / self.n("hits_scale")) as f32;
        row[9] = (getf(prev, "hp_loss", 0.0) / 20.0) as f32;
        row[10] = (getf(prev, "vulnerable", 0.0) / 5.0) as f32;
        row[11] = (getf(prev, "weak", 0.0) / 5.0) as f32;
        row[12] = (getf(prev, "strength", 0.0) / 5.0) as f32;
        self.fill_types(row, 13, card);
    }

    /// card_type one-hot, target_type one-hot, keyword multi-hot starting at `off`.
    fn fill_types(&self, row: &mut [f32], mut off: usize, card: &Value) -> usize {
        row[off + idx(&self.card_type, s(card, "card_type", "__UNKNOWN__"), 0)] = 1.0;
        off += self.num_card_types;
        row[off + idx(&self.target_type, s(card, "target_type", "__UNKNOWN__"), 0)] = 1.0;
        off += self.num_target_types;
        for kw in arr(card, "keywords") {
            if let Some(&k) = kw.as_str().and_then(|k| self.keyword.get(k)) {
                row[off + k] = 1.0;
            }
        }
        off + self.num_keywords
    }

    fn fill_target_summary(&self, row: &mut [f32], off: usize, t: &Target) {
        let hp = getf(t.e, "hp", 0.0);
        let mx = getf(t.e, "max_hp", 0.0).max(1.0);
        let pf = |k: &str| pget(t.pw, k) as f64;
        row[off] = if hp > 0.0 { 1.0 } else { 0.0 };
        row[off + 1] = (hp / self.n("enemy_hp_scale")) as f32;
        row[off + 2] = (hp / mx) as f32;
        row[off + 3] = (getf(t.e, "block", 0.0) / self.n("block_scale")) as f32;
        row[off + 4] = if t.atk > 0 { 1.0 } else { 0.0 };
        row[off + 5] = (t.atk as f64 / self.n("damage_scale")) as f32;
        row[off + 6] = (5.0f64).min(pf("Vulnerable") / 5.0) as f32;
        row[off + 7] = (5.0f64).min(pf("Weak") / 5.0) as f32;
        row[off + 8] = (5.0f64).min(pf("Artifact") / 5.0) as f32;
        row[off + 9] = (5.0f64).min(pf("Slippery") / 5.0) as f32;
        row[off + 10] = if pget(t.pw, "Minion") > 0 { 1.0 } else { 0.0 };
        row[off + 11] = (-5.0f64).max((5.0f64).min(pf("Strength") / 10.0)) as f32;
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_preview_and_types(&self, row: &mut [f32], card: &Value, prev: &Value, t: Option<&Target>, unblocked: i64, energy: f64) {
        let dmg = getf(prev, "damage", 0.0);
        let blk = getf(prev, "block", 0.0);
        let mut rep = (1.0f64).max(getf(prev, "repeat", 1.0));
        if truthy(card.get("is_x_cost")) && dmg > 0.0 {
            rep = rep.max(energy);
        }
        row[13] = (dmg / self.n("damage_scale")) as f32;
        row[14] = (blk / self.n("block_scale")) as f32;
        row[15] = (getf(prev, "cards", 0.0) / 5.0) as f32;
        row[16] = (getf(prev, "energy", 0.0) / self.n("energy_scale")) as f32;
        row[17] = (rep / self.n("hits_scale")) as f32;
        row[18] = (getf(prev, "hp_loss", 0.0) / 20.0) as f32;
        row[19] = (getf(prev, "vulnerable", 0.0) / 5.0) as f32;
        row[20] = (getf(prev, "weak", 0.0) / 5.0) as f32;
        row[21] = (getf(prev, "strength", 0.0) / 5.0) as f32;
        let mut total = dmg * rep;
        let (hp_dmg, lethal) = if let Some(t) = t {
            if pget(t.pw, "Slippery") > 0 && dmg > 1.0 {
                total = 1.0 + dmg * (0.0f64).max(rep - 1.0);
            }
            let (thp, tblk) = (getf(t.e, "hp", 0.0), getf(t.e, "block", 0.0));
            let hd = (0.0f64).max(total - tblk);
            (hd, if thp > 0.0 && hd >= thp { 1.0 } else { 0.0 })
        } else {
            (total, 0.0)
        };
        let useful = blk.min(unblocked.max(0) as f64);
        row[22] = (total / self.n("damage_scale")) as f32;
        row[23] = (hp_dmg / self.n("damage_scale")) as f32;
        row[24] = lethal;
        row[25] = (useful / self.n("block_scale")) as f32;
        let off = self.fill_types(row, 26, card);
        if let Some(t) = t {
            self.fill_target_summary(row, off, t);
        }
    }

    /// Python `Stage2Encoder.encode(state, validate=False)`; with `conserve_potions` also applies
    /// the policy's Monster-room potion mask (`Stage2OnnxCombatPolicy.infer`).
    pub fn encode(&self, st: &Value, conserve_potions: bool) -> CombatFeatures {
        let player = &st["player"];
        let ppw = powers_map(player);
        let mut enemies: Vec<&Value> = arr(st, "enemies").iter().collect();
        enemies.sort_by_key(|e| geti(e, "id", 0)); // stable, like Python sorted()
        let epw: Vec<Vec<(String, i64)>> = enemies.iter().map(|e| powers_map(e)).collect();
        let eatk: Vec<(i64, i64, i64)> = enemies.iter().map(|e| incoming(e)).collect();
        // enemy_by_id: a later duplicate id wins, like the Python dict.
        let by_id = |id: i64| enemies.iter().rposition(|e| geti(e, "id", 0) == id);

        let (mut total_in, mut alive_n) = (0i64, 0usize);
        for (e, a) in enemies.iter().zip(&eatk) {
            if geti(e, "hp", 0) > 0 {
                alive_n += 1;
                total_in += a.2;
            }
        }
        let total_all = total_in + pget(&ppw, "Constrict").max(0);
        let pblock = geti(player, "block", 0);
        let unblocked = (total_all - pblock).max(0);

        let mut g = vec![0f32; self.global_dim];
        let php = getf(player, "hp", 0.0);
        let pmax = getf(player, "max_hp", 0.0).max(1.0);
        let energy = getf(st, "energy", 0.0);
        let max_energy = getf(st, "max_energy", 3.0);
        let hand = arr(st, "hand");
        let potions = arr(st, "potions");
        let room = s(st, "room", "Monster");
        g[0] = (getf(st, "round", 0.0) / self.n("round_scale")) as f32;
        g[1] = (php / self.n("hp_scale")) as f32;
        g[2] = (pmax / self.n("hp_scale")) as f32;
        g[3] = (php / pmax) as f32;
        g[4] = (pblock as f64 / self.n("block_scale")) as f32;
        g[5] = (energy / self.n("energy_scale")) as f32;
        g[6] = (max_energy / self.n("energy_scale")) as f32;
        g[7] = (getf(st, "draw_count", 0.0) / self.n("pile_scale")) as f32;
        g[8] = (getf(st, "discard_count", 0.0) / self.n("pile_scale")) as f32;
        g[9] = (getf(st, "exhaust_count", 0.0) / self.n("pile_scale")) as f32;
        g[10] = (hand.len() as f64 / 10.0) as f32;
        g[11] = (alive_n as f64 / self.max_enemies as f64) as f32;
        g[12] = (potions.len() as f64 / self.max_potions as f64) as f32;
        g[13] = (total_all as f64 / self.n("damage_scale")) as f32;
        g[14] = (unblocked as f64 / self.n("damage_scale")) as f32;
        g[15] = if room == "Monster" { 1.0 } else { 0.0 };
        g[16] = if room == "Elite" { 1.0 } else { 0.0 };
        g[17] = if room == "Boss" { 1.0 } else { 0.0 };
        self.fill_powers(&mut g[18..], &ppw);
        let go = 18 + self.num_powers;
        match st.get("decision").filter(|d| !d.is_null()) {
            Some(d) => {
                g[go] = 1.0;
                g[go + 1] = (getf(d, "min", 0.0) / 5.0) as f32;
                g[go + 2] = (getf(d, "max", 0.0) / 5.0) as f32;
                g[go + 3] = (getf(d, "picked_count", 0.0) / 5.0) as f32;
                g[go + 4 + idx(&self.prompt, s(d, "prompt_text", "__NONE__"), 0)] = 1.0;
            }
            None => g[go + 4] = 1.0,
        }

        let ed = self.enemy_dim;
        let mut ef = vec![0f32; self.max_enemies * ed];
        let mut em = vec![0u8; self.max_enemies];
        for (i, e) in enemies.iter().take(self.max_enemies).enumerate() {
            let ehp = getf(e, "hp", 0.0);
            let emax = getf(e, "max_hp", 0.0).max(1.0);
            let alive = ehp > 0.0;
            em[i] = u8::from(alive);
            let row = &mut ef[i * ed..(i + 1) * ed];
            let (d, h, t) = eatk[i];
            row[0] = if alive { 1.0 } else { 0.0 };
            row[1] = (ehp / self.n("enemy_hp_scale")) as f32;
            row[2] = (emax / self.n("enemy_hp_scale")) as f32;
            row[3] = (ehp / emax) as f32;
            row[4] = (getf(e, "block", 0.0) / self.n("block_scale")) as f32;
            row[5] = (d as f64 / self.n("damage_scale")) as f32;
            row[6] = (h as f64 / self.n("hits_scale")) as f32;
            row[7] = (t as f64 / self.n("damage_scale")) as f32;
            if alive {
                for it in arr(e, "intents") {
                    row[8 + idx(&self.intent, s(it, "kind", ""), 0)] = 1.0;
                }
            }
            let j = by_id(geti(e, "id", 0)).unwrap_or(i);
            self.fill_powers(&mut row[8 + self.num_intents..], &epw[j]);
        }

        let hd = self.hand_dim;
        let mut hids = vec![0i64; self.max_hand];
        let mut hf = vec![0f32; self.max_hand * hd];
        let mut hm = vec![0u8; self.max_hand];
        let empty = Value::Object(Default::default());
        for (i, c) in hand.iter().take(self.max_hand).enumerate() {
            hm[i] = 1;
            hids[i] = idx(&self.card, s(c, "kind", ""), 1) as i64;
            self.fill_card_meta(&mut hf[i * hd..(i + 1) * hd], c, c.get("preview").unwrap_or(&empty));
        }

        let nc = self.num_cards;
        let mut piles = vec![0f32; 3 * nc];
        for (pi, key) in ["draw_pile", "discard_pile", "exhaust_pile"].iter().enumerate() {
            let pile = arr(st, key);
            if !pile.is_empty() {
                let inv = (1.0 / (1.0f64).max(pile.len() as f64)) as f32;
                for ck in pile {
                    piles[pi * nc + idx(&self.card, ck.as_str().unwrap_or(""), 1)] += inv;
                }
            }
        }

        let mut rids = vec![0i64; self.max_relics];
        for (i, r) in arr(st, "relics").iter().take(self.max_relics).enumerate() {
            rids[i] = idx(&self.relic, r.as_str().unwrap_or(""), 1) as i64;
        }
        let mut pids = vec![0i64; self.max_potions];
        for (i, p) in potions.iter().take(self.max_potions).enumerate() {
            pids[i] = idx(&self.potion, s(p, "kind", ""), 1) as i64;
        }

        let (na, ad) = (self.max_actions, self.action_dim);
        let mut acid = vec![0i64; na];
        let mut apid = vec![0i64; na];
        let mut af = vec![0f32; na * ad];
        let mut am = vec![0u8; na];
        let target = |a: &Value| -> Option<usize> {
            a.get("target").filter(|t| !t.is_null()).and_then(|t| by_id(int(t)))
        };
        let es = self.n("energy_scale");
        for (ai, act) in arr(st, "actions").iter().take(na).enumerate() {
            am[ai] = 1;
            let row = &mut af[ai * ad..(ai + 1) * ad];
            match s(act, "type", "") {
                "end" => {
                    row[2] = 1.0;
                    row[8] = (energy / es) as f32;
                }
                "choose_done" => row[4] = 1.0,
                "choose_pick" => {
                    row[3] = 1.0;
                    let card = &act["card"];
                    acid[ai] = idx(&self.card, s(card, "kind", ""), 1) as i64;
                    let cost = getf(card, "cost", 0.0).max(0.0);
                    row[6] = (2.0f64).min(cost / es) as f32;
                    row[9] = if truthy(card.get("is_x_cost")) { 1.0 } else { 0.0 };
                    row[10] = if geti(card, "upgraded", 0) > 0 { 1.0 } else { 0.0 };
                    row[11] = if truthy(card.get("gains_block")) { 1.0 } else { 0.0 };
                    let prev = card.get("preview").unwrap_or(&empty);
                    self.fill_preview_and_types(row, card, prev, None, unblocked, energy);
                }
                "potion" => {
                    row[1] = 1.0;
                    row[5] = (getf(act, "slot", 0.0) / self.max_potions as f64) as f32;
                    apid[ai] = idx(&self.potion, s(act, "potion_kind", "__UNKNOWN__"), 1) as i64;
                    if let Some(j) = target(act) {
                        row[12] = 1.0;
                        let t = Target { e: enemies[j], pw: &epw[j], atk: eatk[j].2 };
                        self.fill_target_summary(row, ad - 12, &t);
                    }
                }
                _ => {
                    row[0] = 1.0;
                    let slot = geti(act, "slot", 0);
                    let card = &hand[slot as usize];
                    acid[ai] = idx(&self.card, s(card, "kind", ""), 1) as i64;
                    let cost = getf(card, "cost", 0.0).max(0.0);
                    let x = truthy(card.get("is_x_cost"));
                    let eff = if x { energy } else { cost };
                    let t = target(act).map(|j| Target { e: enemies[j], pw: &epw[j], atk: eatk[j].2 });
                    row[5] = (slot as f64 / 10.0) as f32;
                    row[6] = (2.0f64).min(eff / es) as f32;
                    row[7] = (2.0f64).min(eff / (1.0f64).max(energy)) as f32;
                    row[8] = ((0.0f64).max(energy - eff) / es) as f32;
                    row[9] = if x { 1.0 } else { 0.0 };
                    row[10] = if geti(card, "upgraded", 0) > 0 { 1.0 } else { 0.0 };
                    row[11] = if truthy(card.get("gains_block")) { 1.0 } else { 0.0 };
                    row[12] = if t.is_some() { 1.0 } else { 0.0 };
                    let prev = match act.get("preview") {
                        p if truthy(p) => p.unwrap(),
                        _ => card.get("preview").unwrap_or(&empty),
                    };
                    self.fill_preview_and_types(row, card, prev, t.as_ref(), unblocked, energy);
                }
            }
        }

        if conserve_potions && should_mask_monster_potions(st) {
            let acts = arr(st, "actions");
            let mut m = am.clone();
            for (i, a) in acts.iter().enumerate().take(na) {
                if s(a, "type", "") == "potion" {
                    m[i] = 0;
                }
            }
            if m.iter().any(|&b| b != 0) {
                am = m;
            }
        }

        CombatFeatures {
            global: g,
            enemy: ef,
            enemy_mask: em,
            hand_ids: hids,
            hand: hf,
            hand_mask: hm,
            piles,
            relic_ids: rids,
            potion_ids: pids,
            act_card_ids: acid,
            act_potion_ids: apid,
            act: af,
            act_mask: am,
        }
    }
}

/// Python `_should_mask_monster_potions` (stage4/combat_policies.py), hp_threshold = 35.
fn should_mask_monster_potions(st: &Value) -> bool {
    if s(st, "room", "") != "Monster" || s(st, "status", "") != "play" {
        return false;
    }
    let player = &st["player"];
    let hp = geti(player, "hp", 0);
    if hp <= 35 {
        return false;
    }
    let mut incoming = 0i64;
    for e in arr(st, "enemies") {
        if geti(e, "hp", 0) <= 0 {
            continue;
        }
        for it in arr(e, "intents") {
            if let Some(a) = it.get("attack").filter(|a| !a.is_null()) {
                incoming += int(&a[0]) * int(&a[1]);
            }
        }
    }
    let unblocked = (incoming - geti(player, "block", 0)).max(0);
    // Python int(0.45 * hp): f64 product truncated toward zero.
    if unblocked >= hp || unblocked >= (0.45 * hp as f64) as i64 {
        return false;
    }
    arr(st, "actions").iter().any(|a| s(a, "type", "") != "potion")
}
