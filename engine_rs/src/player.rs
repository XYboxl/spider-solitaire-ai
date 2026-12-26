//! Stateful per-game policy controller for `strong-fast` and `strong-max`.

use crate::endgame::{try_solve_open_endgame, OpenEndgameResult};
use crate::game::{Move, NUM_COLS};
use crate::net::{NetScratch, NetWeights};
use crate::ranker::{RankerScratch, RankerWeights};
use crate::search::{apply_move, masked_key, Decision, Keys, Search, StageConfig, Tempo};
use crate::state::{bytes_to_moves, PublicObs, BLANK, DONE, DOWN, LEN, MAXC, SIZE};
use crate::worlds::{choose_multiworld, WorkerScratch};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlayerMode {
    StrongFast = 1,
    StrongMax = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EngineProfile {
    M0Baseline,
    Open2,
    M1Cands,
    M1Budget,
    M1Full,
    M2Value,
    M2Joint,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EngineFlags {
    pub legacy_solver_blend: bool,
    pub expanded_cands: bool,
    pub fix_budget_starvation: bool,
    pub block_size: usize,
    pub ttts: bool,
    pub suit_tune_m1: bool,
    pub use_spv4_policy: bool,
}

impl EngineProfile {
    pub fn parse(spec: &str) -> Option<EngineProfile> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "m0" | "m0-baseline" | "baseline" => Some(EngineProfile::M0Baseline),
            "open2" => Some(EngineProfile::Open2),
            "m1-cands" | "a1" => Some(EngineProfile::M1Cands),
            "m1-budget" | "a2" => Some(EngineProfile::M1Budget),
            "m1-full" | "m1" | "a3" => Some(EngineProfile::M1Full),
            "m2-value" | "value-only" => Some(EngineProfile::M2Value),
            "m2-joint" | "joint" | "spv4" => Some(EngineProfile::M2Joint),
            _ => None,
        }
    }

    pub fn flags(self) -> EngineFlags {
        match self {
            EngineProfile::M0Baseline | EngineProfile::Open2 => EngineFlags {
                legacy_solver_blend: true,
                expanded_cands: false,
                fix_budget_starvation: false,
                block_size: 8,
                ttts: false,
                suit_tune_m1: false,
                use_spv4_policy: false,
            },
            EngineProfile::M1Cands => EngineFlags {
                legacy_solver_blend: true,
                expanded_cands: true,
                fix_budget_starvation: false,
                block_size: 8,
                ttts: false,
                suit_tune_m1: false,
                use_spv4_policy: false,
            },
            EngineProfile::M1Budget => EngineFlags {
                legacy_solver_blend: false,
                expanded_cands: true,
                fix_budget_starvation: true,
                block_size: 16,
                ttts: true,
                suit_tune_m1: false,
                use_spv4_policy: false,
            },
            EngineProfile::M1Full => EngineFlags {
                legacy_solver_blend: false,
                expanded_cands: true,
                fix_budget_starvation: true,
                block_size: 16,
                ttts: true,
                suit_tune_m1: true,
                use_spv4_policy: false,
            },
            EngineProfile::M2Value => EngineFlags {
                legacy_solver_blend: true,
                expanded_cands: false,
                fix_budget_starvation: false,
                block_size: 8,
                ttts: false,
                suit_tune_m1: false,
                use_spv4_policy: false,
            },
            EngineProfile::M2Joint => EngineFlags {
                legacy_solver_blend: true,
                expanded_cands: false,
                fix_budget_starvation: false,
                block_size: 8,
                ttts: false,
                suit_tune_m1: false,
                use_spv4_policy: true,
            },
        }
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct StepStats {
    pub budget_us: u64,
    pub elapsed_us: u64,
    pub work: u64,
    pub beam: u32,
    pub depth: u32,
    pub tier: u32,
    pub cached: u32,
    pub candidates: u32,
    pub changed: u32,
    pub worlds: u32,
    pub rollouts: u64,
    pub net_evals: u64,
    pub policy_scored: u32,
    pub endgame_solved: u32,
    pub pruned_lost: u32,
    pub audit_gain: f64,
    pub audit_win_gain: f64,
}

pub struct EnginePlayer {
    pub suits: u8,
    pub mode: PlayerMode,
    pub threads: usize,
    pub profile: EngineProfile,
    pub flags: EngineFlags,
    search: Search,
    ranker: Option<Arc<RankerWeights>>,
    ranker_sc: RankerScratch,
    value_net: Option<Arc<NetWeights>>,
    spv4_sc: Option<NetScratch>,
    fast_stages: [StageConfig; 6],
    roll_stages: [StageConfig; 6],
    pub adv_margin: f32,
    pub audit_worlds: usize,
    pub z_keep: Option<f64>,
    pub stop_override: Option<usize>,
    visited: Keys,
    tempo: Tempo,
    /// Pending verified actions: `(expected_masked_state, move_to_play)` in reverse pop order.
    tail: Vec<([u8; SIZE], Move)>,
    last_progress: Option<(usize, usize, u8)>,
    idle: usize,
    worker_pool: Vec<WorkerScratch>,
}

#[inline]
fn progress_tuple(obs: &PublicObs) -> (usize, usize, u8) {
    (obs.total_hidden(), obs.stock_n, obs.s[DONE])
}

#[inline]
fn same_masked(expected: &[u8; SIZE], actual: &[u8; SIZE]) -> bool {
    if expected[DONE] != actual[DONE] {
        return false;
    }
    for c in 0..NUM_COLS {
        let len = expected[LEN + c];
        if len != actual[LEN + c] || expected[DOWN + c] != actual[DOWN + c] {
            return false;
        }
        let d = expected[DOWN + c] as usize;
        let n = len as usize;
        if expected[c * MAXC + d..c * MAXC + n]
            .iter()
            .zip(&actual[c * MAXC + d..c * MAXC + n])
            .any(|(&e, &a)| e != BLANK && e != a)
        {
            return false;
        }
    }
    true
}

#[inline]
fn is_legal_move(obs: &PublicObs, mv: Move) -> bool {
    match mv {
        Move::Deal => obs.stock_n >= NUM_COLS && (0..NUM_COLS).all(|c| obs.s[LEN + c] > 0),
        Move::Move { from, to, count } => {
            if from >= NUM_COLS || to >= NUM_COLS || from == to || count == 0 {
                return false;
            }
            let fl = obs.s[LEN + from] as usize;
            let fd = obs.s[DOWN + from] as usize;
            if fl < fd + count {
                return false;
            }
            let col = &obs.s[from * MAXC..from * MAXC + fl];
            for i in fl - count + 1..fl {
                let hi = col[i - 1];
                let lo = col[i];
                if hi >= 52 || lo >= 52 || hi / 13 != lo / 13 || hi % 13 != lo % 13 + 1 {
                    return false;
                }
            }
            let tl = obs.s[LEN + to] as usize;
            if tl == 0 {
                true
            } else {
                let top = obs.s[to * MAXC + tl - 1];
                let bot = col[fl - count];
                top < 52 && bot < 52 && top % 13 == bot % 13 + 1
            }
        }
    }
}

impl EnginePlayer {
    pub fn new(
        suits: u8,
        mode: PlayerMode,
        threads: usize,
        value_net: Option<Arc<NetWeights>>,
        ranker: Option<Arc<RankerWeights>>,
    ) -> EnginePlayer {
        let profile = std::env::var("SPIDER_ENGINE_PROFILE")
            .ok()
            .and_then(|s| EngineProfile::parse(&s))
            .unwrap_or_else(|| {
                if value_net.as_ref().is_some_and(|n| n.has_policy_head()) {
                    EngineProfile::M2Joint
                } else {
                    EngineProfile::M1Full
                }
            });
        let ranker_sc = match &ranker {
            Some(r) => RankerScratch::new(r),
            None => RankerScratch::empty(),
        };
        let spv4_sc = value_net.as_ref().filter(|n| n.has_policy_head()).map(|n| NetScratch::new(n));
        let threads = threads.clamp(1, 32);
        let worker_pool = if mode == PlayerMode::StrongMax {
            (0..threads).map(|_| WorkerScratch::new_opt(value_net.as_deref())).collect()
        } else {
            Vec::new()
        };
        let mut player = EnginePlayer {
            suits,
            mode,
            threads,
            profile,
            flags: profile.flags(),
            search: Search::default(),
            ranker,
            ranker_sc,
            value_net,
            spv4_sc,
            fast_stages: StageConfig::strong_fast_stages(suits),
            roll_stages: StageConfig::rollout_stages(suits),
            adv_margin: 0.06,
            audit_worlds: 0,
            z_keep: None,
            stop_override: None,
            visited: Keys::default(),
            tempo: Tempo::default(),
            tail: Vec::new(),
            last_progress: None,
            idle: 0,
            worker_pool,
        };
        player.set_profile(profile);
        player
    }

    pub fn set_profile(&mut self, profile: EngineProfile) {
        self.profile = profile;
        self.flags = profile.flags();
        let spv4_aligned = self.value_net.as_ref().is_some_and(|n| n.is_spv4())
            && !matches!(profile, EngineProfile::M0Baseline | EngineProfile::Open2);
        self.fast_stages = if self.flags.suit_tune_m1 {
            StageConfig::strong_fast_stages_m1(self.suits)
        } else {
            StageConfig::strong_fast_stages(self.suits)
        };
        // Four-suit opening experiment. Keep M0 rollouts and all later stages unchanged.
        if profile == EngineProfile::Open2 && self.suits == 4 {
            for cfg in &mut self.fast_stages[4..=5] {
                cfg.max_steps = 14;
                cfg.beam = 300;
                cfg.expect_steps = 2;
            }
        }
        self.roll_stages = if self.flags.suit_tune_m1 || spv4_aligned {
            StageConfig::rollout_stages_m1(self.suits, spv4_aligned)
        } else {
            StageConfig::rollout_stages(self.suits)
        };
    }

    /// The CLI and data collector must start from the same settings as the FFI player.
    pub fn stages(&self) -> ([StageConfig; 6], [StageConfig; 6]) {
        (self.fast_stages, self.roll_stages)
    }

    pub fn set_stages(&mut self, fast: [StageConfig; 6], roll: [StageConfig; 6], adv_margin: f32) {
        self.fast_stages = fast;
        self.roll_stages = roll;
        self.adv_margin = adv_margin;
    }

    pub fn set_audit_worlds(&mut self, n: usize) {
        self.audit_worlds = n;
    }

    pub fn set_z_keep(&mut self, z: Option<f64>) {
        self.z_keep = z;
    }

    pub fn set_stop_override(&mut self, stop: Option<usize>) {
        self.stop_override = stop;
    }

    pub fn reset(&mut self) {
        self.visited.clear();
        self.tempo = Tempo::default();
        self.tail.clear();
        self.last_progress = None;
        self.idle = 0;
    }

    pub fn choose(&mut self, obs: &PublicObs, cap_us: u64, stats: &mut StepStats) -> Option<Move> {
        let started = Instant::now();
        *stats = StepStats::default();
        if obs.suits != self.suits {
            return None;
        }
        if obs.s[DONE] >= 8 {
            return None;
        }

        if let Some((expected, mv)) = self.tail.pop() {
            if same_masked(&expected, &obs.s) && is_legal_move(obs, mv) {
                stats.cached = 1;
                stats.elapsed_us = started.elapsed().as_micros() as u64;
                return Some(mv);
            }
            self.reset();
        }

        let prog = progress_tuple(obs);
        if self.last_progress != Some(prog) {
            self.tempo = Tempo::default();
            self.idle = 0;
        } else {
            self.idle += 1;
        }
        self.last_progress = Some(prog);

        self.visited.insert(masked_key(&obs.s));
        let deals_left = obs.stock_n / NUM_COLS;

        // 1. Exact Open-Endgame Solver Takeover (0 stock, 0 hidden OR uniquely deduced hidden)
        if deals_left == 0 {
            let solve_cap = match self.mode {
                PlayerMode::StrongFast => 500_000,
                PlayerMode::StrongMax => 1_500_000,
            };
            match try_solve_open_endgame(obs, solve_cap) {
                OpenEndgameResult::Solved(bytes) => {
                    if !bytes.is_empty() {
                        stats.endgame_solved = 1;
                        stats.tier = 9;
                        let moves = bytes_to_moves(&bytes);
                        return self.commit_full_line(obs, &moves, false, stats, started);
                    }
                }
                OpenEndgameResult::ProvablyLost => {
                    stats.pruned_lost = 1;
                    stats.tier = 9;
                    stats.elapsed_us = started.elapsed().as_micros() as u64;
                    return None;
                }
                OpenEndgameResult::NotOpen | OpenEndgameResult::Unknown => {}
            }
        }

        let cfg = self.fast_stages[deals_left.min(5)].clone();
        stats.beam = cfg.beam as u32;
        stats.depth = cfg.max_steps as u32;

        // 2. StrongMax: Multi-world Stretch-level comparison (1-suit can run even with stop=0 and no ValueNet)
        if self.mode == PlayerMode::StrongMax
            && cap_us >= 50_000
            && self.idle < 12
            && (self.value_net.is_some() || obs.suits == 1)
        {
            let stage_budget = if self.flags.fix_budget_starvation {
                if self.idle >= 3 {
                    (cap_us * 3) / 4
                } else {
                    cap_us
                }
            } else {
                let empties = obs.s[LEN..LEN + NUM_COLS].iter().filter(|&&l| l == 0).count();
                if obs.suits == 1 {
                    match (deals_left, empties) {
                        (0..=1, _) | (_, 2..) => cap_us,
                        _ => (cap_us * 2) / 3,
                    }
                } else {
                    match (deals_left, empties) {
                        (0..=1, _) => cap_us,
                        (2..=3, _) | (_, 2..) => (cap_us * 4) / 5,
                        _ => (cap_us * 3) / 5,
                    }
                }
            };
            stats.budget_us = stage_budget;
            stats.tier = 7;

            let (chosen_full, _play_now, wstats) = choose_multiworld(
                obs,
                &self.visited,
                &mut self.tempo,
                &self.fast_stages,
                &self.roll_stages,
                self.value_net.as_ref(),
                self.ranker.as_ref(),
                &mut self.search,
                &mut self.ranker_sc,
                &mut self.worker_pool,
                stage_budget,
                self.threads,
                self.audit_worlds,
                self.z_keep,
                self.stop_override,
                self.flags,
            );

            stats.candidates = wstats.choices;
            stats.worlds = wstats.worlds;
            stats.rollouts = wstats.rollouts;
            stats.net_evals = wstats.net_evals;
            stats.policy_scored = wstats.policy_scored;
            stats.changed = (wstats.chosen != 0) as u32;
            stats.pruned_lost = wstats.pruned_lost;
            stats.audit_gain = wstats.audit_gain;
            stats.audit_win_gain = wstats.audit_win_gain;
            stats.work = self.tempo.work;

            let Some(line_bytes) = chosen_full else {
                stats.elapsed_us = started.elapsed().as_micros() as u64;
                return None;
            };
            let moves = bytes_to_moves(&line_bytes);
            return self.commit_full_line(obs, &moves, false, stats, started);
        }

        // 3. StrongFast (or StrongMax fallback): upgraded fast arena search + online lost_for_all + Policy/AdvNet ranker
        self.choose_fast_fallback(obs, &cfg, deals_left, cap_us, stats, started)
    }

    fn choose_fast_fallback(
        &mut self,
        obs: &PublicObs,
        cfg: &StageConfig,
        deals_left: usize,
        cap_us: u64,
        stats: &mut StepStats,
        started: Instant,
    ) -> Option<Move> {
        stats.budget_us = cap_us;
        let has_spv4_pol = self.flags.use_spv4_policy
            && self.value_net.as_ref().is_some_and(|n| n.has_policy_head());
        stats.tier = if (deals_left <= 1 && self.ranker.is_some()) || has_spv4_pol { 5 } else { 3 };

        let unseen = obs.unseen_counts();

        // 3a. SPV4 Policy Prior re-ranking across all suits when enabled & budget allows.
        if has_spv4_pol && self.idle < 12 && cap_us >= 20_000 {
            if let Some(net) = self.value_net.clone() {
                let sc = self.spv4_sc.get_or_insert_with(|| NetScratch::new(&net));
                let planned: Vec<Move> = self.tempo.plan.iter().flat_map(|v| bytes_to_moves(v)).collect();
                let (mut cands, mut play_now) = self.search.extract_candidates(
                    &obs.s,
                    deals_left,
                    &self.visited,
                    &mut self.tempo,
                    cfg,
                    &unseen,
                    3,
                    2,
                    5,
                    1,
                    true,
                    deals_left > 0,
                    8,
                );
                if cands.is_empty() {
                    stats.elapsed_us = started.elapsed().as_micros() as u64;
                    return None;
                }
                let mut base_pruned = false;
                if deals_left == 0 {
                    let (kept, pruned, root_lost, bp) =
                        crate::endgame::prune_fast_candidates(obs, cands, play_now.as_deref(), 20_000);
                    stats.pruned_lost = pruned as u32;
                    if root_lost {
                        stats.elapsed_us = started.elapsed().as_micros() as u64;
                        return None;
                    }
                    cands = kept;
                    base_pruned = bp;
                    if base_pruned {
                        play_now = None;
                        self.tempo = Tempo::default();
                    }
                }
                let continuing = !base_pruned && !planned.is_empty() && bytes_to_moves(&cands[0]) == planned;
                stats.candidates = cands.len() as u32;
                if !continuing && cands.len() > 1 {
                    let logits = net.score_candidates_v4(sc, &mut self.search, obs, &cands);
                    stats.policy_scored = logits.len() as u32;
                    let sig = |z: f32| 1.0f32 / (1.0f32 + (-z).exp());
                    let p0 = sig(logits[0]);
                    let mut best_idx = 0usize;
                    let mut best_p = p0;
                    for (idx, &z) in logits.iter().enumerate().skip(1) {
                        let p = sig(z);
                        if p > best_p {
                            best_p = p;
                            best_idx = idx;
                        }
                    }
                    if best_idx > 0 && best_p > p0 + self.adv_margin {
                        stats.changed = 1;
                        self.tempo = Tempo::default();
                        let moves = bytes_to_moves(&cands[best_idx]);
                        stats.work = self.tempo.work;
                        return self.commit_full_line(obs, &moves, false, stats, started);
                    }
                }
                let chosen = play_now.as_deref().unwrap_or(&cands[0]);
                let moves = bytes_to_moves(chosen);
                stats.work = self.tempo.work;
                return self.commit_full_line(obs, &moves, false, stats, started);
            }
        }

        // 3b. When stock <= 1 and AdvNet is loaded, extract candidates & let AdvNet rank them.
        if obs.suits == 4 && deals_left <= 1 && self.idle < 12 && cap_us >= 20_000 {
            if let Some(rk) = self.ranker.clone() {
                let sc = &mut self.ranker_sc;
                let planned: Vec<Move> = self.tempo.plan.iter().flat_map(|v| bytes_to_moves(v)).collect();
                let (mut cands, mut play_now) = self.search.extract_candidates(
                    &obs.s,
                    deals_left,
                    &self.visited,
                    &mut self.tempo,
                    cfg,
                    &unseen,
                    3,
                    2,
                    5,
                    1,
                    false,
                    false,
                    8,
                );
                if cands.is_empty() {
                    stats.elapsed_us = started.elapsed().as_micros() as u64;
                    return None;
                }
                let mut base_pruned = false;
                if deals_left == 0 {
                    let (kept, pruned, root_lost, bp) =
                        crate::endgame::prune_fast_candidates(obs, cands, play_now.as_deref(), 20_000);
                    stats.pruned_lost = pruned as u32;
                    if root_lost {
                        stats.elapsed_us = started.elapsed().as_micros() as u64;
                        return None;
                    }
                    cands = kept;
                    base_pruned = bp;
                    if base_pruned {
                        play_now = None;
                        self.tempo = Tempo::default();
                    }
                }
                let continuing = !base_pruned && !planned.is_empty() && bytes_to_moves(&cands[0]) == planned;
                stats.candidates = cands.len() as u32;
                if !continuing && cands.len() > 1 {
                    if let Some(best_idx) = rk.rank_candidates(sc, &obs.s, deals_left, obs.suits, &cands, self.adv_margin) {
                        stats.changed = 1;
                        self.tempo = Tempo::default();
                        let moves = bytes_to_moves(&cands[best_idx]);
                        stats.work = self.tempo.work;
                        return self.commit_full_line(obs, &moves, false, stats, started);
                    }
                }
                let chosen = play_now.as_deref().unwrap_or(&cands[0]);
                let moves = bytes_to_moves(chosen);
                stats.work = self.tempo.work;
                return self.commit_full_line(obs, &moves, false, stats, started);
            }
        }

        // Sound online endgame pruning + deep rescue for 1-suit and 2-suit games (suits == 4 branch untouched).
        if obs.suits != 4 && deals_left == 0 && self.idle < 12 && cap_us >= 20_000 {
            if crate::endgame::is_provably_lost(obs, 20_000).0 {
                stats.pruned_lost = 1;
                stats.elapsed_us = started.elapsed().as_micros() as u64;
                return None;
            }
            let (cands, play_now) = self.search.extract_candidates(
                &obs.s,
                deals_left,
                &self.visited,
                &mut self.tempo,
                cfg,
                &unseen,
                3,
                2,
                5,
                1,
                false,
                false,
                8,
            );
            if !cands.is_empty() {
                let (kept, pruned, root_lost, base_pruned) =
                    crate::endgame::prune_fast_candidates(obs, cands, play_now.as_deref(), 20_000);
                stats.pruned_lost = pruned as u32;
                if root_lost {
                    stats.elapsed_us = started.elapsed().as_micros() as u64;
                    return None;
                }
                if base_pruned {
                    self.tempo = Tempo::default();
                    let moves = bytes_to_moves(&kept[0]);
                    stats.work = self.tempo.work;
                    return self.commit_full_line(obs, &moves, false, stats, started);
                }
                let chosen = play_now.as_deref().unwrap_or(&kept[0]);
                let moves = bytes_to_moves(chosen);
                stats.work = self.tempo.work;
                return self.commit_full_line(obs, &moves, false, stats, started);
            }
            if let Some(line) = self.search.rescue_line(&obs.s, deals_left, &self.visited, &mut self.tempo, obs.suits, false) {
                let moves = bytes_to_moves(&line);
                stats.work = self.tempo.work;
                return self.commit_full_line(obs, &moves, false, stats, started);
            }
            stats.work = self.tempo.work;
            stats.elapsed_us = started.elapsed().as_micros() as u64;
            return None;
        }

        // Pure fast search (with online `lost_for_all` check when stock_n == 0).
        if deals_left == 0 && crate::endgame::is_provably_lost(obs, 20_000).0 {
            stats.pruned_lost = 1;
            stats.elapsed_us = started.elapsed().as_micros() as u64;
            return None;
        }
        let d = self.search.choose(&obs.s, deals_left, &self.visited, &mut self.tempo, cfg, || unseen);
        let d = match d {
            Decision::Stuck if obs.suits != 4 && self.idle < 12 => {
                match self.search.rescue_line(&obs.s, deals_left, &self.visited, &mut self.tempo, obs.suits, false) {
                    Some(line) => Decision::Line(line),
                    None => Decision::Stuck,
                }
            }
            Decision::Deal if obs.suits != 4 && cfg.rescue_deal && deals_left > 0 && obs.total_hidden() > 0 && self.idle < 12 => {
                match self.search.rescue_line(&obs.s, deals_left, &self.visited, &mut self.tempo, obs.suits, true) {
                    Some(line) => Decision::Line(line),
                    None => Decision::Deal,
                }
            }
            other => other,
        };
        stats.work = self.tempo.work;
        let moves = match d {
            Decision::Deal => vec![Move::Deal],
            Decision::Line(bytes) => bytes_to_moves(&bytes),
            Decision::Stuck => {
                stats.elapsed_us = started.elapsed().as_micros() as u64;
                return None;
            }
        };
        self.commit_full_line(obs, &moves, false, stats, started)
    }

    fn commit_full_line(
        &mut self,
        obs: &PublicObs,
        moves: &[Move],
        stop_at_reveal: bool,
        stats: &mut StepStats,
        started: Instant,
    ) -> Option<Move> {
        if moves.is_empty() {
            stats.elapsed_us = started.elapsed().as_micros() as u64;
            return None;
        }
        let mut pred = obs.s;
        let pred_stock = obs.stock_n;
        let mut pending: Vec<([u8; SIZE], Move)> = Vec::with_capacity(moves.len());
        for &mv in moves {
            match mv {
                Move::Deal => {
                    if pred_stock < NUM_COLS || (0..NUM_COLS).any(|c| pred[LEN + c] as usize >= MAXC || pred[LEN + c] == 0) {
                        break;
                    }
                    pending.push((pred, mv));
                    break;
                }
                Move::Move { from, to, count } => {
                    if pred[LEN + to] as usize + count > MAXC {
                        break;
                    }
                    let snap = pred;
                    let before_hidden: usize = (0..NUM_COLS).map(|c| pred[DOWN + c] as usize).sum();
                    let before_done = pred[DONE];
                    let flipped = apply_move(&mut pred, from, to, count, Some(BLANK));
                    pending.push((snap, mv));
                    let after_hidden: usize = (0..NUM_COLS).map(|c| pred[DOWN + c] as usize).sum();
                    if stop_at_reveal && (flipped || after_hidden != before_hidden || pred[DONE] != before_done) {
                        break;
                    }
                }
            }
        }
        if pending.is_empty() {
            stats.elapsed_us = started.elapsed().as_micros() as u64;
            return None;
        }
        pending.reverse();
        let (_, first_move) = pending.pop().unwrap();
        self.tail = pending;
        stats.elapsed_us = started.elapsed().as_micros() as u64;
        Some(first_move)
    }
}
