//! Multi-threaded Common Random Numbers (CRN) sequential-elimination multi-world
//! planner (`strong-max`), using multi-slot systematic stratified determinization,
//! TTTS contender focus, and optional independent-world audit verification.

use crate::endgame::{prune_lost_candidates, solver_verdict_after_cand};
use crate::game::NUM_COLS;
use crate::net::{compute_done_per_suit, NetScratch, NetWeights};
use crate::player::EngineFlags;
use crate::ranker::{RankerScratch, RankerWeights};
use crate::search::{apply_move, masked_key, Keys, Search, StageConfig, Tempo};
use crate::state::{PublicObs, BLANK, DONE, DOWN, LEN, MAXC, SIZE};
use std::sync::Arc;
use std::time::Instant;

#[derive(Default, Clone, Copy, Debug)]
pub struct WorldsStats {
    pub choices: u32,
    pub worlds: u32,
    pub rollouts: u64,
    pub net_evals: u64,
    pub policy_scored: u32,
    pub chosen: u32,
    pub pruned_lost: u32,
    pub audit_gain: f64,
    pub audit_win_gain: f64,
}

#[derive(Clone, Copy)]
pub struct WorldsParams {
    pub first_worlds: usize,
    pub batch_worlds: usize,
    pub z_drop: f64,
    pub z_keep: f64,
    pub z_early_win: f64,
    pub max_eval_cands: usize,
}

impl WorldsParams {
    pub fn for_suits(suits: u8) -> WorldsParams {
        match suits {
            1 => WorldsParams {
                first_worlds: 8,
                batch_worlds: 8,
                z_drop: 1.8,
                z_keep: 0.9,
                z_early_win: 2.0,
                max_eval_cands: 5,
            },
            _ => WorldsParams {
                first_worlds: 16,
                batch_worlds: 8,
                z_drop: 2.0,
                z_keep: 1.0,
                z_early_win: 2.3,
                max_eval_cands: 5,
            },
        }
    }
}

/// Persistent thread-local scratch buffers to eliminate per-batch heap allocation.
pub struct WorkerScratch {
    pub search: Search,
    pub net_sc: Option<NetScratch>,
    pub bag: Vec<u8>,
}

impl WorkerScratch {
    pub fn new(net: &NetWeights) -> Self {
        Self {
            search: Search::default(),
            net_sc: Some(NetScratch::new(net)),
            bag: Vec::with_capacity(104),
        }
    }

    pub fn new_opt(net: Option<&NetWeights>) -> Self {
        Self {
            search: Search::default(),
            net_sc: net.map(NetScratch::new),
            bag: Vec::with_capacity(104),
        }
    }
}

#[inline]
fn total_hidden_arr(s: &[u8; SIZE]) -> usize {
    s[DOWN..DOWN + NUM_COLS].iter().map(|&d| d as usize).sum()
}

#[inline]
fn stock_left_arr(s: &[u8; SIZE]) -> usize {
    104 - 13 * s[DONE] as usize - s[LEN..LEN + NUM_COLS].iter().map(|&n| n as usize).sum::<usize>()
}

/// Returns up to 4 distinct `(col, row)` slots corresponding to the first face-down card
/// flipped by each candidate in `cands`.
fn flipped_slots(obs: &PublicObs, cands: &[Vec<u8>]) -> Vec<(usize, usize)> {
    let mut slots = Vec::with_capacity(4);
    for cand in cands {
        if cand.as_slice() == [255, 255, 255] {
            continue;
        }
        let mut s = obs.s;
        for mv in cand.chunks_exact(3) {
            if mv[0] == 255 {
                break;
            }
            let (from, to, count) = (mv[0] as usize, mv[1] as usize, mv[2] as usize);
            if s[LEN + to] as usize + count > MAXC {
                break;
            }
            if apply_move(&mut s, from, to, count, Some(BLANK)) {
                if let Some(col) = (0..NUM_COLS).find(|&c| s[DOWN + c] < obs.s[DOWN + c]) {
                    let slot = (col, obs.s[DOWN + col] as usize - 1);
                    if !slots.contains(&slot) {
                        slots.push(slot);
                        if slots.len() >= 4 {
                            return slots;
                        }
                    }
                    break;
                }
            }
        }
    }
    slots
}

/// Apply candidate bytes in a determinized world `s` + `stock`.
/// Returns `Some(remaining_stock)` or `None` if column overflows `MAXC`.
pub fn apply_cand_world(s: &mut [u8; SIZE], stock: &[u8], mut left: usize, cand: &[u8]) -> Option<usize> {
    for mv in cand.chunks_exact(3) {
        if mv[0] == 255 {
            if left < NUM_COLS || (0..NUM_COLS).any(|c| s[LEN + c] as usize >= MAXC) {
                return None;
            }
            for c in 0..NUM_COLS {
                left -= 1;
                s[c * MAXC + s[LEN + c] as usize] = stock[left];
                s[LEN + c] += 1;
            }
            for c in 0..NUM_COLS {
                crate::search::remove_if_complete(s, c, None);
            }
        } else {
            if s[LEN + mv[1] as usize] as usize + mv[2] as usize > MAXC {
                return None;
            }
            apply_move(s, mv[0] as usize, mv[1] as usize, mv[2] as usize, None);
        }
    }
    Some(left)
}

#[allow(clippy::too_many_arguments)]
fn played_on(
    search: &mut Search,
    net: Option<&NetWeights>,
    net_sc: Option<&mut NetScratch>,
    roll_cfg: &[StageConfig; 6],
    s: &mut [u8; SIZE],
    stock: &[u8],
    mut left: usize,
    mut shown: usize,
    stop: usize,
    suits: u8,
    net_evals: &mut u64,
) -> f64 {
    if stop == 0 || net.is_none() || net_sc.is_none() {
        search.play_on(s, &stock[..left], left, roll_cfg, None, false, false);
        return (s[DONE] == 8) as u8 as f64;
    }
    let net = net.unwrap();
    let nsc = net_sc.unwrap();
    loop {
        if s[DONE] == 8 {
            return 1.0;
        }
        if shown >= stop {
            *net_evals += 1;
            if net.is_spv4() {
                let done = compute_done_per_suit(s, &stock[..left], suits);
                return net.win_prob_state_with_done(nsc, search, s, &done, left, suits);
            }
            return net.win_prob_state(nsc, search, s, left / NUM_COLS, suits);
        }
        let down = total_hidden_arr(s);
        search.play_on(s, &stock[..left], left, roll_cfg, None, true, false);
        let now = stock_left_arr(s);
        if now == left && total_hidden_arr(s) == down {
            return (s[DONE] == 8) as u8 as f64;
        }
        shown += 1;
        left = now;
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_single_world(
    obs: &PublicObs,
    cand: &[u8],
    base_seed: u64,
    world_idx: usize,
    block_size: usize,
    primary_slots: &[(usize, usize)],
    stop: usize,
    solve_endgame_budget: u64,
    roll_cfg: &[StageConfig; 6],
    net: Option<&NetWeights>,
    ws: &mut WorkerScratch,
    net_evals: &mut u64,
) -> f32 {
    let (mut t, stock_arr) =
        obs.determinize_stratified_multi(base_seed, world_idx, block_size, primary_slots, &mut ws.bag);
    let st = &stock_arr[..obs.stock_n];

    let mut solver_score: Option<f64> = None;
    if solve_endgame_budget > 0 && obs.stock_n == 0 {
        if let Some(won) = solver_verdict_after_cand(&t, &obs.done, obs.suits, cand, solve_endgame_budget) {
            if !won {
                return 0.0;
            }
            solver_score = Some(1.0);
        }
    }

    let Some(left) = apply_cand_world(&mut t, st, st.len(), cand) else {
        return 0.0;
    };
    let revealed = (total_hidden_arr(&t) + left < obs.total_hidden() + obs.stock_n) as usize;
    let rollout_v = played_on(
        &mut ws.search,
        net,
        ws.net_sc.as_mut(),
        roll_cfg,
        &mut t,
        st,
        left,
        revealed,
        stop,
        obs.suits,
        net_evals,
    );
    let v = match solver_score {
        Some(sv) => 0.5 * sv + 0.5 * rollout_v,
        None => rollout_v,
    };
    v as f32
}

#[allow(clippy::too_many_arguments)]
fn run_world_tasks(
    obs: &PublicObs,
    cands: &[Vec<u8>],
    tasks: &[(usize, usize)],
    base_seed: u64,
    block_size: usize,
    slots: &[(usize, usize)],
    stop: usize,
    solve_endgame_budget: u64,
    roll_cfg: &[StageConfig; 6],
    net: Option<&Arc<NetWeights>>,
    worker_pool: &mut [WorkerScratch],
    workers: usize,
) -> (Vec<f32>, u64) {
    let mut results = vec![0.0f32; tasks.len()];
    if tasks.is_empty() {
        return (results, 0);
    }
    let actual_workers = workers.min(tasks.len()).min(worker_pool.len().max(1));
    if actual_workers <= 1 {
        let mut local_fallback;
        let ws = if let Some(first) = worker_pool.first_mut() {
            first
        } else {
            local_fallback = WorkerScratch::new_opt(net.map(|n| n.as_ref()));
            &mut local_fallback
        };
        let mut evals = 0u64;
        for (idx, &(c, w)) in tasks.iter().enumerate() {
            results[idx] = eval_single_world(
                obs,
                &cands[c],
                base_seed,
                w,
                block_size,
                slots,
                stop,
                solve_endgame_budget,
                roll_cfg,
                net.map(|n| n.as_ref()),
                ws,
                &mut evals,
            );
        }
        return (results, evals);
    }
    let chunk_size = tasks.len().div_ceil(actual_workers);
    let mut net_counts = vec![0u64; actual_workers];
    std::thread::scope(|scope| {
        let mut res_chunks = results.chunks_mut(chunk_size);
        let mut net_slices = net_counts.chunks_mut(1);
        let mut ws_iter = worker_pool[..actual_workers].iter_mut();
        for task_chunk in tasks.chunks(chunk_size) {
            let out_slice = res_chunks.next().unwrap();
            let net_cnt = &mut net_slices.next().unwrap()[0];
            let ws = ws_iter.next().unwrap();
            let net_ref = net.cloned();
            scope.spawn(move || {
                let mut evals = 0u64;
                for (i, &(c, w)) in task_chunk.iter().enumerate() {
                    out_slice[i] = eval_single_world(
                        obs,
                        &cands[c],
                        base_seed,
                        w,
                        block_size,
                        slots,
                        stop,
                        solve_endgame_budget,
                        roll_cfg,
                        net_ref.as_deref(),
                        ws,
                        &mut evals,
                    );
                }
                *net_cnt = evals;
            });
        }
    });
    (results, net_counts.iter().sum())
}

// TTTS can skip several batches for a candidate before sampling it again.
// Store each score in its actual world slot, leaving skipped slots empty.
struct WorldScores {
    by_world: Vec<Option<f32>>,
    sum: f64,
    count: usize,
}

impl WorldScores {
    fn new(max_worlds: usize) -> Self {
        Self { by_world: vec![None; max_worlds], sum: 0.0, count: 0 }
    }

    fn record(&mut self, world: usize, value: f32) {
        debug_assert!(self.by_world[world].is_none());
        self.by_world[world] = Some(value);
        self.sum += value as f64;
        self.count += 1;
    }

    fn mean(&self) -> f64 {
        debug_assert!(self.count > 0);
        self.sum / self.count as f64
    }

    fn all_won(&self) -> bool {
        self.count > 0 && self.by_world.iter().flatten().all(|&v| v >= 0.999)
    }
}

/// (shared world count, paired mean difference, standard error).
fn ahead(a: &WorldScores, b: &WorldScores) -> (usize, f64, f64) {
    let diffs = a.by_world.iter().zip(&b.by_world).filter_map(|(&x, &y)| {
        Some(x? as f64 - y? as f64)
    });
    let n = diffs.clone().count();
    let mean = diffs.clone().sum::<f64>() / n.max(1) as f64;
    if n < 2 {
        return (n, mean, f64::INFINITY);
    }
    let var = diffs.map(|d| (d - mean) * (d - mean)).sum::<f64>() / (n - 1) as f64;
    (n, mean, (var / n as f64).sqrt())
}

fn standings(vals: &[WorldScores], alive: &[usize], z_drop: f64, keep_zero: bool) -> (usize, Vec<usize>) {
    let mut best = alive[0];
    let mut most = vals[best].mean();
    for &c in &alive[1..] {
        let m = vals[c].mean();
        if m > most {
            best = c;
            most = m;
        }
    }
    let dropped = alive
        .iter()
        .copied()
        .filter(|&c| {
            !(c == 0 && keep_zero)
                && c != best
                && {
                    let (n, d, se) = ahead(&vals[best], &vals[c]);
                    // The raw leader may trail on the shared subset. Collapse
                    // exact ties only when both candidates saw identical worlds.
                    let tied = se == 0.0 && d == 0.0 && n == vals[c].count && n == vals[best].count;
                    tied || d > z_drop * se
                }
        })
        .collect();
    (best, dropped)
}

/// Pre-screen candidates using `SPV4` Policy Prior while unconditionally keeping
/// index 0, index 1 (if present), and explicit `Deal ([255,255,255])`.
fn prescreen_with_spv4_policy(
    obs: &PublicObs,
    cands: Vec<Vec<u8>>,
    net: &NetWeights,
    ws: Option<&mut WorkerScratch>,
    keep_k: usize,
    stats: &mut WorldsStats,
) -> Vec<Vec<u8>> {
    if cands.len() <= keep_k || !net.has_policy_head() {
        return cands;
    }
    let mut fallback_net_sc;
    let mut fallback_search = Search::default();
    let (search, nsc) = match ws {
        Some(w) if w.net_sc.is_some() => (&mut w.search, w.net_sc.as_mut().unwrap()),
        _ => {
            fallback_net_sc = NetScratch::new(net);
            (&mut fallback_search, &mut fallback_net_sc)
        }
    };
    let logits = net.score_candidates_v4(nsc, search, obs, &cands);
    stats.policy_scored = logits.len() as u32;

    let mut chosen = Vec::with_capacity(keep_k);
    let mut used = vec![false; cands.len()];
    // Always preserve cand 0, cand 1 (when present), and explicit Deal.
    for idx in 0..cands.len() {
        if idx == 0 || idx == 1 || cands[idx].as_slice() == [255, 255, 255] {
            if chosen.len() < keep_k && !used[idx] {
                used[idx] = true;
                chosen.push(cands[idx].clone());
            }
        }
    }
    let mut rest: Vec<(f32, usize)> = (0..cands.len())
        .filter(|&i| !used[i])
        .map(|i| (logits[i], i))
        .collect();
    rest.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, i) in rest {
        if chosen.len() >= keep_k {
            break;
        }
        chosen.push(cands[i].clone());
    }
    chosen
}

/// Choose the strongest line from public observation `obs` using strictly paired CRN
/// sequential elimination with multi-slot systematic stratified determinization.
#[allow(clippy::too_many_arguments)]
pub fn choose_multiworld(
    obs: &PublicObs,
    visited: &Keys,
    tempo: &mut Tempo,
    fast_stages: &[StageConfig; 6],
    roll_cfg: &[StageConfig; 6],
    net: Option<&Arc<NetWeights>>,
    _ranker: Option<&Arc<RankerWeights>>,
    search: &mut Search,
    _ranker_sc: &mut RankerScratch,
    worker_pool: &mut [WorkerScratch],
    target_us: u64,
    threads: usize,
    audit_worlds: usize,
    z_keep_override: Option<f64>,
    stop_override: Option<usize>,
    flags: EngineFlags,
) -> (Option<Vec<u8>>, Option<Vec<u8>>, WorldsStats) {
    let start = Instant::now();
    let deals_left = obs.stock_n / NUM_COLS;
    let mut stats = WorldsStats::default();
    let params = WorldsParams::for_suits(obs.suits);
    let z_keep = z_keep_override.unwrap_or(params.z_keep);

    let mut cands = if let Some(policy) = net.filter(|n| flags.use_spv4_policy && n.has_policy_head()) {
        let raw = search.extract_stretch_candidates_v2(obs, visited, fast_stages, 6, 2, true, 16);
        prescreen_with_spv4_policy(obs, raw, policy, worker_pool.first_mut(), 6, &mut stats)
    } else if flags.expanded_cands {
        search.extract_stretch_candidates_v2(obs, visited, fast_stages, 5, 2, true, 8)
    } else {
        search.extract_stretch_candidates(obs, visited, fast_stages, 3, 2, true, params.max_eval_cands)
    };
    if cands.is_empty() {
        return (None, None, stats);
    }

    // Online `lost_for_all` pruning when stock is empty.
    let mut base_pruned = false;
    if deals_left == 0 {
        let (kept, pruned, all_lost, bp) = prune_lost_candidates(obs, cands, 30_000);
        stats.pruned_lost = pruned as u32;
        if all_lost {
            return (None, None, stats);
        }
        cands = kept;
        base_pruned = bp;
        if base_pruned {
            *tempo = Tempo::default();
        }
    }

    stats.choices = cands.len() as u32;
    if cands.len() <= 1 || target_us < 10_000 {
        return (Some(cands[0].clone()), None, stats);
    }

    let default_stop = if obs.suits == 1 || net.is_none() {
        0
    } else if deals_left == 0 && obs.total_hidden() <= 8 {
        0
    } else {
        8
    };
    let stop = stop_override.unwrap_or(default_stop);
    let max_worlds = if obs.suits == 1 {
        64
    } else {
        match deals_left {
            0 => 96,
            1..=2 => 80,
            _ => 64,
        }
    };
    let slots = flipped_slots(obs, &cands);
    let root_hash = masked_key(&obs.s);
    let base_seed = root_hash ^ 0x5EED_CAFE_BABE_1234u64;
    let block_size = if flags.block_size >= 16 && params.first_worlds >= 16 { 16 } else { 8 };
    let solve_endgame_budget =
        if flags.legacy_solver_blend && deals_left == 0 && obs.total_hidden() <= 6 && target_us >= 200_000 {
            35_000
        } else {
            0
        };

    let n_cands = cands.len();
    let mut vals: Vec<_> = (0..n_cands).map(|_| WorldScores::new(max_worlds)).collect();
    let mut alive: Vec<usize> = (0..n_cands).collect();
    let mut best = 0usize;
    let mut done = 0usize;
    let mut upto = params.first_worlds.min(max_worlds);
    let workers = threads.clamp(1, worker_pool.len().max(1));

    loop {
        if done > 0 && start.elapsed().as_micros() as u64 >= target_us {
            break;
        }
        let active: Vec<usize> = if flags.ttts && done >= params.first_worlds && alive.len() > 2 {
            // Top-Two Challenger focus (+ cand 0 anchor when still alive) using strict paired CRN indices.
            let mut ranked: Vec<(f64, usize)> = alive
                .iter()
                .map(|&c| (vals[c].mean(), c))
                .collect();
            ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut foc = Vec::with_capacity(3);
            foc.push(ranked[0].1);
            if ranked.len() > 1 {
                foc.push(ranked[1].1);
            }
            if !base_pruned && alive.contains(&0) && !foc.contains(&0) {
                foc.push(0);
            }
            foc
        } else {
            alive.clone()
        };

        let batch_worlds = upto - done;
        let tasks: Vec<(usize, usize)> = active
            .iter()
            .flat_map(|&c| (done..upto).map(move |w| (c, w)))
            .collect();
        let (results, evals) = run_world_tasks(
            obs,
            &cands,
            &tasks,
            base_seed,
            block_size,
            &slots,
            stop,
            solve_endgame_budget,
            roll_cfg,
            net,
            worker_pool,
            workers,
        );
        stats.net_evals += evals;
        for (&(c, w), &val) in tasks.iter().zip(results.iter()) {
            vals[c].record(w, val);
        }
        stats.rollouts += tasks.len() as u64;
        stats.worlds += batch_worlds as u32;
        done = upto;

        let (b, dropped) = standings(&vals, &alive, params.z_drop, !base_pruned);
        best = b;
        alive.retain(|c| !dropped.contains(c));
        if alive.len() == 1 || done >= max_worlds {
            break;
        }
        if obs.suits == 1 && !base_pruned && done >= 8 && best == 0 && vals[0].all_won() {
            break;
        }
        if obs.suits == 2 && !base_pruned && done >= 16 && best == 0 && vals[0].all_won() {
            break;
        }
        let early_min = if obs.suits == 1 { 16 } else { 24 };
        if done >= early_min {
            let keep_z = if best == 0 { 1.6 } else { params.z_early_win };
            let clear_leader = alive.iter().all(|&c| {
                if c == best {
                    true
                } else {
                    let (_, d, se) = ahead(&vals[best], &vals[c]);
                    se > 0.0 && d > keep_z * se
                }
            });
            if clear_leader {
                break;
            }
        }
        upto = (done + params.batch_worlds).min(max_worlds);
    }

    if !base_pruned && best != 0 && alive.contains(&0) {
        let (m, d, se) = ahead(&vals[best], &vals[0]);
        if flags.fix_budget_starvation {
            let min_done = if obs.suits == 1 { 8 } else { 16 };
            let eff_z = if let Some(z) = z_keep_override {
                z
            } else if obs.suits == 1 {
                let frac = ((m.saturating_sub(8)) as f64 / 16.0).clamp(0.0, 1.0);
                1.10 - 0.25 * frac
            } else {
                let frac = ((m.saturating_sub(16)) as f64 / 16.0).clamp(0.0, 1.0);
                1.50 - 0.40 * frac
            };
            if m < min_done || d <= eff_z * se {
                best = 0;
            }
        } else if m < 24 || d <= z_keep * se {
            best = 0;
        }
    }

    if audit_worlds > 0 && best != 0 && !base_pruned {
        let pair = [cands[0].clone(), cands[best].clone()];
        let audit_tasks: Vec<(usize, usize)> = (0..audit_worlds).flat_map(|w| [(0usize, w), (1usize, w)]).collect();
        let audit_seed = base_seed ^ 0xA0D1_7000_0000_0001u64;
        let (win_res, _) = run_world_tasks(
            obs,
            &pair,
            &audit_tasks,
            audit_seed,
            block_size,
            &slots,
            0,
            0,
            fast_stages,
            net,
            worker_pool,
            workers,
        );
        let mut win_sum = 0.0f64;
        for chunk in win_res.chunks_exact(2) {
            win_sum += chunk[1] as f64 - chunk[0] as f64;
        }
        stats.audit_win_gain = win_sum / audit_worlds as f64;

        let (net_res, _) = run_world_tasks(
            obs,
            &pair,
            &audit_tasks,
            audit_seed,
            block_size,
            &slots,
            stop,
            0,
            roll_cfg,
            net,
            worker_pool,
            workers,
        );
        let mut net_sum = 0.0f64;
        for chunk in net_res.chunks_exact(2) {
            net_sum += chunk[1] as f64 - chunk[0] as f64;
        }
        stats.audit_gain = net_sum / audit_worlds as f64;
    }

    stats.chosen = best as u32;
    *tempo = Tempo::default();
    (Some(cands[best].clone()), None, stats)
}

/// Evaluate a list of candidates with `n_worlds` strictly paired CRN rollouts for offline `Q_mw` training labels.
#[allow(clippy::too_many_arguments)]
pub fn eval_candidates_crn_q(
    obs: &PublicObs,
    cands: &[Vec<u8>],
    n_worlds: usize,
    stop: usize,
    roll_cfg: &[StageConfig; 6],
    net: Option<&Arc<NetWeights>>,
    worker_pool: &mut [WorkerScratch],
    threads: usize,
) -> Vec<f32> {
    if cands.is_empty() || n_worlds == 0 {
        return vec![0.0; cands.len()];
    }
    let slots = flipped_slots(obs, cands);
    let base_seed = masked_key(&obs.s) ^ 0x5EED_CAFE_BABE_1234u64;
    let block_size = if n_worlds >= 16 { 16 } else { 8 };
    let tasks: Vec<(usize, usize)> = (0..cands.len())
        .flat_map(|c| (0..n_worlds).map(move |w| (c, w)))
        .collect();
    let workers = threads.clamp(1, worker_pool.len().max(1));
    let (res, _) = run_world_tasks(
        obs,
        cands,
        &tasks,
        base_seed,
        block_size,
        &slots,
        stop,
        0,
        roll_cfg,
        net,
        worker_pool,
        workers,
    );
    let mut sums = vec![0.0f64; cands.len()];
    for (&(c, _), &v) in tasks.iter().zip(res.iter()) {
        sums[c] += v as f64;
    }
    sums.into_iter().map(|s| (s / n_worlds as f64) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crn_pairs_only_shared_worlds_after_a_skipped_batch() {
        let mut a = WorldScores::new(32);
        let mut b = WorldScores::new(32);
        for w in 0..32 {
            a.record(w, if w < 24 { 0.25 } else { 1.0 });
            if !(16..24).contains(&w) {
                b.record(w, if w < 16 { 0.25 } else { 0.5 });
            }
        }
        let (n, d, se) = ahead(&a, &b);
        assert_eq!(n, 24);
        assert!((d - 1.0 / 6.0).abs() < 1e-12);
        assert!((se - (1.0f64 / (18.0 * 23.0)).sqrt()).abs() < 1e-12);
        assert_eq!(ahead(&b, &a), (n, -d, se));
    }

    #[test]
    fn a_higher_raw_mean_cannot_eliminate_a_better_paired_candidate() {
        let mut a = WorldScores::new(4);
        let mut b = WorldScores::new(4);
        for w in 0..4 {
            a.record(w, if w < 2 { 0.0 } else { 1.0 });
            if w < 2 { b.record(w, 0.25); }
        }
        assert_eq!(ahead(&a, &b), (2, -0.25, 0.0));
        assert_eq!(standings(&[a, b], &[0, 1], 2.0, false), (0, vec![]));
    }
}
