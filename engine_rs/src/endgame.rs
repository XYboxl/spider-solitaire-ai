//! Exact open-endgame solver takeover, pure public card-counting deduction,
//! and sound online `lost_for_all` pruning.

use crate::certify::lost_for_all_public;
use crate::game::{Card, Game, Move, NUM_COLS};
use crate::search::{apply_move, StageConfig};
use crate::solver::{Config as SolverConfig, Solver, Verdict, MAXC as SOLVER_MAXC};
use crate::state::{bytes_to_moves, moves_to_bytes, PublicObs, BLANK, DONE, DOWN, LEN, MAXC, SIZE};

#[derive(Debug)]
pub enum OpenEndgameResult {
    NotOpen,
    Solved(Vec<u8>),
    ProvablyLost,
    Unknown,
}

/// Checks if the masked public board is provably lost for ALL unseen card assignments.
/// Only proves loss when `stock_n == 0`. Never peeks at hidden cards.
pub fn is_provably_lost(obs: &PublicObs, work_cap: u64) -> (bool, u64) {
    if obs.stock_n > 0 {
        return (false, 0);
    }
    let unseen = obs.unseen_counts();
    let cols: [&[u8]; NUM_COLS] = std::array::from_fn(|c| &obs.s[c * MAXC..c * MAXC + obs.s[LEN + c] as usize]);
    let down: [usize; NUM_COLS] = std::array::from_fn(|c| obs.s[DOWN + c] as usize);
    lost_for_all_public(cols, down, &unseen, work_cap)
}

/// Pure public-information card-counting deduction:
/// When `stock_n == 0` and either `total_hidden == 0` OR all remaining unseen cards
/// share a single identical card identity, the full board is 100% uniquely known.
pub fn exact_unseen_deduction(obs: &PublicObs) -> Option<Game> {
    if obs.stock_n > 0 {
        return None;
    }
    let hidden = obs.total_hidden();
    if hidden == 0 {
        return Some(obs.to_game_masked());
    }
    let unseen = obs.unseen_counts();
    let mut distinct = 0usize;
    let mut only_card = 0u8;
    for (card, &cnt) in unseen.iter().enumerate() {
        if cnt > 0 {
            distinct += 1;
            only_card = card as u8;
            if distinct > 1 {
                return None;
            }
        }
    }
    let mut g = obs.to_game_masked();
    if distinct == 1 {
        for c in 0..NUM_COLS {
            for i in 0..g.face_down[c] {
                g.columns[c][i] = Card(only_card);
            }
        }
    }
    Some(g)
}

/// Attempts exact combinatorial solving when `stock_n == 0` and hidden cards are
/// either 0 or uniquely determined by public card counting.
pub fn try_solve_open_endgame(obs: &PublicObs, work_cap: u64) -> OpenEndgameResult {
    let Some(g) = exact_unseen_deduction(obs) else {
        return OpenEndgameResult::NotOpen;
    };
    if g.is_won() {
        return OpenEndgameResult::Solved(Vec::new());
    }
    if g.columns.iter().any(|c| c.len() > SOLVER_MAXC) {
        return OpenEndgameResult::Unknown;
    }
    let res = Solver::with_config(&g, work_cap, SolverConfig::default()).solve(&g);
    match res.verdict {
        Verdict::Solvable => {
            let bytes = moves_to_bytes(&obs.s, &res.line);
            if verify_full_win(&g, &res.line) {
                OpenEndgameResult::Solved(bytes)
            } else {
                OpenEndgameResult::Unknown
            }
        }
        Verdict::Unsolvable => OpenEndgameResult::ProvablyLost,
        Verdict::Unknown => OpenEndgameResult::Unknown,
    }
}

fn verify_full_win(start: &Game, moves: &[Move]) -> bool {
    let mut g = start.clone();
    for &mv in moves {
        if g.apply(mv).is_err() {
            return false;
        }
    }
    g.is_won()
}

/// Sound check: returns `true` ONLY if applying candidate `cand` (when `stock_n == 0`)
/// produces a state provably lost for ALL possible revealed and hidden cards.
pub fn is_candidate_provably_lost(obs: &PublicObs, cand: &[u8], work_cap: u64) -> bool {
    if obs.stock_n > 0 || cand.is_empty() || cand == [255, 255, 255] {
        return false;
    }
    let mut s = obs.s;
    for mv in cand.chunks_exact(3) {
        if mv[0] == 255 {
            return false;
        }
        let (from, to, count) = (mv[0] as usize, mv[1] as usize, mv[2] as usize);
        if s[LEN + to] as usize + count > MAXC {
            return false;
        }
        apply_move(&mut s, from, to, count, Some(BLANK));
    }
    if s[DONE] >= 8 {
        return false;
    }

    // Locate any face-up BLANK (newly flipped unknown card).
    let mut face_up_blanks = Vec::new();
    for c in 0..NUM_COLS {
        let n = s[LEN + c] as usize;
        let d = s[DOWN + c] as usize;
        for i in d..n {
            if s[c * MAXC + i] == BLANK {
                face_up_blanks.push((c, c * MAXC + i));
            }
        }
    }

    let unseen = obs.unseen_counts();
    if face_up_blanks.is_empty() {
        let cols: [&[u8]; NUM_COLS] = std::array::from_fn(|c| &s[c * MAXC..c * MAXC + s[LEN + c] as usize]);
        let down: [usize; NUM_COLS] = std::array::from_fn(|c| s[DOWN + c] as usize);
        return lost_for_all_public(cols, down, &unseen, work_cap).0;
    }

    if face_up_blanks.len() == 1 {
        let (_, pos) = face_up_blanks[0];
        let mut distinct = 0usize;
        for &cnt in &unseen {
            if cnt > 0 {
                distinct += 1;
            }
        }
        let max_distinct = if obs.suits == 2 { 26 } else { 16 };
        if distinct == 0 || distinct > max_distinct {
            return false;
        }
        let per_card_cap = (work_cap / distinct as u64).max(1_000);
        for (card, &cnt) in unseen.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            s[pos] = card as u8;
            let mut rem = unseen;
            rem[card] -= 1;
            let cols: [&[u8]; NUM_COLS] = std::array::from_fn(|c| &s[c * MAXC..c * MAXC + s[LEN + c] as usize]);
            let down: [usize; NUM_COLS] = std::array::from_fn(|c| s[DOWN + c] as usize);
            if !lost_for_all_public(cols, down, &rem, per_card_cap).0 {
                return false;
            }
        }
        return true;
    }

    false
}

/// Evaluates whether `cand` in a determinized world `world_s` (stock empty) is solvable
/// by the exact combinatorial solver within `solve_budget` work.
/// Returns `Some(true)` = Solvable, `Some(false)` = Unsolvable, `None` = Unknown.
pub fn solver_verdict_after_cand(world_s: &[u8; SIZE], done: &[u8; 4], suits: u8, cand: &[u8], solve_budget: u64) -> Option<bool> {
    if cand == [255, 255, 255] {
        return None;
    }
    let mut g = Game::new(suits, 0);
    g.stock.clear();
    g.completed.clear();
    for (suit, &cnt) in done.iter().enumerate() {
        for _ in 0..cnt {
            g.completed.push(suit as u8);
        }
    }
    for c in 0..NUM_COLS {
        let n = world_s[LEN + c] as usize;
        let d = world_s[DOWN + c] as usize;
        g.face_down[c] = d;
        g.columns[c] = (0..n).map(|i| Card(world_s[c * MAXC + i])).collect();
    }
    for mv in bytes_to_moves(cand) {
        if g.apply(mv).is_err() {
            return Some(false);
        }
    }
    if g.is_won() {
        return Some(true);
    }
    if g.columns.iter().any(|c| c.len() > SOLVER_MAXC) {
        return None;
    }
    match Solver::with_config(&g, solve_budget, SolverConfig::default()).solve(&g).verdict {
        Verdict::Solvable => Some(true),
        Verdict::Unsolvable => Some(false),
        Verdict::Unknown => None,
    }
}

fn prune_candidates_impl(
    obs: &PublicObs,
    cands: Vec<Vec<u8>>,
    play_now: Option<&[u8]>,
    work_cap: u64,
) -> (Vec<Vec<u8>>, usize, bool, bool) {
    if obs.stock_n > 0 || cands.is_empty() {
        return (cands, 0, false, false);
    }
    if is_provably_lost(obs, work_cap.max(20_000)).0 {
        return (Vec::new(), 1, true, true);
    }
    let fallback = cands[0].clone();
    let mut kept = Vec::with_capacity(cands.len());
    let mut pruned = 0usize;
    let mut base_pruned = false;
    let per_cand_cap = (work_cap / cands.len().max(1) as u64).clamp(2_000, 15_000);
    for (idx, c) in cands.into_iter().enumerate() {
        let target = if idx == 0 { play_now.unwrap_or(&c) } else { &c };
        if is_candidate_provably_lost(obs, target, per_cand_cap) {
            pruned += 1;
            if idx == 0 {
                base_pruned = true;
            }
        } else {
            kept.push(c);
        }
    }
    if kept.is_empty() {
        // Root was NOT provably lost; never resign solely because every sampled heuristic candidate pruned.
        return (vec![fallback], pruned, false, false);
    }
    (kept, pruned, false, base_pruned)
}

/// Prunes candidate lines when `stock_n == 0`.
/// Returns `(surviving_cands, pruned_count, root_provably_lost, base_pruned)`.
pub fn prune_lost_candidates(obs: &PublicObs, cands: Vec<Vec<u8>>, work_cap: u64) -> (Vec<Vec<u8>>, usize, bool, bool) {
    prune_candidates_impl(obs, cands, None, work_cap)
}

/// Prunes `strong-fast` candidate lines when `stock_n == 0`, checking `play_now`
/// (the immediate committed prefix) for index 0 instead of the speculative full plan.
/// Returns `(surviving_cands, pruned_count, root_provably_lost, base_pruned)`.
pub fn prune_fast_candidates(
    obs: &PublicObs,
    cands: Vec<Vec<u8>>,
    play_now: Option<&[u8]>,
    work_cap: u64,
) -> (Vec<Vec<u8>>, usize, bool, bool) {
    prune_candidates_impl(obs, cands, play_now, work_cap)
}

#[allow(dead_code)]
pub fn unused_cfg_marker(_: &StageConfig) {}
