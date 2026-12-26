//! C ABI boundary for `spider_engine.dll`.
//! Maps local C++ / Microsoft Classic suit order (0=♠,1=♥,2=♣,3=♦) to
//! canonical upstream suit order (0=♠,1=♥,2=♦,3=♣) and enforces strict public masking.

use crate::game::{Move, NUM_COLS};
use crate::net::NetWeights;
use crate::player::{EnginePlayer, PlayerMode, StepStats};
use crate::ranker::RankerWeights;
use crate::state::{PublicObs, BLANK, DONE, DOWN, LEN, MAXC, SIZE};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::{Arc, OnceLock};

static VALUE_NET: OnceLock<Arc<NetWeights>> = OnceLock::new();
static RANKER_NET: OnceLock<Arc<RankerWeights>> = OnceLock::new();

#[repr(C)]
pub struct CBoard {
    cards: [[u8; 104]; NUM_COLS],
    len: [u8; NUM_COLS],
    hidden: [u8; NUM_COLS],
    stock: [u8; 50],
    stock_n: u8,
    done: [u8; 4],
    suits: u8,
    allow_empty: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CAction {
    src: i32,
    start: i32,
    dst: i32,
}

#[repr(C)]
#[derive(Default)]
pub struct CStats {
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
    pub endgame_solved: u32,
    pub pruned_lost: u32,
}

#[inline]
fn suit_map(s: u8) -> u8 {
    match s {
        2 => 3,
        3 => 2,
        _ => s,
    }
}

#[inline]
fn translate_card(c: u8) -> u8 {
    if c == BLANK {
        BLANK
    } else {
        suit_map(c / 13) * 13 + c % 13
    }
}

fn cboard_to_obs(b: &CBoard) -> Option<PublicObs> {
    if !matches!(b.suits, 1 | 2 | 4) || b.allow_empty || b.stock_n > 50 || b.stock_n % 10 != 0 {
        return None;
    }
    for i in 0..b.stock_n as usize {
        if b.stock[i] != BLANK {
            return None;
        }
    }
    let mut s = [0u8; SIZE];
    let mut done = [0u8; 4];
    for (suit, &cnt) in b.done.iter().enumerate() {
        done[suit_map(suit as u8) as usize] = cnt;
    }
    s[DONE] = done.iter().sum();
    for c in 0..NUM_COLS {
        let n = b.len[c] as usize;
        let d = b.hidden[c] as usize;
        if n > MAXC || d > n {
            return None;
        }
        s[LEN + c] = n as u8;
        s[DOWN + c] = d as u8;
        for i in 0..n {
            let card = b.cards[c][i];
            if i < d {
                if card != BLANK {
                    return None;
                }
                s[c * MAXC + i] = BLANK;
            } else {
                if card >= 13 * b.suits {
                    return None;
                }
                s[c * MAXC + i] = translate_card(card);
            }
        }
    }
    let obs = PublicObs { s, done, stock_n: b.stock_n as usize, suits: b.suits };
    if obs.validate() { Some(obs) } else { None }
}

fn move_to_caction(obs: &PublicObs, mv: Move) -> CAction {
    match mv {
        Move::Deal => CAction { src: -1, start: 0, dst: 0 },
        Move::Move { from, to, count } => CAction {
            src: from as i32,
            start: (obs.s[LEN + from] as usize - count) as i32,
            dst: to as i32,
        },
    }
}

#[no_mangle]
pub extern "C" fn e_version() -> u32 {
    1
}

#[no_mangle]
pub unsafe extern "C" fn e_load_models(
    value_path: *const u8,
    value_len: usize,
    ranker_path: *const u8,
    ranker_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !value_path.is_null() && value_len > 0 && VALUE_NET.get().is_none() {
            let Ok(p) = std::str::from_utf8(std::slice::from_raw_parts(value_path, value_len)) else {
                return 0;
            };
            let Some(net) = NetWeights::load_file(Path::new(p)) else {
                return 0;
            };
            let _ = VALUE_NET.set(net);
        }
        if !ranker_path.is_null() && ranker_len > 0 && RANKER_NET.get().is_none() {
            let Ok(p) = std::str::from_utf8(std::slice::from_raw_parts(ranker_path, ranker_len)) else {
                return 0;
            };
            let Some(rk) = RankerWeights::load_file(Path::new(p)) else {
                return 0;
            };
            let _ = RANKER_NET.set(rk);
        }
        1
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn e_new(suits: u8, mode: u32, threads: u32) -> *mut EnginePlayer {
    if !matches!(suits, 1 | 2 | 4) {
        return std::ptr::null_mut();
    }
    let pmode = match mode {
        1 => PlayerMode::StrongFast,
        2 => PlayerMode::StrongMax,
        _ => return std::ptr::null_mut(),
    };
    let t = if threads == 0 {
        std::thread::available_parallelism().map_or(2, |n| n.get()).min(8)
    } else {
        (threads as usize).clamp(1, 32)
    };
    Box::into_raw(Box::new(EnginePlayer::new(
        suits,
        pmode,
        t,
        VALUE_NET.get().cloned(),
        RANKER_NET.get().cloned(),
    )))
}

#[no_mangle]
pub unsafe extern "C" fn e_free(p: *mut EnginePlayer) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

#[no_mangle]
pub unsafe extern "C" fn e_reset(p: *mut EnginePlayer) {
    if !p.is_null() {
        (*p).reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn e_choose(
    p: *mut EnginePlayer,
    b: *const CBoard,
    cap_us: u64,
    action_out: *mut CAction,
    stats_out: *mut CStats,
) -> i32 {
    if p.is_null() || b.is_null() || action_out.is_null() || stats_out.is_null() {
        return -1;
    }
    *stats_out = CStats::default();
    catch_unwind(AssertUnwindSafe(|| {
        let Some(obs) = cboard_to_obs(&*b) else {
            return -2;
        };
        let mut st = StepStats::default();
        let res = (*p).choose(&obs, cap_us, &mut st);
        *stats_out = CStats {
            budget_us: st.budget_us,
            elapsed_us: st.elapsed_us,
            work: st.work,
            beam: st.beam,
            depth: st.depth,
            tier: st.tier,
            cached: st.cached,
            candidates: st.candidates,
            changed: st.changed,
            worlds: st.worlds,
            rollouts: st.rollouts,
            net_evals: st.net_evals,
            endgame_solved: st.endgame_solved,
            pruned_lost: st.pruned_lost,
        };
        match res {
            Some(mv) => {
                *action_out = move_to_caction(&obs, mv);
                1
            }
            None => 0,
        }
    }))
    .unwrap_or(-1)
}
