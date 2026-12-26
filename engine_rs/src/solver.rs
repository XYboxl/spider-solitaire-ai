//! Exact equivalence-class combinatorial Spider solver.
//! Adapted from daniel-ziegler/spider `src/solver.rs` (zero external dependencies).

use crate::certify::{lost, top_rank_dead};
use crate::game::{Card, Game, Move, DEAL_SIZE, NUM_COLS};
use std::collections::{BinaryHeap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    Solvable,
    Unsolvable,
    Unknown,
}

#[derive(Clone, Debug)]
pub struct SolveResult {
    pub verdict: Verdict,
    pub nodes: u64,
    pub classes: u64,
    pub proof_pass: bool,
    pub config: &'static str,
    pub elapsed: Duration,
    pub line: Vec<Move>,
}

pub(crate) const MAXC: usize = 48;
const CLASS_CAP: usize = 20_000;

pub(crate) fn col_hash(col: &[u8], down: u8) -> u64 {
    let mut h = mix(0x51_7CC1_B727_220A, col.len() as u64 | (down as u64) << 8);
    for chunk in col.chunks(8) {
        let mut w = [0u8; 8];
        w[..chunk.len()].copy_from_slice(chunk);
        h = mix(h, u64::from_le_bytes(w));
    }
    h
}

#[derive(Clone)]
pub(crate) struct State {
    pub(crate) cols: [[u8; MAXC]; NUM_COLS],
    pub(crate) len: [u8; NUM_COLS],
    pub(crate) down: [u8; NUM_COLS],
    pub(crate) colh: [u64; NUM_COLS],
    pub(crate) deals_done: u8,
    pub(crate) completed: u8,
}

impl State {
    pub(crate) fn from_game(g: &Game) -> State {
        let mut s = State {
            cols: [[0; MAXC]; NUM_COLS],
            len: [0; NUM_COLS],
            down: [0; NUM_COLS],
            colh: [0; NUM_COLS],
            deals_done: 0,
            completed: g.completed.len() as u8,
        };
        for c in 0..NUM_COLS {
            assert!(g.columns[c].len() <= MAXC);
            for (i, card) in g.columns[c].iter().enumerate() {
                s.cols[c][i] = card.0;
            }
            s.len[c] = g.columns[c].len() as u8;
            s.down[c] = g.face_down[c] as u8;
            s.rehash(c);
        }
        s
    }

    pub(crate) fn rehash(&mut self, c: usize) {
        self.colh[c] = col_hash(&self.cols[c][..self.len[c] as usize], self.down[c]);
    }

    #[inline]
    pub(crate) fn top(&self, c: usize) -> u8 {
        self.cols[c][self.len[c] as usize - 1]
    }

    #[inline]
    pub(crate) fn run_len(&self, c: usize) -> usize {
        let n = self.len[c] as usize;
        let d = self.down[c] as usize;
        if n == d {
            return 0;
        }
        let col = &self.cols[c];
        let mut k = 1;
        while n - k > d {
            let upper = col[n - k - 1];
            let lower = col[n - k];
            if upper / 13 == lower / 13 && upper % 13 == lower % 13 + 1 {
                k += 1;
            } else {
                break;
            }
        }
        k
    }

    #[inline]
    fn flip_if_needed(&mut self, c: usize) {
        if self.len[c] > 0 && self.down[c] == self.len[c] {
            self.down[c] -= 1;
        }
    }

    #[inline]
    pub(crate) fn remove_if_complete(&mut self, c: usize) {
        if self.len[c] >= 13 && self.top(c) % 13 == 0 && self.run_len(c) >= 13 {
            self.len[c] -= 13;
            self.completed += 1;
            self.flip_if_needed(c);
        }
    }

    pub(crate) fn apply(&mut self, mv: Move, deals: &[[u8; DEAL_SIZE]]) -> bool {
        match mv {
            Move::Move { from, to, count } => {
                let fl = self.len[from] as usize;
                let tl = self.len[to] as usize;
                if tl + count > MAXC {
                    return false;
                }
                for i in 0..count {
                    self.cols[to][tl + i] = self.cols[from][fl - count + i];
                }
                self.len[from] -= count as u8;
                self.len[to] += count as u8;
                self.flip_if_needed(from);
                self.remove_if_complete(to);
                self.rehash(from);
                self.rehash(to);
            }
            Move::Deal => {
                let deal = &deals[self.deals_done as usize];
                if self.len.iter().any(|&l| l as usize >= MAXC) {
                    return false;
                }
                for c in 0..NUM_COLS {
                    self.cols[c][self.len[c] as usize] = deal[c];
                    self.len[c] += 1;
                }
                self.deals_done += 1;
                for c in 0..NUM_COLS {
                    self.remove_if_complete(c);
                    self.rehash(c);
                }
            }
        }
        true
    }

    #[inline]
    pub(crate) fn key(&self) -> u64 {
        self.key_of(self.colh.iter().fold(0u64, |a, &h| a.wrapping_add(key_part(h))))
    }

    #[inline]
    pub(crate) fn key_of(&self, sum: u64) -> u64 {
        mix(sum, 0x9E37_79B9_7F4A_7C15 ^ (self.deals_done as u64) << 8 ^ self.completed as u64)
    }

    pub(crate) fn eval(&self, w: &Weights) -> i32 {
        let mut score: i32 = w.completed * self.completed as i32;
        for c in 0..NUM_COLS {
            score += col_score(&self.cols[c][..self.len[c] as usize], self.down[c] as usize, w);
        }
        score
    }

    fn deal_col_score(&self, c: usize, card: u8, w: &Weights) -> i32 {
        let n = self.len[c] as usize;
        let mut d = self.down[c] as usize;
        let mut buf = [0u8; MAXC + 1];
        buf[..n].copy_from_slice(&self.cols[c][..n]);
        buf[n] = card;
        let mut n = n + 1;
        let mut score = 0;
        if card % 13 == 0 && n - d >= 13 && (1..13).all(|k| buf[n - 1 - k] == card + k as u8) {
            n -= 13;
            score = w.completed;
            if n > 0 && d == n {
                d -= 1;
            }
        }
        score + col_score(&buf[..n], d, w)
    }
}

#[inline]
fn col_score(col: &[u8], d: usize, w: &Weights) -> i32 {
    let n = col.len();
    if n == 0 {
        return w.empty;
    }
    let mut score = -w.hidden * d as i32;
    let mut run = 1;
    for i in d.max(1)..n {
        let upper = col[i - 1];
        let lower = col[i];
        if upper % 13 == lower % 13 + 1 {
            if upper / 13 == lower / 13 {
                score += w.same;
                run += 1;
            } else {
                score += w.diff;
                score += w.run_sq * run * run / 16;
                run = 1;
            }
        } else {
            score -= w.wrong;
            score += w.run_sq * run * run / 16;
            run = 1;
        }
    }
    score += w.run_sq * run * run / 16;
    if d == 0 && col[0] % 13 == 12 {
        score += w.king_base;
    }
    score
}

#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub completed: i32,
    pub hidden: i32,
    pub same: i32,
    pub diff: i32,
    pub wrong: i32,
    pub empty: i32,
    pub king_base: i32,
    pub run_sq: i32,
}

impl Default for Weights {
    fn default() -> Weights {
        Weights { completed: 1000, hidden: 12, same: 4, diff: 1, wrong: 2, empty: 30, king_base: 3, run_sq: 16 }
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub name: &'static str,
    pub weights: Weights,
    pub deals_per_class: usize,
    pub deals_per_stage: usize,
    pub deal_bonus: i32,
    pub sibling_tax: i32,
    pub resume_tax: i32,
    pub sub_alloc: u32,
    pub sub_growth: u32,
    pub stage_cap: Option<u64>,
    pub end_cap: Option<u64>,
    pub end_splits: bool,
    pub depth_w: i32,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            name: "base",
            weights: Weights::default(),
            deals_per_class: DEALS_PER_CLASS,
            deals_per_stage: DEALS_PER_STAGE,
            deal_bonus: DEAL_BONUS,
            sibling_tax: SIBLING_TAX,
            resume_tax: RESUME_TAX,
            sub_alloc: SUB_ALLOC,
            sub_growth: SUB_GROWTH,
            stage_cap: None,
            end_cap: None,
            end_splits: false,
            depth_w: DEPTH_W,
        }
    }
}

#[inline]
pub(crate) fn key_part(colh: u64) -> u64 {
    let x = (colh ^ (colh >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    let x = (x ^ (x >> 33)).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^ (x >> 33)
}

#[inline]
pub(crate) fn mix(h: u64, v: u64) -> u64 {
    let x = (h ^ v).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    (x ^ (x >> 33)).rotate_left(23)
}

#[derive(Default)]
pub(crate) struct IdHasher(u64);
impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
}
pub(crate) type IdBuild = BuildHasherDefault<IdHasher>;

#[derive(Clone)]
struct Compact {
    cards: [u8; 104],
    len: [u8; NUM_COLS],
    down: [u8; NUM_COLS],
    deals_done: u8,
    completed: u8,
}

impl Compact {
    fn from_state(s: &State) -> Compact {
        let mut c = Compact {
            cards: [0; 104],
            len: s.len,
            down: s.down,
            deals_done: s.deals_done,
            completed: s.completed,
        };
        let mut at = 0;
        for col in 0..NUM_COLS {
            let n = s.len[col] as usize;
            c.cards[at..at + n].copy_from_slice(&s.cols[col][..n]);
            at += n;
        }
        c
    }
    fn to_state(&self) -> State {
        let mut s = State {
            cols: [[0; MAXC]; NUM_COLS],
            len: self.len,
            down: self.down,
            colh: [0; NUM_COLS],
            deals_done: self.deals_done,
            completed: self.completed,
        };
        let mut at = 0;
        for col in 0..NUM_COLS {
            let n = self.len[col] as usize;
            s.cols[col][..n].copy_from_slice(&self.cards[at..at + n]);
            at += n;
            s.rehash(col);
        }
        s
    }
}

struct Member {
    state: State,
    parent: u32,
    mv: Move,
}

struct Exit {
    member: u32,
    mv: Move,
    result: State,
}

#[derive(Default)]
struct Class {
    members: Vec<Member>,
    exits: Vec<Exit>,
    win: Option<usize>,
    deal_scores: Vec<[i32; NUM_COLS]>,
    moves: Vec<Move>,
}

fn legal_moves(s: &State, splits: bool, out: &mut Vec<Move>) {
    out.clear();
    let mut tops = [0usize; NUM_COLS];
    let mut with_top = [0u32; 14];
    for c in 0..NUM_COLS {
        if s.len[c] > 0 {
            tops[c] = (s.top(c) % 13) as usize;
            with_top[tops[c]] |= 1 << c;
        } else if with_top[13] == 0 {
            with_top[13] = 1 << c;
        }
    }
    for from in 0..NUM_COLS {
        let fl = s.len[from] as usize;
        if fl == 0 {
            continue;
        }
        let run = s.run_len(from);
        let lo = if splits { 1 } else { run };
        let mut targets = with_top[13];
        for k in lo..=run.min(12 - tops[from]) {
            targets |= with_top[tops[from] + k];
        }
        while targets != 0 {
            let to = targets.trailing_zeros() as usize;
            targets &= targets - 1;
            if s.len[to] == 0 {
                for k in lo..=run {
                    if k == fl {
                        continue;
                    }
                    out.push(Move::Move { from, to, count: k });
                }
            } else {
                out.push(Move::Move { from, to, count: tops[to] - tops[from] });
            }
        }
    }
}

#[inline]
fn reversible_move(s: &State, from: usize, to: usize, count: usize, splits: bool, split_exits: bool) -> bool {
    let fl = s.len[from] as usize;
    let bottom = s.cols[from][fl - count];
    if count == fl - s.down[from] as usize && s.down[from] > 0 {
        return false;
    }
    if s.len[to] > 0 && s.top(to) / 13 == bottom / 13 {
        if !splits || split_exits {
            return false;
        }
        if s.top(from) % 13 == 0 && s.run_len(to) + count >= 13 {
            return false;
        }
    }
    if splits && split_exits && count < s.run_len(from) {
        return false;
    }
    count == fl || s.cols[from][fl - count - 1] % 13 == bottom % 13 + 1
}

fn enumerate_class_into(
    entry: &State,
    deals: &[[u8; DEAL_SIZE]],
    cap: usize,
    splits: bool,
    split_exits: bool,
    deal_scores: Option<&Weights>,
    found: &mut HashSet<u64, IdBuild>,
    cls: &mut Class,
) {
    let deal = deals.get(entry.deals_done as usize);
    let stock_left = deal.is_some();
    let Class { members, exits, win, deal_scores: scores, moves } = cls;
    members.clear();
    exits.clear();
    scores.clear();
    *win = None;
    let scored = deal.zip(deal_scores);
    let score = |s: &State, c: usize| match scored {
        Some((deal, w)) if s.len[c] > 0 => s.deal_col_score(c, deal[c], w),
        _ => 0,
    };
    if scored.is_some() {
        scores.push(std::array::from_fn(|c| score(entry, c)));
    }
    members.push(Member { state: entry.clone(), parent: 0, mv: Move::Deal });
    found.insert(entry.key());
    let mut i = 0;
    'bfs: while i < members.len() {
        let s = members[i].state.clone();
        legal_moves(&s, splits, moves);
        let parts = s.colh.map(key_part);
        let sum = parts.iter().fold(0u64, |a, &p| a.wrapping_add(p));
        for &mv in moves.iter() {
            let Move::Move { from, to, count } = mv else { unreachable!() };
            let (fl, tl) = (s.len[from] as usize, s.len[to] as usize);
            if tl + count > MAXC {
                continue;
            }
            if reversible_move(&s, from, to, count, splits, split_exits) {
                let nf = col_hash(&s.cols[from][..fl - count], s.down[from]);
                let mut buf = [0u8; MAXC];
                buf[..tl].copy_from_slice(&s.cols[to][..tl]);
                buf[tl..tl + count].copy_from_slice(&s.cols[from][fl - count..fl]);
                let nt = col_hash(&buf[..tl + count], s.down[to]);
                let h = s.key_of(sum.wrapping_sub(parts[from]).wrapping_sub(parts[to]).wrapping_add(key_part(nf)).wrapping_add(key_part(nt)));
                if found.contains(&h) {
                    continue;
                }
                let mut t = s.clone();
                t.cols[to][..tl + count].copy_from_slice(&buf[..tl + count]);
                t.len[from] -= count as u8;
                t.len[to] += count as u8;
                t.colh[from] = nf;
                t.colh[to] = nt;
                if members.len() >= cap {
                    exits.push(Exit { member: i as u32, mv, result: t });
                    continue;
                }
                found.insert(h);
                if scored.is_some() {
                    let mut sc = scores[i];
                    sc[from] = score(&t, from);
                    sc[to] = score(&t, to);
                    scores.push(sc);
                }
                members.push(Member { state: t, parent: i as u32, mv });
            } else {
                let mut t = s.clone();
                t.apply(mv, deals);
                let won = t.completed == 8;
                exits.push(Exit { member: i as u32, mv, result: t });
                if won {
                    *win = Some(exits.len() - 1);
                    break 'bfs;
                }
            }
        }
        if stock_left && deal_scores.is_none() && s.len.iter().all(|&l| l > 0) {
            let mut t = s.clone();
            if t.apply(Move::Deal, deals) {
                let won = t.completed == 8;
                exits.push(Exit { member: i as u32, mv: Move::Deal, result: t });
                if won {
                    *win = Some(exits.len() - 1);
                    break 'bfs;
                }
            }
        }
        i += 1;
    }
}

struct SNode {
    parent: u32,
    path: Box<[u8]>,
    state: Compact,
}

fn encode_path(cls: &Class, ei: usize) -> Box<[u8]> {
    let ex = &cls.exits[ei];
    encode_path_via(cls, ex.member, ex.mv)
}

fn encode_path_via(cls: &Class, member: u32, mv: Move) -> Box<[u8]> {
    let mut moves = vec![mv];
    let mut m = member;
    while m != 0 {
        moves.push(cls.members[m as usize].mv);
        m = cls.members[m as usize].parent;
    }
    let mut out = Vec::with_capacity(moves.len() * 2);
    for mv in moves.iter().rev() {
        match *mv {
            Move::Deal => out.push(255),
            Move::Move { from, to, count } => {
                out.push((from * NUM_COLS + to) as u8);
                out.push(count as u8);
            }
        }
    }
    out.into_boxed_slice()
}

fn decode_path(path: &[u8], out: &mut Vec<Move>) {
    let mut i = 0;
    while i < path.len() {
        if path[i] == 255 {
            out.push(Move::Deal);
            i += 1;
        } else {
            out.push(Move::Move { from: path[i] as usize / NUM_COLS, to: path[i] as usize % NUM_COLS, count: path[i + 1] as usize });
            i += 2;
        }
    }
}

const NO_PARENT: u32 = u32::MAX;

struct Pending {
    key: i32,
    seq: u64,
    parent: u32,
    path: Box<[u8]>,
    depth: u16,
    state: Compact,
}
impl PartialEq for Pending {
    fn eq(&self, o: &Self) -> bool {
        self.key == o.key && self.seq == o.seq
    }
}
impl Eq for Pending {}
impl PartialOrd for Pending {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Pending {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        (self.key, self.seq).cmp(&(o.key, o.seq))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Outcome {
    Solvable,
    Unsolvable,
    NotFound,
    Unknown,
}

const STAGE_CAP_DIV: u64 = 100;
const SPLIT_FIND_DIV: u64 = 8;
const STAGE_CAP_MIN: u64 = 20_000;
const END_CAP_DIV: u64 = 100;
const DEALS_PER_CLASS: usize = 4;
const DEALS_PER_STAGE: usize = 8;
const DEAL_BONUS: i32 = 0;
const SIBLING_TAX: i32 = 0;
const RESUME_TAX: i32 = 30;
const SUB_ALLOC: u32 = 8;
const SUB_GROWTH: u32 = 2;
const DEPTH_W: i32 = 100_000;

struct Cand {
    key: i32,
    seq: u64,
    kind: CandKind,
    origin: u32,
    charged: u32,
}
enum CandKind {
    Deal { nid: u32, path: Box<[u8]>, state: Compact },
    Resume(u32),
}
impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.key == o.key && self.seq == o.seq
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        (self.key, self.seq).cmp(&(o.key, o.seq))
    }
}

struct Stage {
    heap: BinaryHeap<Pending>,
    pending_deals: BinaryHeap<Cand>,
    frozen: Vec<Cand>,
    entry: u32,
    base_key: i32,
    origin: u32,
    subtree: u64,
    allowance: u64,
    resumes: u32,
    failures: u32,
    resume_queued: bool,
    end: bool,
}

const CERTIFY_LIMIT: u64 = 10_000;
const ENTRY_CERTIFY_LIMIT: u64 = 1_000;
const ROOT_CERTIFY_LIMIT: u64 = 120_000;
const SUSPEND_KEEP: usize = 20_000;

pub struct Solver {
    deals: Vec<[u8; DEAL_SIZE]>,
    found: HashSet<u64, IdBuild>,
    queue: BinaryHeap<Cand>,
    stages: Vec<Stage>,
    incomplete: bool,
    cfg: Config,
    nodes: Vec<SNode>,
    work: u64,
    classes: u64,
    budget: u64,
    pub cancel: Option<Arc<AtomicBool>>,
    pub work_counter: Option<Arc<AtomicU64>>,
    aborted: bool,
    splits: bool,
    stage_cap: u64,
    end_cap: u64,
    seq: u64,
    win: Option<u32>,
    class_cap: usize,
    split_exits: bool,
    certify: bool,
}

impl Solver {
    pub fn new(g: &Game, budget: u64) -> Solver {
        Solver::with_config(g, budget, Config::default())
    }

    pub fn with_config(g: &Game, budget: u64, cfg: Config) -> Solver {
        Solver {
            deals: stock_deals(g),
            found: HashSet::default(),
            queue: BinaryHeap::new(),
            stages: Vec::new(),
            incomplete: false,
            stage_cap: cfg.stage_cap.unwrap_or((budget / STAGE_CAP_DIV).max(STAGE_CAP_MIN)),
            end_cap: cfg.end_cap.unwrap_or((budget / END_CAP_DIV).max(STAGE_CAP_MIN)),
            cfg,
            nodes: Vec::new(),
            work: 0,
            classes: 0,
            budget,
            cancel: None,
            work_counter: None,
            aborted: false,
            splits: false,
            seq: 0,
            win: None,
            class_cap: CLASS_CAP,
            split_exits: false,
            certify: true,
        }
    }

    pub fn solve(&mut self, g: &Game) -> SolveResult {
        let start = Instant::now();
        let root = State::from_game(g);
        let mut certified = false;
        let certify = |solver: &mut Solver, limit: u64| {
            let (dead, nodes) = lost(
                std::array::from_fn(|c| &root.cols[c][..root.len[c] as usize]),
                root.down.map(|d| d as usize),
                &solver.deals,
                limit,
            );
            solver.work += nodes.min(limit);
            dead
        };
        if self.certify && root.completed < 8 && self.deals.len() <= 1 {
            certified = certify(self, CERTIFY_LIMIT);
        }
        let mut outcome = if root.completed == 8 {
            Outcome::Solvable
        } else if certified {
            Outcome::Unsolvable
        } else {
            let root_id = self.push_node(NO_PARENT, Box::new([]), &root);
            self.search(root_id)
        };
        let mut proof_pass = false;
        if outcome == Outcome::Unsolvable && root.completed < 8 && !certified {
            proof_pass = true;
            self.splits = true;
            self.split_exits = true;
            self.reset_search();
            let full = self.budget;
            self.budget = full.min(self.work + full / SPLIT_FIND_DIV);
            let root_id = self.push_node(NO_PARENT, Box::new([]), &root);
            outcome = self.search(root_id);
            self.budget = full;
            let cancelled = self.cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed));
            if !matches!(outcome, Outcome::Solvable | Outcome::Unsolvable) && !cancelled {
                self.split_exits = false;
                self.aborted = false;
                self.reset_search();
                let root_id = self.push_node(NO_PARENT, Box::new([]), &root);
                outcome = self.search(root_id);
            }
        }
        if self.certify && matches!(outcome, Outcome::NotFound | Outcome::Unknown) && certify(self, ROOT_CERTIFY_LIMIT) {
            outcome = Outcome::Unsolvable;
        }
        let verdict = match outcome {
            Outcome::Solvable => Verdict::Solvable,
            Outcome::Unsolvable => Verdict::Unsolvable,
            Outcome::NotFound | Outcome::Unknown => Verdict::Unknown,
        };
        let line = if verdict == Verdict::Solvable { self.build_line() } else { Vec::new() };
        SolveResult {
            verdict,
            nodes: self.work,
            classes: self.classes,
            proof_pass,
            config: self.cfg.name,
            elapsed: start.elapsed(),
            line,
        }
    }

    fn reset_search(&mut self) {
        self.found.clear();
        self.nodes.clear();
        self.stages.clear();
        self.queue.clear();
        self.incomplete = false;
    }

    #[inline]
    fn stock_left(&self, s: &State) -> bool {
        (s.deals_done as usize) < self.deals.len()
    }

    fn push_node(&mut self, parent: u32, path: Box<[u8]>, s: &State) -> u32 {
        self.nodes.push(SNode { parent, path, state: Compact::from_state(s) });
        (self.nodes.len() - 1) as u32
    }

    fn tick(&mut self) -> bool {
        if let Some(c) = &self.work_counter {
            c.store(self.work, Ordering::Relaxed);
        }
        if let Some(c) = &self.cancel {
            if c.load(Ordering::Relaxed) {
                self.aborted = true;
            }
        }
        if self.work >= self.budget {
            self.aborted = true;
        }
        self.aborted
    }

    fn expand_class(&mut self, entry: &State, cls: &mut Class) {
        let splits = self.splits || (self.cfg.end_splits && !self.stock_left(entry));
        enumerate_class_into(entry, &self.deals, self.class_cap, splits, self.split_exits, Some(&self.cfg.weights), &mut self.found, cls);
        self.work += cls.members.len() as u64;
        self.classes += 1;
    }

    fn new_stage(&mut self, entry: u32, base_key: i32, origin: u32) -> u32 {
        let node = &self.nodes[entry as usize];
        let state = node.state.to_state();
        let mut heap = BinaryHeap::new();
        heap.push(Pending {
            key: state.eval(&self.cfg.weights),
            seq: 0,
            parent: node.parent,
            path: Box::new([]),
            depth: 0,
            state: node.state.clone(),
        });
        let end = !self.stock_left(&state);
        let allowance = if self.stages.is_empty() { u64::MAX } else { self.stage_cap * self.cfg.sub_alloc as u64 };
        self.stages.push(Stage {
            heap,
            pending_deals: BinaryHeap::new(),
            frozen: Vec::new(),
            entry,
            base_key,
            origin,
            subtree: 0,
            allowance,
            resumes: 0,
            failures: 0,
            resume_queued: false,
            end,
        });
        (self.stages.len() - 1) as u32
    }

    fn explore_stage(&mut self, sid: u32) -> Outcome {
        let mut heap = std::mem::take(&mut self.stages[sid as usize].heap);
        let stage = &self.stages[sid as usize];
        let (entry, end) = (stage.entry, stage.end);
        let allowance = if end { self.end_cap } else { self.stage_cap };
        let entry_state = self.nodes[entry as usize].state.to_state();
        let w = self.cfg.weights;
        let start_work = self.work;
        let mut suspended = false;
        let mut found_deals: BinaryHeap<Cand> = std::mem::take(&mut self.stages[sid as usize].pending_deals);

        let mut cls = Class::default();
        while let Some(p) = heap.pop() {
            if self.tick() {
                self.stages[sid as usize].heap = heap;
                return Outcome::Unknown;
            }
            if self.work - start_work > allowance {
                heap.push(p);
                suspended = true;
                break;
            }
            let s = p.state.to_state();
            if self.found.contains(&s.key()) {
                continue;
            }
            if end && self.certify {
                let (cols, down) = (std::array::from_fn(|c| &s.cols[c][..s.len[c] as usize]), s.down.map(|d| d as usize));
                let (dead, nodes) = if p.seq == 0 { lost(cols, down, &[], ENTRY_CERTIFY_LIMIT) } else { top_rank_dead(cols, down, CERTIFY_LIMIT) };
                self.work += nodes.min(if p.seq == 0 { ENTRY_CERTIFY_LIMIT } else { CERTIFY_LIMIT });
                if dead {
                    self.found.insert(s.key());
                    continue;
                }
            }
            self.expand_class(&s, &mut cls);
            let nid = if p.seq == 0 { entry } else { self.push_node(p.parent, p.path, &s) };
            if let Some(w_idx) = cls.win {
                let path = encode_path(&cls, w_idx);
                let win_node = self.push_node(nid, path, &cls.exits[w_idx].result);
                self.win = Some(win_node);
                self.stages[sid as usize].heap = heap;
                return Outcome::Solvable;
            }
            for (ei, ex) in cls.exits.iter().enumerate() {
                self.seq += 1;
                self.work += 1;
                if self.found.contains(&ex.result.key()) {
                    continue;
                }
                heap.push(Pending {
                    key: ex.result.eval(&w) + self.cfg.depth_w * (p.depth as i32 + 1),
                    seq: self.seq,
                    parent: nid,
                    path: encode_path(&cls, ei),
                    depth: p.depth + 1,
                    state: Compact::from_state(&ex.result),
                });
            }
            let mut class_deals: Vec<(i32, u32)> = Vec::new();
            for (mi, sc) in cls.deal_scores.iter().enumerate() {
                let m = &cls.members[mi].state;
                if m.len.iter().all(|&l| l > 0 && (l as usize) < MAXC) {
                    class_deals.push((w.completed * m.completed as i32 + sc.iter().sum::<i32>(), mi as u32));
                }
            }
            if class_deals.len() > self.cfg.deals_per_class {
                class_deals.sort_unstable_by(|a, b| b.cmp(a));
                let last_deal = self.certify && entry_state.deals_done as usize + 1 == self.deals.len();
                for &(_, mi) in &class_deals[self.cfg.deals_per_class..] {
                    if !last_deal {
                        self.incomplete = true;
                        break;
                    }
                    let mut t = cls.members[mi as usize].state.clone();
                    t.apply(Move::Deal, &self.deals);
                    let (dead, nodes) = lost(std::array::from_fn(|c| &t.cols[c][..t.len[c] as usize]), t.down.map(|d| d as usize), &[], ENTRY_CERTIFY_LIMIT);
                    self.work += 1 + nodes;
                    if !dead {
                        self.incomplete = true;
                        break;
                    }
                }
                class_deals.truncate(self.cfg.deals_per_class);
            }
            for (k, mi) in class_deals {
                self.seq += 1;
                let mut dealt = cls.members[mi as usize].state.clone();
                dealt.apply(Move::Deal, &self.deals);
                found_deals.push(Cand {
                    key: k + self.cfg.deal_bonus * (entry_state.deals_done as i32 + 1),
                    seq: self.seq,
                    kind: CandKind::Deal { nid, path: encode_path_via(&cls, mi, Move::Deal), state: Compact::from_state(&dealt) },
                    origin: sid,
                    charged: 0,
                });
            }
        }
        let spent = self.work - start_work;
        for _ in 0..self.cfg.deals_per_stage {
            match found_deals.pop() {
                Some(c) => self.queue.push(c),
                None => break,
            }
        }
        let more_deals = !found_deals.is_empty();
        let mut a = sid;
        loop {
            self.stages[a as usize].subtree += spent;
            if a == 0 {
                break;
            }
            a = self.stages[a as usize].origin;
        }
        let st = &mut self.stages[sid as usize];
        st.pending_deals = found_deals;
        if suspended && heap.len() > SUSPEND_KEEP {
            let mut v = heap.into_vec();
            v.sort_unstable_by(|a, b| b.cmp(a));
            v.truncate(SUSPEND_KEEP);
            heap = BinaryHeap::from(v);
            self.incomplete = true;
        }
        st.heap = heap;
        if suspended || more_deals {
            self.queue_resume(sid);
            Outcome::NotFound
        } else {
            Outcome::Unsolvable
        }
    }

    fn queue_resume(&mut self, sid: u32) {
        let st = &mut self.stages[sid as usize];
        if st.resume_queued {
            return;
        }
        st.resume_queued = true;
        let key = st.base_key - self.cfg.resume_tax * (st.resumes as i32 + 1);
        let origin = st.origin;
        self.seq += 1;
        let charged = self.stages[origin as usize].failures;
        self.queue.push(Cand { key, seq: self.seq, kind: CandKind::Resume(sid), origin, charged });
    }

    fn over_budget(&self, sid: u32) -> Option<u32> {
        let mut chain = Vec::new();
        let mut a = sid;
        loop {
            chain.push(a);
            if a == 0 {
                break;
            }
            a = self.stages[a as usize].origin;
        }
        chain.into_iter().rev().find(|&a| {
            let st = &self.stages[a as usize];
            st.subtree >= st.allowance
        })
    }

    fn search(&mut self, root: u32) -> Outcome {
        let root_state = self.nodes[root as usize].state.to_state();
        let key = root_state.eval(&self.cfg.weights);
        let sid = self.new_stage(root, key, 0);
        match self.explore_stage(sid) {
            Outcome::Solvable => return Outcome::Solvable,
            Outcome::Unknown => return Outcome::Unknown,
            _ => {}
        }
        while let Some(mut c) = self.queue.pop() {
            if self.tick() {
                return Outcome::Unknown;
            }
            let f = self.stages[c.origin as usize].failures;
            if c.charged < f {
                c.key -= self.cfg.sibling_tax * (f - c.charged) as i32;
                c.charged = f;
                self.queue.push(c);
                continue;
            }
            let owner = match c.kind {
                CandKind::Deal { .. } => c.origin,
                CandKind::Resume(sid) => sid,
            };
            if let Some(a) = self.over_budget(owner) {
                if !(matches!(c.kind, CandKind::Resume(sid) if sid == a)) {
                    self.stages[a as usize].frozen.push(c);
                    self.queue_resume(a);
                    continue;
                }
            }
            let sid = match c.kind {
                CandKind::Deal { nid, path, state } => {
                    let child = self.push_node(nid, path, &state.to_state());
                    self.new_stage(child, c.key, c.origin)
                }
                CandKind::Resume(sid) => {
                    let st = &mut self.stages[sid as usize];
                    st.resume_queued = false;
                    st.resumes += 1;
                    st.allowance = st.allowance.saturating_mul(self.cfg.sub_growth as u64);
                    let frozen = std::mem::take(&mut st.frozen);
                    for fc in frozen {
                        self.queue.push(fc);
                    }
                    let st = &self.stages[sid as usize];
                    if st.heap.is_empty() && st.pending_deals.is_empty() {
                        continue;
                    }
                    sid
                }
            };
            match self.explore_stage(sid) {
                Outcome::Solvable => return Outcome::Solvable,
                Outcome::Unknown => return Outcome::Unknown,
                _ => {}
            }
            self.stages[c.origin as usize].failures += 1;
        }
        if self.incomplete {
            Outcome::NotFound
        } else {
            Outcome::Unsolvable
        }
    }

    fn build_line(&self) -> Vec<Move> {
        let mut nid = match self.win {
            Some(w) => w,
            None => return Vec::new(),
        };
        let mut paths: Vec<&[u8]> = Vec::new();
        loop {
            let n = &self.nodes[nid as usize];
            paths.push(&n.path);
            if n.parent == NO_PARENT {
                break;
            }
            nid = n.parent;
        }
        let mut out = Vec::new();
        for path in paths.iter().rev() {
            decode_path(path, &mut out);
        }
        out
    }
}

pub(crate) fn stock_deals(g: &Game) -> Vec<[u8; DEAL_SIZE]> {
    let mut deals = Vec::new();
    let mut stock: Vec<Card> = g.stock.clone();
    while stock.len() >= DEAL_SIZE {
        let mut d = [0u8; DEAL_SIZE];
        for slot in d.iter_mut() {
            *slot = stock.pop().unwrap().0;
        }
        deals.push(d);
    }
    deals
}
