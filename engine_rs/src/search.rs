//! Zero-allocation macro-step Spider search engine with incremental hashing,
//! incremental two-column evaluation, concave empty-column tables, and zero-alloc `next_kind`.

use crate::game::NUM_COLS;
use crate::state::{BLANK, DONE, DOWN, LEN, MAXC, SIZE};
use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};

pub const LOST: i32 = -1_073_741_824;
pub const ROWS: usize = 32;
pub const ENC: usize = NUM_COLS * ROWS + 2;

#[inline]
pub const fn linear_empty_table(w: i32) -> [i32; 11] {
    [0, w, 2 * w, 3 * w, 4 * w, 5 * w, 6 * w, 7 * w, 8 * w, 9 * w, 10 * w]
}

/// Concave empty-column value table: first two empty columns unlock multi-piece
/// transfers and workbenches; marginal value of 3+ empty columns tapers off.
#[inline]
pub const fn concave_empty_table(e1: i32, e2: i32, tail: i32) -> [i32; 11] {
    [
        0,
        e1,
        e1 + e2,
        e1 + e2 + tail,
        e1 + e2 + 2 * tail,
        e1 + e2 + 3 * tail,
        e1 + e2 + 4 * tail,
        e1 + e2 + 5 * tail,
        e1 + e2 + 6 * tail,
        e1 + e2 + 7 * tail,
        e1 + e2 + 8 * tail,
    ]
}

#[derive(Clone, Copy, Debug)]
pub struct StageConfig {
    pub max_steps: usize,
    pub touch: bool,
    pub beam: usize,
    pub replan: usize,
    pub expect_top: usize,
    pub expect_steps: usize,
    pub expect_beam: usize,
    pub splits: u8,
    pub deal_splits: u8,
    pub completed: i32,
    pub hidden: i32,
    pub empty_table: [i32; 11],
    pub deal_empty_table: [i32; 11],
    pub end_empty_table: [i32; 11],
    pub deal_flip: i32,
    pub same: i32,
    pub off: i32,
    pub off_rank: i32,
    pub king: i32,
    pub ranks: i32,
    pub run_sq: i32,
    pub wrong: i32,
    pub clear: i32,
    pub hidden_sq: i32,
    pub dig: i32,
    pub rescue_suits: u8,
    pub rescue_deal: bool,
}

impl StageConfig {
    /// Upstream `LineConfig::fast(suits)` with exact linear empty-column tables (for `next_kind` parity).
    pub fn fast(suits: u8) -> StageConfig {
        let base = StageConfig {
            max_steps: 6,
            touch: true,
            beam: 0,
            replan: 0,
            expect_top: 0,
            expect_steps: 4,
            expect_beam: 20,
            splits: if suits == 1 { 2 } else { 1 },
            deal_splits: 0,
            completed: 1000,
            hidden: 47,
            empty_table: linear_empty_table(53),
            deal_empty_table: linear_empty_table(-72),
            end_empty_table: linear_empty_table(3),
            deal_flip: 0,
            same: 0,
            off: -6,
            off_rank: 3,
            king: 0,
            ranks: 9,
            run_sq: 13,
            wrong: 0,
            clear: 0,
            hidden_sq: 0,
            dig: 0,
            rescue_suits: 0,
            rescue_deal: false,
        };
        match suits {
            1 => StageConfig {
                max_steps: 2,
                hidden: 20,
                empty_table: linear_empty_table(60),
                deal_empty_table: linear_empty_table(-60),
                end_empty_table: linear_empty_table(0),
                same: 11,
                off: -2,
                off_rank: 0,
                king: 11,
                ranks: 3,
                run_sq: 13,
                ..base
            },
            2 => StageConfig {
                beam: 50,
                hidden: 22,
                empty_table: linear_empty_table(26),
                deal_empty_table: linear_empty_table(-28),
                end_empty_table: linear_empty_table(5),
                same: 5,
                off: -8,
                off_rank: 4,
                king: -10,
                ranks: 8,
                run_sq: 1,
                ..base
            },
            _ => StageConfig {
                beam: 50,
                hidden: 71,
                empty_table: linear_empty_table(103),
                deal_empty_table: linear_empty_table(-72),
                end_empty_table: linear_empty_table(39),
                off: -10,
                run_sq: 7,
                wrong: -3,
                clear: 16,
                hidden_sq: -4,
                ..base
            },
        }
    }

    /// Upstream `LineConfig::for_suits(suits)` (reference weights for AdvNet `extras` compatibility).
    pub fn reference_for_suits(suits: u8) -> StageConfig {
        let f = StageConfig::fast(suits);
        match suits {
            1 => f,
            2 => StageConfig { max_steps: 14, beam: 300, expect_top: 4, replan: 4, ..f },
            _ => StageConfig { max_steps: 14, beam: 300, expect_top: 4, replan: 4, deal_splits: 3, ..f },
        }
    }

    /// Upgraded fast per-stage policy (`strong-fast`), using 20-step lines, `deal_splits=3`,
    /// 1-step expectimax, and 4-step replanning.
    pub fn strong_fast_stages(suits: u8) -> [StageConfig; 6] {
        match suits {
            1 => {
                let r = StageConfig {
                    max_steps: 2,
                    beam: 0,
                    replan: 0,
                    expect_top: 8,
                    expect_steps: 2,
                    expect_beam: 40,
                    hidden: 120,
                    empty_table: concave_empty_table(140, 110, 40),
                    end_empty_table: concave_empty_table(120, 90, 30),
                    same: 4,
                    run_sq: 2,
                    clear: 40,
                    hidden_sq: -6,
                    dig: 20,
                    rescue_suits: 1,
                    rescue_deal: false,
                    ..StageConfig::fast(1)
                };
                let mut stages = [r; 6];
                stages[3].max_steps = 3;
                stages[2].max_steps = 3;
                stages[1].max_steps = 4;
                stages[0] = StageConfig { max_steps: 12, beam: 700, replan: 4, ..r };
                stages
            }
            2 => {
                let base = StageConfig {
                    max_steps: 18,
                    beam: 400,
                    expect_top: 6,
                    expect_steps: 2,
                    expect_beam: 30,
                    replan: 4,
                    deal_splits: 3,
                    rescue_suits: 2,
                    rescue_deal: false,
                    ..StageConfig::fast(2)
                };
                let mut stages = [base; 6];
                stages[5].max_steps = 8;
                stages[5].beam = 200;
                stages[4].max_steps = 8;
                stages[4].beam = 200;
                stages[1].max_steps = 22;
                stages[1].beam = 500;
                stages[0].max_steps = 24;
                stages[0].beam = 600;
                stages[0].end_empty_table = concave_empty_table(15, 10, 5);
                stages
            }
            _ => {
                let base = StageConfig {
                    max_steps: 20,
                    beam: 400,
                    expect_top: 4,
                    expect_steps: 1,
                    replan: 4,
                    deal_splits: 3,
                    ..StageConfig::fast(4)
                };
                let mut stages = [base; 6];
                // Late stages get wider beam in fast mode (confirmed +2.34pp on tune512).
                stages[0].beam = 500;
                stages[1].beam = 500;
                stages
            }
        }
    }

    /// Rollout player used inside `strong-max` multi-world evaluations, matching upstream `Config::analysis`
    /// (`SPV3` training distribution, without slow `deal_splits` overhead).
    pub fn rollout_stages(suits: u8) -> [StageConfig; 6] {
        match suits {
            1 => {
                let r = StageConfig {
                    max_steps: 2,
                    beam: 0,
                    replan: 0,
                    expect_top: 4,
                    expect_steps: 1,
                    expect_beam: 20,
                    hidden: 120,
                    empty_table: concave_empty_table(140, 110, 40),
                    end_empty_table: concave_empty_table(120, 90, 30),
                    same: 4,
                    run_sq: 2,
                    clear: 40,
                    hidden_sq: -6,
                    dig: 20,
                    rescue_suits: 0,
                    rescue_deal: false,
                    ..StageConfig::fast(1)
                };
                let mut stages = [r; 6];
                stages[0] = StageConfig { max_steps: 4, ..r };
                stages
            }
            _ => {
                let r = StageConfig {
                    max_steps: 14,
                    beam: 150,
                    expect_top: 4,
                    expect_steps: 1,
                    replan: 4,
                    deal_splits: 0,
                    ..StageConfig::fast(suits)
                };
                let mut stages = [r; 6];
                stages[0] = StageConfig { beam: 100, replan: 8, ..r };
                stages
            }
        }
    }

    /// M1 Route 3 stage configs:
    /// - 1-suit: deeper early/mid search (`max_steps=4..5`) with bounded beam (`80..120`, never `0`).
    /// - 2-suit: concave empty-column weights across stages `1..=5` and rescue_deal=false safe baseline.
    /// - 4-suit: identical to `strong_fast_stages(4)`.
    pub fn strong_fast_stages_m1(suits: u8) -> [StageConfig; 6] {
        match suits {
            1 => {
                let mut stages = StageConfig::strong_fast_stages(1);
                stages[5].max_steps = 4;
                stages[5].beam = 80;
                stages[4].max_steps = 4;
                stages[4].beam = 80;
                stages[3].max_steps = 4;
                stages[3].beam = 100;
                stages[2].max_steps = 4;
                stages[2].beam = 100;
                stages[1].max_steps = 5;
                stages[1].beam = 120;
                stages
            }
            2 => {
                let mut stages = StageConfig::strong_fast_stages(2);
                for st in stages.iter_mut().skip(1) {
                    st.empty_table = concave_empty_table(32, 24, 14);
                }
                stages
            }
            _ => StageConfig::strong_fast_stages(suits),
        }
    }

    /// M1 Route 3 / SPV4 rollout stage configs.
    /// When `spv4_aligned` is true, 2/4-suit rollouts match `strong_fast_stages_m1` policy weights (`deal_splits=0`).
    pub fn rollout_stages_m1(suits: u8, spv4_aligned: bool) -> [StageConfig; 6] {
        match suits {
            1 => {
                let mut stages = StageConfig::rollout_stages(1);
                for st in stages.iter_mut().skip(1) {
                    st.max_steps = 3;
                    st.beam = 60;
                }
                stages[0].max_steps = 5;
                stages[0].beam = 120;
                stages
            }
            2 if spv4_aligned => {
                let mut stages = StageConfig::strong_fast_stages_m1(2);
                for st in &mut stages {
                    st.max_steps = st.max_steps.min(16);
                    st.beam = st.beam.min(180);
                    st.deal_splits = 0;
                    st.expect_top = 4;
                    st.expect_steps = 1;
                }
                stages[0].replan = 8;
                stages
            }
            4 if spv4_aligned => {
                let mut stages = StageConfig::strong_fast_stages_m1(4);
                for st in &mut stages {
                    st.max_steps = 16;
                    st.beam = 180;
                    st.deal_splits = 0;
                }
                stages[0].replan = 8;
                stages
            }
            _ => StageConfig::rollout_stages(suits),
        }
    }

    #[inline]
    pub fn eval_raw(&self, s: &[u8; SIZE], deals_left: usize, empty_table: &[i32; 11]) -> i32 {
        let mut node = BLANK_NODE;
        node.s = *s;
        node.evaluate(self);
        node.value(deals_left, empty_table)
    }

    /// Parse comma-separated `scope:key=val` stage weight / concave-empty overrides.
    /// Scopes: `all` (`0..=5`), `early` (`4..=5`), `mid` (`2..=3`), `late` (`0..=1`), or `0`..`5`.
    pub fn apply_overrides(mut stages: [StageConfig; 6], spec: &str) -> [StageConfig; 6] {
        let mut emp = [(0i32, 0i32, 0i32); 6];
        let mut end_emp = [(0i32, 0i32, 0i32); 6];
        let mut deal_emp = [(0i32, 0i32, 0i32); 6];
        for (k, st) in stages.iter().enumerate() {
            emp[k] = (
                st.empty_table[1],
                st.empty_table[2] - st.empty_table[1],
                st.empty_table[3] - st.empty_table[2],
            );
            end_emp[k] = (
                st.end_empty_table[1],
                st.end_empty_table[2] - st.end_empty_table[1],
                st.end_empty_table[3] - st.end_empty_table[2],
            );
            deal_emp[k] = (
                st.deal_empty_table[1],
                st.deal_empty_table[2] - st.deal_empty_table[1],
                st.deal_empty_table[3] - st.deal_empty_table[2],
            );
        }

        for raw in spec.split(',') {
            let item = raw.trim();
            if item.is_empty() {
                continue;
            }
            let (scope, rest) = item
                .split_once(':')
                .unwrap_or_else(|| panic!("override entry must be scope:key=val, got {item:?}"));
            let (key, val_str) = rest
                .split_once('=')
                .unwrap_or_else(|| panic!("override entry missing '=', got {item:?}"));
            let scope = scope.trim();
            let key = key.trim();
            let val: i32 = val_str
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("invalid integer value in override {item:?}"));

            let indices: &[usize] = match scope {
                "all" => &[0, 1, 2, 3, 4, 5],
                "late" => &[0, 1],
                "mid" => &[2, 3],
                "early" => &[4, 5],
                "0" => &[0],
                "1" => &[1],
                "2" => &[2],
                "3" => &[3],
                "4" => &[4],
                "5" => &[5],
                _ => panic!("unknown stage scope in override: {scope:?}"),
            };

            for &idx in indices {
                let st = &mut stages[idx];
                match key {
                    "e1" => {
                        emp[idx].0 = val;
                        st.empty_table = concave_empty_table(emp[idx].0, emp[idx].1, emp[idx].2);
                    }
                    "e2" => {
                        emp[idx].1 = val;
                        st.empty_table = concave_empty_table(emp[idx].0, emp[idx].1, emp[idx].2);
                    }
                    "etail" => {
                        emp[idx].2 = val;
                        st.empty_table = concave_empty_table(emp[idx].0, emp[idx].1, emp[idx].2);
                    }
                    "empty" => {
                        emp[idx] = (val, val, val);
                        st.empty_table = linear_empty_table(val);
                    }
                    "end_e1" => {
                        end_emp[idx].0 = val;
                        st.end_empty_table = concave_empty_table(end_emp[idx].0, end_emp[idx].1, end_emp[idx].2);
                    }
                    "end_e2" => {
                        end_emp[idx].1 = val;
                        st.end_empty_table = concave_empty_table(end_emp[idx].0, end_emp[idx].1, end_emp[idx].2);
                    }
                    "end_etail" => {
                        end_emp[idx].2 = val;
                        st.end_empty_table = concave_empty_table(end_emp[idx].0, end_emp[idx].1, end_emp[idx].2);
                    }
                    "end_empty" => {
                        end_emp[idx] = (val, val, val);
                        st.end_empty_table = linear_empty_table(val);
                    }
                    "deal_e1" => {
                        deal_emp[idx].0 = val;
                        st.deal_empty_table = concave_empty_table(deal_emp[idx].0, deal_emp[idx].1, deal_emp[idx].2);
                    }
                    "deal_e2" => {
                        deal_emp[idx].1 = val;
                        st.deal_empty_table = concave_empty_table(deal_emp[idx].0, deal_emp[idx].1, deal_emp[idx].2);
                    }
                    "deal_etail" => {
                        deal_emp[idx].2 = val;
                        st.deal_empty_table = concave_empty_table(deal_emp[idx].0, deal_emp[idx].1, deal_emp[idx].2);
                    }
                    "deal_empty" => {
                        deal_emp[idx] = (val, val, val);
                        st.deal_empty_table = linear_empty_table(val);
                    }
                    "completed" => st.completed = val,
                    "hidden" => st.hidden = val,
                    "hidden_sq" => st.hidden_sq = val,
                    "clear" => st.clear = val,
                    "dig" => st.dig = val,
                    "king" => st.king = val,
                    "same" => st.same = val,
                    "off" => st.off = val,
                    "off_rank" => st.off_rank = val,
                    "ranks" => st.ranks = val,
                    "run_sq" => st.run_sq = val,
                    "wrong" => st.wrong = val,
                    "deal_flip" => st.deal_flip = val,
                    "max_steps" => st.max_steps = val.max(1) as usize,
                    "beam" => st.beam = val.max(0) as usize,
                    "replan" => st.replan = val.max(0) as usize,
                    "expect_top" => st.expect_top = val.max(0) as usize,
                    "expect_steps" => st.expect_steps = val.max(0) as usize,
                    "expect_beam" => st.expect_beam = val.max(1) as usize,
                    "splits" => st.splits = val.max(0) as u8,
                    "deal_splits" => st.deal_splits = val.max(0) as u8,
                    "rescue_suits" => st.rescue_suits = val.max(0) as u8,
                    "rescue_deal" => st.rescue_deal = val != 0,
                    _ => panic!("unknown StageConfig override key: {key:?}"),
                }
            }
        }
        stages
    }
}

// ---------------------------------------------------------------- hashing

#[inline]
fn col_hash(col: &[u8], n: usize, d: usize) -> (u32, u32) {
    let mut a = (n as u32 + 1).wrapping_mul(0x0100_0193) ^ (d as u32 + 1).wrapping_mul(0x7FEB_352D);
    let mut b = (n as u32 + 0x51).wrapping_mul(0x2C1B_3C6D).wrapping_add(d as u32);
    for &card in &col[d..n] {
        let x = card as u32 + 1;
        a = (a ^ x).wrapping_mul(0x0100_0193);
        b = b.wrapping_add(x).wrapping_mul(0xCC9E_2D51).rotate_left(15);
    }
    a ^= a >> 16;
    a = a.wrapping_mul(0x85EB_CA6B);
    a ^= a >> 13;
    a = a.wrapping_mul(0xC2B2_AE35);
    a ^= a >> 16;
    b ^= b >> 15;
    b = b.wrapping_mul(0x2C1B_3C6D);
    b ^= b >> 12;
    b = b.wrapping_mul(0x297A_2D39);
    b ^= b >> 15;
    (a, b)
}

#[inline]
pub fn key_of(a: u32, b: u32) -> u64 {
    ((b & 0x1F_FFFF) as u64) << 32 | a as u64
}

pub fn masked_key(s: &[u8; SIZE]) -> u64 {
    let done = s[DONE] as u32;
    let (mut a, mut b) = (done.wrapping_mul(0x9E37_79B9), done.wrapping_mul(0x85EB_CA77));
    for c in 0..NUM_COLS {
        let (ca, cb) = col_hash(&s[c * MAXC..(c + 1) * MAXC], s[LEN + c] as usize, s[DOWN + c] as usize);
        a = a.wrapping_add(ca);
        b = b.wrapping_add(cb);
    }
    key_of(a, b)
}

#[derive(Default)]
pub struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("keys are u64")
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

pub type Keys = HashSet<u64, BuildHasherDefault<KeyHasher>>;

struct Seen {
    cap: usize,
    table: Vec<[u32; 3]>,
    gen: u32,
    count: usize,
}

impl Seen {
    fn reset(&mut self) {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.table.fill([0; 3]);
            self.gen = 1;
        }
        self.count = 0;
    }

    #[inline]
    fn insert(&mut self, a: u32, b: u32) -> bool {
        let mask = self.cap - 1;
        let mut i = (a ^ b.wrapping_mul(0x9E37_79B9)) as usize & mask;
        while self.table[i][0] == self.gen {
            if self.table[i][1] == a && self.table[i][2] == b {
                return false;
            }
            i = (i + 1) & mask;
        }
        self.table[i] = [self.gen, a, b];
        self.count += 1;
        if self.count * 2 > self.cap {
            self.grow();
        }
        true
    }

    fn grow(&mut self) {
        let old = std::mem::take(&mut self.table);
        let ogen = self.gen;
        self.cap *= 2;
        self.table = vec![[0; 3]; self.cap];
        self.gen = 1;
        let mask = self.cap - 1;
        for e in old {
            if e[0] != ogen {
                continue;
            }
            let mut i = (e[1] ^ e[2].wrapping_mul(0x9E37_79B9)) as usize & mask;
            while self.table[i][0] == self.gen {
                i = (i + 1) & mask;
            }
            self.table[i] = [self.gen, e[1], e[2]];
        }
    }
}

// ---------------------------------------------------------------- search nodes

#[derive(Clone, Copy)]
pub struct Node {
    pub s: [u8; SIZE],
    pub leaf: bool,
    pub ev_empties: u8,
    pub touched: u16,
    pub ev_cards: u16,
    pub parent: u32,
    pub pa: u32,
    pub pb: u32,
    pub ev_base: i32,
    pub step: (u32, u32),
    ca: [u32; NUM_COLS],
    cb: [u32; NUM_COLS],
    col_score: [i32; NUM_COLS],
    col_off: [i32; NUM_COLS],
}

const BLANK_NODE: Node = Node {
    s: [0; SIZE],
    leaf: false,
    ev_empties: 0,
    touched: 0,
    ev_cards: 0,
    parent: 0,
    pa: 0,
    pb: 0,
    ev_base: 0,
    step: (0, 0),
    ca: [0; NUM_COLS],
    cb: [0; NUM_COLS],
    col_score: [0; NUM_COLS],
    col_off: [0; NUM_COLS],
};

impl Node {
    #[inline]
    fn rehash_col(&mut self, c: usize) {
        let (a, b) = col_hash(&self.s[c * MAXC..(c + 1) * MAXC], self.s[LEN + c] as usize, self.s[DOWN + c] as usize);
        self.ca[c] = a;
        self.cb[c] = b;
    }

    #[inline]
    fn sum_hash(&mut self) {
        let done = self.s[DONE] as u32;
        let (mut a, mut b) = (done.wrapping_mul(0x9E37_79B9), done.wrapping_mul(0x85EB_CA77));
        for c in 0..NUM_COLS {
            a = a.wrapping_add(self.ca[c]);
            b = b.wrapping_add(self.cb[c]);
        }
        self.pa = a;
        self.pb = b;
    }

    fn evaluate(&mut self, cfg: &StageConfig) {
        for c in 0..NUM_COLS {
            self.evaluate_col(c, cfg);
        }
        self.evaluate_sum(cfg);
    }

    fn evaluate_col(&mut self, c: usize, cfg: &StageConfig) {
        let n = self.s[LEN + c] as usize;
        let (mut score, mut off_rank) = (0i32, 0i32);
        if n != 0 {
            let d = self.s[DOWN + c] as usize;
            let col = &self.s[c * MAXC..c * MAXC + n];
            let di = d as i32;
            score = -(cfg.hidden * di + cfg.hidden_sq * di * di / 16);
            if d == 0 {
                score += cfg.clear;
            }
            let low = col[d];
            if low != BLANK && low % 13 == 12 {
                score += cfg.king;
            }
            let (mut run, mut seq) = (1i32, true);
            for i in d + 1..n {
                let (upper, lower) = (col[i - 1], col[i]);
                if upper % 13 == lower % 13 + 1 {
                    if upper / 13 == lower / 13 {
                        score += cfg.same;
                        run += 1;
                        continue;
                    }
                    score += cfg.off;
                    off_rank += (lower % 13) as i32;
                } else if upper != BLANK && lower != BLANK {
                    score += cfg.wrong;
                    seq = false;
                }
                score += cfg.run_sq * run * run / 16;
                run = 1;
            }
            score += cfg.run_sq * run * run / 16;
            if d > 0 && seq {
                score += cfg.dig;
            }
        }
        self.col_score[c] = score;
        self.col_off[c] = off_rank;
    }

    fn evaluate_sum(&mut self, cfg: &StageConfig) {
        let mut score = cfg.completed * self.s[DONE] as i32;
        let (mut off_rank, mut top_ranks, mut empties, mut cards) = (0i32, 0u32, 0u8, 0u16);
        for c in 0..NUM_COLS {
            let n = self.s[LEN + c] as usize;
            if n == 0 {
                empties += 1;
                continue;
            }
            cards += n as u16;
            score += self.col_score[c];
            off_rank += self.col_off[c];
            let top = self.s[c * MAXC + n - 1];
            if top != BLANK && top % 13 != 0 {
                top_ranks |= 1 << (top % 13);
            }
        }
        self.ev_base = score + cfg.off_rank * off_rank / 4 + cfg.ranks * top_ranks.count_ones() as i32;
        self.ev_empties = empties;
        self.ev_cards = cards;
    }

    #[inline]
    pub fn value(&self, deals_left: usize, empty_table: &[i32; 11]) -> i32 {
        if deals_left > 0 && (self.ev_cards as usize) < NUM_COLS {
            LOST
        } else {
            self.ev_base + empty_table[(self.ev_empties as usize).min(10)]
        }
    }
}

#[inline]
fn run_len(s: &[u8], c: usize) -> usize {
    let (n, d) = (s[LEN + c] as usize, s[DOWN + c] as usize);
    if n == d {
        return 0;
    }
    let col = &s[c * MAXC..];
    let mut k = 1;
    while n - k > d {
        let (upper, lower) = (col[n - k - 1], col[n - k]);
        if upper.wrapping_sub(lower) == 1 && upper % 13 != 0 && upper > lower {
            k += 1;
        } else {
            break;
        }
    }
    k
}

#[inline]
pub fn apply_move(s: &mut [u8], from: usize, to: usize, n: usize, turned: Option<u8>) -> bool {
    let (fl, tl) = (s[LEN + from] as usize, s[LEN + to] as usize);
    let (fo, t) = (from * MAXC + fl - n, to * MAXC + tl);
    s.copy_within(fo..fo + n, t);
    s[LEN + from] = (fl - n) as u8;
    s[LEN + to] = (tl + n) as u8;
    let mut flipped = false;
    if fl - n > 0 && s[DOWN + from] as usize == fl - n {
        s[DOWN + from] -= 1;
        if let Some(x) = turned {
            s[fo - 1] = x;
        }
        flipped = true;
    }
    remove_if_complete(s, to, turned) || flipped
}

#[inline]
pub fn remove_if_complete(s: &mut [u8], c: usize, turned: Option<u8>) -> bool {
    let n = s[LEN + c] as usize;
    if n < 13 || s[c * MAXC + n - 1] % 13 != 0 || run_len(s, c) < 13 {
        return false;
    }
    s[LEN + c] = (n - 13) as u8;
    s[DONE] += 1;
    if n - 13 > 0 && s[DOWN + c] as usize == n - 13 {
        s[DOWN + c] -= 1;
        if let Some(x) = turned {
            s[c * MAXC + n - 14] = x;
        }
        return true;
    }
    false
}

fn move_pieces(
    s: &mut [u8],
    from: usize,
    to: usize,
    sizes: &[u8],
    lo: usize,
    hi: usize,
    free: &[u8],
    f: usize,
    out: &mut Option<&mut Vec<u8>>,
    flip: &mut bool,
) {
    let k = hi - lo;
    if k == 0 {
        return;
    }
    if k == 1 {
        if apply_move(s, from, to, sizes[lo] as usize, Some(BLANK)) {
            *flip = true;
        }
        if let Some(out) = out {
            out.extend([from as u8, to as u8, sizes[lo]]);
        }
        return;
    }
    let (t, mid) = (free[f] as usize, lo + k - (k >> 1));
    move_pieces(s, from, t, sizes, mid, hi, free, f + 1, out, flip);
    move_pieces(s, from, to, sizes, lo, mid, free, f + 1, out, flip);
    move_pieces(s, t, to, sizes, mid, hi, free, f + 1, out, flip);
}

enum Mode {
    Nodes,
    Peek { empty_table: [i32; 11], deals: usize, best: [i32; 2] },
}

#[derive(Debug)]
pub enum Decision<L> {
    Line(L),
    Deal,
    Stuck,
}

#[derive(Default, Clone)]
pub struct Tempo {
    pub dealing: bool,
    pub turns: bool,
    pub value: i32,
    pub work: u64,
    pub plan: Vec<Vec<u8>>,
    pub plan_value: i32,
    pub plan_dealing: bool,
}

pub struct Search {
    seen: Seen,
    pub nodes: Vec<Node>,
    pub count: usize,
    steps: Vec<u8>,
    frontier: Vec<u32>,
    keys: Vec<u64>,
    keep: Vec<bool>,
}

impl Default for Search {
    fn default() -> Search {
        Search {
            seen: Seen { cap: 1 << 14, table: vec![[0; 3]; 1 << 14], gen: 0, count: 0 },
            nodes: vec![BLANK_NODE; 4096],
            count: 0,
            steps: Vec::new(),
            frontier: Vec::new(),
            keys: Vec::new(),
            keep: Vec::new(),
        }
    }
}

impl Search {
    #[inline]
    fn room(&mut self, k: usize) {
        if k >= self.nodes.len() {
            let n = self.nodes.len();
            self.nodes.resize(2 * n, BLANK_NODE);
        }
    }

    fn expand(&mut self, i: usize, splits: u8, require: u16, cfg: &StageConfig, mode: &mut Mode) {
        let p0 = self.nodes[i];
        let s = &p0.s;
        let mut empty_cols = [0u8; NUM_COLS];
        let mut ne = 0;
        let mut on_rank = [0u16; 14];
        for c in 0..NUM_COLS {
            let n = s[LEN + c] as usize;
            if n == 0 {
                empty_cols[ne] = c as u8;
                ne += 1;
            } else {
                on_rank[(s[c * MAXC + n - 1] % 13) as usize] |= 1 << c;
            }
        }
        let mut sizes = [0u8; MAXC];
        let mut free = [0u8; NUM_COLS];
        let mut tmp = [0u8; 2 * MAXC];
        for from in 0..NUM_COLS {
            let (n, d) = (s[LEN + from] as usize, s[DOWN + from] as usize);
            if n == d {
                continue;
            }
            let col = &s[from * MAXC..(from + 1) * MAXC];
            let mut start = n - 1;
            while start > d && col[start - 1] % 13 == col[start] % 13 + 1 {
                start -= 1;
            }
            for p in start..n {
                let bottom = col[p];
                let suit = bottom / 13;
                let split = p > start && col[p - 1] / 13 == suit;
                if split && splits == 0 {
                    continue;
                }
                let mut places = on_rank[(bottom % 13 + 1) as usize] & !(1 << from);
                if ne > 0 && p != 0 && !(split && splits < 2) {
                    places |= 1 << empty_cols[0];
                }
                if places == 0 {
                    continue;
                }
                let mut np = 0;
                let mut a = p;
                while a < n {
                    let mut b = a + 1;
                    while b < n && col[b] / 13 == col[b - 1] / 13 {
                        b += 1;
                    }
                    sizes[np] = (b - a) as u8;
                    np += 1;
                    a = b;
                }
                while places != 0 {
                    let to = places.trailing_zeros() as usize;
                    places &= places - 1;
                    let tl = s[LEN + to] as usize;
                    let tcol = &s[to * MAXC..(to + 1) * MAXC];
                    if tl != 0 && split && splits < 3 && tcol[tl - 1] / 13 != suit {
                        continue;
                    }
                    if tl + n - p > MAXC {
                        continue;
                    }
                    let mut nf = 0;
                    for &e in &empty_cols[..ne] {
                        if e as usize != to {
                            free[nf] = e;
                            nf += 1;
                        }
                    }
                    if np > 1 << nf {
                        continue;
                    }
                    if require != 0 && require & (1 << from | 1 << to) == 0 {
                        continue;
                    }
                    let k = self.count;
                    self.room(k);
                    if let Mode::Peek { empty_table, deals, best } = mode {
                        let node = &mut self.nodes[k];
                        *node = p0;
                        move_pieces(&mut node.s, from, to, &sizes, 0, np, &free, 0, &mut None, &mut false);
                        node.evaluate_col(from, cfg);
                        node.evaluate_col(to, cfg);
                        node.evaluate_sum(cfg);
                        if *deals > 0 && (node.ev_cards as usize) < NUM_COLS {
                            continue;
                        }
                        let e_cnt = (node.ev_empties as usize).min(10);
                        best[0] = best[0].max(node.ev_base + cfg.empty_table[e_cnt]);
                        best[1] = best[1].max(node.ev_base + empty_table[e_cnt]);
                        continue;
                    }
                    let (td, nt) = (s[DOWN + to] as usize, tl + n - p);
                    let mut completes = false;
                    if nt - td >= 13 && col[n - 1] % 13 == 0 {
                        let (mut r, mut x) = (1, col[n - 1]);
                        while r < 13 {
                            if nt < r + 1 || nt - r - 1 < td {
                                break;
                            }
                            let j = nt - r - 1;
                            let y = if j >= tl { col[p + j - tl] } else { tcol[j] };
                            if y != x.wrapping_add(1) || y % 13 == 0 {
                                break;
                            }
                            x = y;
                            r += 1;
                        }
                        completes = r == 13;
                    }
                    let (mut ha, mut hb, mut fh, mut th) = (0, 0, (0, 0), (0, 0));
                    if !completes {
                        if p > 0 && p == d {
                            tmp[d - 1] = BLANK;
                            fh = col_hash(&tmp, p, d - 1);
                        } else {
                            fh = col_hash(col, p, d);
                        }
                        tmp[td..tl].copy_from_slice(&tcol[td..tl]);
                        tmp[tl..nt].copy_from_slice(&col[p..n]);
                        th = col_hash(&tmp, nt, td);
                        ha = p0.pa.wrapping_sub(p0.ca[from]).wrapping_sub(p0.ca[to]).wrapping_add(fh.0).wrapping_add(th.0);
                        hb = p0.pb.wrapping_sub(p0.cb[from]).wrapping_sub(p0.cb[to]).wrapping_add(fh.1).wrapping_add(th.1);
                        if !self.seen.insert(ha, hb) {
                            continue;
                        }
                    }
                    let node = &mut self.nodes[k];
                    *node = p0;
                    let at = self.steps.len();
                    let mut flip = false;
                    move_pieces(&mut node.s, from, to, &sizes, 0, np, &free, 0, &mut Some(&mut self.steps), &mut flip);
                    if completes {
                        node.rehash_col(from);
                        node.rehash_col(to);
                        node.sum_hash();
                        if !self.seen.insert(node.pa, node.pb) {
                            self.steps.truncate(at);
                            continue;
                        }
                    } else {
                        node.ca[from] = fh.0;
                        node.cb[from] = fh.1;
                        node.ca[to] = th.0;
                        node.cb[to] = th.1;
                        node.pa = ha;
                        node.pb = hb;
                    }
                    self.count += 1;
                    node.parent = i as u32;
                    node.step = (at as u32, self.steps.len() as u32);
                    node.leaf = flip;
                    node.touched = p0.touched | 1 << from | 1 << to;
                    node.evaluate_col(from, cfg);
                    node.evaluate_col(to, cfg);
                    node.evaluate_sum(cfg);
                }
            }
        }
    }

    pub fn search(&mut self, root: &[u8; SIZE], cfg: &StageConfig, splits: u8, beam: usize) {
        self.nodes[0].s.copy_from_slice(root);
        self.steps.clear();
        self.search_from(0, cfg, splits, cfg.max_steps, beam);
    }

    fn search_from(&mut self, r: usize, cfg: &StageConfig, splits: u8, max_steps: usize, beam: usize) {
        self.count = r + 1;
        self.room(self.count);
        let root = &mut self.nodes[r];
        for c in 0..NUM_COLS {
            root.rehash_col(c);
        }
        root.sum_hash();
        self.seen.reset();
        self.seen.insert(root.pa, root.pb);
        root.parent = u32::MAX;
        root.leaf = false;
        root.touched = 0;
        root.evaluate(cfg);
        let mut frontier = std::mem::take(&mut self.frontier);
        frontier.clear();
        frontier.push(r as u32);
        for depth in 0..max_steps {
            let first = self.count;
            for &i in &frontier {
                let require = if cfg.touch && depth > 0 { self.nodes[i as usize].touched } else { 0 };
                self.expand(i as usize, splits, require, cfg, &mut Mode::Nodes);
            }
            frontier.clear();
            frontier.extend((first..self.count).filter(|&k| !self.nodes[k].leaf).map(|k| k as u32));
            if beam > 0 && frontier.len() > beam {
                let m = frontier.len();
                self.keep.clear();
                self.keep.resize(self.count - first, false);
                for (empty_table, n) in [(&cfg.empty_table, beam - (beam >> 1)), (&cfg.deal_empty_table, beam >> 1)] {
                    self.keys.clear();
                    self.keys.extend(frontier.iter().map(|&k| {
                        let node = &self.nodes[k as usize];
                        let sc = node.ev_base + empty_table[(node.ev_empties as usize).min(10)];
                        ((sc as i64 + 1_073_741_824) as u64) << 21 | (2_097_151 - k as u64)
                    }));
                    if n < m {
                        self.keys.select_nth_unstable(m - n);
                    }
                    for &key in &self.keys[m - n..] {
                        self.keep[2_097_151 - (key & 2_097_151) as usize - first] = true;
                    }
                }
                frontier.retain(|&k| self.keep[k as usize - first]);
            }
            if frontier.is_empty() {
                break;
            }
        }
        self.frontier = frontier;
    }

    fn expect_flips(&mut self, deals_left: usize, visited: &Keys, cfg: &StageConfig, other_empty: &[i32; 11], unseen: &[u8; 52]) -> Vec<(usize, [i32; 2])> {
        let n = self.count;
        let mut picked: Vec<usize> = Vec::new();
        for empty_table in [&cfg.empty_table, other_empty] {
            let mut leaves: Vec<(i32, usize)> = (1..n)
                .filter(|&k| self.nodes[k].leaf)
                .map(|k| (self.nodes[k].value(deals_left, empty_table), k))
                .filter(|&(v, k)| v > LOST && !visited.contains(&key_of(self.nodes[k].pa, self.nodes[k].pb)))
                .collect();
            leaves.sort_unstable_by_key(|&(v, k)| (std::cmp::Reverse(v), k));
            for &(_, k) in leaves.iter().take(cfg.expect_top) {
                if !picked.contains(&k) {
                    picked.push(k);
                }
            }
        }
        let mut out = Vec::new();
        if picked.is_empty() {
            return out;
        }
        let total: i64 = unseen.iter().map(|&x| x as i64).sum();
        if total == 0 {
            return out;
        }
        let steps = self.steps.len();
        for k in picked {
            let s = &self.nodes[k].s;
            let Some(at) = (0..NUM_COLS).find_map(|c| {
                let len = s[LEN + c] as usize;
                (len > 0 && s[DOWN + c] as usize + 1 == len && s[c * MAXC + len - 1] == BLANK).then(|| c * MAXC + len - 1)
            }) else {
                continue;
            };
            let mut sum = [0i64; 2];
            for card in 0..52 {
                if unseen[card] == 0 {
                    continue;
                }
                self.room(n);
                self.nodes[n] = self.nodes[k];
                self.nodes[n].s[at] = card as u8;
                let mut best = [LOST; 2];
                if cfg.expect_steps == 1 {
                    self.count = n + 1;
                    let node = &mut self.nodes[n];
                    node.evaluate(cfg);
                    if !(deals_left > 0 && (node.ev_cards as usize) < NUM_COLS) {
                        let e_cnt = (node.ev_empties as usize).min(10);
                        best = [node.ev_base + cfg.empty_table[e_cnt], node.ev_base + other_empty[e_cnt]];
                    }
                    let mut mode = Mode::Peek { empty_table: *other_empty, deals: deals_left, best };
                    self.expand(n, cfg.splits, 0, cfg, &mut mode);
                    if let Mode::Peek { best: b, .. } = mode {
                        best = b;
                    }
                } else {
                    self.search_from(n, cfg, cfg.splits, cfg.expect_steps, cfg.expect_beam);
                    for node in &self.nodes[n..self.count] {
                        if deals_left > 0 && (node.ev_cards as usize) < NUM_COLS {
                            continue;
                        }
                        let e_cnt = (node.ev_empties as usize).min(10);
                        best[0] = best[0].max(node.ev_base + cfg.empty_table[e_cnt]);
                        best[1] = best[1].max(node.ev_base + other_empty[e_cnt]);
                    }
                    self.steps.truncate(steps);
                }
                for m in 0..2 {
                    sum[m] += unseen[card] as i64 * best[m].max(LOST / 2) as i64;
                }
            }
            out.push((k, [(sum[0] / total) as i32, (sum[1] / total) as i32]));
        }
        self.count = n;
        out
    }

    pub fn line_to(&self, mut k: usize) -> Vec<Vec<u8>> {
        let mut steps = Vec::new();
        while k != 0 {
            let (a, b) = self.nodes[k].step;
            steps.push(self.steps[a as usize..b as usize].to_vec());
            k = self.nodes[k].parent as usize;
        }
        steps.reverse();
        steps
    }

    pub fn decide_steps(
        &mut self,
        root: &[u8; SIZE],
        deals_left: usize,
        visited: &Keys,
        tempo: &mut Tempo,
        cfg: &StageConfig,
        unseen: impl FnOnce() -> [u8; 52],
    ) -> Decision<Vec<Vec<u8>>> {
        if root[DONE] >= 8 {
            return Decision::Stuck;
        }
        let other_empty = if deals_left > 0 { &cfg.deal_empty_table } else { &cfg.end_empty_table };
        let widen = cfg.deal_splits != 0 && cfg.deal_splits != cfg.splits;

        let find_fill = |s: &Search| -> usize {
            let (mut at, mut most) = (0, 0);
            for k in 1..s.count {
                let node = &s.nodes[k];
                if node.ev_empties != 0 || visited.contains(&key_of(node.pa, node.pb)) {
                    continue;
                }
                let v = node.value(deals_left, other_empty);
                if at == 0 || v > most {
                    at = k;
                    most = v;
                }
            }
            if at != 0 && most > LOST { at } else { 0 }
        };

        let mut ran_base = false;
        let mut saved_base_fill: Option<(Vec<Vec<u8>>, bool, i32)> = None;
        let mut expected: Vec<(usize, [i32; 2])> = Vec::new();

        if !tempo.dealing || !widen {
            self.search(root, cfg, cfg.splits, cfg.beam);
            tempo.work += self.count as u64;
            ran_base = true;
            if cfg.expect_top > 0 {
                expected = self.expect_flips(deals_left, visited, cfg, other_empty, &unseen());
            }
            if !tempo.dealing {
                let count = self.count;
                let nodes = &self.nodes;
                let (mut best, mut best_score) = (0, nodes[0].value(deals_left, &cfg.empty_table));
                for k in 1..count {
                    let sc = match expected.iter().find(|x| x.0 == k) {
                        Some(x) => x.1[0],
                        None => nodes[k].value(deals_left, &cfg.empty_table),
                    };
                    if sc > best_score && !visited.contains(&key_of(nodes[k].pa, nodes[k].pb)) {
                        best = k;
                        best_score = sc;
                    }
                }
                if best != 0 {
                    tempo.turns = nodes[best].leaf;
                    tempo.value = best_score;
                    return Decision::Line(self.line_to(best));
                }
            }
            if widen && deals_left > 0 && self.nodes[0].ev_empties > 0 {
                let fk = find_fill(self);
                if fk != 0 {
                    saved_base_fill = Some((
                        self.line_to(fk),
                        self.nodes[fk].leaf,
                        self.nodes[fk].value(deals_left, other_empty),
                    ));
                }
            }
        }

        if widen {
            self.search(root, cfg, cfg.deal_splits, cfg.beam);
            tempo.work += self.count as u64;
        }

        {
            let dcount = self.count;
            let nodes = &self.nodes;
            let (mut best, mut best_score) = (0, nodes[0].value(deals_left, other_empty));
            for k in 1..dcount {
                let mut sc = if widen {
                    nodes[k].value(deals_left, other_empty)
                } else {
                    match expected.iter().find(|x| x.0 == k) {
                        Some(x) => x.1[1],
                        None => nodes[k].value(deals_left, other_empty),
                    }
                };
                if sc > LOST && nodes[k].leaf {
                    sc += cfg.deal_flip;
                }
                if sc > best_score && !visited.contains(&key_of(nodes[k].pa, nodes[k].pb)) {
                    best = k;
                    best_score = sc;
                }
            }
            if best != 0 {
                tempo.dealing = true;
                tempo.turns = nodes[best].leaf;
                tempo.value = best_score;
                return Decision::Line(self.line_to(best));
            }
        }

        if deals_left == 0 {
            return Decision::Stuck;
        }
        if self.nodes[0].ev_empties == 0 {
            return Decision::Deal;
        }

        tempo.dealing = true;
        if widen {
            if ran_base {
                if let Some((line, leaf, val)) = saved_base_fill {
                    tempo.turns = leaf;
                    tempo.value = val;
                    return Decision::Line(line);
                }
                // No base-splits fill existed; reuse current `deal_splits` tree if it already matches `(splits=3, beam>=100)`.
                let k = if cfg.deal_splits == 3 && cfg.beam >= 100 {
                    find_fill(self)
                } else {
                    self.search(root, cfg, 3, cfg.beam.max(100));
                    tempo.work += self.count as u64;
                    find_fill(self)
                };
                if k == 0 {
                    return Decision::Stuck;
                }
                tempo.turns = self.nodes[k].leaf;
                tempo.value = self.nodes[k].value(deals_left, other_empty);
                return Decision::Line(self.line_to(k));
            }

            let mut wide_fill = None;
            if cfg.deal_splits == 3 && cfg.beam >= 100 {
                let wk = find_fill(self);
                if wk != 0 {
                    wide_fill = Some((
                        self.line_to(wk),
                        self.nodes[wk].leaf,
                        self.nodes[wk].value(deals_left, other_empty),
                    ));
                }
            }
            self.search(root, cfg, cfg.splits, cfg.beam);
            tempo.work += self.count as u64;
            let k = find_fill(self);
            if k != 0 {
                tempo.turns = self.nodes[k].leaf;
                tempo.value = self.nodes[k].value(deals_left, other_empty);
                return Decision::Line(self.line_to(k));
            }
            if let Some((line, leaf, val)) = wide_fill {
                tempo.turns = leaf;
                tempo.value = val;
                return Decision::Line(line);
            }
            if cfg.deal_splits == 3 && cfg.beam >= 100 {
                return Decision::Stuck;
            }
            self.search(root, cfg, 3, cfg.beam.max(100));
            tempo.work += self.count as u64;
            let k = find_fill(self);
            if k == 0 {
                return Decision::Stuck;
            }
            tempo.turns = self.nodes[k].leaf;
            tempo.value = self.nodes[k].value(deals_left, other_empty);
            return Decision::Line(self.line_to(k));
        }

        let mut k = find_fill(self);
        if k == 0 {
            self.search(root, cfg, 3, cfg.beam.max(100));
            tempo.work += self.count as u64;
            k = find_fill(self);
            if k == 0 {
                return Decision::Stuck;
            }
        }
        tempo.turns = self.nodes[k].leaf;
        tempo.value = self.nodes[k].value(deals_left, other_empty);
        Decision::Line(self.line_to(k))
    }

    pub fn choose(
        &mut self,
        root: &[u8; SIZE],
        deals_left: usize,
        visited: &Keys,
        tempo: &mut Tempo,
        cfg: &StageConfig,
        unseen: impl FnOnce() -> [u8; 52],
    ) -> Decision<Vec<u8>> {
        let line = match self.decide_steps(root, deals_left, visited, tempo, cfg, unseen) {
            Decision::Line(line) => line,
            Decision::Deal => return Decision::Deal,
            Decision::Stuck => return Decision::Stuck,
        };
        if cfg.replan == 0 {
            return Decision::Line(line.concat());
        }
        if tempo.plan.is_empty() || tempo.dealing != tempo.plan_dealing || tempo.value > tempo.plan_value {
            tempo.plan = line;
            tempo.plan_value = tempo.value;
            tempo.plan_dealing = tempo.dealing;
        }
        let n = cfg.replan.min(tempo.plan.len());
        Decision::Line(tempo.plan.drain(..n).flatten().collect())
    }

    /// Deep progress-focused rescue search for 1-suit and 2-suit games (`suits != 4`) when
    /// standard heuristic search gets `Decision::Stuck` (at `stock == 0`) or is about to `Deal`.
    pub fn rescue_line(
        &mut self,
        root: &[u8; SIZE],
        deals_left: usize,
        visited: &Keys,
        tempo: &mut Tempo,
        suits: u8,
        before_deal: bool,
    ) -> Option<Vec<u8>> {
        if suits == 4 || root[DONE] >= 8 {
            return None;
        }
        let rcfg = StageConfig {
            max_steps: if before_deal { 12 } else { 16 },
            touch: false,
            beam: if before_deal { 350 } else { 600 },
            replan: 0,
            expect_top: 0,
            expect_steps: 1,
            expect_beam: 20,
            splits: if !before_deal && suits == 2 { 3 } else { 2 },
            deal_splits: 0,
            completed: 10_000,
            hidden: 400,
            empty_table: concave_empty_table(500, 350, 150),
            deal_empty_table: concave_empty_table(500, 350, 150),
            end_empty_table: concave_empty_table(500, 350, 150),
            deal_flip: 0,
            same: 4,
            off: if suits == 1 { 0 } else { -4 },
            off_rank: 0,
            king: 10,
            ranks: 6,
            run_sq: 1,
            wrong: 0,
            clear: 80,
            hidden_sq: -8,
            dig: 40,
            rescue_suits: 0,
            rescue_deal: false,
        };
        self.search(root, &rcfg, rcfg.splits, rcfg.beam);
        tempo.work += self.count as u64;

        let root_done = root[DONE];
        let root_empties = self.nodes[0].ev_empties;
        let mut best_k = 0usize;
        let mut best_rank = (0u8, 0u8, 0u8, i32::MIN);

        for k in 1..self.count {
            let node = &self.nodes[k];
            if deals_left > 0 && (node.ev_cards as usize) < NUM_COLS {
                continue;
            }
            if visited.contains(&key_of(node.pa, node.pb)) {
                continue;
            }
            let done_gain = node.s[DONE].saturating_sub(root_done);
            let flipped = node.leaf as u8;
            let empty_gain = node.ev_empties.saturating_sub(root_empties);
            let accepted = if !before_deal {
                done_gain > 0 || flipped != 0 || empty_gain > 0
            } else {
                done_gain > 0
                    || (flipped != 0 && node.ev_empties >= root_empties)
                    || (empty_gain > 0 && node.ev_empties >= 1)
            };
            if !accepted {
                continue;
            }
            let val = node.value(deals_left, &rcfg.empty_table);
            let rank = (done_gain, flipped, empty_gain, val);
            if best_k == 0 || rank > best_rank {
                best_k = k;
                best_rank = rank;
            }
        }
        if best_k == 0 {
            None
        } else {
            tempo.plan.clear();
            tempo.dealing = false;
            tempo.plan_dealing = false;
            tempo.plan_value = i32::MIN;
            tempo.turns = self.nodes[best_k].leaf;
            tempo.value = 0;
            Some(self.line_to(best_k).concat())
        }
    }

    /// Play a full game (or up to `to_show` / `stop_at_deals`) in a determinized world.
    /// Returns `(stopped_at_reveal, total_work)`.
    pub fn play_on(
        &mut self,
        s: &mut [u8; SIZE],
        stock: &[u8],
        mut left: usize,
        cfg: &[StageConfig; 6],
        mut moves: Option<&mut Vec<u8>>,
        to_show: bool,
        dealing: bool,
    ) -> (bool, u64) {
        let mut visited = Keys::default();
        let mut tempo = Tempo { dealing, ..Tempo::default() };
        let mut played = 0usize;
        let progress = |s: &[u8; SIZE], left: usize| {
            (s[DOWN..DOWN + NUM_COLS].iter().map(|&d| d as usize).sum::<usize>(), left, s[DONE])
        };
        while s[DONE] < 8 && played < 5000 {
            let before = progress(s, left);
            let unseen = || {
                let mut counts = [0u8; 52];
                for c in 0..NUM_COLS {
                    for &card in &s[c * MAXC..c * MAXC + s[DOWN + c] as usize] {
                        if card < 52 {
                            counts[card as usize] += 1;
                        }
                    }
                }
                for &card in &stock[..left] {
                    if card < 52 {
                        counts[card as usize] += 1;
                    }
                }
                counts
            };
            let st = &cfg[(left / NUM_COLS).min(5)];
            let mut d = self.choose(s, left / NUM_COLS, &visited, &mut tempo, st, unseen);
            if st.rescue_suits != 0 {
                match &d {
                    Decision::Stuck => {
                        if let Some(line) = self.rescue_line(s, left / NUM_COLS, &visited, &mut tempo, st.rescue_suits, false) {
                            d = Decision::Line(line);
                        }
                    }
                    Decision::Deal if st.rescue_deal && left >= NUM_COLS => {
                        let hid: usize = s[DOWN..DOWN + NUM_COLS].iter().map(|&x| x as usize).sum();
                        if hid > 0 {
                            if let Some(line) = self.rescue_line(s, left / NUM_COLS, &visited, &mut tempo, st.rescue_suits, true) {
                                d = Decision::Line(line);
                            }
                        }
                    }
                    _ => {}
                }
            }
            visited.insert(key_of(self.nodes[0].pa, self.nodes[0].pb));
            match d {
                Decision::Stuck => break,
                Decision::Deal => {
                    played += 1;
                    if let Some(moves) = &mut moves {
                        moves.extend([255, 255, 255]);
                    }
                    if left < NUM_COLS || (0..NUM_COLS).any(|c| s[LEN + c] as usize >= MAXC) {
                        break;
                    }
                    for c in 0..NUM_COLS {
                        left -= 1;
                        s[c * MAXC + s[LEN + c] as usize] = stock[left];
                        s[LEN + c] += 1;
                    }
                    for c in 0..NUM_COLS {
                        remove_if_complete(s, c, None);
                    }
                }
                Decision::Line(line) => {
                    for mv in line.chunks_exact(3) {
                        let turned = apply_move(s, mv[0] as usize, mv[1] as usize, mv[2] as usize, None);
                        if let Some(moves) = &mut moves {
                            moves.extend_from_slice(mv);
                        }
                        if turned && to_show {
                            return (true, tempo.work);
                        }
                    }
                    played += line.len() / 3;
                }
            }
            let after = progress(s, left);
            if after != before {
                tempo.dealing = false;
                tempo.plan.clear();
                if to_show && (after.0, after.1) != (before.0, before.1) {
                    return (true, tempo.work);
                }
            }
        }
        (false, tempo.work)
    }

    /// Zero-allocation `next_kind` matching `spider::vnet::next_kind` bit-for-bit.
    pub fn next_kind(&mut self, enc: &[u8; ENC], suits: u8) -> u8 {
        if enc[NUM_COLS * ROWS + 1] >= 8 {
            return 0;
        }
        let mut s = [0u8; SIZE];
        for c in 0..NUM_COLS {
            let codes = &enc[c * ROWS..(c + 1) * ROWS];
            let mut n = 0usize;
            let mut d = 0usize;
            for &x in codes {
                if x == 0 {
                    break;
                }
                if x == 2 {
                    return 0;
                }
                if x == 1 {
                    s[c * MAXC + n] = BLANK;
                    d += 1;
                } else {
                    s[c * MAXC + n] = x - 3;
                }
                n += 1;
            }
            s[LEN + c] = n as u8;
            s[DOWN + c] = d as u8;
        }
        s[DONE] = enc[NUM_COLS * ROWS + 1];
        let deals_left = enc[NUM_COLS * ROWS] as usize;
        let cfg = StageConfig::fast(suits);
        let mut tempo = Tempo::default();
        let visited = Keys::default();
        match self.decide_steps(&s, deals_left, &visited, &mut tempo, &cfg, || [0u8; 52]) {
            Decision::Line(_) => 1 + tempo.turns as u8 + 2 * tempo.dealing as u8,
            Decision::Deal => 5,
            Decision::Stuck => 6,
        }
    }

    /// Full-board (`MAXC=48`, zero 32-card truncation) public `next_kind` for `SPV4`.
    /// Masks face-down slots `0..d` to `BLANK` so hidden cards can never influence decisions.
    pub fn next_kind_obs(&mut self, root: &[u8; SIZE], deals_left: usize, suits: u8) -> u8 {
        if root[DONE] >= 8 {
            return 0;
        }
        let mut s = *root;
        for c in 0..NUM_COLS {
            let n = (s[LEN + c] as usize).min(MAXC);
            let d = (s[DOWN + c] as usize).min(n);
            for i in 0..d {
                s[c * MAXC + i] = BLANK;
            }
            for i in d..n {
                if s[c * MAXC + i] == BLANK {
                    return 0;
                }
            }
        }
        let cfg = StageConfig::fast(suits);
        let mut tempo = Tempo::default();
        let visited = Keys::default();
        match self.decide_steps(&s, deals_left, &visited, &mut tempo, &cfg, || [0u8; 52]) {
            Decision::Line(_) => 1 + tempo.turns as u8 + 2 * tempo.dealing as u8,
            Decision::Deal => 5,
            Decision::Stuck => 6,
        }
    }

    /// Extract candidate lines for `AdvNet` ranking or multi-world comparison.
    /// Candidate 0 is ALWAYS the base `decide` full line (`moves` + `tempo.plan` or `Deal`),
    /// and `play_first` is the immediate slice (`moves` or `Deal`) to execute if base wins.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_candidates(
        &mut self,
        root: &[u8; SIZE],
        deals_left: usize,
        visited: &Keys,
        tempo: &mut Tempo,
        cfg: &StageConfig,
        unseen: &[u8; 52],
        extra_improve: usize,
        extra_deal: usize,
        max_flips: usize,
        _per_col_flip: usize,
        include_splits_unlock: bool,
        include_deal: bool,
        max_cands: usize,
    ) -> (Vec<Vec<u8>>, Option<Vec<u8>>) {
        let mut base_tempo = tempo.clone();
        let (first_full, play_now) = match self.choose(root, deals_left, visited, &mut base_tempo, cfg, || *unseen) {
            Decision::Line(moves) => {
                let mut full = moves.clone();
                full.extend(base_tempo.plan.iter().flatten().copied());
                (full, moves)
            }
            Decision::Deal => (vec![255, 255, 255], vec![255, 255, 255]),
            Decision::Stuck => return (Vec::new(), None),
        };
        *tempo = base_tempo;

        let mut out: Vec<Vec<u8>> = vec![first_full.clone()];
        let mut ends: Vec<u64> = Vec::new();
        ends.push(endpoint_key(root, &first_full));

        self.search(root, cfg, cfg.splits, cfg.beam);
        let n = self.count;
        let other_empty = if deals_left > 0 { &cfg.deal_empty_table } else { &cfg.end_empty_table };

        let fresh: Vec<usize> = (1..n)
            .filter(|&k| !visited.contains(&key_of(self.nodes[k].pa, self.nodes[k].pb)))
            .collect();

        let mut push_node = |search: &Search, out: &mut Vec<Vec<u8>>, k: usize| {
            if out.len() >= max_cands {
                return;
            }
            let h = key_of(search.nodes[k].pa, search.nodes[k].pb);
            if !ends.contains(&h) {
                ends.push(h);
                out.push(search.line_to(k).concat());
            }
        };

        // 1. Next-best improving lines (normal mode)
        let base_norm = self.nodes[0].value(deals_left, &cfg.empty_table);
        let mut ranked_norm: Vec<(i32, usize)> = fresh
            .iter()
            .map(|&k| (self.nodes[k].value(deals_left, &cfg.empty_table), k))
            .filter(|&(sc, _)| sc > base_norm)
            .collect();
        ranked_norm.sort_unstable_by_key(|&(sc, k)| (std::cmp::Reverse(sc), k));
        for &(_, k) in ranked_norm.iter().take(extra_improve + 1) {
            push_node(self, &mut out, k);
        }

        // 2. Next-best about-to-deal / endgame lines (on the same `cfg.splits` tree, matching `pimc.rs`)
        let base_other = self.nodes[0].value(deals_left, other_empty);
        let mut ranked_other: Vec<(i32, usize)> = fresh
            .iter()
            .map(|&k| (self.nodes[k].value(deals_left, other_empty), k))
            .filter(|&(sc, _)| sc > base_other)
            .collect();
        ranked_other.sort_unstable_by_key(|&(sc, k)| (std::cmp::Reverse(sc), k));
        for &(_, k) in ranked_other.iter().take(extra_deal + 1) {
            push_node(self, &mut out, k);
        }

        // 3. Best flip line for each set of flipped columns (`u16` bitmask, matching `pimc.rs:231-251`)
        let mut best_by_mask: Vec<(u16, i32, usize)> = Vec::new();
        for &k in &fresh {
            if !self.nodes[k].leaf {
                continue;
            }
            let sc = self.nodes[k].value(deals_left, &cfg.empty_table);
            if sc <= LOST {
                continue;
            }
            let mask: u16 = (0..NUM_COLS)
                .filter(|&c| self.nodes[k].s[DOWN + c] < root[DOWN + c])
                .fold(0u16, |m, c| m | (1u16 << c));
            if mask == 0 {
                continue;
            }
            match best_by_mask.iter_mut().find(|b| b.0 == mask) {
                Some(b) if b.1 >= sc => {}
                Some(b) => *b = (mask, sc, k),
                None => best_by_mask.push((mask, sc, k)),
            }
        }
        best_by_mask.sort_unstable_by_key(|&(_, sc, k)| (std::cmp::Reverse(sc), k));
        for &(_, _, k) in best_by_mask.iter().take(max_flips) {
            push_node(self, &mut out, k);
        }

        // 4. Optional unlocking lines via splits (splits=3, shallow beam)
        if include_splits_unlock && out.len() < max_cands {
            let split_cfg = StageConfig { max_steps: 10, beam: 120, expect_top: 0, splits: 3, ..*cfg };
            self.search(root, &split_cfg, 3, 120);
            let root_empties = (0..NUM_COLS).filter(|&c| root[LEN + c] == 0).count() as u8;
            let mut unlock: Vec<(i32, usize)> = (1..self.count)
                .filter(|&k| {
                    let node = &self.nodes[k];
                    !visited.contains(&key_of(node.pa, node.pb))
                        && (node.leaf || node.ev_empties > root_empties || node.s[DONE] > root[DONE])
                })
                .map(|k| (self.nodes[k].value(deals_left, &cfg.empty_table), k))
                .filter(|&(sc, _)| sc > LOST)
                .collect();
            unlock.sort_unstable_by_key(|&(sc, k)| (std::cmp::Reverse(sc), k));
            for &(_, k) in unlock.iter().take(2) {
                push_node(self, &mut out, k);
            }
        }

        // 5. Optional immediate Deal candidate
        if include_deal && deals_left > 0 && (0..NUM_COLS).all(|c| root[LEN + c] > 0) && out.len() < max_cands {
            let deal_bytes = vec![255u8, 255, 255];
            if !out.contains(&deal_bytes) {
                out.push(deal_bytes);
            }
        }

        (out, Some(play_now))
    }

    /// Collect top `most` lines that turn a card (at most `per_col` per flipped column),
    /// matching upstream `strong.rs::candidates` leaf selection.
    pub fn leaf_lines(
        &mut self,
        root: &[u8; SIZE],
        deals_left: usize,
        visited: &Keys,
        cfg: &StageConfig,
        most: usize,
        per_col: usize,
    ) -> Vec<Vec<u8>> {
        self.search(root, cfg, cfg.splits, cfg.beam);
        let n = self.count;
        let mut leaves: Vec<(i32, usize, usize)> = Vec::new();
        for k in 1..n {
            if !self.nodes[k].leaf || visited.contains(&key_of(self.nodes[k].pa, self.nodes[k].pb)) {
                continue;
            }
            let sc = self.nodes[k].value(deals_left, &cfg.empty_table);
            if sc <= LOST {
                continue;
            }
            if let Some(col) = (0..NUM_COLS).find(|&c| self.nodes[k].s[DOWN + c] < root[DOWN + c]) {
                leaves.push((sc, k, col));
            }
        }
        leaves.sort_unstable_by_key(|&(sc, k, _)| (std::cmp::Reverse(sc), k));

        let mut per_col_cnt = [0usize; NUM_COLS];
        let mut out = Vec::with_capacity(most);
        for &(_, k, col) in &leaves {
            if out.len() >= most {
                break;
            }
            if per_col_cnt[col] >= per_col {
                continue;
            }
            per_col_cnt[col] += 1;
            out.push(truncate_to_reveal(root, &self.line_to(k).concat()));
        }
        out
    }

    /// Play purely public moves from `obs` until the first card flip or deal.
    /// Zero hidden or stock information is ever inspected.
    pub fn play_stretch_public(
        &mut self,
        obs: &crate::state::PublicObs,
        visited: &Keys,
        stages: &[StageConfig; 6],
        dealing: bool,
    ) -> Option<Vec<u8>> {
        let mut s = obs.s;
        let mut local_visited = visited.clone();
        let mut tempo = Tempo { dealing, ..Tempo::default() };
        let unseen = obs.unseen_counts();
        let deals_left = obs.stock_n / NUM_COLS;
        let mut moves_out: Vec<u8> = Vec::new();

        for _ in 0..40 {
            if moves_out.len() / 3 >= 60 {
                break;
            }
            let step_done = s[DONE];
            local_visited.insert(masked_key(&s));
            let st = &stages[deals_left.min(5)];
            let mut d = self.choose(&s, deals_left, &local_visited, &mut tempo, st, || unseen);
            if st.rescue_suits != 0 && moves_out.is_empty() && matches!(d, Decision::Stuck) {
                if let Some(line) = self.rescue_line(&s, deals_left, &local_visited, &mut tempo, st.rescue_suits, false) {
                    d = Decision::Line(line);
                }
            }
            match d {
                Decision::Deal => {
                    if deals_left > 0 && (0..NUM_COLS).all(|c| s[LEN + c] > 0 && (s[LEN + c] as usize) < MAXC) {
                        moves_out.extend_from_slice(&[255, 255, 255]);
                        return Some(moves_out);
                    }
                    break;
                }
                Decision::Stuck => break,
                Decision::Line(bytes) => {
                    for mv in bytes.chunks_exact(3) {
                        if mv[0] == 255 {
                            if deals_left > 0 && (0..NUM_COLS).all(|c| s[LEN + c] > 0 && (s[LEN + c] as usize) < MAXC) {
                                moves_out.extend_from_slice(&[255, 255, 255]);
                                return Some(moves_out);
                            }
                            return if moves_out.is_empty() { None } else { Some(moves_out) };
                        }
                        let (from, to, count) = (mv[0] as usize, mv[1] as usize, mv[2] as usize);
                        if s[LEN + to] as usize + count > MAXC {
                            return if moves_out.is_empty() { None } else { Some(moves_out) };
                        }
                        let flipped = apply_move(&mut s, from, to, count, Some(BLANK));
                        moves_out.extend_from_slice(mv);
                        if flipped {
                            return Some(moves_out);
                        }
                    }
                    if s[DONE] != step_done {
                        tempo = Tempo::default();
                    }
                }
            }
        }
        if moves_out.is_empty() { None } else { Some(moves_out) }
    }

    /// Extract stretch-to-reveal candidates:
    /// - cand 0: base full stretch to next reveal or deal
    /// - cand 1: board preparation stretch for dealing (`dealing=true`) + Deal
    /// - cand 2..: top distinct card-flipping lines (plus endgame improving lines when stock==0)
    #[allow(clippy::too_many_arguments)]
    pub fn extract_stretch_candidates(
        &mut self,
        obs: &crate::state::PublicObs,
        visited: &Keys,
        stages: &[StageConfig; 6],
        max_flips: usize,
        per_col: usize,
        include_deal_prep: bool,
        max_cands: usize,
    ) -> Vec<Vec<u8>> {
        let mut out: Vec<Vec<u8>> = Vec::new();
        let mut seen_keys: Vec<(u64, bool)> = Vec::new();
        let push_unique = |out: &mut Vec<Vec<u8>>, seen_keys: &mut Vec<(u64, bool)>, cand: Vec<u8>| {
            if cand.is_empty() || out.len() >= max_cands {
                return;
            }
            let key = (endpoint_key(&obs.s, &cand), cand.ends_with(&[255, 255, 255]));
            if !seen_keys.contains(&key) {
                seen_keys.push(key);
                out.push(cand);
            }
        };

        if let Some(base) = self.play_stretch_public(obs, visited, stages, false) {
            push_unique(&mut out, &mut seen_keys, base);
        }
        if include_deal_prep && obs.stock_n >= NUM_COLS {
            if let Some(deal_prep) = self.play_stretch_public(obs, visited, stages, true) {
                push_unique(&mut out, &mut seen_keys, deal_prep);
            }
        }

        let deals_left = obs.stock_n / NUM_COLS;
        let cfg = &stages[deals_left.min(5)];
        if obs.total_hidden() > 0 && max_flips > 0 {
            let flips = self.leaf_lines(&obs.s, deals_left, visited, cfg, max_flips, per_col);
            for line in flips {
                push_unique(&mut out, &mut seen_keys, line);
            }
        }

        out
    }

    /// Expanded non-destructive candidate extractor for Phase 4 (`M1+`):
    /// includes `cand 0`, `cand 1` (`dealing=true`), explicit `Deal ([255,255,255])`,
    /// `leaf_lines`, `splits=3` unlocking lines, `rescue_line`, and `hidden==0` improving lines.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_stretch_candidates_v2(
        &mut self,
        obs: &crate::state::PublicObs,
        visited: &Keys,
        stages: &[StageConfig; 6],
        max_flips: usize,
        per_col: usize,
        include_deal_prep: bool,
        max_cands: usize,
    ) -> Vec<Vec<u8>> {
        let mut out: Vec<Vec<u8>> = Vec::new();
        let mut seen_keys: Vec<(u64, bool)> = Vec::new();
        let push_unique = |out: &mut Vec<Vec<u8>>, seen_keys: &mut Vec<(u64, bool)>, cand: Vec<u8>| {
            if cand.is_empty() || out.len() >= max_cands {
                return;
            }
            let key = (endpoint_key(&obs.s, &cand), cand.ends_with(&[255, 255, 255]));
            if !seen_keys.contains(&key) {
                seen_keys.push(key);
                out.push(cand);
            }
        };

        if let Some(base) = self.play_stretch_public(obs, visited, stages, false) {
            push_unique(&mut out, &mut seen_keys, base);
        }
        if include_deal_prep && obs.stock_n >= NUM_COLS {
            if let Some(deal_prep) = self.play_stretch_public(obs, visited, stages, true) {
                push_unique(&mut out, &mut seen_keys, deal_prep);
            }
        }

        let deals_left = obs.stock_n / NUM_COLS;
        let can_deal = obs.stock_n >= NUM_COLS
            && (0..NUM_COLS).all(|c| obs.s[LEN + c] > 0 && (obs.s[LEN + c] as usize) < MAXC);
        if can_deal {
            push_unique(&mut out, &mut seen_keys, vec![255, 255, 255]);
        }

        let cfg = &stages[deals_left.min(5)];
        if obs.total_hidden() > 0 && max_flips > 0 {
            let flips = self.leaf_lines(&obs.s, deals_left, visited, cfg, max_flips, per_col);
            for line in flips {
                push_unique(&mut out, &mut seen_keys, line);
            }
        } else if obs.total_hidden() == 0 && out.len() < max_cands {
            // Fix blind spot when all tableau cards are already face-up and stock may remain.
            self.search(&obs.s, cfg, cfg.splits, cfg.beam);
            let mut improving: Vec<(i32, usize)> = (1..self.count)
                .filter(|&k| !visited.contains(&key_of(self.nodes[k].pa, self.nodes[k].pb)))
                .map(|k| (self.nodes[k].value(deals_left, &cfg.empty_table), k))
                .filter(|&(sc, _)| sc > LOST)
                .collect();
            improving.sort_unstable_by_key(|&(sc, k)| (std::cmp::Reverse(sc), k));
            for &(_, k) in improving.iter().take(4) {
                let raw = self.line_to(k).concat();
                push_unique(&mut out, &mut seen_keys, truncate_to_reveal(&obs.s, &raw));
            }
        }

        if out.len() < max_cands {
            let split_cfg = StageConfig {
                max_steps: 10,
                beam: 120,
                expect_top: 0,
                splits: 3,
                ..*cfg
            };
            self.search(&obs.s, &split_cfg, 3, 120);
            let root_empties = (0..NUM_COLS).filter(|&c| obs.s[LEN + c] == 0).count() as u8;
            let mut unlock: Vec<(i32, usize)> = (1..self.count)
                .filter(|&k| {
                    let node = &self.nodes[k];
                    !visited.contains(&key_of(node.pa, node.pb))
                        && (node.leaf || node.ev_empties > root_empties || node.s[DONE] > obs.s[DONE])
                })
                .map(|k| (self.nodes[k].value(deals_left, &cfg.empty_table), k))
                .filter(|&(sc, _)| sc > LOST)
                .collect();
            unlock.sort_unstable_by_key(|&(sc, k)| (std::cmp::Reverse(sc), k));
            for &(_, k) in unlock.iter().take(2) {
                let raw = self.line_to(k).concat();
                push_unique(&mut out, &mut seen_keys, truncate_to_reveal(&obs.s, &raw));
            }
        }

        if out.len() < max_cands && obs.suits != 4 && obs.total_hidden() > 0 {
            let mut r_tempo = Tempo::default();
            if let Some(line) = self.rescue_line(&obs.s, deals_left, visited, &mut r_tempo, obs.suits, false) {
                push_unique(&mut out, &mut seen_keys, truncate_to_reveal(&obs.s, &line));
            }
        }

        out
    }
}

#[inline]
pub fn endpoint_key(root: &[u8; SIZE], cand: &[u8]) -> u64 {
    if cand == [255, 255, 255] {
        return masked_key(root) ^ 0xDEAD_BEEF_CAFE_BABEu64;
    }
    let mut s = *root;
    for mv in cand.chunks_exact(3) {
        if mv[0] == 255 {
            break;
        }
        apply_move(&mut s, mv[0] as usize, mv[1] as usize, mv[2] as usize, Some(BLANK));
    }
    masked_key(&s)
}

#[inline]
pub fn truncate_to_reveal(root: &[u8; SIZE], cand: &[u8]) -> Vec<u8> {
    if cand == [255, 255, 255] {
        return cand.to_vec();
    }
    let mut s = *root;
    let mut n = 0usize;
    for mv in cand.chunks_exact(3) {
        n += 3;
        if mv[0] == 255 {
            break;
        }
        if apply_move(&mut s, mv[0] as usize, mv[1] as usize, mv[2] as usize, Some(BLANK)) {
            break;
        }
    }
    cand[..n].to_vec()
}

pub fn encode_compact(s: &[u8; SIZE], deals_left: usize, out: &mut [u8; ENC]) {
    out.fill(0);
    for c in 0..NUM_COLS {
        let n = s[LEN + c] as usize;
        let d = s[DOWN + c] as usize;
        let start = n.saturating_sub(ROWS);
        for (r, i) in (start..n).enumerate() {
            let card = s[c * MAXC + i];
            out[c * ROWS + r] = if i < d {
                1
            } else if card == BLANK {
                2
            } else {
                3 + card
            };
        }
    }
    out[NUM_COLS * ROWS] = deals_left as u8;
    out[NUM_COLS * ROWS + 1] = s[DONE];
}
