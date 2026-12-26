//! Compact zero-allocation board layout, public-information validation, and world determinization.

use crate::game::{Card, Game, Move, BLANK as CARD_BLANK, NUM_COLS};

pub const MAXC: usize = 48;
pub const BLANK: u8 = 255;
pub const LEN: usize = NUM_COLS * MAXC;
pub const DOWN: usize = LEN + NUM_COLS;
pub const DONE: usize = DOWN + NUM_COLS;
pub const SIZE: usize = DONE + 1;

/// SplitMix64 PRNG for world sampling (strictly independent of any deal seed).
#[derive(Clone, Copy)]
pub struct Rng(pub u64);

impl Rng {
    #[inline]
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Public observation representation using canonical suit order (0=♠,1=♥,2=♦,3=♣).
#[derive(Clone)]
pub struct PublicObs {
    pub s: [u8; SIZE],
    pub done: [u8; 4],
    pub stock_n: usize,
    pub suits: u8,
}

impl PublicObs {
    /// Validate strict public observation invariants:
    /// - valid suit count (1, 2, 4) and stock_n (0..=50, multiple of 10)
    /// - every face-down card slot equals BLANK (255)
    /// - every face-up card is within 0..13*suits
    /// - total cards (tableau + stock + 13*completed) == 104 and counts do not exceed per-suit copies
    pub fn validate(&self) -> bool {
        if !matches!(self.suits, 1 | 2 | 4) || self.stock_n > 50 || self.stock_n % 10 != 0 {
            return false;
        }
        let max_sets = 8 / self.suits;
        let mut completed_total = 0u8;
        let mut remaining = [0i32; 52];
        for suit in 0..4usize {
            let d = self.done[suit];
            if (suit >= self.suits as usize && d != 0) || d > max_sets {
                return false;
            }
            completed_total += d;
            if suit < self.suits as usize {
                for r in 0..13 {
                    remaining[suit * 13 + r] = (max_sets - d) as i32;
                }
            }
        }
        if completed_total != self.s[DONE] {
            return false;
        }
        let mut total = self.stock_n + 13 * completed_total as usize;
        for c in 0..NUM_COLS {
            let n = self.s[LEN + c] as usize;
            let d = self.s[DOWN + c] as usize;
            if n > MAXC || d > n || (n > 0 && d == n) {
                return false;
            }
            total += n;
            for i in 0..n {
                let card = self.s[c * MAXC + i];
                if i < d {
                    if card != BLANK {
                        return false;
                    }
                } else {
                    if card >= 13 * self.suits {
                        return false;
                    }
                    remaining[card as usize] -= 1;
                    if remaining[card as usize] < 0 {
                        return false;
                    }
                }
            }
        }
        total == 104
    }

    pub fn unseen_counts(&self) -> [u8; 52] {
        let mut rem = [0i32; 52];
        let max_sets = 8 / self.suits;
        for suit in 0..self.suits as usize {
            let copies = (max_sets - self.done[suit]) as i32;
            for r in 0..13 {
                rem[suit * 13 + r] = copies;
            }
        }
        for c in 0..NUM_COLS {
            let n = self.s[LEN + c] as usize;
            let d = self.s[DOWN + c] as usize;
            for i in d..n {
                let card = self.s[c * MAXC + i];
                if card < 52 {
                    rem[card as usize] -= 1;
                }
            }
        }
        let mut out = [0u8; 52];
        for i in 0..52 {
            out[i] = rem[i].max(0) as u8;
        }
        out
    }

    pub fn total_hidden(&self) -> usize {
        (0..NUM_COLS).map(|c| self.s[DOWN + c] as usize).sum()
    }

    pub fn to_game_masked(&self) -> Game {
        let mut columns = Vec::with_capacity(NUM_COLS);
        let mut face_down = [0usize; NUM_COLS];
        for c in 0..NUM_COLS {
            let n = self.s[LEN + c] as usize;
            let d = self.s[DOWN + c] as usize;
            face_down[c] = d;
            let mut col = Vec::with_capacity(n.max(16));
            for i in 0..n {
                col.push(if i < d { CARD_BLANK } else { Card(self.s[c * MAXC + i]) });
            }
            columns.push(col);
        }
        let mut completed = Vec::with_capacity(self.s[DONE] as usize);
        for (suit, &cnt) in self.done.iter().enumerate() {
            for _ in 0..cnt {
                completed.push(suit as u8);
            }
        }
        let mut g = Game::new(self.suits, 0);
        g.columns = columns;
        g.face_down = face_down;
        g.stock = vec![CARD_BLANK; self.stock_n];
        g.completed = completed;
        g
    }

    /// Determinize unseen slots (hidden tableau slots + stock) cleanly from public multiset.
    pub fn determinize(&self, seed: u64, bag_buf: &mut Vec<u8>) -> ([u8; SIZE], [u8; 50]) {
        let counts = self.unseen_counts();
        bag_buf.clear();
        for (card, &cnt) in counts.iter().enumerate() {
            for _ in 0..cnt {
                bag_buf.push(card as u8);
            }
        }
        let mut rng = Rng(seed ^ 0xA076_1D64_78BD_642F);
        for i in (1..bag_buf.len()).rev() {
            let j = rng.below(i + 1);
            bag_buf.swap(i, j);
        }
        let mut board = self.s;
        let mut idx = 0usize;
        for c in 0..NUM_COLS {
            let d = board[DOWN + c] as usize;
            for i in 0..d {
                board[c * MAXC + i] = bag_buf[idx];
                idx += 1;
            }
        }
        let mut stock = [0u8; 50];
        for i in 0..self.stock_n {
            stock[i] = bag_buf[idx];
            idx += 1;
        }
        (board, stock)
    }

    /// Zero-bias multi-slot systematic stratified determinization for up to 4 top-flipped slots.
    /// Keeps `bag_buf` strictly sorted by `(rank, suit)` via `remove()` across slots so every
    /// world remains an exact uniform sample without replacement over the unseen multiset.
    pub fn determinize_stratified_multi(
        &self,
        base_seed: u64,
        world_idx: usize,
        block_size: usize,
        primary_slots: &[(usize, usize)],
        bag_buf: &mut Vec<u8>,
    ) -> ([u8; SIZE], [u8; 50]) {
        let mut slots = [(0usize, 0usize); 4];
        let mut slots_n = 0usize;
        for &(c, r) in primary_slots {
            if c < NUM_COLS && r < self.s[DOWN + c] as usize && !slots[..slots_n].contains(&(c, r)) {
                slots[slots_n] = (c, r);
                slots_n += 1;
                if slots_n == 4 {
                    break;
                }
            }
        }
        if slots_n > 0 && block_size >= 2 {
            let counts = self.unseen_counts();
            bag_buf.clear();
            for rank in 0..13usize {
                for suit in 0..self.suits as usize {
                    let card = suit * 13 + rank;
                    for _ in 0..counts[card] {
                        bag_buf.push(card as u8);
                    }
                }
            }
            if bag_buf.len() >= slots_n {
                let block_id = world_idx / block_size;
                let pos = world_idx % block_size;
                let mut picked = [((0usize, 0usize), 0u8); 4];
                for s_idx in 0..slots_n {
                    let u = bag_buf.len();
                    let mut brng = Rng(
                        base_seed
                            ^ (((block_id as u64) << 4) ^ s_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
                    );
                    let u0 = ((brng.next() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                    let mut stack_perm = [0usize; 16];
                    let mut heap_perm;
                    let perm: &mut [usize] = if block_size <= 16 {
                        for i in 0..block_size {
                            stack_perm[i] = i;
                        }
                        &mut stack_perm[..block_size]
                    } else {
                        heap_perm = (0..block_size).collect::<Vec<_>>();
                        &mut heap_perm
                    };
                    for i in (1..block_size).rev() {
                        let k = brng.below(i + 1);
                        perm.swap(i, k);
                    }
                    let j = perm[pos];
                    let idx = ((((u0 + j as f64) / block_size as f64) * u as f64).floor() as usize).min(u - 1);
                    let card = bag_buf.remove(idx);
                    picked[s_idx] = (slots[s_idx], card);
                }

                let mut rng = Rng(base_seed ^ (world_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                for i in (1..bag_buf.len()).rev() {
                    let k = rng.below(i + 1);
                    bag_buf.swap(i, k);
                }

                let mut board = self.s;
                let mut cur = 0usize;
                for c in 0..NUM_COLS {
                    let d = board[DOWN + c] as usize;
                    for i in 0..d {
                        if let Some(&(_, card)) = picked[..slots_n].iter().find(|&&(slot, _)| slot == (c, i)) {
                            board[c * MAXC + i] = card;
                        } else {
                            board[c * MAXC + i] = bag_buf[cur];
                            cur += 1;
                        }
                    }
                }
                let mut stock = [0u8; 50];
                for i in 0..self.stock_n {
                    stock[i] = bag_buf[cur];
                    cur += 1;
                }
                return (board, stock);
            }
        }
        let mut r_rng = Rng(base_seed ^ (world_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let ws = r_rng.next();
        self.determinize(ws, bag_buf)
    }

    pub fn determinize_stratified(
        &self,
        base_seed: u64,
        world_idx: usize,
        block_size: usize,
        primary_slot: Option<(usize, usize)>,
        bag_buf: &mut Vec<u8>,
    ) -> ([u8; SIZE], [u8; 50]) {
        match primary_slot {
            Some(slot) => self.determinize_stratified_multi(base_seed, world_idx, block_size, &[slot], bag_buf),
            None => self.determinize_stratified_multi(base_seed, world_idx, block_size, &[], bag_buf),
        }
    }

    /// Determinize into a full `Game` (for solver / endgame analysis).
    pub fn determinize_game(&self, seed: u64) -> Game {
        let mut bag = Vec::with_capacity(104);
        let (board, stock_arr) = self.determinize(seed, &mut bag);
        let mut g = self.to_game_masked();
        for c in 0..NUM_COLS {
            let d = self.s[DOWN + c] as usize;
            for i in 0..d {
                g.columns[c][i] = Card(board[c * MAXC + i]);
            }
        }
        g.stock = stock_arr[..self.stock_n].iter().map(|&x| Card(x)).collect();
        g
    }
}

/// Apply compact 3-byte moves `(from, to, count)` or `(255, 255, 255)` for deal on a masked or full board.
/// Wait: `Move` converter helper.
#[inline]
pub fn moves_to_bytes(s: &[u8], moves: &[Move]) -> Vec<u8> {
    let mut tmp_len = [0u8; NUM_COLS];
    tmp_len.copy_from_slice(&s[LEN..LEN + NUM_COLS]);
    let mut out = Vec::with_capacity(moves.len() * 3);
    for &mv in moves {
        match mv {
            Move::Deal => out.extend_from_slice(&[255, 255, 255]),
            Move::Move { from, to, count } => {
                out.extend_from_slice(&[from as u8, to as u8, count as u8]);
                tmp_len[from] -= count as u8;
                tmp_len[to] += count as u8;
            }
        }
    }
    out
}

#[inline]
pub fn bytes_to_moves(bytes: &[u8]) -> Vec<Move> {
    bytes
        .chunks_exact(3)
        .map(|mv| {
            if mv[0] == 255 {
                Move::Deal
            } else {
                Move::Move { from: mv[0] as usize, to: mv[1] as usize, count: mv[2] as usize }
            }
        })
        .collect()
}

pub fn from_game_to_compact(g: &Game) -> PublicObs {
    let mut s = [0u8; SIZE];
    let mut done = [0u8; 4];
    for &suit in &g.completed {
        if (suit as usize) < 4 {
            done[suit as usize] += 1;
        }
    }
    s[DONE] = g.completed.len() as u8;
    for c in 0..NUM_COLS {
        let n = g.columns[c].len();
        assert!(n <= MAXC);
        s[LEN + c] = n as u8;
        s[DOWN + c] = g.face_down[c] as u8;
        for (i, &card) in g.columns[c].iter().enumerate() {
            s[c * MAXC + i] = if i < g.face_down[c] { BLANK } else { card.0 };
        }
    }
    PublicObs { s, done, stock_n: g.stock.len(), suits: g.suits }
}
