//! Sufficient unsolvability certificates (zero false positives).
//! Adapted from the verified mathematical certificates in daniel-ziegler/spider.

use crate::game::{DEAL_SIZE, NUM_COLS};

pub(crate) fn top_rank_dead(cols: [&[u8]; NUM_COLS], down: [usize; NUM_COLS], limit: u64) -> (bool, u64) {
    if cols.iter().any(|c| c.is_empty()) {
        return (false, 0);
    }
    let mut tops = [0u8; 14];
    let mut left = [0u8; NUM_COLS];
    for c in 0..NUM_COLS {
        tops[(cols[c][cols[c].len() - 1] % 13) as usize] += 1;
        left[c] = cols[c].len() as u8;
    }
    let mut game = Units { cols, down, seen: Vec::new(), nodes: 0, limit };
    let event = game.event(left, tops);
    (!event, game.nodes)
}

struct Units<'a> {
    cols: [&'a [u8]; NUM_COLS],
    down: [usize; NUM_COLS],
    seen: Vec<[u8; NUM_COLS]>,
    nodes: u64,
    limit: u64,
}

impl Units<'_> {
    fn unit(&self, c: usize, left: u8) -> usize {
        let col = self.cols[c];
        let mut u = left as usize - 1;
        while u > self.down[c] && col[u - 1] == col[u] + 1 && col[u] % 13 != 12 {
            u -= 1;
        }
        u
    }

    fn event(&mut self, mut left: [u8; NUM_COLS], tops: [u8; 14]) -> bool {
        self.nodes += 1;
        if self.nodes > self.limit {
            return true;
        }
        let mut steps = [(0usize, 0u8, 0usize, 0usize); NUM_COLS];
        let mut n;
        loop {
            n = 0;
            let mut free = false;
            for c in 0..NUM_COLS {
                let u = self.unit(c, left[c]);
                let rank = (self.cols[c][u] % 13) as usize;
                if tops[rank + 1] == 0 {
                    continue;
                }
                if u == 0 {
                    return true;
                }
                let under = (self.cols[c][u - 1] % 13) as usize;
                if under == rank + 1 {
                    left[c] = u as u8;
                    free = true;
                } else {
                    steps[n] = (c, u as u8, rank + 1, under);
                    n += 1;
                }
            }
            if !free {
                break;
            }
        }
        if self.completable(&left) {
            return true;
        }
        if self.seen.contains(&left) {
            return false;
        }
        self.seen.push(left);
        for &(c, u, takes, gives) in &steps[..n] {
            let (mut l, mut t) = (left, tops);
            l[c] = u;
            t[takes] -= 1;
            t[gives] += 1;
            if self.event(l, t) {
                return true;
            }
        }
        false
    }

    fn completable(&self, left: &[u8; NUM_COLS]) -> bool {
        let starts: [usize; NUM_COLS] = std::array::from_fn(|c| self.unit(c, left[c]));
        (0..NUM_COLS).any(|c| {
            let king = self.cols[c][starts[c]];
            if king % 13 != 12 {
                return false;
            }
            let lowest = self.cols[c][left[c] as usize - 1];
            (king - 12..lowest).all(|card| (0..NUM_COLS).any(|j| self.cols[j][starts[j] + 1..].contains(&card)))
        })
    }
}

pub(crate) fn lost(cols: [&[u8]; NUM_COLS], down: [usize; NUM_COLS], deals: &[[u8; DEAL_SIZE]], limit: u64) -> (bool, u64) {
    lost_unseen(cols, down, deals, &Unseen::default(), limit)
}

#[derive(Default)]
pub struct Unseen {
    pub hidden: [usize; NUM_COLS],
    pub cards: [u8; 13],
    pub values: u64,
}

/// Proves a position lost for ALL possible assignments of unseen face-down cards.
/// `seen_down[c]` is the number of unseen face-down cards in column `c`.
/// Nothing is proved if stock cards are unseen (`!g.stock.is_empty() && !stock_seen`).
pub fn lost_for_all(g: &crate::game::Game, seen_down: [usize; NUM_COLS], stock_seen: bool, limit: u64) -> (bool, u64) {
    if !g.stock.is_empty() && !stock_seen {
        return (false, 0);
    }
    let mut cols: Vec<Vec<u8>> = g.columns.iter().map(|c| c.iter().map(|k| k.0).collect()).collect();
    let deals = crate::solver::stock_deals(g);
    let mut unseen = Unseen { hidden: seen_down, ..Default::default() };
    for c in 0..NUM_COLS {
        assert!(seen_down[c] <= g.face_down[c]);
        for v in &mut cols[c][..seen_down[c]] {
            if *v < 52 {
                unseen.cards[(*v % 13) as usize] += 1;
                unseen.values |= 1 << *v;
            }
            *v = 255;
        }
    }
    lost_unseen(std::array::from_fn(|c| cols[c].as_slice()), g.face_down, &deals, &unseen, limit)
}

/// Fast direct proof from a masked public board + unseen card multiset (no dummy deal needed).
pub fn lost_for_all_public(
    cols: [&[u8]; NUM_COLS],
    down: [usize; NUM_COLS],
    unseen_counts: &[u8; 52],
    limit: u64,
) -> (bool, u64) {
    let mut unseen = Unseen { hidden: down, ..Default::default() };
    for (card, &cnt) in unseen_counts.iter().enumerate() {
        if cnt > 0 {
            unseen.cards[card % 13] += cnt;
            unseen.values |= 1u64 << card;
        }
    }
    lost_unseen(cols, down, &[], &unseen, limit)
}

fn lost_unseen(cols: [&[u8]; NUM_COLS], down: [usize; NUM_COLS], deals: &[[u8; DEAL_SIZE]], unseen: &Unseen, limit: u64) -> (bool, u64) {
    if deals.len() > MAX_DEALS {
        return (false, 0);
    }
    let mut st = Dealt {
        left: [0; NUM_COLS],
        base: [0; NUM_COLS],
        tops: [0; 14],
        ever: 0,
        deals: 0,
        in_place: [0; MAX_DEALS],
        pool: [[0; 13]; MAX_DEALS],
        under: None,
        shown: [0; NUM_COLS],
        unseen: unseen.cards,
        unseen_moved: 0,
    };
    for c in 0..NUM_COLS {
        st.left[c] = cols[c].len() as u8;
        match cols[c].last() {
            Some(&v) => {
                st.tops[(v % 13) as usize] += 1;
                st.ever |= 1 << (v % 13);
            }
            None => st.ever = ANY_RANK,
        }
    }
    let mut game = Dealing {
        cols,
        down,
        deals,
        hidden: unseen.hidden,
        values: unseen.values,
        seen: Default::default(),
        nodes: 0,
        limit,
    };
    let event = game.event(st);
    (!event, game.nodes)
}

const MAX_DEALS: usize = 5;
const ANY_RANK: u16 = 0x3FFF;

#[derive(Clone, PartialEq, Eq, Hash)]
struct Dealt {
    left: [u8; NUM_COLS],
    base: [u8; NUM_COLS],
    tops: [u8; 14],
    ever: u16,
    deals: u8,
    in_place: [u16; MAX_DEALS],
    pool: [[u8; 13]; MAX_DEALS],
    under: Option<std::rc::Rc<[[u64; NUM_COLS]; MAX_DEALS]>>,
    shown: [u8; NUM_COLS],
    unseen: [u8; 13],
    unseen_moved: u16,
}

struct Dealing<'a> {
    cols: [&'a [u8]; NUM_COLS],
    down: [usize; NUM_COLS],
    deals: &'a [[u8; DEAL_SIZE]],
    hidden: [usize; NUM_COLS],
    values: u64,
    seen: std::collections::HashSet<Dealt, std::hash::BuildHasherDefault<Mixer>>,
    nodes: u64,
    limit: u64,
}

#[derive(Default)]
struct Mixer(u64);

impl std::hash::Hasher for Mixer {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(word)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        self.0 ^= self.0 >> 29;
    }
}

#[inline]
fn of_rank(cards: u64, rank: usize) -> u64 {
    cards & (0x0000_0080_0400_2001u64 << rank)
}

#[derive(Clone, Copy, PartialEq)]
enum Under {
    Nothing,
    Rank(usize),
    Unseen,
}

impl Dealing<'_> {
    fn unit(&self, c: usize, left: u8) -> usize {
        let col = self.cols[c];
        let mut u = left as usize - 1;
        while u > self.down[c] && col[u - 1] == col[u] + 1 && col[u] % 13 != 12 {
            u -= 1;
        }
        u
    }

    fn top_unit(&self, st: &Dealt, c: usize) -> (usize, usize, Under) {
        let left = st.left[c] as usize;
        let (u, rank) = if left <= self.hidden[c] {
            (left - 1, st.shown[c] as usize - 1)
        } else {
            let u = self.unit(c, st.left[c]);
            (u, (self.cols[c][u] % 13) as usize)
        };
        let under = match u {
            0 => Under::Nothing,
            _ if u <= self.hidden[c] => Under::Unseen,
            _ => Under::Rank((self.cols[c][u - 1] % 13) as usize),
        };
        (u, rank, under)
    }

    fn dealt_on(&self, st: &Dealt, c: usize) -> Option<usize> {
        (0..st.deals as usize).rev().find(|&j| st.in_place[j] >> c & 1 == 1)
    }

    fn stem_tops(&self, st: &Dealt, c: usize) -> u64 {
        let (col, left) = (self.cols[c], st.left[c] as usize);
        if left <= self.hidden[c] {
            return of_rank(self.values, st.shown[c] as usize - 1);
        }
        (self.unit(c, st.left[c])..left)
            .filter(|&i| i == left - 1 || st.ever >> (col[i + 1] % 13 + 1) & 1 == 1)
            .fold(0, |a, i| a | 1 << col[i])
    }

    fn moved(&self, st: &Dealt) -> u64 {
        let mut cards = 0u64;
        for c in 0..NUM_COLS {
            let (col, left) = (self.cols[c], st.left[c] as usize);
            for &v in &col[left.max(self.hidden[c])..] {
                cards |= 1 << v;
            }
            if left > self.hidden[c] {
                let u = self.unit(c, st.left[c]);
                if let Some(i) = (u + 1..left).find(|&i| st.ever >> (col[i] % 13 + 1) & 1 == 1) {
                    for &v in &col[i..left] {
                        cards |= 1 << v;
                    }
                }
            }
        }
        for j in 0..st.deals as usize {
            for c in 0..NUM_COLS {
                if st.in_place[j] >> c & 1 == 0 {
                    cards |= 1 << self.deals[j][c];
                }
            }
        }
        for rank in 0..13 {
            if st.unseen_moved >> rank & 1 == 1 {
                cards |= of_rank(self.values, rank);
            }
        }
        cards
    }

    fn event(&mut self, start: Dealt) -> bool {
        let mut stack = vec![start];
        while let Some(mut st) = stack.pop() {
            self.nodes += 1;
            if self.nodes > self.limit {
                return true;
            }
            let from = stack.len();
            if self.step(&mut st, &mut stack) {
                return true;
            }
            stack[from..].reverse();
        }
        false
    }

    fn uncover(&self, mut t: Dealt, c: usize, u: usize, under: Under, stack: &mut Vec<Dealt>) {
        if (t.left[c] as usize) <= self.hidden[c] {
            t.unseen_moved |= 1 << (t.shown[c] - 1);
        }
        t.left[c] = u as u8;
        t.shown[c] = 0;
        match under {
            Under::Nothing => stack.push(t),
            Under::Rank(a) => {
                t.tops[a] += 1;
                t.ever |= 1 << a;
                stack.push(t);
            }
            Under::Unseen => {
                for rank in 0..13 {
                    if t.unseen[rank] > 0 {
                        let mut t = t.clone();
                        t.unseen[rank] -= 1;
                        t.shown[c] = rank as u8 + 1;
                        t.tops[rank] += 1;
                        t.ever |= 1 << rank;
                        stack.push(t);
                    }
                }
            }
        }
    }

    fn step(&mut self, st: &mut Dealt, stack: &mut Vec<Dealt>) -> bool {
        loop {
            let mut free = false;
            for c in 0..NUM_COLS {
                if st.left[c] == 0 || self.dealt_on(st, c).is_some() {
                    continue;
                }
                let (u, rank, under) = self.top_unit(st, c);
                if st.tops[rank + 1] > 0 && under == Under::Rank(rank + 1) {
                    st.left[c] = u as u8;
                    free = true;
                }
            }
            if !free {
                break;
            }
        }
        let dealt_all = st.deals as usize == self.deals.len();
        let alike = |st: &Dealt, c: usize| st.left[c] == 0 && self.dealt_on(st, c).is_none();
        if dealt_all && st.left.contains(&0) {
            let (mut which, mut bases, mut n) = ([0; NUM_COLS], [0u8; NUM_COLS], 0);
            for c in 0..NUM_COLS {
                if alike(st, c) {
                    (which[n], bases[n]) = (c, st.base[c]);
                    n += 1;
                }
            }
            bases[..n].sort_unstable();
            for i in 0..n {
                st.base[which[i]] = bases[i];
            }
        }
        let (mut empties, mut n) = ([0; NUM_COLS], 0);
        for c in 0..NUM_COLS {
            if st.left[c] == 0 && st.base[c] == 0 {
                empties[n] = c;
                n += 1;
            }
        }
        let mut empty = &empties[..n];
        if !empty.is_empty() {
            st.ever = ANY_RANK;
        }
        let moved = self.moved(st);
        if self.completable(st, moved) {
            return true;
        }
        if !self.seen.insert(st.clone()) {
            return false;
        }
        let can_deal = !dealt_all && empty.is_empty();
        if dealt_all {
            empty = &empty[..empty.len().min(1)];
        }
        for c in 0..NUM_COLS {
            if let Some(j) = self.dealt_on(st, c) {
                let card = self.deals[j][c];
                let rank = (card % 13) as usize;
                let under = st.under.as_ref().expect("dealt")[j][c];
                if rank < 12 && st.pool[j][rank + 1] > 0 && under >> (card + 1) & 1 == 1 {
                    let mut t = st.clone();
                    t.in_place[j] &= !(1 << c);
                    t.pool[j][rank + 1] -= 1;
                    stack.push(t);
                }
                for gives in 0..13 {
                    if st.pool[j][gives] == 0 || of_rank(under, gives) == 0 {
                        continue;
                    }
                    let mut t = st.clone();
                    t.in_place[j] &= !(1 << c);
                    t.pool[j][gives] -= 1;
                    t.tops[gives] += 1;
                    t.ever |= 1 << gives;
                    if st.tops[rank + 1] > 0 {
                        let mut t = t.clone();
                        t.tops[rank + 1] -= 1;
                        stack.push(t);
                    }
                    for &e in empty {
                        let mut t = t.clone();
                        t.base[e] = rank as u8 + 1;
                        stack.push(t);
                    }
                }
                continue;
            }
            if st.left[c] == 0 {
                let b = st.base[c] as usize;
                if b > 0 && st.tops[b] > 0 {
                    let mut t = st.clone();
                    t.base[c] = 0;
                    t.tops[b] -= 1;
                    stack.push(t);
                }
                continue;
            }
            let (u, rank, under) = self.top_unit(st, c);
            if st.tops[rank + 1] > 0 {
                let mut t = st.clone();
                t.tops[rank + 1] -= 1;
                self.uncover(t, c, u, under, stack);
            }
            if under != Under::Nothing {
                for &e in empty {
                    let mut t = st.clone();
                    t.base[e] = rank as u8 + 1;
                    self.uncover(t, c, u, under, stack);
                }
            }
        }
        for &e in empty {
            let mut loose = moved;
            for c in 0..NUM_COLS {
                if st.left[c] as usize > self.hidden[c] && self.dealt_on(st, c).is_none() {
                    for &v in &self.cols[c][self.unit(c, st.left[c]) + 1..st.left[c] as usize] {
                        loose |= 1 << v;
                    }
                }
            }
            for rank in 0..12 {
                if of_rank(loose, rank) != 0 {
                    let mut t = st.clone();
                    t.base[e] = rank as u8 + 1;
                    t.tops[rank + 1] += 1;
                    stack.push(t);
                }
            }
        }
        if can_deal {
            let j = st.deals as usize;
            let mut t = st.clone();
            let mut under = st.under.as_deref().copied().unwrap_or([[0; NUM_COLS]; MAX_DEALS]);
            for c in 0..NUM_COLS {
                let mut top = match self.dealt_on(st, c) {
                    Some(k) => 1u64 << self.deals[k][c],
                    None if st.left[c] > 0 => self.stem_tops(st, c),
                    None => of_rank(moved, st.base[c] as usize - 1),
                };
                for rank in (1..13).rev() {
                    if of_rank(top, rank) != 0 {
                        top |= of_rank(moved, rank - 1);
                    }
                }
                under[j][c] = top;
            }
            t.under = Some(std::rc::Rc::new(under));
            t.pool[j].copy_from_slice(&st.tops[..13]);
            t.tops = [0; 14];
            for c in 0..NUM_COLS {
                let rank = self.deals[j][c] % 13;
                t.tops[rank as usize] += 1;
                t.ever |= 1 << rank;
            }
            t.in_place[j] = (1 << NUM_COLS) - 1;
            t.deals += 1;
            stack.push(t);
        }
        false
    }

    fn completable(&self, st: &Dealt, moved: u64) -> bool {
        let mut refilled = 0u64;
        for j in 0..st.deals as usize {
            for c in 0..NUM_COLS {
                if st.left[c] == 0 && st.in_place[j] >> c & 1 == 1 {
                    refilled |= 1 << self.deals[j][c];
                }
            }
        }
        (0..4u8).any(|suit| {
            let (king, ace) = (suit * 13 + 12, suit * 13);
            let all = |lowest: u8, have: u64| (ace..lowest).all(|card| have >> card & 1 == 1);
            if moved >> king & 1 == 1 && all(king, moved | refilled) {
                return true;
            }
            (0..NUM_COLS).any(|c| {
                let mut dealt = 0u64;
                for j in (0..st.deals as usize).rev().filter(|&j| st.in_place[j] >> c & 1 == 1) {
                    let v = self.deals[j][c];
                    if v == king && all(king, moved | dealt) {
                        return true;
                    }
                    if v / 13 != suit {
                        return false;
                    }
                    dealt |= 1 << v;
                }
                let left = st.left[c] as usize;
                if left == 0 {
                    false
                } else if left <= self.hidden[c] {
                    st.shown[c] == 13 && self.values >> king & 1 == 1 && all(king, moved | dealt)
                } else {
                    self.cols[c][self.unit(c, st.left[c])] == king && all(self.cols[c][left - 1], moved | dealt)
                }
            })
        })
    }
}
