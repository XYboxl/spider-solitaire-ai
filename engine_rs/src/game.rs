//! Core Spider Solitaire rules, deal generator, and public-observation masking.
//! Uses canonical upstream suit ordering: 0=♠, 1=♥, 2=♦, 3=♣.

use std::fmt;

pub const NUM_COLS: usize = 10;
pub const DEAL_SIZE: usize = 10;
pub const NUM_DEALS: usize = 5;
pub const TOTAL_CARDS: usize = 104;

/// A card packed as `suit * 13 + rank`. Rank 0 = Ace .. 12 = King.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Card(pub u8);

pub const BLANK: Card = Card(255);

impl Card {
    #[inline]
    pub fn new(suit: u8, rank: u8) -> Card {
        debug_assert!(suit < 4 && rank < 13);
        Card(suit * 13 + rank)
    }

    #[inline]
    pub fn suit(self) -> u8 {
        self.0 / 13
    }

    #[inline]
    pub fn rank(self) -> u8 {
        self.0 % 13
    }

    pub fn rank_str(self) -> &'static str {
        const R: [&str; 13] = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"];
        R[self.rank() as usize]
    }

    pub fn suit_char(self) -> char {
        const S: [char; 4] = ['♠', '♥', '♦', '♣'];
        S[self.suit() as usize]
    }
}

impl fmt::Display for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == BLANK {
            write!(f, "??")
        } else {
            write!(f, "{}{}", self.rank_str(), self.suit_char())
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum Move {
    Move { from: usize, to: usize, count: usize },
    Deal,
}

impl Move {
    pub fn encode(self) -> String {
        match self {
            Move::Deal => "d".into(),
            Move::Move { from, to, count } => format!("{from}>{to}:{count}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Record {
    pub mv: Move,
    pub flips: Vec<usize>,
    pub completed: Vec<(usize, u8)>,
}

#[derive(Clone, Debug)]
pub struct Game {
    pub columns: Vec<Vec<Card>>,
    pub face_down: [usize; NUM_COLS],
    pub stock: Vec<Card>,
    pub completed: Vec<u8>,
    pub suits: u8,
    pub seed: u64,
    history: Vec<Record>,
}

#[inline]
pub fn run_len(col: &[Card], face_down: usize) -> usize {
    let n = col.len();
    if n <= face_down {
        return 0;
    }
    let top = col[n - 1];
    if top == BLANK {
        return 0;
    }
    let mut k = 1;
    while n - k > face_down {
        let upper = col[n - k - 1];
        let lower = col[n - k];
        if upper == BLANK || lower == BLANK {
            break;
        }
        if upper.suit() == lower.suit() && upper.rank() == lower.rank() + 1 {
            k += 1;
        } else {
            break;
        }
    }
    k
}

struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

impl Game {
    pub fn new(suits: u8, seed: u64) -> Game {
        assert!(matches!(suits, 1 | 2 | 4), "suits must be 1, 2, or 4");
        let mut deck: Vec<Card> = Vec::with_capacity(TOTAL_CARDS);
        for set in 0..8u8 {
            let suit = match suits {
                1 => 0,
                2 => set % 2,
                _ => set % 4,
            };
            for rank in 0..13 {
                deck.push(Card::new(suit, rank));
            }
        }
        let mut rng = SplitMix64(seed ^ 0xD1B5_4A32_D192_ED03);
        for i in (1..deck.len()).rev() {
            let j = rng.below(i + 1);
            deck.swap(i, j);
        }

        let mut columns: Vec<Vec<Card>> = (0..NUM_COLS).map(|_| Vec::with_capacity(32)).collect();
        for i in 0..54 {
            columns[i % NUM_COLS].push(deck.pop().unwrap());
        }
        let mut face_down = [0; NUM_COLS];
        for (c, col) in columns.iter().enumerate() {
            face_down[c] = col.len() - 1;
        }
        Game {
            columns,
            face_down,
            stock: deck,
            completed: Vec::new(),
            suits,
            seed,
            history: Vec::new(),
        }
    }

    pub fn from_position_text(suits: u8, text: &str) -> Option<Game> {
        let mut parts = text.trim().split(';');
        let completed: usize = parts.next()?.parse().ok()?;
        let mut columns = Vec::with_capacity(NUM_COLS);
        let mut face_down = [0; NUM_COLS];
        for fd in face_down.iter_mut() {
            let part = parts.next()?;
            let (d, cards) = part.split_once('/')?;
            *fd = d.parse().ok()?;
            let col: Vec<Card> = if cards.is_empty() {
                Vec::new()
            } else {
                cards.split(',').map(|x| x.parse::<u8>().ok().map(Card)).collect::<Option<Vec<_>>>()?
            };
            columns.push(col);
        }
        Some(Game {
            columns,
            face_down,
            stock: Vec::new(),
            completed: vec![0; completed],
            suits,
            seed: 0,
            history: Vec::new(),
        })
    }

    #[inline]
    pub fn deals_remaining(&self) -> usize {
        self.stock.len() / DEAL_SIZE
    }

    #[inline]
    pub fn move_count(&self) -> usize {
        self.history.len()
    }

    #[inline]
    pub fn is_won(&self) -> bool {
        self.completed.len() == 8
    }

    pub fn history(&self) -> &[Record] {
        &self.history
    }

    #[inline]
    pub fn run_len(&self, col: usize) -> usize {
        run_len(&self.columns[col], self.face_down[col])
    }

    pub fn check_move(&self, from: usize, to: usize, count: usize) -> Result<(), &'static str> {
        if from >= NUM_COLS || to >= NUM_COLS || from == to || count == 0 {
            return Err("invalid column or count");
        }
        if count > self.run_len(from) {
            return Err("not a same-suit descending run");
        }
        let src = &self.columns[from];
        let bottom = src[src.len() - count];
        if let Some(&top) = self.columns[to].last() {
            if top == BLANK || top.rank() != bottom.rank() + 1 {
                return Err("destination card must be one rank higher");
            }
        }
        Ok(())
    }

    pub fn check_deal(&self) -> Result<(), &'static str> {
        if self.stock.is_empty() {
            return Err("stock is empty");
        }
        if self.columns.iter().any(|c| c.is_empty()) {
            return Err("cannot deal with an empty column");
        }
        Ok(())
    }

    pub fn apply(&mut self, mv: Move) -> Result<(), &'static str> {
        let mut rec = Record { mv, flips: Vec::new(), completed: Vec::new() };
        match mv {
            Move::Move { from, to, count } => {
                self.check_move(from, to, count)?;
                let at = self.columns[from].len() - count;
                let cards: Vec<Card> = self.columns[from].drain(at..).collect();
                self.columns[to].extend(cards);
                self.flip_if_needed(from, &mut rec);
                self.collect_complete(to, &mut rec);
            }
            Move::Deal => {
                self.check_deal()?;
                for col in 0..NUM_COLS {
                    let c = self.stock.pop().unwrap();
                    self.columns[col].push(c);
                }
                for col in 0..NUM_COLS {
                    self.collect_complete(col, &mut rec);
                }
            }
        }
        self.history.push(rec);
        Ok(())
    }

    fn flip_if_needed(&mut self, col: usize, rec: &mut Record) {
        let len = self.columns[col].len();
        if len > 0 && self.face_down[col] == len {
            self.face_down[col] -= 1;
            rec.flips.push(col);
        }
    }

    fn collect_complete(&mut self, col: usize, rec: &mut Record) {
        let c = &self.columns[col];
        if let Some(&top) = c.last() {
            if top != BLANK && top.rank() == 0 && self.run_len(col) >= 13 {
                let suit = top.suit();
                let at = c.len() - 13;
                self.columns[col].truncate(at);
                self.completed.push(suit);
                rec.completed.push((col, suit));
                self.flip_if_needed(col, rec);
            }
        }
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut moves = Vec::with_capacity(32);
        for from in 0..NUM_COLS {
            let r = self.run_len(from);
            if r == 0 {
                continue;
            }
            let src = &self.columns[from];
            for count in 1..=r {
                let bottom = src[src.len() - count];
                for to in 0..NUM_COLS {
                    if to == from {
                        continue;
                    }
                    if let Some(&top) = self.columns[to].last() {
                        if top != BLANK && top.rank() == bottom.rank() + 1 {
                            moves.push(Move::Move { from, to, count });
                        }
                    } else {
                        moves.push(Move::Move { from, to, count });
                    }
                }
            }
        }
        if self.check_deal().is_ok() {
            moves.push(Move::Deal);
        }
        moves
    }
}

pub fn mask(g: &Game) -> Game {
    let mut m = g.clone();
    for c in 0..NUM_COLS {
        for card in &mut m.columns[c][..g.face_down[c]] {
            *card = BLANK;
        }
    }
    for card in &mut m.stock {
        *card = BLANK;
    }
    m
}

pub fn unseen_counts(obs: &Game) -> [u8; 52] {
    let mut count = [0u8; 52];
    for set in 0..8u8 {
        let suit = match obs.suits {
            1 => 0,
            2 => set % 2,
            _ => set % 4,
        };
        for rank in 0..13 {
            count[Card::new(suit, rank).0 as usize] += 1;
        }
    }
    for &suit in &obs.completed {
        for rank in 0..13 {
            count[Card::new(suit, rank).0 as usize] -= 1;
        }
    }
    for c in 0..NUM_COLS {
        for &card in &obs.columns[c][obs.face_down[c]..] {
            if card != BLANK && card.0 < 52 {
                count[card.0 as usize] -= 1;
            }
        }
    }
    count
}
