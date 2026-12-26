//! High-speed AVX2/FMA3 Transformer Value & Joint Policy Prior Network (`SPV3` and `SPV4`).
//! Immutable weights live in `Arc<NetWeights>`; each worker thread owns a reusable `NetScratch`.

use crate::game::NUM_COLS;
use crate::search::{apply_move, Search, StageConfig, ENC, LOST, ROWS};
use crate::state::{PublicObs, BLANK, DONE, DOWN, LEN, MAXC, SIZE};
use std::sync::Arc;

const EMPTY_ID: usize = 55;
const GLOBAL_ID: usize = 56;
const SPV3_TABLES: [usize; 12] = [57, ROWS, NUM_COLS, 6, 6, 13, 13, 2, 6, 9, 5, 7];
const SPV4_TABLES: [usize; 13] = [57, MAXC, NUM_COLS, 6, 6, 13, 13, 2, 6, 9, 5, 7, 8];

pub const SPV4_GLOBAL_DIM: usize = 60;
pub const SPV4_POL_SCALARS: usize = 8;
pub const SPV4_VERSION: u32 = 1;
pub const SPV4_FLAG_POLICY: u32 = 1 << 0;
pub const SPV4_FLAG_FP16: u32 = 1 << 1;

const CODE: usize = 0;
const ROW: usize = 1;
const COL: usize = 2;
const REL_ABOVE: usize = 3;
const REL_BELOW: usize = 4;
const RUN_ABOVE: usize = 5;
const RUN_BELOW: usize = 6;
const WHOLE: usize = 7;
const DEALS: usize = 8;
const COMPLETED: usize = 9;
const SUITS: usize = 10;
const NEXT: usize = 11;
const COL_HIDDEN: usize = 12;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NetFormat {
    Spv3,
    Spv4,
}

struct Layer {
    in_w: Vec<f32>,
    in_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    n1w: Vec<f32>,
    n1b: Vec<f32>,
    n2w: Vec<f32>,
    n2b: Vec<f32>,
}

struct PolicyHead {
    pol_d: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
}

pub struct NetWeights {
    pub format: NetFormat,
    pub d: usize,
    pub ff: usize,
    pub heads: usize,
    emb: Vec<Vec<f32>>,
    global_proj_w: Vec<f32>,
    global_proj_b: Vec<f32>,
    layers: Vec<Layer>,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
    policy: Option<PolicyHead>,
    has_avx2_fma: bool,
}

pub struct NetScratch {
    x: Vec<f32>,
    n: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    proj: Vec<f32>,
    hid: Vec<f32>,
    score: Vec<f32>,
    mix: Vec<f32>,
    h_root: Vec<f32>,
    pol_in: Vec<f32>,
    pol_hid: Vec<f32>,
}

impl NetScratch {
    pub fn new(w: &NetWeights) -> NetScratch {
        let rows = match w.format {
            NetFormat::Spv3 => ROWS,
            NetFormat::Spv4 => MAXC,
        };
        let t = NUM_COLS * rows + 1;
        let pol_d = w.policy.as_ref().map_or(0, |p| p.pol_d);
        NetScratch {
            x: vec![0.0; t * w.d],
            n: vec![0.0; t * w.d],
            qkv: vec![0.0; t * 3 * w.d],
            att: vec![0.0; t * w.d],
            proj: vec![0.0; t * w.d],
            hid: vec![0.0; t * w.ff],
            score: vec![0.0; t],
            mix: vec![0.0; w.d / w.heads],
            h_root: vec![0.0; w.d],
            pol_in: vec![0.0; 2 * w.d + SPV4_POL_SCALARS],
            pol_hid: vec![0.0; pol_d],
        }
    }
}

#[inline]
fn float16(h: u16) -> f32 {
    let (e, m) = ((h >> 10) & 31, (h & 1023) as f32);
    let v = if e == 0 {
        m * 2f32.powi(-24)
    } else if e == 31 {
        if m != 0.0 { f32::NAN } else { f32::INFINITY }
    } else {
        (m + 1024.0) * 2f32.powi(e as i32 - 25)
    };
    if h & 0x8000 != 0 { -v } else { v }
}

#[inline]
pub fn suit_slot(suits: u8) -> usize {
    match suits {
        1 => 0,
        2 => 1,
        _ => 2,
    }
}

/// Exact per-suit completed count from a determinized board `s` and remaining `stock[..left]`
/// (since each completed suit removes exactly one Ace of that suit).
#[inline]
pub fn compute_done_per_suit(s: &[u8; SIZE], stock: &[u8], suits: u8) -> [u8; 4] {
    let max_sets = 8 / suits.max(1);
    let mut aces = [0u8; 4];
    for c in 0..NUM_COLS {
        let n = s[LEN + c] as usize;
        for &card in &s[c * MAXC..c * MAXC + n] {
            if card < 52 && card % 13 == 0 {
                let su = (card / 13) as usize;
                if su < 4 {
                    aces[su] += 1;
                }
            }
        }
    }
    for &card in stock {
        if card < 52 && card % 13 == 0 {
            let su = (card / 13) as usize;
            if su < 4 {
                aces[su] += 1;
            }
        }
    }
    let mut done = [0u8; 4];
    for su in 0..suits.min(4) as usize {
        done[su] = max_sets.saturating_sub(aces[su]);
    }
    done
}

/// Compute public unseen card multiset using only face-up cards (`d..n`) and `done[4]`.
/// Never inspects face-down slots `0..d`.
#[inline]
pub fn unseen_from_board(s: &[u8; SIZE], done: &[u8; 4], suits: u8) -> [u8; 52] {
    let mut rem = [0i32; 52];
    let max_sets = (8 / suits.max(1)) as i32;
    for su in 0..suits.min(4) as usize {
        let copies = (max_sets - done[su] as i32).max(0);
        for r in 0..13 {
            rem[su * 13 + r] = copies;
        }
    }
    for c in 0..NUM_COLS {
        let n = s[LEN + c] as usize;
        let d = s[DOWN + c] as usize;
        for i in d..n {
            let card = s[c * MAXC + i];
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

/// Compute the 60-dim public global vector `g[0..60]` for `SPV4`.
#[inline]
pub fn compute_global_features_v4(
    s: &[u8; SIZE],
    done: &[u8; 4],
    stock_n: usize,
    suits: u8,
    unseen: &[u8; 52],
) -> [f32; SPV4_GLOBAL_DIM] {
    let mut g = [0.0f32; SPV4_GLOBAL_DIM];
    for su in 0..4 {
        g[su] = done[su] as f32 / 8.0;
    }
    for idx in 0..52 {
        g[4 + idx] = unseen[idx] as f32 / 8.0;
    }
    let total_hidden: usize = (0..NUM_COLS).map(|c| s[DOWN + c] as usize).sum();
    let empties: usize = (0..NUM_COLS).filter(|&c| s[LEN + c] == 0).count();
    g[56] = total_hidden as f32 / 44.0;
    g[57] = empties as f32 / 10.0;
    g[58] = stock_n as f32 / 50.0;

    let mut exposed_rank = [false; 13];
    for c in 0..NUM_COLS {
        let n = s[LEN + c] as usize;
        let d = s[DOWN + c] as usize;
        if n > d {
            let tail = s[c * MAXC + n - 1];
            if tail < 52 {
                exposed_rank[(tail % 13) as usize] = true;
            }
        }
    }
    let mut unseen_rank = [false; 13];
    for r in 0..13 {
        unseen_rank[r] = (0..suits.min(4) as usize).any(|su| unseen[su * 13 + r] > 0);
    }
    let mut dead = 0usize;
    for c in 0..NUM_COLS {
        let n = s[LEN + c] as usize;
        let d = s[DOWN + c] as usize;
        if n > d {
            let tail = s[c * MAXC + n - 1];
            if tail < 52 && tail % 13 < 12 {
                let nr = (tail % 13 + 1) as usize;
                if !exposed_rank[nr] && !unseen_rank[nr] {
                    dead += 1;
                }
            }
        }
    }
    g[59] = dead as f32 / 10.0;
    g
}

impl NetWeights {
    pub fn from_bytes(buf: &[u8]) -> Option<Arc<NetWeights>> {
        if buf.len() < 20 {
            return None;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let has_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let has_avx2_fma = false;

        if &buf[..4] == b"SPV3" {
            let word = |i: usize| u32::from_le_bytes(buf[4 * i..4 * i + 4].try_into().unwrap()) as usize;
            let (d, n_layers, heads, ff) = (word(1), word(2), word(3), word(4));
            let mut at = 20;
            let mut take = |n: usize| -> Option<Vec<f32>> {
                let bytes = buf.get(at..at + 2 * n)?;
                at += 2 * n;
                Some(bytes.chunks_exact(2).map(|h| float16(u16::from_le_bytes([h[0], h[1]]))).collect())
            };
            let emb = SPV3_TABLES.iter().map(|&n| take(n * d)).collect::<Option<Vec<_>>>()?;
            let layers = (0..n_layers)
                .map(|_| {
                    Some(Layer {
                        in_w: take(3 * d * d)?,
                        in_b: take(3 * d)?,
                        out_w: take(d * d)?,
                        out_b: take(d)?,
                        w1: take(ff * d)?,
                        b1: take(ff)?,
                        w2: take(d * ff)?,
                        b2: take(d)?,
                        n1w: take(d)?,
                        n1b: take(d)?,
                        n2w: take(d)?,
                        n2b: take(d)?,
                    })
                })
                .collect::<Option<Vec<_>>>()?;
            let (norm_w, norm_b, head_w, head_b) = (take(d)?, take(d)?, take(2 * d)?, take(2)?);
            if at != buf.len() || d == 0 || heads == 0 || d % heads != 0 {
                return None;
            }
            return Some(Arc::new(NetWeights {
                format: NetFormat::Spv3,
                d,
                ff,
                heads,
                emb,
                global_proj_w: Vec::new(),
                global_proj_b: Vec::new(),
                layers,
                norm_w,
                norm_b,
                head_w,
                head_b,
                policy: None,
                has_avx2_fma,
            }));
        }

        if &buf[..4] == b"SPV4" && buf.len() >= 28 {
            let word_u32 = |i: usize| u32::from_le_bytes(buf[4 * i..4 * i + 4].try_into().unwrap());
            let version = word_u32(1);
            if version != SPV4_VERSION {
                return None;
            }
            let d = word_u32(2) as usize;
            let n_layers = word_u32(3) as usize;
            let heads = word_u32(4) as usize;
            let ff = word_u32(5) as usize;
            let flags = word_u32(6);
            if d == 0 || n_layers == 0 || heads == 0 || d % heads != 0 {
                return None;
            }
            let mut at = 28usize;
            let take = |pos: &mut usize, n: usize| -> Option<Vec<f32>> {
                let bytes = buf.get(*pos..*pos + 2 * n)?;
                *pos += 2 * n;
                Some(bytes.chunks_exact(2).map(|h| float16(u16::from_le_bytes([h[0], h[1]]))).collect())
            };
            let emb = SPV4_TABLES.iter().map(|&n| take(&mut at, n * d)).collect::<Option<Vec<_>>>()?;
            let global_proj_w = take(&mut at, d * SPV4_GLOBAL_DIM)?;
            let global_proj_b = take(&mut at, d)?;
            let layers = (0..n_layers)
                .map(|_| {
                    Some(Layer {
                        in_w: take(&mut at, 3 * d * d)?,
                        in_b: take(&mut at, 3 * d)?,
                        out_w: take(&mut at, d * d)?,
                        out_b: take(&mut at, d)?,
                        w1: take(&mut at, ff * d)?,
                        b1: take(&mut at, ff)?,
                        w2: take(&mut at, d * ff)?,
                        b2: take(&mut at, d)?,
                        n1w: take(&mut at, d)?,
                        n1b: take(&mut at, d)?,
                        n2w: take(&mut at, d)?,
                        n2b: take(&mut at, d)?,
                    })
                })
                .collect::<Option<Vec<_>>>()?;
            let norm_w = take(&mut at, d)?;
            let norm_b = take(&mut at, d)?;
            let head_w = take(&mut at, 9 * d)?;
            let head_b = take(&mut at, 9)?;
            let policy = if (flags & SPV4_FLAG_POLICY) != 0 {
                let pd_bytes: [u8; 4] = buf.get(at..at + 4)?.try_into().ok()?;
                at += 4;
                let pol_d = u32::from_le_bytes(pd_bytes) as usize;
                if pol_d == 0 {
                    return None;
                }
                let in_dim = 2 * d + SPV4_POL_SCALARS;
                let w1 = take(&mut at, pol_d * in_dim)?;
                let b1 = take(&mut at, pol_d)?;
                let w2 = take(&mut at, 3 * pol_d)?;
                let b2 = take(&mut at, 3)?;
                Some(PolicyHead { pol_d, w1, b1, w2, b2 })
            } else {
                None
            };
            if at != buf.len() {
                return None;
            }
            return Some(Arc::new(NetWeights {
                format: NetFormat::Spv4,
                d,
                ff,
                heads,
                emb,
                global_proj_w,
                global_proj_b,
                layers,
                norm_w,
                norm_b,
                head_w,
                head_b,
                policy,
                has_avx2_fma,
            }));
        }

        None
    }

    pub fn load_file(path: &std::path::Path) -> Option<Arc<NetWeights>> {
        let raw = std::fs::read(path).ok()?;
        NetWeights::from_bytes(&raw)
    }

    #[inline]
    pub fn is_spv4(&self) -> bool {
        self.format == NetFormat::Spv4
    }

    #[inline]
    pub fn has_policy_head(&self) -> bool {
        self.policy.is_some()
    }

    #[inline]
    fn add_emb(&self, scratch: &mut NetScratch, t: usize, table: usize, i: usize) {
        let d = self.d;
        let x = &mut scratch.x[t * d..(t + 1) * d];
        let e = &self.emb[table][i * d..(i + 1) * d];
        for k in 0..d {
            x[k] += e[k];
        }
    }

    fn tokens(&self, scratch: &mut NetScratch, enc: &[u8; ENC], suits: u8, next: u8) -> usize {
        let d = self.d;
        scratch.x[..d].fill(0.0);
        self.add_emb(scratch, 0, CODE, GLOBAL_ID);
        self.add_emb(scratch, 0, DEALS, (enc[NUM_COLS * ROWS] as usize).min(5));
        self.add_emb(scratch, 0, COMPLETED, (enc[NUM_COLS * ROWS + 1] as usize).min(8));
        self.add_emb(scratch, 0, SUITS, suits as usize);
        self.add_emb(scratch, 0, NEXT, next as usize);
        let mut t = 1;
        let (mut rel, mut above, mut below) = ([0u8; ROWS + 1], [0u8; ROWS + 1], [0u8; ROWS + 1]);
        for c in 0..NUM_COLS {
            let o = c * ROWS;
            let n = enc[o..o + ROWS].iter().take_while(|&&x| x != 0).count();
            if n == 0 {
                scratch.x[t * d..(t + 1) * d].fill(0.0);
                for (table, i) in [
                    (CODE, EMPTY_ID),
                    (ROW, 0),
                    (COL, c),
                    (REL_ABOVE, 0),
                    (REL_BELOW, 0),
                    (RUN_ABOVE, 0),
                    (RUN_BELOW, 0),
                    (WHOLE, 0),
                ] {
                    self.add_emb(scratch, t, table, i);
                }
                t += 1;
                continue;
            }
            let mut face_up = 0;
            for r in 0..n {
                let a = enc[o + r] as i32;
                let b = if r + 1 < n { enc[o + r + 1] as i32 } else { 0 };
                if a != 1 {
                    face_up += 1;
                }
                rel[r] = if b == 0 {
                    0
                } else if a == 1 || b == 1 {
                    1
                } else if a == 2 || b == 2 {
                    5
                } else if (a - 3) % 13 != (b - 3) % 13 + 1 {
                    4
                } else if (a - 3) / 13 == (b - 3) / 13 {
                    2
                } else {
                    3
                };
            }
            above[0] = 0;
            for r in 1..n {
                above[r] = if rel[r - 1] == 2 { above[r - 1] + 1 } else { 0 };
            }
            below[n - 1] = 0;
            for r in (0..n - 1).rev() {
                below[r] = if rel[r] == 2 { below[r + 1] + 1 } else { 0 };
            }
            let whole = (enc[o + n - 1] >= 3 && above[n - 1] as usize + 1 == face_up) as usize;
            for r in 0..n {
                if enc[o + r] == 1 {
                    continue;
                }
                scratch.x[t * d..(t + 1) * d].fill(0.0);
                self.add_emb(scratch, t, CODE, enc[o + r] as usize);
                self.add_emb(scratch, t, ROW, r);
                self.add_emb(scratch, t, COL, c);
                self.add_emb(scratch, t, REL_ABOVE, if r > 0 { rel[r - 1] as usize } else { 0 });
                self.add_emb(scratch, t, REL_BELOW, rel[r] as usize);
                self.add_emb(scratch, t, RUN_ABOVE, (above[r] as usize).min(12));
                self.add_emb(scratch, t, RUN_BELOW, (below[r] as usize).min(12));
                self.add_emb(scratch, t, WHOLE, whole);
                t += 1;
            }
        }
        t
    }

    /// Full non-truncated (`MAXC=48`) tokenization directly from board `s` for `SPV4`.
    /// Never reads face-down slots `0..s[DOWN + c]`.
    fn tokens_v4(
        &self,
        scratch: &mut NetScratch,
        s: &[u8; SIZE],
        done: &[u8; 4],
        stock_n: usize,
        suits: u8,
        unseen: &[u8; 52],
        next: u8,
    ) -> usize {
        let d = self.d;
        let deals_left = stock_n / NUM_COLS;
        scratch.x[..d].fill(0.0);
        self.add_emb(scratch, 0, CODE, GLOBAL_ID);
        self.add_emb(scratch, 0, DEALS, deals_left.min(5));
        self.add_emb(scratch, 0, COMPLETED, (s[DONE] as usize).min(8));
        self.add_emb(scratch, 0, SUITS, suits as usize);
        self.add_emb(scratch, 0, NEXT, next as usize);
        self.add_emb(scratch, 0, COL_HIDDEN, 0);

        let gf = compute_global_features_v4(s, done, stock_n, suits, unseen);
        for o in 0..d {
            let w_row = &self.global_proj_w[o * SPV4_GLOBAL_DIM..(o + 1) * SPV4_GLOBAL_DIM];
            let mut sum = self.global_proj_b[o];
            for k in 0..SPV4_GLOBAL_DIM {
                sum += w_row[k] * gf[k];
            }
            scratch.x[o] += sum;
        }

        let mut t = 1;
        let (mut rel, mut above, mut below) = ([0u8; MAXC + 1], [0u8; MAXC + 1], [0u8; MAXC + 1]);
        let mut codes = [0i32; MAXC];
        for c in 0..NUM_COLS {
            let n = (s[LEN + c] as usize).min(MAXC);
            let col_hid = (s[DOWN + c] as usize).min(n);
            if n == 0 {
                scratch.x[t * d..(t + 1) * d].fill(0.0);
                for (table, i) in [
                    (CODE, EMPTY_ID),
                    (ROW, 0),
                    (COL, c),
                    (REL_ABOVE, 0),
                    (REL_BELOW, 0),
                    (RUN_ABOVE, 0),
                    (RUN_BELOW, 0),
                    (WHOLE, 0),
                    (COL_HIDDEN, 0),
                ] {
                    self.add_emb(scratch, t, table, i);
                }
                t += 1;
                continue;
            }
            let mut face_up = 0usize;
            for r in 0..n {
                codes[r] = if r < col_hid {
                    1
                } else {
                    let card = s[c * MAXC + r];
                    face_up += 1;
                    if card == BLANK { 2 } else { 3 + card as i32 }
                };
            }
            for r in 0..n {
                let a = codes[r];
                let b = if r + 1 < n { codes[r + 1] } else { 0 };
                rel[r] = if b == 0 {
                    0
                } else if a == 1 || b == 1 {
                    1
                } else if a == 2 || b == 2 {
                    5
                } else if (a - 3) % 13 != (b - 3) % 13 + 1 {
                    4
                } else if (a - 3) / 13 == (b - 3) / 13 {
                    2
                } else {
                    3
                };
            }
            above[0] = 0;
            for r in 1..n {
                above[r] = if rel[r - 1] == 2 { above[r - 1] + 1 } else { 0 };
            }
            below[n - 1] = 0;
            for r in (0..n - 1).rev() {
                below[r] = if rel[r] == 2 { below[r + 1] + 1 } else { 0 };
            }
            let whole = (codes[n - 1] >= 3 && above[n - 1] as usize + 1 == face_up) as usize;
            let hid_bucket = col_hid.min(7);
            for r in col_hid..n {
                scratch.x[t * d..(t + 1) * d].fill(0.0);
                self.add_emb(scratch, t, CODE, codes[r] as usize);
                self.add_emb(scratch, t, ROW, r);
                self.add_emb(scratch, t, COL, c);
                self.add_emb(scratch, t, REL_ABOVE, if r > 0 { rel[r - 1] as usize } else { 0 });
                self.add_emb(scratch, t, REL_BELOW, rel[r] as usize);
                self.add_emb(scratch, t, RUN_ABOVE, (above[r] as usize).min(12));
                self.add_emb(scratch, t, RUN_BELOW, (below[r] as usize).min(12));
                self.add_emb(scratch, t, WHOLE, whole);
                self.add_emb(scratch, t, COL_HIDDEN, hid_bucket);
                t += 1;
            }
        }
        t
    }

    pub fn win_prob_from_enc(&self, scratch: &mut NetScratch, enc: &[u8; ENC], suits: u8, next: u8) -> f64 {
        let t_n = self.tokens(scratch, enc, suits, next);
        let last = self.layers.len() - 1;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.has_avx2_fma {
            // SAFETY: checked via is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma").
            unsafe {
                return self.forward_avx2_prob(scratch, t_n, last, suits);
            }
        }
        self.forward_scalar_prob(scratch, t_n, last, suits)
    }

    pub fn win_prob_scalar(&self, scratch: &mut NetScratch, enc: &[u8; ENC], suits: u8, next: u8) -> f64 {
        let t_n = self.tokens(scratch, enc, suits, next);
        let last = self.layers.len() - 1;
        self.forward_scalar_prob(scratch, t_n, last, suits)
    }

    #[inline]
    pub fn win_prob_state(&self, scratch: &mut NetScratch, search: &mut Search, s: &[u8; SIZE], deals_left: usize, suits: u8) -> f64 {
        if self.format == NetFormat::Spv4 {
            let mut done = [0u8; 4];
            let su_n = suits.min(4) as usize;
            for i in 0..s[DONE] as usize {
                done[i % su_n] += 1;
            }
            return self.win_prob_state_with_done(scratch, search, s, &done, deals_left * NUM_COLS, suits);
        }
        let mut enc = [0u8; ENC];
        crate::search::encode_compact(s, deals_left, &mut enc);
        let next = search.next_kind(&enc, suits);
        self.win_prob_from_enc(scratch, &enc, suits, next)
    }

    #[inline]
    pub fn win_prob_state_with_done(
        &self,
        scratch: &mut NetScratch,
        search: &mut Search,
        s: &[u8; SIZE],
        done: &[u8; 4],
        stock_n: usize,
        suits: u8,
    ) -> f64 {
        if self.format == NetFormat::Spv3 {
            let mut enc = [0u8; ENC];
            crate::search::encode_compact(s, stock_n / NUM_COLS, &mut enc);
            let next = search.next_kind(&enc, suits);
            return self.win_prob_from_enc(scratch, &enc, suits, next);
        }
        let unseen = unseen_from_board(s, done, suits);
        let next = search.next_kind_obs(s, stock_n / NUM_COLS, suits);
        let t_n = self.tokens_v4(scratch, s, done, stock_n, suits, &unseen, next);
        let last = self.layers.len() - 1;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.has_avx2_fma {
            // SAFETY: checked via is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma").
            unsafe {
                return self.forward_avx2_prob(scratch, t_n, last, suits);
            }
        }
        self.forward_scalar_prob(scratch, t_n, last, suits)
    }

    #[inline]
    pub fn win_prob_obs(&self, scratch: &mut NetScratch, search: &mut Search, obs: &PublicObs) -> f64 {
        self.win_prob_state_with_done(scratch, search, &obs.s, &obs.done, obs.stock_n, obs.suits)
    }

    #[inline]
    pub fn win_prob_obs_scalar(&self, scratch: &mut NetScratch, search: &mut Search, obs: &PublicObs) -> f64 {
        if self.format == NetFormat::Spv3 {
            let mut enc = [0u8; ENC];
            crate::search::encode_compact(&obs.s, obs.stock_n / NUM_COLS, &mut enc);
            let next = search.next_kind(&enc, obs.suits);
            return self.win_prob_scalar(scratch, &enc, obs.suits, next);
        }
        let unseen = obs.unseen_counts();
        let next = search.next_kind_obs(&obs.s, obs.stock_n / NUM_COLS, obs.suits);
        let t_n = self.tokens_v4(scratch, &obs.s, &obs.done, obs.stock_n, obs.suits, &unseen, next);
        let last = self.layers.len() - 1;
        self.forward_scalar_prob(scratch, t_n, last, obs.suits)
    }

    #[inline]
    pub fn encode_obs_hidden(&self, scratch: &mut NetScratch, search: &mut Search, obs: &PublicObs) {
        let unseen = obs.unseen_counts();
        let t_n = if self.format == NetFormat::Spv4 {
            let next = search.next_kind_obs(&obs.s, obs.stock_n / NUM_COLS, obs.suits);
            self.tokens_v4(scratch, &obs.s, &obs.done, obs.stock_n, obs.suits, &unseen, next)
        } else {
            let mut enc = [0u8; ENC];
            crate::search::encode_compact(&obs.s, obs.stock_n / NUM_COLS, &mut enc);
            let next = search.next_kind(&enc, obs.suits);
            self.tokens(scratch, &enc, obs.suits, next)
        };
        let last = self.layers.len() - 1;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.has_avx2_fma {
            // SAFETY: checked via is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma").
            unsafe {
                self.forward_avx2_hidden(scratch, t_n, last);
                return;
            }
        }
        self.forward_scalar_hidden(scratch, t_n, last);
    }

    #[inline]
    pub fn encode_obs_hidden_scalar(&self, scratch: &mut NetScratch, search: &mut Search, obs: &PublicObs) {
        let unseen = obs.unseen_counts();
        let t_n = if self.format == NetFormat::Spv4 {
            let next = search.next_kind_obs(&obs.s, obs.stock_n / NUM_COLS, obs.suits);
            self.tokens_v4(scratch, &obs.s, &obs.done, obs.stock_n, obs.suits, &unseen, next)
        } else {
            let mut enc = [0u8; ENC];
            crate::search::encode_compact(&obs.s, obs.stock_n / NUM_COLS, &mut enc);
            let next = search.next_kind(&enc, obs.suits);
            self.tokens(scratch, &enc, obs.suits, next)
        };
        let last = self.layers.len() - 1;
        self.forward_scalar_hidden(scratch, t_n, last);
    }

    #[inline]
    fn eval_policy_head(&self, sc: &mut NetScratch, ph: &PolicyHead, h_root: &[f32], h_end: &[f32], scalars: &[f32; SPV4_POL_SCALARS], suits: u8) -> f32 {
        let d = self.d;
        let in_dim = 2 * d + SPV4_POL_SCALARS;
        sc.pol_in[..d].copy_from_slice(h_root);
        sc.pol_in[d..2 * d].copy_from_slice(h_end);
        sc.pol_in[2 * d..in_dim].copy_from_slice(scalars);

        let slot = suit_slot(suits);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.has_avx2_fma {
            // SAFETY: checked via is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma").
            unsafe {
                linear_avx2(&sc.pol_in[..in_dim], 1, in_dim, &ph.w1, &ph.b1, ph.pol_d, &mut sc.pol_hid[..ph.pol_d]);
                for v in &mut sc.pol_hid[..ph.pol_d] {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
                return ph.b2[slot] + dot_avx2(&ph.w2[slot * ph.pol_d..(slot + 1) * ph.pol_d], &sc.pol_hid[..ph.pol_d]);
            }
        }
        linear_scalar(&sc.pol_in[..in_dim], 1, in_dim, &ph.w1, &ph.b1, ph.pol_d, &mut sc.pol_hid[..ph.pol_d]);
        for v in &mut sc.pol_hid[..ph.pol_d] {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        ph.b2[slot] + dot_scalar(&ph.w2[slot * ph.pol_d..(slot + 1) * ph.pol_d], &sc.pol_hid[..ph.pol_d])
    }

    /// Score candidates with the `SPV4` Policy Prior Head, returning one logit per candidate.
    pub fn score_candidates_v4(
        &self,
        sc: &mut NetScratch,
        search: &mut Search,
        obs: &PublicObs,
        cands: &[Vec<u8>],
    ) -> Vec<f32> {
        self.score_candidates_v4_impl(sc, search, obs, cands, false)
    }

    pub fn score_candidates_v4_scalar(
        &self,
        sc: &mut NetScratch,
        search: &mut Search,
        obs: &PublicObs,
        cands: &[Vec<u8>],
    ) -> Vec<f32> {
        self.score_candidates_v4_impl(sc, search, obs, cands, true)
    }

    fn score_candidates_v4_impl(
        &self,
        sc: &mut NetScratch,
        search: &mut Search,
        obs: &PublicObs,
        cands: &[Vec<u8>],
        force_scalar: bool,
    ) -> Vec<f32> {
        let Some(ph) = &self.policy else {
            return vec![0.0; cands.len()];
        };
        let d = self.d;
        if force_scalar {
            self.encode_obs_hidden_scalar(sc, search, obs);
        } else {
            self.encode_obs_hidden(sc, search, obs);
        }
        sc.h_root[..d].copy_from_slice(&sc.n[..d]);
        let h_root_copy = sc.h_root.clone();

        let deals_left = obs.stock_n / NUM_COLS;
        let ref_cfg = StageConfig::strong_fast_stages_m1(obs.suits)[deals_left.min(5)];
        let deal_tbl = if deals_left > 0 { &ref_cfg.deal_empty_table } else { &ref_cfg.end_empty_table };
        let root_norm = ref_cfg.eval_raw(&obs.s, deals_left, &ref_cfg.empty_table).max(LOST) as f64;
        let root_deal_heur = ref_cfg.eval_raw(&obs.s, deals_left, deal_tbl).max(LOST) as f64;
        let root_empties = (0..NUM_COLS).filter(|&c| obs.s[LEN + c] == 0).count() as f32;
        let root_hidden = obs.total_hidden() as f32;
        let root_done = obs.s[DONE] as f32;

        let mut logits = Vec::with_capacity(cands.len());
        for (i, cand) in cands.iter().enumerate() {
            let (scalars, end_obs, ok) = build_candidate_endpoint(
                obs,
                cand,
                i == 0,
                &ref_cfg,
                deal_tbl,
                root_norm,
                root_deal_heur,
                root_empties,
                root_hidden,
                root_done,
            );
            if !ok {
                logits.push(f32::NEG_INFINITY);
                continue;
            }
            let logit = if cand.as_slice() == [255, 255, 255] {
                if force_scalar {
                    let in_dim = 2 * d + SPV4_POL_SCALARS;
                    sc.pol_in[..d].copy_from_slice(&h_root_copy);
                    sc.pol_in[d..2 * d].copy_from_slice(&h_root_copy);
                    sc.pol_in[2 * d..in_dim].copy_from_slice(&scalars);
                    linear_scalar(&sc.pol_in[..in_dim], 1, in_dim, &ph.w1, &ph.b1, ph.pol_d, &mut sc.pol_hid[..ph.pol_d]);
                    for v in &mut sc.pol_hid[..ph.pol_d] {
                        if *v < 0.0 { *v = 0.0; }
                    }
                    let slot = suit_slot(obs.suits);
                    ph.b2[slot] + dot_scalar(&ph.w2[slot * ph.pol_d..(slot + 1) * ph.pol_d], &sc.pol_hid[..ph.pol_d])
                } else {
                    self.eval_policy_head(sc, ph, &h_root_copy, &h_root_copy, &scalars, obs.suits)
                }
            } else {
                if force_scalar {
                    self.encode_obs_hidden_scalar(sc, search, &end_obs);
                    let in_dim = 2 * d + SPV4_POL_SCALARS;
                    sc.pol_in[..d].copy_from_slice(&h_root_copy);
                    sc.pol_in[d..2 * d].copy_from_slice(&sc.n[..d]);
                    sc.pol_in[2 * d..in_dim].copy_from_slice(&scalars);
                    linear_scalar(&sc.pol_in[..in_dim], 1, in_dim, &ph.w1, &ph.b1, ph.pol_d, &mut sc.pol_hid[..ph.pol_d]);
                    for v in &mut sc.pol_hid[..ph.pol_d] {
                        if *v < 0.0 { *v = 0.0; }
                    }
                    let slot = suit_slot(obs.suits);
                    ph.b2[slot] + dot_scalar(&ph.w2[slot * ph.pol_d..(slot + 1) * ph.pol_d], &sc.pol_hid[..ph.pol_d])
                } else {
                    self.encode_obs_hidden(sc, search, &end_obs);
                    let h_end_copy = sc.n[..d].to_vec();
                    self.eval_policy_head(sc, ph, &h_root_copy, &h_end_copy, &scalars, obs.suits)
                }
            };
            logits.push(logit);
        }
        logits
    }

    fn forward_scalar_hidden(&self, sc: &mut NetScratch, t_n: usize, last: usize) {
        let (d, ff, heads) = (self.d, self.ff, self.heads);
        let dh = d / heads;
        let scale = 1.0 / (dh as f32).sqrt();
        for (l, lw) in self.layers.iter().enumerate() {
            let q_n = if l == last { 1 } else { t_n };
            layer_norm_scalar(&sc.x, t_n, d, &lw.n1w, &lw.n1b, &mut sc.n);
            linear_scalar(&sc.n, t_n, d, &lw.in_w, &lw.in_b, 3 * d, &mut sc.qkv);
            for h in 0..heads {
                let (qo, ko, vo) = (h * dh, d + h * dh, 2 * d + h * dh);
                for i in 0..q_n {
                    let q = &sc.qkv[i * 3 * d + qo..i * 3 * d + qo + dh];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..t_n {
                        let k = &sc.qkv[j * 3 * d + ko..j * 3 * d + ko + dh];
                        let s = dot_scalar(q, k) * scale;
                        sc.score[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for j in 0..t_n {
                        let e = (sc.score[j] - max_s).exp();
                        sc.score[j] = e;
                        sum += e;
                    }
                    let inv_sum = 1.0 / sum;
                    sc.mix.fill(0.0);
                    for j in 0..t_n {
                        let a = sc.score[j] * inv_sum;
                        let v = &sc.qkv[j * 3 * d + vo..j * 3 * d + vo + dh];
                        for idx in 0..dh {
                            sc.mix[idx] += a * v[idx];
                        }
                    }
                    sc.att[i * d + qo..i * d + qo + dh].copy_from_slice(&sc.mix);
                }
            }
            linear_scalar(&sc.att, q_n, d, &lw.out_w, &lw.out_b, d, &mut sc.proj);
            for i in 0..q_n * d {
                sc.x[i] += sc.proj[i];
            }
            layer_norm_scalar(&sc.x, q_n, d, &lw.n2w, &lw.n2b, &mut sc.n);
            linear_scalar(&sc.n, q_n, d, &lw.w1, &lw.b1, ff, &mut sc.hid);
            for v in &mut sc.hid[..q_n * ff] {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
            linear_scalar(&sc.hid, q_n, ff, &lw.w2, &lw.b2, d, &mut sc.proj);
            for i in 0..q_n * d {
                sc.x[i] += sc.proj[i];
            }
        }
        layer_norm_scalar(&sc.x, 1, d, &self.norm_w, &self.norm_b, &mut sc.n);
    }

    fn forward_scalar_prob(&self, sc: &mut NetScratch, t_n: usize, last: usize, suits: u8) -> f64 {
        self.forward_scalar_hidden(sc, t_n, last);
        let d = self.d;
        let row = if self.format == NetFormat::Spv4 { suit_slot(suits) * 3 } else { 0 };
        let z = self.head_b[row] + dot_scalar(&self.head_w[row * d..(row + 1) * d], &sc.n[..d]);
        (1.0 / (1.0 + (-z).exp())) as f64
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward_avx2_hidden(&self, sc: &mut NetScratch, t_n: usize, last: usize) {
        let (d, ff, heads) = (self.d, self.ff, self.heads);
        let dh = d / heads;
        let scale = 1.0 / (dh as f32).sqrt();
        for (l, lw) in self.layers.iter().enumerate() {
            let q_n = if l == last { 1 } else { t_n };
            layer_norm_avx2(&sc.x, t_n, d, &lw.n1w, &lw.n1b, &mut sc.n);
            linear_avx2(&sc.n, t_n, d, &lw.in_w, &lw.in_b, 3 * d, &mut sc.qkv);
            for h in 0..heads {
                let (qo, ko, vo) = (h * dh, d + h * dh, 2 * d + h * dh);
                for i in 0..q_n {
                    let q = &sc.qkv[i * 3 * d + qo..i * 3 * d + qo + dh];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..t_n {
                        let k = &sc.qkv[j * 3 * d + ko..j * 3 * d + ko + dh];
                        let s = dot_avx2(q, k) * scale;
                        sc.score[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for j in 0..t_n {
                        let e = (sc.score[j] - max_s).exp();
                        sc.score[j] = e;
                        sum += e;
                    }
                    let inv_sum = 1.0 / sum;
                    sc.mix.fill(0.0);
                    for j in 0..t_n {
                        let a = sc.score[j] * inv_sum;
                        let v = &sc.qkv[j * 3 * d + vo..j * 3 * d + vo + dh];
                        axpy_avx2(a, v, &mut sc.mix);
                    }
                    sc.att[i * d + qo..i * d + qo + dh].copy_from_slice(&sc.mix);
                }
            }
            linear_avx2(&sc.att, q_n, d, &lw.out_w, &lw.out_b, d, &mut sc.proj);
            for i in 0..q_n * d {
                sc.x[i] += sc.proj[i];
            }
            layer_norm_avx2(&sc.x, q_n, d, &lw.n2w, &lw.n2b, &mut sc.n);
            linear_avx2(&sc.n, q_n, d, &lw.w1, &lw.b1, ff, &mut sc.hid);
            for v in &mut sc.hid[..q_n * ff] {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
            linear_avx2(&sc.hid, q_n, ff, &lw.w2, &lw.b2, d, &mut sc.proj);
            for i in 0..q_n * d {
                sc.x[i] += sc.proj[i];
            }
        }
        layer_norm_avx2(&sc.x, 1, d, &self.norm_w, &self.norm_b, &mut sc.n);
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward_avx2_prob(&self, sc: &mut NetScratch, t_n: usize, last: usize, suits: u8) -> f64 {
        self.forward_avx2_hidden(sc, t_n, last);
        let d = self.d;
        let row = if self.format == NetFormat::Spv4 { suit_slot(suits) * 3 } else { 0 };
        let z = self.head_b[row] + dot_avx2(&self.head_w[row * d..(row + 1) * d], &sc.n[..d]);
        (1.0 / (1.0 + (-z).exp())) as f64
    }
}

/// Simulate candidate on `obs` (masking any revealed cards to `BLANK`) and compute the 8 Policy scalars:
/// `[is_base, is_deal, deal_empty_delta, flips_norm, sets_gained, empties_delta_norm, norm_heur_delta, moves_norm]`.
#[allow(clippy::too_many_arguments)]
pub fn build_candidate_endpoint(
    obs: &PublicObs,
    cand: &[u8],
    is_base: bool,
    ref_cfg: &StageConfig,
    deal_tbl: &[i32; 11],
    root_norm: f64,
    root_deal_heur: f64,
    root_empties: f32,
    root_hidden: f32,
    root_done: f32,
) -> ([f32; SPV4_POL_SCALARS], PublicObs, bool) {
    let is_deal = cand == [255, 255, 255];
    let mut after = obs.s;
    let mut done = obs.done;
    let mut moves = 0usize;
    let mut stock_n = obs.stock_n;
    if !is_deal {
        for mv in cand.chunks_exact(3) {
            if mv[0] == 255 {
                if stock_n < NUM_COLS || (0..NUM_COLS).any(|c| after[LEN + c] as usize >= MAXC) {
                    return ([0.0; SPV4_POL_SCALARS], obs.clone(), false);
                }
                stock_n -= NUM_COLS;
                // Public deal endpoint preserves current tableau up to Deal boundary.
                moves += 1;
                break;
            }
            let (from, to, count) = (mv[0] as usize, mv[1] as usize, mv[2] as usize);
            if after[LEN + to] as usize + count > MAXC {
                return ([0.0; SPV4_POL_SCALARS], obs.clone(), false);
            }
            let before_done = after[DONE];
            let completed_suit = if after[LEN + from] as usize >= count {
                after[from * MAXC + after[LEN + from] as usize - 1] / 13
            } else {
                0
            };
            apply_move(&mut after, from, to, count, Some(BLANK));
            if after[DONE] > before_done && (completed_suit as usize) < 4 {
                done[completed_suit as usize] += after[DONE] - before_done;
            }
            moves += 1;
        }
    }
    let end_obs = PublicObs {
        s: after,
        done,
        stock_n,
        suits: obs.suits,
    };
    let deals_left = obs.stock_n / NUM_COLS;
    let after_norm = ref_cfg.eval_raw(&after, deals_left, &ref_cfg.empty_table).max(LOST) as f64;
    let after_deal_heur = ref_cfg.eval_raw(&after, deals_left, deal_tbl).max(LOST) as f64;
    let after_empties = (0..NUM_COLS).filter(|&c| after[LEN + c] == 0).count() as f32;
    let after_hidden: f32 = (0..NUM_COLS).map(|c| after[DOWN + c] as f32).sum();
    let flips = (root_hidden - after_hidden).max(0.0);
    let sets_gained = (after[DONE] as f32 - root_done).max(0.0);

    let norm_delta = ((after_norm - root_norm) / 100.0).clamp(-8.0, 8.0) as f32;
    let deal_delta = if is_deal {
        0.5
    } else {
        ((after_deal_heur - root_deal_heur) / 100.0).clamp(-8.0, 8.0) as f32
    };
    let scalars = [
        is_base as u8 as f32,
        is_deal as u8 as f32,
        deal_delta,
        (flips / 3.0).clamp(0.0, 2.0),
        sets_gained.clamp(0.0, 4.0),
        ((after_empties - root_empties) / 4.0).clamp(-2.5, 2.5),
        norm_delta,
        (moves as f32 / 20.0).clamp(0.0, 3.0),
    ];
    (scalars, end_obs, true)
}

#[inline]
pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

pub fn linear_scalar(inp: &[f32], t_n: usize, from: usize, w: &[f32], b: &[f32], to: usize, out: &mut [f32]) {
    for t in 0..t_n {
        let x = &inp[t * from..(t + 1) * from];
        let y = &mut out[t * to..(t + 1) * to];
        for o in 0..to {
            y[o] = b[o] + dot_scalar(&w[o * from..(o + 1) * from], x);
        }
    }
}

pub fn layer_norm_scalar(inp: &[f32], t_n: usize, d: usize, w: &[f32], b: &[f32], out: &mut [f32]) {
    for t in 0..t_n {
        let o = t * d;
        let x = &inp[o..o + d];
        let mut mean = 0.0f32;
        for &v in x {
            mean += v;
        }
        mean /= d as f32;
        let mut var = 0.0f32;
        for &v in x {
            let diff = v - mean;
            var += diff * diff;
        }
        let inv = 1.0 / (var / d as f32 + 1e-5).sqrt();
        for k in 0..d {
            out[o + k] = (x[k] - mean) * inv * w[k] + b[k];
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut k = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    while k + 16 <= n {
        let a0 = _mm256_loadu_ps(ap.add(k));
        let b0 = _mm256_loadu_ps(bp.add(k));
        let a1 = _mm256_loadu_ps(ap.add(k + 8));
        let b1 = _mm256_loadu_ps(bp.add(k + 8));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        k += 16;
    }
    if k + 8 <= n {
        let a0 = _mm256_loadu_ps(ap.add(k));
        let b0 = _mm256_loadu_ps(bp.add(k));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        k += 8;
    }
    let mut sum = hsum256(_mm256_add_ps(acc0, acc1));
    while k < n {
        sum += *ap.add(k) * *bp.add(k);
        k += 1;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn axpy_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let yp = y.as_mut_ptr();
    let va = _mm256_set1_ps(alpha);
    let mut k = 0usize;
    while k + 8 <= n {
        let vx = _mm256_loadu_ps(xp.add(k));
        let vy = _mm256_loadu_ps(yp.add(k));
        _mm256_storeu_ps(yp.add(k), _mm256_fmadd_ps(va, vx, vy));
        k += 8;
    }
    while k < n {
        *yp.add(k) += alpha * *xp.add(k);
        k += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn layer_norm_avx2(inp: &[f32], t_n: usize, d: usize, w: &[f32], b: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let wp = w.as_ptr();
    let bp = b.as_ptr();
    let inv_d = 1.0 / d as f32;
    for t in 0..t_n {
        let o = t * d;
        let xp = inp.as_ptr().add(o);
        let op = out.as_mut_ptr().add(o);
        let mut svec = _mm256_setzero_ps();
        let mut k = 0usize;
        while k + 8 <= d {
            svec = _mm256_add_ps(svec, _mm256_loadu_ps(xp.add(k)));
            k += 8;
        }
        let mut mean = hsum256(svec);
        while k < d {
            mean += *xp.add(k);
            k += 1;
        }
        mean *= inv_d;

        let vmean = _mm256_set1_ps(mean);
        let mut vvec = _mm256_setzero_ps();
        k = 0;
        while k + 8 <= d {
            let diff = _mm256_sub_ps(_mm256_loadu_ps(xp.add(k)), vmean);
            vvec = _mm256_fmadd_ps(diff, diff, vvec);
            k += 8;
        }
        let mut var = hsum256(vvec);
        while k < d {
            let diff = *xp.add(k) - mean;
            var += diff * diff;
            k += 1;
        }
        let inv = 1.0 / (var * inv_d + 1e-5).sqrt();
        let vinv = _mm256_set1_ps(inv);
        k = 0;
        while k + 8 <= d {
            let vx = _mm256_loadu_ps(xp.add(k));
            let vw = _mm256_loadu_ps(wp.add(k));
            let vb = _mm256_loadu_ps(bp.add(k));
            let norm = _mm256_mul_ps(_mm256_sub_ps(vx, vmean), vinv);
            _mm256_storeu_ps(op.add(k), _mm256_fmadd_ps(norm, vw, vb));
            k += 8;
        }
        while k < d {
            *op.add(k) = (*xp.add(k) - mean) * inv * *wp.add(k) + *bp.add(k);
            k += 1;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn linear_avx2(inp: &[f32], t_n: usize, from: usize, w: &[f32], b: &[f32], to: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let wp = w.as_ptr();
    for t in 0..t_n {
        let x = &inp[t * from..(t + 1) * from];
        let xp = x.as_ptr();
        let y = &mut out[t * to..(t + 1) * to];
        let mut o = 0usize;
        while o + 8 <= to {
            let r0 = wp.add(o * from);
            let r1 = wp.add((o + 1) * from);
            let r2 = wp.add((o + 2) * from);
            let r3 = wp.add((o + 3) * from);
            let r4 = wp.add((o + 4) * from);
            let r5 = wp.add((o + 5) * from);
            let r6 = wp.add((o + 6) * from);
            let r7 = wp.add((o + 7) * from);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();
            let mut k = 0usize;
            while k + 8 <= from {
                let vx = _mm256_loadu_ps(xp.add(k));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(k)), vx, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(k)), vx, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(k)), vx, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(k)), vx, a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(r4.add(k)), vx, a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(r5.add(k)), vx, a5);
                a6 = _mm256_fmadd_ps(_mm256_loadu_ps(r6.add(k)), vx, a6);
                a7 = _mm256_fmadd_ps(_mm256_loadu_ps(r7.add(k)), vx, a7);
                k += 8;
            }
            let (mut s0, mut s1, mut s2, mut s3) = (hsum256(a0), hsum256(a1), hsum256(a2), hsum256(a3));
            let (mut s4, mut s5, mut s6, mut s7) = (hsum256(a4), hsum256(a5), hsum256(a6), hsum256(a7));
            while k < from {
                let xk = *xp.add(k);
                s0 += *r0.add(k) * xk;
                s1 += *r1.add(k) * xk;
                s2 += *r2.add(k) * xk;
                s3 += *r3.add(k) * xk;
                s4 += *r4.add(k) * xk;
                s5 += *r5.add(k) * xk;
                s6 += *r6.add(k) * xk;
                s7 += *r7.add(k) * xk;
                k += 1;
            }
            y[o] = b[o] + s0;
            y[o + 1] = b[o + 1] + s1;
            y[o + 2] = b[o + 2] + s2;
            y[o + 3] = b[o + 3] + s3;
            y[o + 4] = b[o + 4] + s4;
            y[o + 5] = b[o + 5] + s5;
            y[o + 6] = b[o + 6] + s6;
            y[o + 7] = b[o + 7] + s7;
            o += 8;
        }
        while o + 4 <= to {
            let r0 = wp.add(o * from);
            let r1 = wp.add((o + 1) * from);
            let r2 = wp.add((o + 2) * from);
            let r3 = wp.add((o + 3) * from);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut k = 0usize;
            while k + 8 <= from {
                let vx = _mm256_loadu_ps(xp.add(k));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(k)), vx, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(k)), vx, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(k)), vx, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(k)), vx, a3);
                k += 8;
            }
            let mut s0 = hsum256(a0);
            let mut s1 = hsum256(a1);
            let mut s2 = hsum256(a2);
            let mut s3 = hsum256(a3);
            while k < from {
                let xk = *xp.add(k);
                s0 += *r0.add(k) * xk;
                s1 += *r1.add(k) * xk;
                s2 += *r2.add(k) * xk;
                s3 += *r3.add(k) * xk;
                k += 1;
            }
            y[o] = b[o] + s0;
            y[o + 1] = b[o + 1] + s1;
            y[o + 2] = b[o + 2] + s2;
            y[o + 3] = b[o + 3] + s3;
            o += 4;
        }
        while o < to {
            y[o] = b[o] + dot_avx2(&w[o * from..(o + 1) * from], x);
            o += 1;
        }
    }
}
