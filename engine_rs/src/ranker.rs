//! AVX2/FMA3 accelerated candidate ranker (`vnet/rank.bin`, `AdvNet` format).

use crate::game::NUM_COLS;
use crate::net::{dot_scalar, layer_norm_scalar, linear_scalar};
use crate::search::{apply_move, encode_compact, StageConfig, ENC, LOST, ROWS};
use crate::state::{BLANK, MAXC, SIZE};
use std::collections::HashMap;
use std::sync::Arc;

pub const EXT: usize = ENC + 3;

struct Layer {
    in_w: Vec<f32>,
    in_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
    l1_w: Vec<f32>,
    l1_b: Vec<f32>,
    l2_w: Vec<f32>,
    l2_b: Vec<f32>,
    n1: (Vec<f32>, Vec<f32>),
    n2: (Vec<f32>, Vec<f32>),
}

pub struct RankerWeights {
    pub d: usize,
    pub heads: usize,
    pub ff: usize,
    emb: HashMap<String, Vec<f32>>,
    layers: Vec<Layer>,
    norm: (Vec<f32>, Vec<f32>),
    head_w: Vec<f32>,
    head_b: f32,
    has_avx2_fma: bool,
}

pub struct RankerScratch {
    x: Vec<f32>,
    h: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    proj: Vec<f32>,
    mid: Vec<f32>,
    delta: Vec<f32>,
    w: Vec<f32>,
}

impl RankerScratch {
    pub fn empty() -> RankerScratch {
        RankerScratch {
            x: Vec::new(),
            h: Vec::new(),
            qkv: Vec::new(),
            att: Vec::new(),
            proj: Vec::new(),
            mid: Vec::new(),
            delta: Vec::new(),
            w: Vec::new(),
        }
    }

    pub fn new(r: &RankerWeights) -> RankerScratch {
        let max_t = NUM_COLS * ROWS + 1;
        RankerScratch {
            x: Vec::with_capacity(max_t * r.d),
            h: vec![0.0; max_t * r.d],
            qkv: vec![0.0; max_t * 3 * r.d],
            att: vec![0.0; r.d],
            proj: vec![0.0; r.d],
            mid: vec![0.0; r.ff],
            delta: vec![0.0; max_t * r.d],
            w: vec![0.0; max_t],
        }
    }
}

impl RankerWeights {
    pub fn from_bytes(raw: &[u8]) -> Option<Arc<RankerWeights>> {
        let mut at = 0usize;
        let u32_at = |at: &mut usize| -> Option<usize> {
            let bytes = raw.get(*at..*at + 4)?;
            *at += 4;
            Some(u32::from_le_bytes(bytes.try_into().unwrap()) as usize)
        };
        let mut t: HashMap<String, Vec<f32>> = HashMap::new();
        while at < raw.len() {
            let n = u32_at(&mut at)?;
            let name_bytes = raw.get(at..at + n)?;
            let name = std::str::from_utf8(name_bytes).ok()?.to_string();
            at += n;
            let nd = u32_at(&mut at)?;
            let mut size = 1usize;
            for _ in 0..nd {
                size *= u32_at(&mut at)?;
            }
            let val_bytes = raw.get(at..at + 4 * size)?;
            let vals: Vec<f32> = val_bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            at += 4 * size;
            t.insert(name, vals);
        }
        let heads = t.remove("heads")?[0] as usize;
        let norm = (t.remove("norm.weight")?, t.remove("norm.bias")?);
        let d = norm.0.len();
        let mut layers = Vec::new();
        while t.contains_key(&format!("enc.layers.{}.linear1.bias", layers.len())) {
            let p = format!("enc.layers.{}.", layers.len());
            let mut g = |s: &str| t.remove(&format!("{p}{s}"));
            layers.push(Layer {
                in_w: g("self_attn.in_proj_weight")?,
                in_b: g("self_attn.in_proj_bias")?,
                out_w: g("self_attn.out_proj.weight")?,
                out_b: g("self_attn.out_proj.bias")?,
                l1_w: g("linear1.weight")?,
                l1_b: g("linear1.bias")?,
                l2_w: g("linear2.weight")?,
                l2_b: g("linear2.bias")?,
                n1: (g("norm1.weight")?, g("norm1.bias")?),
                n2: (g("norm2.weight")?, g("norm2.bias")?),
            });
        }
        let ff = layers.first()?.l1_b.len();
        let head_w = t.remove("head.weight")?[..d].to_vec();
        let head_b = t.remove("head.bias")?[0];

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let has_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let has_avx2_fma = false;

        Some(Arc::new(RankerWeights {
            d,
            heads,
            ff,
            emb: t,
            layers,
            norm,
            head_w,
            head_b,
            has_avx2_fma,
        }))
    }

    pub fn load_file(path: &std::path::Path) -> Option<Arc<RankerWeights>> {
        let raw = std::fs::read(path).ok()?;
        RankerWeights::from_bytes(&raw)
    }

    fn tokens(&self, sc: &mut RankerScratch, enc: &[u8; EXT]) -> usize {
        let d = self.d;
        let e = |name: &str, i: usize| &self.emb[name][i * d..(i + 1) * d];
        let add = |x: &mut [f32], y: &[f32]| x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
        sc.x.clear();
        sc.x.extend_from_slice(e("code.weight", 56));
        let deals = enc[ENC - 2] as usize;
        add(&mut sc.x[..d], e("deals.weight", (deals & 15).min(5)));
        add(&mut sc.x[..d], e("dealt.weight", deals >> 4));
        add(&mut sc.x[..d], e("completed.weight", (enc[ENC - 1] as usize).min(8)));
        let ext_val = [
            enc[ENC] as f32,
            (enc[ENC + 1] as f32 - 128.0) / 32.0,
            (enc[ENC + 2] as f32 - 128.0) / 32.0,
        ];
        let ext_w = &self.emb["ext.weight"];
        let ext_b = &self.emb["ext.bias"];
        for i in 0..d {
            sc.x[i] += ext_b[i] + ext_w[i * 3] * ext_val[0] + ext_w[i * 3 + 1] * ext_val[1] + ext_w[i * 3 + 2] * ext_val[2];
        }
        for c in 0..NUM_COLS {
            let code = &enc[c * ROWS..(c + 1) * ROWS];
            let n = code.iter().filter(|&&x| x > 0).count();
            let at = sc.x.len();
            if n == 0 {
                sc.x.extend_from_slice(e("code.weight", 55));
                add(&mut sc.x[at..], e("row.weight", 0));
                add(&mut sc.x[at..], e("col.weight", c));
                for name in ["rel_above.weight", "rel_below.weight", "run_above.weight", "run_below.weight", "whole.weight"] {
                    add(&mut sc.x[at..], e(name, 0));
                }
                continue;
            }
            let mut rel = [0usize; ROWS];
            for r in 0..n - 1 {
                let (a, b) = (code[r], code[r + 1]);
                let (ca, cb) = (a.saturating_sub(3), b.saturating_sub(3));
                let seq = ca % 13 == cb % 13 + 1;
                let same = ca / 13 == cb / 13;
                rel[r] = if a == 1 || b == 1 {
                    1
                } else if a == 2 || b == 2 {
                    5
                } else if seq && same {
                    2
                } else if seq {
                    3
                } else {
                    4
                };
            }
            let mut above = [0usize; ROWS];
            for r in 1..n {
                above[r] = if rel[r - 1] == 2 { above[r - 1] + 1 } else { 0 };
            }
            let mut below = [0usize; ROWS];
            for r in (0..n - 1).rev() {
                below[r] = if rel[r] == 2 { below[r + 1] + 1 } else { 0 };
            }
            let faceup = code[..n].iter().filter(|&&x| x != 1).count();
            let whole = (code[n - 1] >= 3 && above[n - 1] + 1 == faceup) as usize;
            for r in 0..n {
                let at = sc.x.len();
                sc.x.extend_from_slice(e("code.weight", code[r] as usize));
                add(&mut sc.x[at..], e("row.weight", r));
                add(&mut sc.x[at..], e("col.weight", c));
                add(&mut sc.x[at..], e("rel_above.weight", if r > 0 { rel[r - 1] } else { 0 }));
                add(&mut sc.x[at..], e("rel_below.weight", rel[r]));
                add(&mut sc.x[at..], e("run_above.weight", above[r].min(12)));
                add(&mut sc.x[at..], e("run_below.weight", below[r].min(12)));
                add(&mut sc.x[at..], e("whole.weight", whole));
            }
        }
        sc.x.len() / d
    }

    pub fn value(&self, sc: &mut RankerScratch, enc: &[u8; EXT]) -> f32 {
        let t = self.tokens(sc, enc);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.has_avx2_fma {
            // SAFETY: checked via is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma").
            unsafe {
                return self.forward_avx2(sc, t);
            }
        }
        self.forward_scalar(sc, t)
    }

    pub fn value_scalar(&self, sc: &mut RankerScratch, enc: &[u8; EXT]) -> f32 {
        let t = self.tokens(sc, enc);
        self.forward_scalar(sc, t)
    }

    fn forward_scalar(&self, sc: &mut RankerScratch, t: usize) -> f32 {
        let (d, heads, ff) = (self.d, self.heads, self.ff);
        let dh = d / heads;
        let scale = 1.0 / (dh as f32).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            let outs = if li + 1 == self.layers.len() { 1 } else { t };
            layer_norm_scalar(&sc.x, t, d, &l.n1.0, &l.n1.1, &mut sc.h);
            linear_scalar(&sc.h, t, d, &l.in_w, &l.in_b, 3 * d, &mut sc.qkv);
            for i in 0..outs {
                for hd in 0..heads {
                    let q = &sc.qkv[i * 3 * d + hd * dh..i * 3 * d + (hd + 1) * dh];
                    let mut max_s = f32::MIN;
                    for j in 0..t {
                        sc.w[j] = scale * dot_scalar(q, &sc.qkv[j * 3 * d + d + hd * dh..j * 3 * d + d + (hd + 1) * dh]);
                        if sc.w[j] > max_s {
                            max_s = sc.w[j];
                        }
                    }
                    let mut sum = 0.0f32;
                    for wj in &mut sc.w[..t] {
                        *wj = (*wj - max_s).exp();
                        sum += *wj;
                    }
                    let inv = 1.0 / sum;
                    let o = &mut sc.att[hd * dh..(hd + 1) * dh];
                    o.fill(0.0);
                    for j in 0..t {
                        let a = sc.w[j] * inv;
                        let v = &sc.qkv[j * 3 * d + 2 * d + hd * dh..j * 3 * d + 2 * d + (hd + 1) * dh];
                        for (ok, vk) in o.iter_mut().zip(v) {
                            *ok += a * vk;
                        }
                    }
                }
                linear_scalar(&sc.att, 1, d, &l.out_w, &l.out_b, d, &mut sc.delta[i * d..(i + 1) * d]);
            }
            for i in 0..outs {
                let xi = &mut sc.x[i * d..(i + 1) * d];
                for k in 0..d {
                    xi[k] += sc.delta[i * d + k];
                }
                layer_norm_scalar(xi, 1, d, &l.n2.0, &l.n2.1, &mut sc.h[..d]);
                linear_scalar(&sc.h[..d], 1, d, &l.l1_w, &l.l1_b, ff, &mut sc.mid);
                for v in &mut sc.mid[..ff] {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
                linear_scalar(&sc.mid, 1, ff, &l.l2_w, &l.l2_b, d, &mut sc.proj);
                for k in 0..d {
                    xi[k] += sc.proj[k];
                }
            }
        }
        layer_norm_scalar(&sc.x[..d], 1, d, &self.norm.0, &self.norm.1, &mut sc.h[..d]);
        self.head_b + dot_scalar(&self.head_w, &sc.h[..d])
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward_avx2(&self, sc: &mut RankerScratch, t: usize) -> f32 {
        use crate::net::{axpy_avx2, dot_avx2, linear_avx2};
        let (d, heads, ff) = (self.d, self.heads, self.ff);
        let dh = d / heads;
        let scale = 1.0 / (dh as f32).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            let outs = if li + 1 == self.layers.len() { 1 } else { t };
            layer_norm_scalar(&sc.x, t, d, &l.n1.0, &l.n1.1, &mut sc.h);
            linear_avx2(&sc.h, t, d, &l.in_w, &l.in_b, 3 * d, &mut sc.qkv);
            for i in 0..outs {
                for hd in 0..heads {
                    let q = &sc.qkv[i * 3 * d + hd * dh..i * 3 * d + (hd + 1) * dh];
                    let mut max_s = f32::MIN;
                    for j in 0..t {
                        sc.w[j] = scale * dot_avx2(q, &sc.qkv[j * 3 * d + d + hd * dh..j * 3 * d + d + (hd + 1) * dh]);
                        if sc.w[j] > max_s {
                            max_s = sc.w[j];
                        }
                    }
                    let mut sum = 0.0f32;
                    for wj in &mut sc.w[..t] {
                        *wj = (*wj - max_s).exp();
                        sum += *wj;
                    }
                    let inv = 1.0 / sum;
                    let o = &mut sc.att[hd * dh..(hd + 1) * dh];
                    o.fill(0.0);
                    for j in 0..t {
                        let a = sc.w[j] * inv;
                        let v = &sc.qkv[j * 3 * d + 2 * d + hd * dh..j * 3 * d + 2 * d + (hd + 1) * dh];
                        axpy_avx2(a, v, o);
                    }
                }
                linear_avx2(&sc.att, 1, d, &l.out_w, &l.out_b, d, &mut sc.delta[i * d..(i + 1) * d]);
            }
            for i in 0..outs {
                let xi = &mut sc.x[i * d..(i + 1) * d];
                for k in 0..d {
                    xi[k] += sc.delta[i * d + k];
                }
                layer_norm_scalar(xi, 1, d, &l.n2.0, &l.n2.1, &mut sc.h[..d]);
                linear_avx2(&sc.h[..d], 1, d, &l.l1_w, &l.l1_b, ff, &mut sc.mid);
                for v in &mut sc.mid[..ff] {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
                linear_avx2(&sc.mid, 1, ff, &l.l2_w, &l.l2_b, d, &mut sc.proj);
                for k in 0..d {
                    xi[k] += sc.proj[k];
                }
            }
        }
        layer_norm_scalar(&sc.x[..d], 1, d, &self.norm.0, &self.norm.1, &mut sc.h[..d]);
        self.head_b + dot_avx2(&self.head_w, &sc.h[..d])
    }

    /// Rank candidate lines `[cand0, cand1, ...]` from public board `root`.
    /// Returns `Some(best_index)` if `best_index > 0` beats index 0 by `margin`, else `None`.
    pub fn rank_candidates(
        &self,
        sc: &mut RankerScratch,
        root: &[u8; SIZE],
        deals_left: usize,
        suits: u8,
        cands: &[Vec<u8>],
        margin: f32,
    ) -> Option<usize> {
        if cands.len() <= 1 {
            return None;
        }
        let ref_cfg = StageConfig::reference_for_suits(suits);
        let end_table = if deals_left > 0 { &ref_cfg.deal_empty_table } else { &ref_cfg.end_empty_table };

        let mut after_states: Vec<([u8; SIZE], bool)> = Vec::with_capacity(cands.len());
        for cand in cands {
            let mut after = *root;
            let is_deal = cand == &[255, 255, 255];
            let mut overflow = false;
            if !is_deal {
                for mv in cand.chunks_exact(3) {
                    if mv[0] == 255 {
                        break;
                    }
                    let (from, to, count) = (mv[0] as usize, mv[1] as usize, mv[2] as usize);
                    if after[crate::state::LEN + to] as usize + count > MAXC {
                        overflow = true;
                        break;
                    }
                    apply_move(&mut after, from, to, count, Some(BLANK));
                }
            }
            if overflow {
                after_states.push(([0u8; SIZE], false));
            } else {
                after_states.push((after, true));
            }
        }
        if !after_states[0].1 {
            return None;
        }
        let f0 = after_states[0].0;
        let f0_norm = ref_cfg.eval_raw(&f0, deals_left, &ref_cfg.empty_table).max(LOST) as i64;
        let f0_end = ref_cfg.eval_raw(&f0, deals_left, end_table).max(LOST) as i64;

        let mut scores = Vec::with_capacity(cands.len());
        for (i, (st, ok)) in after_states.iter().enumerate() {
            if !*ok {
                scores.push(f32::NEG_INFINITY);
                continue;
            }
            let mut enc = [0u8; EXT];
            let mut core_enc = [0u8; ENC];
            encode_compact(st, deals_left, &mut core_enc);
            if cands[i] == [255, 255, 255] {
                core_enc[ENC - 2] += 16;
            }
            enc[..ENC].copy_from_slice(&core_enc);
            let q_norm = (((ref_cfg.eval_raw(st, deals_left, &ref_cfg.empty_table).max(LOST) as i64 - f0_norm) / 2)
                .clamp(-127, 127)
                + 128) as u8;
            let q_end = (((ref_cfg.eval_raw(st, deals_left, end_table).max(LOST) as i64 - f0_end) / 2)
                .clamp(-127, 127)
                + 128) as u8;
            enc[ENC] = (i == 0) as u8;
            enc[ENC + 1] = q_norm;
            enc[ENC + 2] = q_end;
            let logit = self.value(sc, &enc);
            scores.push(1.0 / (1.0 + (-logit).exp()));
        }
        let best = (1..cands.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(b.cmp(&a)))?;
        if scores[best] > scores[0] + margin {
            Some(best)
        } else {
            None
        }
    }
}
