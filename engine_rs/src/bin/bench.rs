//! Standalone microbenchmark, batch evaluator (`verify_ziegler.mjs`-compatible),
//! parity probe, and strictly public-information trajectory collector for `engine_rs`.

use spider_engine::game::{mask, Game, Move, NUM_COLS};
use spider_engine::net::{build_candidate_endpoint, NetScratch, NetWeights, SPV4_POL_SCALARS};
use spider_engine::player::{EnginePlayer, EngineProfile, PlayerMode, StepStats};
use spider_engine::ranker::{RankerScratch, RankerWeights, EXT};
use spider_engine::search::{encode_compact, Search, StageConfig, ENC};
use spider_engine::state::{from_game_to_compact, PublicObs, BLANK, DONE, DOWN, LEN, MAXC, Rng, SIZE};
use spider_engine::worlds::{eval_candidates_crn_q, WorkerScratch};
use std::collections::HashSet;
use std::fs::File;
use std::hash::BuildHasherDefault;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Minimal zero-dependency SHA-256 (for `verify_ziegler.mjs` deck_sha256)
// ---------------------------------------------------------------------------

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (hv, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hv = hv.wrapping_add(add);
        }
    }
    let mut out = String::with_capacity(64);
    for v in h {
        out.push_str(&format!("{v:08x}"));
    }
    out
}

#[inline]
fn local_card(c: u8) -> u8 {
    let su = match c / 13 {
        2 => 3,
        3 => 2,
        x => x,
    };
    su * 13 + (c % 13)
}

fn opening_deck_sha256(g: &Game) -> String {
    let mut deck = Vec::with_capacity(105);
    deck.push(g.suits);
    for col in &g.columns {
        for &c in col {
            deck.push(local_card(c.0));
        }
    }
    for &c in g.stock.iter().rev() {
        deck.push(local_card(c.0));
    }
    sha256_hex(&deck)
}

fn read_lock_commit() -> String {
    let lock_path = Path::new("benchmarks/ziegler-lock.json");
    if let Ok(txt) = std::fs::read_to_string(lock_path) {
        if let Some(pos) = txt.find("\"commit\"") {
            if let Some(colon) = txt[pos..].find(':') {
                let rest = txt[pos + colon + 1..].trim_start();
                if let Some(stripped) = rest.strip_prefix('"') {
                    if let Some(end) = stripped.find('"') {
                        return stripped[..end].to_string();
                    }
                }
            }
        }
    }
    "ebdefd6dda58375d32a6bd1fbdbe94774e5ba582".to_string()
}

fn load_models(
    value_path: Option<&Path>,
    ranker_path: Option<&Path>,
) -> (Option<std::sync::Arc<NetWeights>>, Option<std::sync::Arc<RankerWeights>>) {
    let base = Path::new("build/reference/ebdefd6dda58375d32a6bd1fbdbe94774e5ba582");
    let vp = value_path
        .map(PathBuf::from)
        .unwrap_or_else(|| base.join("web/static/nets/value.bin"));
    let rp = ranker_path
        .map(PathBuf::from)
        .unwrap_or_else(|| base.join("vnet/rank.bin"));
    let v = NetWeights::load_file(&vp);
    let r = RankerWeights::load_file(&rp);
    (v, r)
}

fn write_cols_json(out: &mut String, obs: &PublicObs) {
    out.push('[');
    for c in 0..NUM_COLS {
        if c > 0 {
            out.push(',');
        }
        let n = obs.s[LEN + c] as usize;
        let d = obs.s[DOWN + c] as usize;
        out.push('[');
        out.push_str(&d.to_string());
        for i in 0..n {
            out.push(',');
            let v = if i < d { BLANK } else { obs.s[c * MAXC + i] };
            out.push_str(&v.to_string());
        }
        out.push(']');
    }
    out.push(']');
}

fn obs_compact_json_into(out: &mut String, obs: &PublicObs, next_kind: u8) {
    out.push_str("{\"suits\":");
    out.push_str(&obs.suits.to_string());
    out.push_str(",\"stock_n\":");
    out.push_str(&obs.stock_n.to_string());
    out.push_str(",\"done\":[");
    for i in 0..4 {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&obs.done[i].to_string());
    }
    out.push_str("],\"nk\":");
    out.push_str(&next_kind.to_string());
    out.push_str(",\"cols\":");
    write_cols_json(out, obs);
    out.push('}');
}

fn run_micro(args: &[String]) {
    let mut val_override: Option<PathBuf> = None;
    let mut rk_override: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--value-net" => { i += 1; val_override = Some(PathBuf::from(&args[i])); }
            "--ranker-net" => { i += 1; rk_override = Some(PathBuf::from(&args[i])); }
            _ => {}
        }
        i += 1;
    }

    let (vnet, rnet) = load_models(val_override.as_deref(), rk_override.as_deref());
    let net = vnet.expect("missing value net (run python -m experiments.build_reference or pass --value-net)");
    let rk = rnet.expect("missing rank.bin; run python -m experiments.build_reference");

    let mut positions = Vec::new();
    for seed in 1..=50u64 {
        let mut g = Game::new(4, seed);
        for _ in 0..((seed % 4) + 1) {
            if g.check_deal().is_ok() {
                let _ = g.apply(Move::Deal);
            }
        }
        let obs = from_game_to_compact(&mask(&g));
        let mut enc = [0u8; ENC];
        encode_compact(&obs.s, obs.stock_n / NUM_COLS, &mut enc);
        positions.push((obs, enc));
    }

    let mut net_sc = NetScratch::new(&net);
    let mut rk_sc = RankerScratch::new(&rk);
    let mut search = Search::default();

    let mut max_net_diff = 0.0f64;
    let mut max_rk_diff = 0.0f32;
    let mut nks = Vec::with_capacity(positions.len());
    for (obs, enc) in &positions {
        let nk = if net.is_spv4() {
            search.next_kind_obs(&obs.s, obs.stock_n / NUM_COLS, obs.suits)
        } else {
            search.next_kind(enc, 4)
        };
        nks.push(nk);
        let p_avx = net.win_prob_obs(&mut net_sc, &mut search, obs);
        let p_sca = net.win_prob_obs_scalar(&mut net_sc, &mut search, obs);
        max_net_diff = max_net_diff.max((p_avx - p_sca).abs());

        let mut ext = [0u8; EXT];
        ext[..ENC].copy_from_slice(enc);
        ext[ENC] = 1;
        ext[ENC + 1] = 128;
        ext[ENC + 2] = 128;
        let r_avx = rk.value(&mut rk_sc, &ext);
        let r_sca = rk.value_scalar(&mut rk_sc, &ext);
        max_rk_diff = max_rk_diff.max((r_avx - r_sca).abs());
    }

    let rounds = 4;
    let t0 = Instant::now();
    let mut sink = 0.0f64;
    for _ in 0..rounds {
        for (i, (obs, enc)) in positions.iter().enumerate() {
            if net.is_spv4() {
                sink += net.win_prob_obs(&mut net_sc, &mut search, obs);
            } else {
                sink += net.win_prob_from_enc(&mut net_sc, enc, 4, nks[i]);
            }
        }
    }
    let net_only_ms = t0.elapsed().as_secs_f64() * 1000.0 / (rounds * positions.len()) as f64;

    let t1 = Instant::now();
    for _ in 0..rounds {
        for (obs, enc) in &positions {
            if net.is_spv4() {
                sink += net.win_prob_obs(&mut net_sc, &mut search, obs);
            } else {
                let nk = search.next_kind(enc, 4);
                sink += net.win_prob_from_enc(&mut net_sc, enc, 4, nk);
            }
        }
    }
    let net_with_nk_ms = t1.elapsed().as_secs_f64() * 1000.0 / (rounds * positions.len()) as f64;

    let t2 = Instant::now();
    for _ in 0..rounds {
        for (obs, _) in &positions {
            sink += net.win_prob_obs_scalar(&mut net_sc, &mut search, obs);
        }
    }
    let net_scalar_ms = t2.elapsed().as_secs_f64() * 1000.0 / (rounds * positions.len()) as f64;

    let t3 = Instant::now();
    let mut r_sink = 0.0f32;
    for _ in 0..rounds {
        for (_, enc) in &positions {
            let mut ext = [0u8; EXT];
            ext[..ENC].copy_from_slice(enc);
            ext[ENC] = 1;
            ext[ENC + 1] = 128;
            ext[ENC + 2] = 128;
            r_sink += rk.value(&mut rk_sc, &ext);
        }
    }
    let rk_avx_ms = t3.elapsed().as_secs_f64() * 1000.0 / (rounds * positions.len()) as f64;

    let cfg = StageConfig::strong_fast_stages(4)[5];
    let t4 = Instant::now();
    let mut total_nodes = 0usize;
    for (obs, _) in &positions {
        search.search(&obs.s, &cfg, cfg.splits, cfg.beam);
        total_nodes += search.count;
    }
    let search_s = t4.elapsed().as_secs_f64();
    let nodes_per_sec = total_nodes as f64 / search_s;

    let mut rng = Rng(777);
    let _ = rng.next();
    println!(
        "{{\"format\":\"{}\",\"net_max_abs_diff\":{:.3e},\"ranker_max_abs_diff\":{:.3e},\"net_avx2_ms\":{:.4},\"net_with_nextkind_ms\":{:.4},\"net_scalar_ms\":{:.4},\"ranker_avx2_ms\":{:.4},\"search_nodes_per_sec\":{:.0},\"sink\":{:.3}}}",
        if net.is_spv4() { "SPV4" } else { "SPV3" },
        max_net_diff,
        max_rk_diff,
        net_only_ms,
        net_with_nk_ms,
        net_scalar_ms,
        rk_avx_ms,
        nodes_per_sec,
        sink + r_sink as f64
    );
}

fn run_spv4_parity(args: &[String]) {
    let mut val_path: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--value-net" {
            i += 1;
            val_path = Some(PathBuf::from(&args[i]));
        }
        i += 1;
    }
    let vp = val_path.expect("spv4-parity requires --value-net PATH");
    let net = NetWeights::load_file(&vp).expect("failed to load SPV4 value net");
    let mut sc = NetScratch::new(&net);
    let mut search = Search::default();
    let visited = HashSet::<u64, BuildHasherDefault<spider_engine::search::KeyHasher>>::default();

    // Build deterministic positions across 4/2/1 suits plus a deep len>32 board.
    let mut positions: Vec<PublicObs> = Vec::new();
    for (suits, seed, deals) in [(4u8, 1u64, 1usize), (4, 2, 2), (2, 1, 1), (2, 3, 2), (1, 1, 1), (1, 2, 0)] {
        let mut g = Game::new(suits, seed);
        for _ in 0..deals {
            if g.check_deal().is_ok() {
                let _ = g.apply(Move::Deal);
            }
        }
        positions.push(from_game_to_compact(&mask(&g)));
    }
    // Synthetic valid 4-suit board with col 0 length = 36 (> 32!) to exercise zero truncation.
    let mut deep_s = [0u8; SIZE];
    let mut counts = [2i32; 52];
    deep_s[LEN] = 36;
    deep_s[DOWN] = 2;
    deep_s[0] = BLANK;
    deep_s[1] = BLANK;
    let mut card_pool: Vec<u8> = Vec::new();
    for c in 0..52u8 {
        card_pool.push(c);
        card_pool.push(c);
    }
    let mut idx = 0usize;
    for r in 2..36usize {
        deep_s[r] = card_pool[idx];
        counts[card_pool[idx] as usize] -= 1;
        idx += 1;
    }
    for c in 1..NUM_COLS {
        deep_s[LEN + c] = 2;
        deep_s[DOWN + c] = 1;
        deep_s[c * MAXC] = BLANK;
        let card = card_pool[idx];
        deep_s[c * MAXC + 1] = card;
        counts[card as usize] -= 1;
        idx += 1;
    }
    let deep_obs = PublicObs {
        s: deep_s,
        done: [0; 4],
        stock_n: 50,
        suits: 4,
    };
    assert!(deep_obs.validate(), "synthetic deep_obs must be valid");
    positions.push(deep_obs);

    let mut max_avx_diff = 0.0f64;
    let mut out = String::from("{\"cases\":[");
    for (p_idx, obs) in positions.iter().enumerate() {
        if p_idx > 0 {
            out.push(',');
        }
        let deals_left = obs.stock_n / NUM_COLS;
        let nk = search.next_kind_obs(&obs.s, deals_left, obs.suits);
        let p_avx = net.win_prob_obs(&mut sc, &mut search, obs);
        let p_sca = net.win_prob_obs_scalar(&mut sc, &mut search, obs);
        max_avx_diff = max_avx_diff.max((p_avx - p_sca).abs());

        let stages = StageConfig::strong_fast_stages_m1(obs.suits);
        let cands = search.extract_stretch_candidates_v2(obs, &visited, &stages, 4, 1, true, 6);
        let logits_avx = net.score_candidates_v4(&mut sc, &mut search, obs, &cands);
        let logits_sca = net.score_candidates_v4_scalar(&mut sc, &mut search, obs, &cands);
        for (&la, &ls) in logits_avx.iter().zip(&logits_sca) {
            if la.is_finite() && ls.is_finite() {
                max_avx_diff = max_avx_diff.max((la - ls).abs() as f64);
            }
        }

        let ref_cfg = stages[deals_left.min(5)];
        let deal_tbl = if deals_left > 0 { &ref_cfg.deal_empty_table } else { &ref_cfg.end_empty_table };
        let root_norm = ref_cfg.eval_raw(&obs.s, deals_left, &ref_cfg.empty_table).max(spider_engine::search::LOST) as f64;
        let root_deal_heur = ref_cfg.eval_raw(&obs.s, deals_left, deal_tbl).max(spider_engine::search::LOST) as f64;
        let root_empties = (0..NUM_COLS).filter(|&c| obs.s[LEN + c] == 0).count() as f32;
        let root_hidden = obs.total_hidden() as f32;
        let root_done = obs.s[DONE] as f32;

        out.push_str("{\"obs\":");
        obs_compact_json_into(&mut out, obs, nk);
        out.push_str(&format!(",\"win_prob\":{p_avx:.8},\"cands\":["));
        for (ci, cand) in cands.iter().enumerate() {
            if ci > 0 {
                out.push(',');
            }
            let (scalars, end_obs, ok) = build_candidate_endpoint(
                obs,
                cand,
                ci == 0,
                &ref_cfg,
                deal_tbl,
                root_norm,
                root_deal_heur,
                root_empties,
                root_hidden,
                root_done,
            );
            let end_nk = search.next_kind_obs(&end_obs.s, end_obs.stock_n / NUM_COLS, end_obs.suits);
            out.push_str("{\"is_deal\":");
            out.push_str(if cand.as_slice() == [255, 255, 255] { "true" } else { "false" });
            out.push_str(",\"ok\":");
            out.push_str(if ok { "true" } else { "false" });
            out.push_str(",\"logit\":");
            out.push_str(&format!("{:.8}", logits_avx[ci]));
            out.push_str(",\"sc\":[");
            for (si, &sv) in scalars.iter().enumerate() {
                if si > 0 {
                    out.push(',');
                }
                out.push_str(&format!("{sv:.7}"));
            }
            out.push_str("],\"end\":");
            obs_compact_json_into(&mut out, &end_obs, end_nk);
            out.push('}');
        }
        out.push_str("]}");
    }
    out.push_str(&format!("],\"avx2_vs_scalar_max_diff\":{max_avx_diff:.6e}}}"));
    println!("{out}");
}

struct PlayRow {
    idx: usize,
    seed: u64,
    deck_sha256: String,
    won: u8,
    sets: usize,
    steps: usize,
    end: &'static str,
    endg: u32,
    pruned: u32,
    game_s: f64,
    think_s: f64,
    calls: u64,
    cached: u64,
    audit_sum: f64,
    audit_win_sum: f64,
    overrides: u32,
    worlds_sum: u64,
    mw_calls: u64,
    rollouts_sum: u64,
    policy_scored: u64,
    trace: Vec<[i32; 3]>,
}

fn run_play(args: &[String]) {
    let mut suits = 4u8;
    let mut first = 9_600_001u64;
    let mut count = 16usize;
    let mut mode = PlayerMode::StrongFast;
    let mut budget_us = 250_000u64;
    let mut threads = 4usize;
    let mut workers = 1usize;
    let mut weights_spec = String::new();
    let mut roll_spec = String::new();
    let mut adv_margin = 0.06f32;
    let mut dump_outcomes = false;
    let mut audit = 0usize;
    let mut z_keep: Option<f64> = None;
    let mut stop_override: Option<usize> = None;
    let mut profile_arg: Option<EngineProfile> = None;
    let mut val_override: Option<PathBuf> = None;
    let mut rk_override: Option<PathBuf> = None;
    let mut dump_dir: Option<PathBuf> = None;
    let mut arm_name: Option<String> = None;
    let mut suite_name: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--suits" => { i += 1; suits = args[i].parse().unwrap(); }
            "--first" => { i += 1; first = args[i].parse().unwrap(); }
            "--count" => { i += 1; count = args[i].parse().unwrap(); }
            "--mode" => {
                i += 1;
                mode = match args[i].as_str() {
                    "strong-max" | "max" => PlayerMode::StrongMax,
                    _ => PlayerMode::StrongFast,
                };
            }
            "--budget-us" => { i += 1; budget_us = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            "--workers" => { i += 1; workers = args[i].parse().unwrap(); }
            "--weights" => { i += 1; weights_spec = args[i].clone(); }
            "--roll-weights" => { i += 1; roll_spec = args[i].clone(); }
            "--adv-margin" => { i += 1; adv_margin = args[i].parse().unwrap(); }
            "--audit" => { i += 1; audit = args[i].parse().unwrap(); }
            "--z-keep" => { i += 1; z_keep = Some(args[i].parse().unwrap()); }
            "--stop" => { i += 1; stop_override = Some(args[i].parse().unwrap()); }
            "--profile" => {
                i += 1;
                profile_arg = Some(EngineProfile::parse(&args[i]).expect("unknown --profile value"));
            }
            "--value-net" => { i += 1; val_override = Some(PathBuf::from(&args[i])); }
            "--ranker-net" => { i += 1; rk_override = Some(PathBuf::from(&args[i])); }
            "--dump-dir" => { i += 1; dump_dir = Some(PathBuf::from(&args[i])); }
            "--arm" => { i += 1; arm_name = Some(args[i].clone()); }
            "--suite-name" => { i += 1; suite_name = Some(args[i].clone()); }
            "--dump-outcomes" => { dump_outcomes = true; }
            _ => {}
        }
        i += 1;
    }

    let (vnet, rnet) = load_models(val_override.as_deref(), rk_override.as_deref());
    let resolved_arm = arm_name.unwrap_or_else(|| match mode {
        PlayerMode::StrongMax => "strong-max".to_string(),
        PlayerMode::StrongFast => "strong-fast".to_string(),
    });
    let need_trace = dump_dir.is_some();

    let next_idx = AtomicUsize::new(0);
    let results: Mutex<Vec<PlayRow>> = Mutex::new(Vec::with_capacity(count));
    let actual_workers = workers.clamp(1, count.max(1));
    let t_wall = Instant::now();

    std::thread::scope(|scope| {
        for _ in 0..actual_workers {
            let vref = vnet.clone();
            let rref = rnet.clone();
            let weights_spec_ref = &weights_spec;
            let roll_spec_ref = &roll_spec;
            let next_idx_ref = &next_idx;
            let results_ref = &results;
            scope.spawn(move || {
                let mut player = EnginePlayer::new(suits, mode, threads, vref.clone(), rref);
                if let Some(p) = profile_arg {
                    player.set_profile(p);
                }
                let (base_fast, base_roll) = player.stages();
                let fast_cfg = StageConfig::apply_overrides(base_fast, weights_spec_ref);
                let roll_cfg = StageConfig::apply_overrides(base_roll, roll_spec_ref);
                player.set_stages(fast_cfg, roll_cfg, adv_margin);
                player.set_audit_worlds(audit);
                player.set_z_keep(z_keep);
                player.set_stop_override(stop_override);

                let mut stats = StepStats::default();
                loop {
                    let idx = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= count {
                        break;
                    }
                    let seed = first + idx as u64;
                    let mut g = Game::new(suits, seed);
                    let deck_sha256 = if need_trace { opening_deck_sha256(&g) } else { String::new() };
                    let mut trace: Vec<[i32; 3]> = if need_trace { Vec::with_capacity(256) } else { Vec::new() };
                    player.reset();
                    let mut endg = 0u32;
                    let mut pruned = 0u32;
                    let mut audit_sum = 0.0f64;
                    let mut audit_win_sum = 0.0f64;
                    let mut overrides = 0u32;
                    let mut worlds_sum = 0u64;
                    let mut mw_calls = 0u64;
                    let mut rollouts_sum = 0u64;
                    let mut policy_scored = 0u64;
                    let mut calls = 0u64;
                    let mut cached = 0u64;
                    let mut think_s = 0.0f64;
                    let mut end = "limit";
                    let t_game = Instant::now();
                    for _ in 0..5000 {
                        if g.is_won() {
                            end = "win";
                            break;
                        }
                        if g.legal_moves().is_empty() {
                            end = "deadlock";
                            break;
                        }
                        let obs = from_game_to_compact(&mask(&g));
                        let t0 = Instant::now();
                        let choice = player.choose(&obs, budget_us, &mut stats);
                        policy_scored += u64::from(stats.policy_scored);
                        let Some(mv) = choice else {
                            think_s += t0.elapsed().as_secs_f64();
                            calls += 1;
                            pruned += stats.pruned_lost;
                            end = "give_up";
                            break;
                        };
                        think_s += t0.elapsed().as_secs_f64();
                        calls += 1;
                        if stats.cached != 0 {
                            cached += 1;
                        } else {
                            rollouts_sum += stats.rollouts;
                            if stats.tier == 7 && stats.worlds > 0 {
                                worlds_sum += stats.worlds as u64;
                                mw_calls += 1;
                            }
                        }
                        endg |= stats.endgame_solved;
                        pruned += stats.pruned_lost;
                        audit_sum += stats.audit_gain;
                        audit_win_sum += stats.audit_win_gain;
                        overrides += stats.changed;
                        if need_trace {
                            let step = match mv {
                                Move::Deal => [-1i32, 0, 0],
                                Move::Move { from, to, count } => {
                                    [from as i32, (g.columns[from].len() - count) as i32, to as i32]
                                }
                            };
                            trace.push(step);
                        }
                        g.apply(mv).expect("illegal move");
                    }
                    let won = g.is_won() as u8;
                    if won != 0 {
                        end = "win";
                    }
                    let sets = g.completed.len();
                    let steps = trace.len();
                    let game_s = t_game.elapsed().as_secs_f64();
                    results_ref.lock().unwrap().push(PlayRow {
                        idx,
                        seed,
                        deck_sha256,
                        won,
                        sets,
                        steps,
                        end,
                        endg,
                        pruned,
                        game_s,
                        think_s,
                        calls,
                        cached,
                        audit_sum,
                        audit_win_sum,
                        overrides,
                        worlds_sum,
                        mw_calls,
                        rollouts_sum,
                        policy_scored,
                        trace,
                    });
                }
            });
        }
    });

    let wall_s = t_wall.elapsed().as_secs_f64();
    let mut rows = results.into_inner().unwrap();
    rows.sort_unstable_by_key(|r| r.idx);

    if let Some(dir) = dump_dir {
        std::fs::create_dir_all(&dir).expect("failed to create --dump-dir");
        let deals_path = dir.join("deals.jsonl");
        let f = File::create(&deals_path).expect("failed to create deals.jsonl");
        let mut bw = BufWriter::new(f);
        for r in &rows {
            let mut line = format!(
                "{{\"arm\":\"{}\",\"seed\":{},\"suits\":{},\"deck_sha256\":\"{}\",\"won\":{},\"sets\":{},\"steps\":{},\"end\":\"{}\",\"game_ms\":{:.3},\"think_ms\":{:.3},\"policy_scored\":{},\"trace\":[",
                resolved_arm,
                r.seed,
                suits,
                r.deck_sha256,
                if r.won != 0 { "true" } else { "false" },
                r.sets,
                r.steps,
                r.end,
                r.game_s * 1000.0,
                r.think_s * 1000.0,
                r.policy_scored
            );
            for (ti, mv) in r.trace.iter().enumerate() {
                if ti > 0 {
                    line.push(',');
                }
                line.push_str(&format!("[{},{},{}]", mv[0], mv[1], mv[2]));
            }
            line.push_str("]}");
            writeln!(bw, "{line}").unwrap();
        }
        bw.flush().unwrap();

        let wins: usize = rows.iter().map(|r| r.won as usize).sum();
        let sets_total: usize = rows.iter().map(|r| r.sets).sum();
        let steps_total: usize = rows.iter().map(|r| r.steps).sum();
        let cpu_s: f64 = rows.iter().map(|r| r.game_s).sum();
        let think_s: f64 = rows.iter().map(|r| r.think_s).sum();
        let non_cached: u64 = rows.iter().map(|r| r.calls.saturating_sub(r.cached)).sum();
        let worlds_tot: u64 = rows.iter().map(|r| r.worlds_sum).sum();
        let rolls_tot: u64 = rows.iter().map(|r| r.rollouts_sum).sum();
        let commit = read_lock_commit();
        let sname = suite_name.unwrap_or_else(|| format!("{suits}suit-{first}-{count}"));
        let sum_json = format!(
            "{{\n  \"suite\": \"{sname}\",\n  \"schedule\": [[{suits}, {first}, {count}]],\n  \"arm_budgets\": {{\"{resolved_arm}\": {budget_us}}},\n  \"threads\": {threads},\n  \"workers\": {workers},\n  \"reference\": {{\"commit\": \"{commit}\"}},\n  \"groups\": [{{\n    \"suits\": {suits},\n    \"arm\": \"{resolved_arm}\",\n    \"games\": {count},\n    \"wins\": {wins},\n    \"win_rate\": {:.6},\n    \"mean_sets\": {:.4},\n    \"mean_steps\": {:.2},\n    \"mean_game_ms\": {:.3},\n    \"mean_think_ms\": {:.3},\n    \"mean_worlds_per_call\": {:.2},\n    \"mean_rollouts_per_call\": {:.2}\n  }}],\n  \"paired\": []\n}}\n",
            wins as f64 / count as f64,
            sets_total as f64 / count as f64,
            steps_total as f64 / count as f64,
            (cpu_s * 1000.0) / count as f64,
            (think_s * 1000.0) / count as f64,
            if non_cached > 0 { worlds_tot as f64 / non_cached as f64 } else { 0.0 },
            if non_cached > 0 { rolls_tot as f64 / non_cached as f64 } else { 0.0 },
        );
        std::fs::write(dir.join("summary.json"), sum_json).expect("failed to write summary.json");
    }

    let wins: usize = rows.iter().map(|r| r.won as usize).sum();
    let sets_total: usize = rows.iter().map(|r| r.sets).sum();
    let endgame_solves: u32 = rows.iter().map(|r| r.endg).sum();
    let pruned_total: u32 = rows.iter().map(|r| r.pruned).sum();
    let cpu_s: f64 = rows.iter().map(|r| r.game_s).sum();
    let audit_total: f64 = rows.iter().map(|r| r.audit_sum).sum();
    let audit_win_total: f64 = rows.iter().map(|r| r.audit_win_sum).sum();
    let overrides_total: u32 = rows.iter().map(|r| r.overrides).sum();
    let worlds_total: u64 = rows.iter().map(|r| r.worlds_sum).sum();
    let mw_calls_total: u64 = rows.iter().map(|r| r.mw_calls).sum();

    let mean_audit_win = audit_win_total / count as f64;
    let se_audit_win = if count > 1 {
        let var: f64 = rows.iter().map(|r| (r.audit_win_sum - mean_audit_win).powi(2)).sum::<f64>() / (count - 1) as f64;
        (var / count as f64).sqrt()
    } else {
        0.0
    };
    let mean_audit_net = audit_total / count as f64;
    let mean_worlds = if mw_calls_total > 0 {
        worlds_total as f64 / mw_calls_total as f64
    } else {
        0.0
    };

    if dump_outcomes {
        let bits: String = rows.iter().map(|r| if r.won != 0 { '1' } else { '0' }).collect();
        println!(
            "{{\"mode\":\"{:?}\",\"suits\":{},\"first\":{},\"count\":{},\"wins\":{},\"win_rate\":{:.4},\"mean_sets\":{:.3},\"mean_game_s\":{:.3},\"wall_s\":{:.3},\"endgame_solves\":{},\"pruned_lost\":{},\"mean_overrides\":{:.3},\"mean_worlds\":{:.2},\"mean_audit_win_gain\":{:.4},\"se_audit_win_gain\":{:.4},\"mean_audit_net_gain\":{:.4},\"mean_audit_gain\":{:.4},\"outcomes\":\"{}\"}}",
            mode, suits, first, count, wins, wins as f64 / count as f64, sets_total as f64 / count as f64, cpu_s / count as f64, wall_s, endgame_solves, pruned_total, overrides_total as f64 / count as f64, mean_worlds, mean_audit_win, se_audit_win, mean_audit_net, mean_audit_net, bits
        );
    } else {
        println!(
            "{{\"mode\":\"{:?}\",\"suits\":{},\"first\":{},\"count\":{},\"wins\":{},\"win_rate\":{:.4},\"mean_sets\":{:.3},\"mean_game_s\":{:.3},\"wall_s\":{:.3},\"endgame_solves\":{},\"pruned_lost\":{},\"mean_overrides\":{:.3},\"mean_worlds\":{:.2},\"mean_audit_win_gain\":{:.4},\"se_audit_win_gain\":{:.4},\"mean_audit_net_gain\":{:.4},\"mean_audit_gain\":{:.4}}}",
            mode, suits, first, count, wins, wins as f64 / count as f64, sets_total as f64 / count as f64, cpu_s / count as f64, wall_s, endgame_solves, pruned_total, overrides_total as f64 / count as f64, mean_worlds, mean_audit_win, se_audit_win, mean_audit_net, mean_audit_net
        );
    }
}

struct CollectCand {
    end_obs: PublicObs,
    end_nk: u8,
    scalars: [f32; SPV4_POL_SCALARS],
    q_mw: f32,
    is_deal: bool,
}

struct CollectSample {
    obs: PublicObs,
    nk: u8,
    step: usize,
    cands: Vec<CollectCand>,
}

fn run_collect(args: &[String]) {
    let mut suits = 4u8;
    let mut first = 10_000_001u64;
    let mut count = 100usize;
    let mut mode = PlayerMode::StrongFast;
    let mut budget_us = 250_000u64;
    let mut workers = 1usize;
    let mut q_worlds = 0usize;
    let mut q_prob = 0.15f64;
    let mut val_prob = 0.25f64;
    let mut profile_arg: Option<EngineProfile> = None;
    let mut val_override: Option<PathBuf> = None;
    let mut rk_override: Option<PathBuf> = None;
    let mut out_path = PathBuf::from("collect.jsonl");

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--suits" => { i += 1; suits = args[i].parse().unwrap(); }
            "--first" => { i += 1; first = args[i].parse().unwrap(); }
            "--count" => { i += 1; count = args[i].parse().unwrap(); }
            "--mode" => {
                i += 1;
                mode = match args[i].as_str() {
                    "strong-max" | "max" => PlayerMode::StrongMax,
                    _ => PlayerMode::StrongFast,
                };
            }
            "--budget-us" => { i += 1; budget_us = args[i].parse().unwrap(); }
            "--workers" => { i += 1; workers = args[i].parse().unwrap(); }
            "--q-worlds" => { i += 1; q_worlds = args[i].parse().unwrap(); }
            "--q-prob" => { i += 1; q_prob = args[i].parse().unwrap(); }
            "--val-prob" => { i += 1; val_prob = args[i].parse().unwrap(); }
            "--profile" => {
                i += 1;
                profile_arg = Some(EngineProfile::parse(&args[i]).expect("unknown --profile"));
            }
            "--value-net" => { i += 1; val_override = Some(PathBuf::from(&args[i])); }
            "--ranker-net" => { i += 1; rk_override = Some(PathBuf::from(&args[i])); }
            "--out" => { i += 1; out_path = PathBuf::from(&args[i]); }
            _ => {}
        }
        i += 1;
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).expect("failed to create collect output dir");
        }
    }
    let (vnet, rnet) = load_models(val_override.as_deref(), rk_override.as_deref());
    let file = File::create(&out_path).expect("failed to create collect output file");
    let writer = Mutex::new(BufWriter::new(file));
    let next_idx = AtomicUsize::new(0);
    let actual_workers = workers.clamp(1, count.max(1));
    let t_wall = Instant::now();
    let total_samples = AtomicUsize::new(0);
    let total_q = AtomicUsize::new(0);
    let total_wins = AtomicUsize::new(0);

    std::thread::scope(|scope| {
        for _ in 0..actual_workers {
            let vref = vnet.clone();
            let rref = rnet.clone();
            let writer_ref = &writer;
            let total_samples_ref = &total_samples;
            let total_q_ref = &total_q;
            let total_wins_ref = &total_wins;
            let next_idx_ref = &next_idx;
            scope.spawn(move || {
                // Use threads=1 inside collect workers so outer `--workers` scales linearly without oversubscription.
                let mut player = EnginePlayer::new(suits, mode, 1, vref.clone(), rref);
                if let Some(p) = profile_arg {
                    player.set_profile(p);
                }
                let (fast_cfg, roll_cfg) = player.stages();
                let expanded = player.flags.expanded_cands
                    || (player.flags.use_spv4_policy && vref.as_ref().is_some_and(|n| n.has_policy_head()));

                let mut search = Search::default();
                let mut worker_pool = vec![WorkerScratch::new_opt(vref.as_deref())];
                let mut stats = StepStats::default();
                let visited = HashSet::<u64, BuildHasherDefault<spider_engine::search::KeyHasher>>::default();

                loop {
                    let idx = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= count {
                        break;
                    }
                    let seed = first + idx as u64;
                    let mut g = Game::new(suits, seed);
                    player.reset();
                    let mut rng = Rng(seed ^ 0xC011_EC70_9988_7766u64);
                    let mut samples: Vec<CollectSample> = Vec::with_capacity(64);

                    for step_idx in 0..5000 {
                        if g.is_won() || g.legal_moves().is_empty() {
                            break;
                        }
                        let obs = from_game_to_compact(&mask(&g));
                        debug_assert!(obs.validate());
                        let u_rand = ((rng.next() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                        let u_q = ((rng.next() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                        let take_q = q_worlds > 0 && u_q < q_prob;
                        let take_val = take_q || u_rand < val_prob;

                        if take_val && step_idx % 2 == 0 {
                            let deals_left = obs.stock_n / NUM_COLS;
                            let nk = search.next_kind_obs(&obs.s, deals_left, obs.suits);
                            let mut cand_recs = Vec::new();
                            if take_q && obs.total_hidden() > 0 {
                                let raw_cands = if expanded {
                                    search.extract_stretch_candidates_v2(
                                        &obs,
                                        &visited,
                                        &fast_cfg,
                                        6,
                                        2,
                                        true,
                                        10,
                                    )
                                } else {
                                    search.extract_stretch_candidates(
                                        &obs,
                                        &visited,
                                        &fast_cfg,
                                        3,
                                        2,
                                        true,
                                        5,
                                    )
                                };
                                if raw_cands.len() > 1 {
                                    let stop = if suits == 1 || vref.is_none() { 0 } else if deals_left == 0 && obs.total_hidden() <= 8 { 0 } else { 8 };
                                    let q_vals = eval_candidates_crn_q(
                                        &obs,
                                        &raw_cands,
                                        q_worlds,
                                        stop,
                                        &roll_cfg,
                                        vref.as_ref(),
                                        &mut worker_pool,
                                        1,
                                    );
                                    let ref_cfg = fast_cfg[deals_left.min(5)];
                                    let deal_tbl = if deals_left > 0 { &ref_cfg.deal_empty_table } else { &ref_cfg.end_empty_table };
                                    let root_norm = ref_cfg.eval_raw(&obs.s, deals_left, &ref_cfg.empty_table).max(spider_engine::search::LOST) as f64;
                                    let root_deal = ref_cfg.eval_raw(&obs.s, deals_left, deal_tbl).max(spider_engine::search::LOST) as f64;
                                    let root_emp = (0..NUM_COLS).filter(|&c| obs.s[LEN + c] == 0).count() as f32;
                                    let root_hid = obs.total_hidden() as f32;
                                    let root_done = obs.s[DONE] as f32;
                                    for (ci, cand) in raw_cands.iter().enumerate() {
                                        let (scalars, end_obs, ok) = build_candidate_endpoint(
                                            &obs,
                                            cand,
                                            ci == 0,
                                            &ref_cfg,
                                            deal_tbl,
                                            root_norm,
                                            root_deal,
                                            root_emp,
                                            root_hid,
                                            root_done,
                                        );
                                        if ok {
                                            let end_nk = search.next_kind_obs(&end_obs.s, end_obs.stock_n / NUM_COLS, end_obs.suits);
                                            cand_recs.push(CollectCand {
                                                end_obs,
                                                end_nk,
                                                scalars,
                                                q_mw: q_vals[ci],
                                                is_deal: cand.as_slice() == [255, 255, 255],
                                            });
                                        }
                                    }
                                    total_q_ref.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            samples.push(CollectSample {
                                obs: obs.clone(),
                                nk,
                                step: step_idx,
                                cands: cand_recs,
                            });
                        }

                        let Some(mv) = player.choose(&obs, budget_us, &mut stats) else {
                            break;
                        };
                        g.apply(mv).expect("illegal move in collect");
                    }

                    let won = g.is_won() as u8;
                    if won != 0 {
                        total_wins_ref.fetch_add(1, Ordering::Relaxed);
                    }
                    let final_sets = g.completed.len();
                    let final_hidden_rem: usize = g.face_down.iter().sum();

                    let mut chunk_buf = String::with_capacity(samples.len() * 256);
                    for s_rec in samples {
                        chunk_buf.push_str("{\"seed\":");
                        chunk_buf.push_str(&seed.to_string());
                        chunk_buf.push_str(",\"step\":");
                        chunk_buf.push_str(&s_rec.step.to_string());
                        chunk_buf.push_str(",\"won\":");
                        chunk_buf.push_str(&won.to_string());
                        chunk_buf.push_str(",\"final_sets\":");
                        chunk_buf.push_str(&final_sets.to_string());
                        chunk_buf.push_str(",\"final_hidden_rem\":");
                        chunk_buf.push_str(&final_hidden_rem.to_string());
                        chunk_buf.push_str(",\"obs\":");
                        obs_compact_json_into(&mut chunk_buf, &s_rec.obs, s_rec.nk);
                        if !s_rec.cands.is_empty() {
                            chunk_buf.push_str(",\"cands\":[");
                            for (ci, cc) in s_rec.cands.iter().enumerate() {
                                if ci > 0 {
                                    chunk_buf.push(',');
                                }
                                chunk_buf.push_str("{\"is_deal\":");
                                chunk_buf.push_str(if cc.is_deal { "true" } else { "false" });
                                chunk_buf.push_str(&format!(",\"q\":{:.6},\"sc\":[", cc.q_mw));
                                for (si, &sv) in cc.scalars.iter().enumerate() {
                                    if si > 0 {
                                        chunk_buf.push(',');
                                    }
                                    chunk_buf.push_str(&format!("{sv:.6}"));
                                }
                                chunk_buf.push_str("],\"end\":");
                                obs_compact_json_into(&mut chunk_buf, &cc.end_obs, cc.end_nk);
                                chunk_buf.push('}');
                            }
                            chunk_buf.push(']');
                        }
                        chunk_buf.push_str("}\n");
                        total_samples_ref.fetch_add(1, Ordering::Relaxed);
                    }
                    if !chunk_buf.is_empty() {
                        let mut guard = writer_ref.lock().unwrap();
                        guard.write_all(chunk_buf.as_bytes()).unwrap();
                    }
                }
            });
        }
    });
    writer.lock().unwrap().flush().unwrap();
    println!(
        "{{\"suits\":{},\"first\":{},\"count\":{},\"wins\":{},\"samples\":{},\"q_samples\":{},\"wall_s\":{:.3},\"out\":\"{}\"}}",
        suits,
        first,
        count,
        total_wins.load(Ordering::Relaxed),
        total_samples.load(Ordering::Relaxed),
        total_q.load(Ordering::Relaxed),
        t_wall.elapsed().as_secs_f64(),
        out_path.display()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("micro") => run_micro(&args[1..]),
        Some("spv4-parity") => run_spv4_parity(&args[1..]),
        Some("play") => run_play(&args[1..]),
        Some("collect") => run_collect(&args[1..]),
        _ => {
            eprintln!("Usage: spider_bench micro | spv4-parity | play | collect [options]");
            std::process::exit(2);
        }
    }
}
