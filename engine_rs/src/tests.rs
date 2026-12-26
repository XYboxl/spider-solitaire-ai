use crate::endgame::{exact_unseen_deduction, is_provably_lost, try_solve_open_endgame, OpenEndgameResult};
use crate::game::{mask, Card, Game, Move, NUM_COLS};
use crate::net::{NetScratch, NetWeights};
use crate::player::{EnginePlayer, PlayerMode, StepStats};
use crate::ranker::{RankerScratch, RankerWeights, EXT};
use crate::search::{encode_compact, Search, ENC};
use crate::state::{from_game_to_compact, LEN};
use std::path::Path;

fn model_paths() -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    let base = Path::new("build/reference/ebdefd6dda58375d32a6bd1fbdbe94774e5ba582");
    let v = base.join("web/static/nets/value.bin");
    let r = base.join("vnet/rank.bin");
    if v.is_file() && r.is_file() {
        Some((v, r))
    } else {
        None
    }
}

#[test]
fn public_validation_rejects_leaked_hidden_cards() {
    let g = Game::new(4, 42);
    let mut obs = from_game_to_compact(&g);
    assert!(obs.validate());
    // Inject a real card into a face-down slot -> must fail validation.
    obs.s[0] = 0;
    assert!(!obs.validate());
}

#[test]
fn hidden_card_invariance_across_modes() {
    let models = model_paths();
    let vnet = models.as_ref().and_then(|(v, _)| NetWeights::load_file(v));
    let rnet = models.as_ref().and_then(|(_, r)| RankerWeights::load_file(r));

    let real = Game::new(4, 123);
    let mut alt = real.clone();
    alt.columns[0].swap(0, 1);
    alt.stock.reverse();

    let obs_a = from_game_to_compact(&mask(&real));
    let obs_b = from_game_to_compact(&mask(&alt));

    for mode in [PlayerMode::StrongFast, PlayerMode::StrongMax] {
        let mut pa = EnginePlayer::new(4, mode, 2, vnet.clone(), rnet.clone());
        let mut pb = EnginePlayer::new(4, mode, 2, vnet.clone(), rnet.clone());
        let (mut sa, mut sb) = (StepStats::default(), StepStats::default());
        let ma = pa.choose(&obs_a, 120_000, &mut sa);
        let mb = pb.choose(&obs_b, 120_000, &mut sb);
        assert_eq!(ma, mb);
        assert!(ma.is_some());
    }
}

#[test]
fn zero_hidden_open_endgame_solved_to_win() {
    let mut g = Game::new(2, 3);
    for c in g.columns.iter_mut() {
        c.clear();
    }
    g.face_down = [0; NUM_COLS];
    g.stock.clear();
    g.completed = vec![0; 7];
    // K..9 in col 0, 8..2 on wrong parent in col 1, Ace in col 2.
    g.columns[0] = (8..13).rev().map(|r| Card::new(0, r)).collect();
    g.columns[1] = vec![Card::new(1, 9)];
    g.columns[1].extend((1..8).rev().map(|r| Card::new(0, r)));
    g.columns[2] = vec![Card::new(0, 0), Card::new(1, 8)];

    let obs = from_game_to_compact(&mask(&g));
    match try_solve_open_endgame(&obs, 100_000) {
        OpenEndgameResult::Solved(bytes) => {
            assert!(!bytes.is_empty());
            let mut sim = g.clone();
            for mv in crate::state::bytes_to_moves(&bytes) {
                sim.apply(mv).expect("legal move");
            }
            assert!(sim.is_won());
        }
        other => panic!("expected Solved, got {other:?}"),
    }
}

#[test]
fn one_hidden_card_deduced_and_solved() {
    let mut g = Game::new(2, 3);
    for c in g.columns.iter_mut() {
        c.clear();
    }
    g.face_down = [0; NUM_COLS];
    g.stock.clear();
    g.completed = vec![0; 7];
    // All 7 sets of suit 0/1 completed? Wait: if completed = 7, only 13 cards of suit 0 remain in play!
    // Let's make 6 completed (3 of suit 0, 3 of suit 1), and leave 1 complete suit of suit 0 + 1 complete suit of suit 1,
    // wait: easiest is 7 completed (say 4 of suit 0, 3 of suit 1 -> remaining is one suit of 1).
    g.completed = vec![0, 0, 0, 0, 1, 1, 1];
    g.columns[0] = (2..13).rev().map(|r| Card::new(1, r)).collect();
    g.columns[1] = vec![Card::new(1, 0), Card::new(1, 1)];
    g.face_down[1] = 1;
    // Wait: col 1 has A♥ (face down) and 2♥ (face up), col 0 has K..3♥. Moving 2♥ onto 3♥ flips A♥ and completes? No, moving 2♥ flips A♥, then A♥ moves onto 2♥.
    let masked = mask(&g);
    let obs = from_game_to_compact(&masked);
    assert!(obs.validate());
    assert_eq!(obs.total_hidden(), 1);
    let deduced = exact_unseen_deduction(&obs).expect("should deduce unique hidden A♥");
    assert_eq!(deduced.columns[1][0], Card::new(1, 0));
    match try_solve_open_endgame(&obs, 100_000) {
        OpenEndgameResult::Solved(bytes) => {
            let mut sim = g.clone();
            for mv in crate::state::bytes_to_moves(&bytes) {
                sim.apply(mv).expect("legal move");
            }
            assert!(sim.is_won());
        }
        other => panic!("expected Solved via deduction, got {other:?}"),
    }
}

#[test]
fn stuck_endgame_provably_lost_never_false_positive_on_opening() {
    let stuck_text = "0;3/36,42,36,45,8,33,32;5/15,20,22,50,21,51,26,47,18,43,3,2,1,0;5/46,38,7,48,18,27,26,37,41,40,30,29,28,27;0/25;4/10,0,44,7,14,44,24,23,45,5,4,3,2,1,39,40,39,17;3/32,35,11,9,34,31,30,29,28,14,13,19,5,4,12,46;0/23,48,8,51,50;2/34,22,20,19,31,17,16,41;3/13,21,37,33,6,47,43,12,49;4/42,15,35,6,9,38,24,10,25,11,49,16";
    let g = Game::from_position_text(4, stuck_text).unwrap();
    let obs = from_game_to_compact(&mask(&g));
    assert!(is_provably_lost(&obs, 50_000).0);

    let open = Game::new(4, 1);
    let obs_open = from_game_to_compact(&mask(&open));
    assert!(!is_provably_lost(&obs_open, 50_000).0);
}

#[test]
fn avx2_and_scalar_networks_match() {
    let Some((vpath, rpath)) = model_paths() else {
        return;
    };
    let net = NetWeights::load_file(&vpath).expect("load value.bin");
    let rk = RankerWeights::load_file(&rpath).expect("load rank.bin");
    let mut net_sc = NetScratch::new(&net);
    let mut rk_sc = RankerScratch::new(&rk);
    let mut search = Search::default();

    for seed in 1..=20u64 {
        let mut g = Game::new(4, seed);
        for _ in 0..3 {
            let _ = g.apply(Move::Deal);
        }
        let obs = from_game_to_compact(&mask(&g));
        let mut enc = [0u8; ENC];
        encode_compact(&obs.s, obs.stock_n / NUM_COLS, &mut enc);
        let nk = search.next_kind(&enc, 4);
        let p_fast = net.win_prob_from_enc(&mut net_sc, &enc, 4, nk);
        let p_ref = net.win_prob_scalar(&mut net_sc, &enc, 4, nk);
        assert!((p_fast - p_ref).abs() < 1e-4, "Net AVX2 mismatch: {p_fast} vs {p_ref}");

        let mut ext = [0u8; EXT];
        ext[..ENC].copy_from_slice(&enc);
        ext[ENC] = 1;
        ext[ENC + 1] = 128;
        ext[ENC + 2] = 128;
        let r_fast = rk.value(&mut rk_sc, &ext);
        let r_ref = rk.value_scalar(&mut rk_sc, &ext);
        assert!((r_fast - r_ref).abs() < 1e-4, "AdvNet AVX2 mismatch: {r_fast} vs {r_ref}");
        let _ = obs.s[LEN];
    }
}

#[test]
fn strong_fast_full_game_plays_legally() {
    let models = model_paths();
    let vnet = models.as_ref().and_then(|(v, _)| NetWeights::load_file(v));
    let rnet = models.as_ref().and_then(|(_, r)| RankerWeights::load_file(r));
    let mut g = Game::new(1, 1);
    let mut p = EnginePlayer::new(1, PlayerMode::StrongFast, 1, vnet, rnet);
    let mut stats = StepStats::default();
    for _ in 0..1000 {
        if g.is_won() {
            break;
        }
        let obs = from_game_to_compact(&mask(&g));
        let Some(mv) = p.choose(&obs, 100_000, &mut stats) else {
            break;
        };
        g.apply(mv).expect("engine move must be legal");
    }
    assert!(g.is_won());
}

#[test]
fn stratified_determinize_is_valid_and_uniform() {
    use crate::state::{DONE, DOWN, LEN, MAXC};
    let g = Game::new(4, 9600001);
    let obs = from_game_to_compact(&mask(&g));
    let expected_counts = obs.unseen_counts();
    let total_unseen: usize = expected_counts.iter().map(|&x| x as usize).sum();
    let mut slot_counts = [0usize; 52];
    let mut bag = Vec::with_capacity(104);
    let base_seed = 0x1234_5678_9ABC_DEF0u64;
    let total_worlds = 8_000usize;

    for w in 0..total_worlds {
        let (board, stock) = obs.determinize_stratified(base_seed, w, 8, Some((0, 4)), &mut bag);
        let mut seen = [0u8; 52];
        for c in 0..NUM_COLS {
            let n = board[LEN + c] as usize;
            let d = board[DOWN + c] as usize;
            assert_eq!(n, obs.s[LEN + c] as usize);
            assert_eq!(d, obs.s[DOWN + c] as usize);
            for i in d..n {
                assert_eq!(board[c * MAXC + i], obs.s[c * MAXC + i]);
            }
            for i in 0..n {
                let card = board[c * MAXC + i] as usize;
                assert!(card < 52);
                seen[card] += 1;
            }
        }
        for i in 0..obs.stock_n {
            let card = stock[i] as usize;
            assert!(card < 52);
            seen[card] += 1;
        }
        assert_eq!(seen.iter().map(|&x| x as usize).sum::<usize>() + 13 * board[DONE] as usize, 104);
        assert!(seen.iter().all(|&x| x == 2));
        slot_counts[board[4] as usize] += 1;
    }

    for card in 0..52 {
        let emp = slot_counts[card] as f64 / total_worlds as f64;
        let true_p = expected_counts[card] as f64 / total_unseen as f64;
        assert!(
            (emp - true_p).abs() < 0.015,
            "card {card}: empirical {emp:.4} vs true {true_p:.4}"
        );
    }

    // Multi-slot stratified uniformity + conservation check across two distinct slots:
    let mut slot2_counts = [0usize; 52];
    for w in 0..total_worlds {
        let (board, stock) = obs.determinize_stratified_multi(base_seed ^ 77, w, 8, &[(0, 4), (1, 4)], &mut bag);
        let mut seen = [0u8; 52];
        for c in 0..NUM_COLS {
            for i in 0..board[LEN + c] as usize {
                seen[board[c * MAXC + i] as usize] += 1;
            }
        }
        for i in 0..obs.stock_n {
            seen[stock[i] as usize] += 1;
        }
        assert!(seen.iter().all(|&x| x == 2));
        slot2_counts[board[MAXC + 4] as usize] += 1;
    }
    for card in 0..52 {
        let emp = slot2_counts[card] as f64 / total_worlds as f64;
        let true_p = expected_counts[card] as f64 / total_unseen as f64;
        assert!(
            (emp - true_p).abs() < 0.015,
            "multi-slot card {card}: empirical {emp:.4} vs true {true_p:.4}"
        );
    }
}

#[test]
fn apply_overrides_updates_concave_tables_and_scopes() {
    use crate::search::StageConfig;
    let stages = StageConfig::apply_overrides(
        StageConfig::strong_fast_stages(4),
        "all:e1=140,all:e2=100,all:etail=55,early:hidden=90,late:beam=500,0:deal_flip=45",
    );
    assert_eq!(stages[5].empty_table[0], 0);
    assert_eq!(stages[5].empty_table[1], 140);
    assert_eq!(stages[5].empty_table[2], 240);
    assert_eq!(stages[5].empty_table[3], 295);
    assert_eq!(stages[5].empty_table[4], 350);
    assert_eq!(stages[5].hidden, 90);
    assert_eq!(stages[2].hidden, 71);
    assert_eq!(stages[0].beam, 500);
    assert_eq!(stages[1].beam, 500);
    assert_eq!(stages[2].beam, 400);
    assert_eq!(stages[0].deal_flip, 45);
    assert_eq!(stages[1].deal_flip, 0);
}

fn empty_test_game(suits: u8) -> Game {
    let mut g = Game::new(suits, 0);
    for c in g.columns.iter_mut() {
        c.clear();
    }
    g.face_down = [0; NUM_COLS];
    g.stock.clear();
    g
}

#[test]
fn multipiece_flip_completes_macro_step_without_stranding_empty_col() {
    // Col 0 has 1 hidden card + (9♠, 8♥) mixed sequence. Col 1 has 10♣.
    // Col 2 is empty (workbench); cols 3..9 are non-empty blockers so only 1 empty workbench exists.
    // Keep 1 stock deal so the minimal synthetic board is not judged provably lost by open endgame.
    let mut g = empty_test_game(4);
    g.stock = vec![Card::new(0, 0); 10];
    g.columns[0] = vec![Card::new(3, 5), Card::new(0, 8), Card::new(1, 7)];
    g.face_down[0] = 1;
    g.columns[1] = vec![Card::new(3, 9)];
    for c in 3..NUM_COLS {
        g.columns[c] = vec![Card::new(c as u8 % 4, 12)];
    }

    let mut player = EnginePlayer::new(4, PlayerMode::StrongFast, 1, None, None);
    let mut cfg = crate::search::StageConfig::reference_for_suits(4);
    cfg.expect_top = 0;
    let stages = [cfg; 6];
    player.set_stages(stages, stages, 9.0);
    let mut stats = StepStats::default();

    // First move puts 8♥ in empty col 2; second flips col 0 with 9♠->10♣; third completes 8♥->9♠.
    for step_idx in 0..3 {
        let obs = from_game_to_compact(&mask(&g));
        let mv = player.choose(&obs, 250_000, &mut stats).expect("move should exist");
        if step_idx > 0 {
            assert_eq!(stats.cached, 1, "remaining sub-moves of macro-step must use cached tail even across BLANK flip");
        }
        g.apply(mv).expect("legal move");
    }
    assert_eq!(g.face_down[0], 0, "hidden card in col 0 must be flipped");
    assert!(g.columns[2].is_empty(), "workbench col 2 must NOT be left with stranded 8♥");
    assert_eq!(g.columns[1].len(), 3, "col 1 must receive both 9♠ and 8♥");
}

#[test]
fn decide_steps_uses_splits1_fill_before_splits3() {
    use crate::search::{Decision, Keys, StageConfig, Tempo};
    let mut g = empty_test_game(4);
    g.stock = vec![Card::new(0, 0); 10];
    // Col 0 empty.
    // Col 1: NO hidden cards, K♠ Q♠ (p==0 whole-col move is skipped, so only Q♠ split at splits>=2/3).
    // Col 2: hidden + 9♥ 2♣ (movable via splits=1, loses top_rank 2♣ -> lower score than col 1).
    g.columns[1] = vec![Card::new(0, 12), Card::new(0, 11)];
    g.face_down[1] = 0;
    g.columns[2] = vec![Card::new(3, 2), Card::new(1, 8), Card::new(3, 1)];
    g.face_down[2] = 1;
    g.columns[3] = vec![Card::new(2, 8)];
    for c in 4..NUM_COLS {
        g.columns[c] = vec![Card::new(1, 5)]; // 6♥: cannot legally move onto anything and p==0 skips empty
    }

    let obs = from_game_to_compact(&mask(&g));
    let mut cfg = StageConfig::reference_for_suits(4);
    cfg.deal_empty_table = crate::search::linear_empty_table(500);
    cfg.deal_splits = 3;
    cfg.expect_top = 0;

    let mut search = Search::default();
    let visited = Keys::default();
    let mut tempo = Tempo { dealing: true, ..Tempo::default() };
    let d = search.decide_steps(&obs.s, 1, &visited, &mut tempo, &cfg, || obs.unseen_counts());
    match d {
        Decision::Line(steps) => {
            assert_eq!(steps.len(), 1);
            assert_eq!(steps[0], vec![2, 0, 1], "must fill empty col 0 using non-splitting col 2 before splits=3 col 1");
        }
        other => panic!("expected fill Decision::Line, got {other:?}"),
    }
}

#[test]
fn prune_lost_candidates_never_resigns_if_root_not_lost() {
    use crate::endgame::{prune_fast_candidates, prune_lost_candidates};
    let mut g = empty_test_game(4);
    g.completed = vec![1, 1, 1, 2, 2, 3, 3];
    // Root: 4♣ -> 5♣ uncovers K♠ and Q♠..A♠ solves suit 0.
    // Bad cand: 4♥ -> 5♣ leaves zero empties and dead tops (ranks {3, 0, 5, 8}: needs {4, 1, 6, 9} -> all missing!).
    g.columns[0] = vec![Card::new(0, 12), Card::new(3, 3)]; // K♠, 4♣
    g.columns[1] = (0..12).rev().map(|r| Card::new(0, r)).collect(); // Q♠..A♠
    g.columns[2] = vec![Card::new(3, 4)]; // 5♣
    g.columns[3] = vec![Card::new(2, 5), Card::new(1, 3)]; // 6♦, 4♥
    g.columns[4] = vec![Card::new(1, 5)]; // 6♥
    for c in 5..NUM_COLS {
        g.columns[c] = vec![Card::new(3, 8)]; // 9♣ (rank 8)
    }

    let obs = from_game_to_compact(&mask(&g));
    assert!(!is_provably_lost(&obs, 20_000).0, "root is winnable via 4♣->5♣");
    let bad_cand = vec![3u8, 2u8, 1u8]; // 4♥ -> 5♣ covers 5♣ permanently
    let (kept1, pruned1, root_lost1, bp1) = prune_lost_candidates(&obs, vec![bad_cand.clone()], 20_000);
    assert!(!root_lost1, "prune_lost_candidates must NEVER return root_lost=true if root isn't provably lost");
    assert_eq!(pruned1, 1);
    assert!(!bp1);
    assert_eq!(kept1, vec![bad_cand.clone()]);

    let (kept2, pruned2, root_lost2, bp2) = prune_fast_candidates(&obs, vec![bad_cand.clone()], Some(&bad_cand), 20_000);
    assert!(!root_lost2, "prune_fast_candidates must NEVER resign if root isn't provably lost");
    assert_eq!(pruned2, 1);
    assert!(!bp2);
    assert_eq!(kept2, vec![bad_cand]);
}

#[test]
fn extract_candidates_matches_advnet_contract() {
    use crate::search::{Keys, StageConfig, Tempo};
    // Build a 4-suit board with 1 deal remaining and a 2-piece flip move through an empty col.
    let mut g = Game::new(4, 9100001);
    while g.deals_remaining() > 1 {
        let _ = g.apply(Move::Deal);
    }
    let obs = from_game_to_compact(&mask(&g));
    let mut search = Search::default();
    let visited = Keys::default();
    let mut tempo = Tempo::default();
    let cfg = StageConfig::reference_for_suits(4);
    let unseen = obs.unseen_counts();

    let (cands, play_now) = search.extract_candidates(
        &obs.s,
        1,
        &visited,
        &mut tempo,
        &cfg,
        &unseen,
        3,
        2,
        5,
        1,
        false,
        false,
        8,
    );
    assert!(!cands.is_empty());
    assert!(play_now.is_some());
    // With include_deal=false, Deal [255,255,255] must not be injected unless base chose Deal.
    if cands[0] != vec![255, 255, 255] {
        assert!(!cands.contains(&vec![255u8, 255, 255]));
    }
    // Every alternative candidate in `cands` must finish without leaving a card stranded mid-macro-step:
    // verify all candidates apply cleanly without panicking or illegal state.
    for cand in &cands {
        if cand.as_slice() == [255, 255, 255] {
            continue;
        }
        let mut s = obs.s;
        for mv in cand.chunks_exact(3) {
            assert_ne!(mv[0], 255);
            crate::search::apply_move(&mut s, mv[0] as usize, mv[1] as usize, mv[2] as usize, Some(crate::state::BLANK));
        }
    }
}

#[test]
fn stretch_candidates_exclude_non_flipping_endgame_lines_and_play_legally() {
    use crate::search::{apply_move, Keys, StageConfig};
    use crate::state::{BLANK, DOWN};
    // Test 1: When stock == 0 and total_hidden > 0, every returned stretch candidate must flip at least 1 card.
    let mut g = Game::new(4, 9100001);
    while g.deals_remaining() > 0 {
        let _ = g.apply(Move::Deal);
    }
    let obs = from_game_to_compact(&mask(&g));
    let mut search = Search::default();
    let visited = Keys::default();
    let stages = StageConfig::strong_fast_stages(4);
    let cands = search.extract_stretch_candidates(&obs, &visited, &stages, 3, 2, true, 5);
    assert!(!cands.is_empty());
    let root_hidden: usize = (0..NUM_COLS).map(|c| obs.s[DOWN + c] as usize).sum();
    for (idx, cand) in cands.iter().enumerate() {
        if idx == 0 {
            continue;
        }
        let mut s = obs.s;
        for mv in cand.chunks_exact(3) {
            assert_ne!(mv[0], 255);
            apply_move(&mut s, mv[0] as usize, mv[1] as usize, mv[2] as usize, Some(BLANK));
        }
        let after_hidden: usize = (0..NUM_COLS).map(|c| s[DOWN + c] as usize).sum();
        assert!(after_hidden < root_hidden, "alternative stretch candidate {idx} must flip at least 1 card");
    }

    // Test 2: EnginePlayer StrongMax plays legally to completion on 1-suit seed 1.
    let models = model_paths();
    let vnet = models.as_ref().and_then(|(v, _)| NetWeights::load_file(v));
    let rnet = models.as_ref().and_then(|(_, r)| RankerWeights::load_file(r));
    let mut g1 = Game::new(1, 1);
    let mut p = EnginePlayer::new(1, PlayerMode::StrongMax, 2, vnet, rnet);
    let mut stats = StepStats::default();
    for _ in 0..1000 {
        if g1.is_won() {
            break;
        }
        let o1 = from_game_to_compact(&mask(&g1));
        let Some(mv) = p.choose(&o1, 100_000, &mut stats) else {
            break;
        };
        g1.apply(mv).expect("StrongMax move must be legal");
    }
    assert!(g1.is_won());
}

#[test]
fn rescue_deal_seed_9100196_plays_legally() {
    use crate::search::StageConfig;
    let models = model_paths();
    let vnet = models.as_ref().and_then(|(v, _)| NetWeights::load_file(v));
    let rnet = models.as_ref().and_then(|(_, r)| RankerWeights::load_file(r));
    let mut g = Game::new(2, 9100196);
    let mut p = EnginePlayer::new(2, PlayerMode::StrongFast, 1, vnet, rnet);
    let fast = StageConfig::apply_overrides(StageConfig::strong_fast_stages(2), "all:rescue_deal=1");
    let roll = StageConfig::rollout_stages(2);
    p.set_stages(fast, roll, 0.06);
    let mut stats = StepStats::default();
    for step in 0..5000 {
        if g.is_won() {
            break;
        }
        let obs = from_game_to_compact(&mask(&g));
        let Some(mv) = p.choose(&obs, 250_000, &mut stats) else {
            break;
        };
        if let Err(e) = g.apply(mv) {
            eprintln!("FAIL step={step} mv={mv:?} err={e}");
            for c in 0..NUM_COLS {
                eprintln!("c{c} (d={}): {:?}", g.face_down[c], g.columns[c]);
            }
            panic!("illegal move on 9100196 at step {step}: {e}");
        }
    }
}

#[test]
fn two_suit_strong_max_plays_legally() {
    let models = model_paths();
    let vnet = models.as_ref().and_then(|(v, _)| NetWeights::load_file(v));
    let rnet = models.as_ref().and_then(|(_, r)| RankerWeights::load_file(r));
    let mut g = Game::new(2, 1);
    let mut p = EnginePlayer::new(2, PlayerMode::StrongMax, 2, vnet, rnet);
    let mut stats = StepStats::default();
    for _ in 0..2000 {
        if g.is_won() {
            break;
        }
        let obs = from_game_to_compact(&mask(&g));
        let Some(mv) = p.choose(&obs, 100_000, &mut stats) else {
            break;
        };
        g.apply(mv).expect("2-suit StrongMax move must be legal");
    }
}

#[test]
fn extract_stretch_candidates_v2_includes_deal_and_zero_hidden() {
    use crate::search::{Keys, StageConfig};
    use crate::state::{PublicObs, BLANK, DONE, DOWN, LEN};
    let g = Game::new(4, 9600001);
    let obs = from_game_to_compact(&mask(&g));
    let mut search = Search::default();
    let visited = Keys::default();
    let stages = StageConfig::strong_fast_stages_m1(4);
    let cands = search.extract_stretch_candidates_v2(&obs, &visited, &stages, 6, 2, true, 12);
    assert!(cands.iter().any(|c| c.as_slice() == [255, 255, 255]), "v2 must expose Deal candidate");

    // Zero face-down cards with stock remaining: v2 must still extract candidates when legal improving moves exist.
    let mut g2 = Game::new(1, 5);
    for c in 0..NUM_COLS {
        g2.face_down[c] = 0;
    }
    let obs2 = from_game_to_compact(&mask(&g2));
    assert_eq!(obs2.total_hidden(), 0);
    let cands2 = search.extract_stretch_candidates_v2(&obs2, &visited, &StageConfig::strong_fast_stages_m1(1), 6, 2, true, 8);
    assert!(!cands2.is_empty());
    assert_eq!(obs2.s[DONE], 0);
    let _ = (BLANK, DOWN, LEN, std::mem::size_of::<PublicObs>());
}

#[test]
fn done_per_suit_ace_counting_identity() {
    use crate::net::compute_done_per_suit;
    use crate::state::{LEN, MAXC, SIZE};
    for suits in [1u8, 2, 4] {
        let mut g = Game::new(suits, 70 + suits as u64);
        // Simulate 1 completed set of suit 0 and remaining Aces on board+stock
        g.columns.iter_mut().for_each(|c| c.clear());
        g.face_down = [0; NUM_COLS];
        g.stock.clear();
        g.completed.clear();
        let max_sets = 8 / suits;
        for su in 0..suits {
            let done_cnt = if su == 0 { 1 } else { 0 };
            for _ in 0..done_cnt {
                g.completed.push(su);
            }
            for _ in 0..(max_sets - done_cnt) {
                g.stock.push(crate::game::Card::new(su, 0));
            }
        }
        let mut s = [0u8; SIZE];
        for c in 0..NUM_COLS {
            s[LEN + c] = g.columns[c].len() as u8;
            for (i, &card) in g.columns[c].iter().enumerate() {
                s[c * MAXC + i] = card.0;
            }
        }
        let stock_bytes: Vec<u8> = g.stock.iter().map(|c| c.0).collect();
        let computed = compute_done_per_suit(&s, &stock_bytes, suits);
        assert_eq!(computed, [1, 0, 0, 0]);
    }
}

fn synthetic_policy_net() -> std::sync::Arc<NetWeights> {
    use crate::net::{SPV4_FLAG_FP16, SPV4_FLAG_POLICY, SPV4_GLOBAL_DIM, SPV4_POL_SCALARS, SPV4_VERSION};

    fn f32_to_f16_bits(x: f32) -> u16 {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF) as i32;
        let mant = b & 0x7F_FFFF;
        if exp == 0 {
            return sign;
        }
        let new_exp = exp - 127 + 15;
        if new_exp <= 0 {
            return sign;
        }
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    let (d, n_layers, heads, ff, pol_d) = (80usize, 4usize, 4usize, 320usize, 64usize);
    let mut raw = Vec::new();
    raw.extend_from_slice(b"SPV4");
    for v in [SPV4_VERSION, d as u32, n_layers as u32, heads as u32, ff as u32, SPV4_FLAG_POLICY | SPV4_FLAG_FP16] {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let mut state = 1234567u64;
    let mut push_f16_vals = |out: &mut Vec<u8>, n: usize, ones: bool| {
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = if ones { 1.0f32 } else { ((((state >> 48) as i32 % 200) - 100) as f32) * 0.002 };
            out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
    };
    for &sz in &[57usize, 48, 10, 6, 6, 13, 13, 2, 6, 9, 5, 7, 8] {
        push_f16_vals(&mut raw, sz * d, false);
    }
    push_f16_vals(&mut raw, d * SPV4_GLOBAL_DIM + d, false);
    for _ in 0..n_layers {
        push_f16_vals(&mut raw, 3 * d * d + 3 * d + d * d + d + ff * d + ff + d * ff + d, false);
        push_f16_vals(&mut raw, d, true);
        push_f16_vals(&mut raw, d, false);
        push_f16_vals(&mut raw, d, true);
        push_f16_vals(&mut raw, d, false);
    }
    push_f16_vals(&mut raw, d, true);
    push_f16_vals(&mut raw, d, false);
    push_f16_vals(&mut raw, 9 * d + 9, false);
    raw.extend_from_slice(&(pol_d as u32).to_le_bytes());
    push_f16_vals(&mut raw, pol_d * (2 * d + SPV4_POL_SCALARS) + pol_d + 3 * pol_d + 3, false);

    NetWeights::from_bytes(&raw).expect("valid SPV4 binary must load")
}

#[test]
fn spv4_binary_roundtrip_avx2_parity_and_non_truncation() {
    use crate::search::{Keys, StageConfig};
    use crate::state::{PublicObs, BLANK, DOWN, LEN, MAXC, SIZE};

    let net = synthetic_policy_net();
    assert!(net.is_spv4());
    assert!(net.has_policy_head());

    let mut sc = NetScratch::new(&net);
    let mut search = Search::default();
    let visited = Keys::default();

    // Verify len > 32 non-truncation (build valid board with col 0 length 36, then swap card at row 34 & 35)
    let mut s = [0u8; SIZE];
    s[LEN] = 36;
    s[DOWN] = 2;
    s[0] = BLANK;
    s[1] = BLANK;
    let mut pool = Vec::new();
    for card in 0..52u8 {
        pool.push(card);
        pool.push(card);
    }
    let mut idx = 0usize;
    for r in 2..36usize {
        s[r] = pool[idx];
        idx += 1;
    }
    for c in 1..NUM_COLS {
        s[LEN + c] = 2;
        s[DOWN + c] = 1;
        s[c * MAXC] = BLANK;
        s[c * MAXC + 1] = pool[idx];
        idx += 1;
    }
    let obs_a = PublicObs { s, done: [0; 4], stock_n: 50, suits: 4 };
    assert!(obs_a.validate());
    let mut s_b = s;
    s_b[35] = 51; // Distinct unused card at row 35 (>32)
    let obs_b = PublicObs { s: s_b, done: [0; 4], stock_n: 50, suits: 4 };
    assert!(obs_b.validate());

    let p_a = net.win_prob_obs(&mut sc, &mut search, &obs_a);
    let p_a_sca = net.win_prob_obs_scalar(&mut sc, &mut search, &obs_a);
    assert!((p_a - p_a_sca).abs() < 1e-5, "AVX2 vs scalar value diff={}", (p_a - p_a_sca).abs());
    let p_b = net.win_prob_obs(&mut sc, &mut search, &obs_b);
    assert_ne!(p_a, p_b, "Row 34/35 >32 must remain visible to SPV4 (no 32-card truncation)");

    let g = Game::new(4, 9600001);
    let obs_g = from_game_to_compact(&mask(&g));
    let cands = search.extract_stretch_candidates_v2(&obs_g, &visited, &StageConfig::strong_fast_stages_m1(4), 4, 1, true, 6);
    let la = net.score_candidates_v4(&mut sc, &mut search, &obs_g, &cands);
    let ls = net.score_candidates_v4_scalar(&mut sc, &mut search, &obs_g, &cands);
    for (x, y) in la.iter().zip(&ls) {
        assert!((x - y).abs() < 1e-5, "Policy AVX2 vs scalar diff={}", (x - y).abs());
    }
}

#[test]
fn one_suit_strong_max_runs_without_net_and_m1_profiles_play_legally() {
    use crate::player::EngineProfile;
    let mut g = Game::new(1, 2);
    let mut p = EnginePlayer::new(1, PlayerMode::StrongMax, 2, None, None);
    p.set_profile(EngineProfile::M1Full);
    let mut stats = StepStats::default();
    for _ in 0..800 {
        if g.is_won() {
            break;
        }
        let obs = from_game_to_compact(&mask(&g));
        let Some(mv) = p.choose(&obs, 80_000, &mut stats) else {
            break;
        };
        g.apply(mv).expect("1-suit StrongMax without net must be legal");
    }
    assert!(g.is_won());
}

#[test]
fn open2_changes_only_the_first_two_four_suit_stages() {
    use crate::player::EngineProfile;
    use crate::search::StageConfig;
    let profile = EngineProfile::parse("open2").unwrap();
    assert_eq!(profile.flags(), EngineProfile::M0Baseline.flags());
    for suits in [1, 2, 4] {
        let mut player = EnginePlayer::new(suits, PlayerMode::StrongFast, 1, None, None);
        player.set_profile(profile);
        let (fast, roll) = player.stages();
        for i in 0..6 {
            let base = StageConfig::strong_fast_stages(suits)[i];
            let cfg = fast[i];
            let expected = if suits == 4 && i >= 4 {
                (14, 300, 2)
            } else {
                (base.max_steps, base.beam, base.expect_steps)
            };
            assert_eq!((cfg.max_steps, cfg.beam, cfg.expect_steps), expected);
            assert_eq!(roll[i].max_steps, StageConfig::rollout_stages(suits)[i].max_steps);
        }
    }
}

#[test]
fn joint_max_prescreens_with_policy_but_value_only_does_not() {
    use crate::player::EngineProfile;
    use crate::search::{Keys, StageConfig, Tempo};
    use crate::worlds::{choose_multiworld, WorkerScratch};
    let net = synthetic_policy_net();
    let fast = StageConfig::strong_fast_stages(4);
    let rolls = StageConfig::rollout_stages_m1(4, true);
    let mut search = Search::default();
    let mut pool = [WorkerScratch::new(&net)];
    let mut ranker = RankerScratch::empty();
    let visited = Keys::default();
    // Force an early exit after candidate generation, before any timed sampling.
    let obs = (1..=32).map(|i| from_game_to_compact(&Game::new(4, 9_100_000 + i)))
        .find(|o| search.extract_stretch_candidates_v2(o, &visited, &fast, 6, 2, true, 16).len() > 6)
        .expect("test needs an opening with more candidates than the screen keeps");
    for profile in [EngineProfile::M2Joint, EngineProfile::M2Value] {
        let (plan, _, stats) = choose_multiworld(
            &obs, &visited, &mut Tempo::default(), &fast, &rolls, Some(&net), None,
            &mut search, &mut ranker, &mut pool, 1, 1, 0, None, None, profile.flags(),
        );
        assert!(plan.is_some());
        assert_eq!(stats.rollouts, 0);
        if profile == EngineProfile::M2Joint {
            assert!(stats.policy_scored > 6);
            assert_eq!(stats.choices, 6);
        } else {
            assert_eq!(stats.policy_scored, 0);
            assert!(stats.choices <= 5);
        }
    }
}
