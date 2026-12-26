//! Local adapter for daniel-ziegler/spider. Compile against the pinned, unmodified rlib.
//! Only opening() receives a deal seed. choose() receives a masked board from Python.
use spider::game::{Card, Game, Move};
use spider::human::BLANK;
use spider::lines::{self, Decision, LineConfig, Tempo};
use spider::advnet::AdvNet;
use spider::pimc::{self,Cand,PimcConfig};
use std::collections::HashSet;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;
use std::sync::OnceLock;

const COLS: usize = 10;
const MAX_COLUMN: usize = 48; // upstream search uses a 48-card buffer
static RANKER: OnceLock<AdvNet> = OnceLock::new();

#[repr(C)]
pub struct Board {
    cards: [[u8; 104]; COLS], len: [u8; COLS], hidden: [u8; COLS],
    stock: [u8; 50], stock_n: u8, done: [u8; 4], suits: u8, allow_empty: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Action { src: i32, start: i32, dst: i32 }

#[repr(C)]
#[derive(Default)]
pub struct Stats {
    pub budget_us: u64, pub elapsed_us: u64, pub work: u64,
    pub beam: u32, pub depth: u32, pub tier: u32, pub cached: u32,
    pub candidates: u32, pub changed: u32,
}

pub struct Player {
    seen: HashSet<u64>,
    tempo: Tempo,
    tail: Vec<(Game, Move)>,
    last_progress: Option<(usize, usize, usize)>,
    us_per_node: f64,
    idle: usize,
}

fn suit_map(s: u8) -> u8 { match s { 2 => 3, 3 => 2, _ => s } }
fn translate(c: u8) -> u8 { if c == 255 { c } else { suit_map(c / 13) * 13 + c % 13 } }

fn observation(b: &Board) -> Option<Game> {
    if ![1, 2, 4].contains(&b.suits) || b.allow_empty || b.stock_n > 50 || b.stock_n % 10 != 0 { return None; }
    // Constant constructor seed; overwrite all state that depends on this seed.
    let mut g = Game::new(b.suits, 0);
    g.stock = vec![BLANK; b.stock_n as usize];
    g.completed.clear();
    for (s, &n) in b.done.iter().enumerate() {
        g.completed.extend(std::iter::repeat_n(suit_map(s as u8), n as usize));
    }
    for c in 0..COLS {
        let (n, down) = (b.len[c] as usize, b.hidden[c] as usize);
        if n > MAX_COLUMN || down > n { return None; }
        g.columns[c] = b.cards[c][..n].iter().enumerate().map(|(i,&card)|
            if i < down { BLANK } else { Card(translate(card)) }).collect();
        g.face_down[c] = down;
    }
    Some(g)
}

fn to_action(g: &Game, m: Move) -> Action {
    match m {
        Move::Deal => Action { src: -1, start: 0, dst: 0 },
        Move::Move { from, to, count } => Action { src: from as i32, start: (g.columns[from].len()-count) as i32, dst: to as i32 },
    }
}

fn same_board(a: &Game, b: &Game) -> bool {
    a.suits == b.suits && a.face_down == b.face_down &&
    a.stock.len() == b.stock.len() && a.completed.len() == b.completed.len() &&
    a.columns.iter().zip(&b.columns).all(|(expected,actual)| {
        expected.len()==actual.len() && expected.iter().zip(actual).all(|(x,y)| *x==BLANK || x==y)
    })
}

fn legal(g: &Game, m: Move) -> bool {
    match m {
        Move::Deal => g.check_deal().is_ok(),
        Move::Move{from,to,count} => g.check_move(from,to,count).is_ok(),
    }
}

impl Player {
    fn reset(&mut self) {
        self.seen.clear();
        self.tempo = Tempo::default();
        self.tail.clear();
        self.last_progress = None;
        self.idle=0;
    }

    fn config(&self, g: &Game, cap_us: u64, stats: &mut Stats) -> LineConfig {
        let left = g.deals_remaining();
        let down = g.face_down.iter().sum::<usize>();
        let empty = g.columns.iter().filter(|c| c.is_empty()).count();
        let options = g.hint_moves().len();
        let mut cfg = LineConfig::for_suits(g.suits);
        // Search effort is a target. Upstream completes each search before
        // returning, so even a single search can exceed this wall-clock target.
        let importance = if options <= 2 { 0.15 }
            else if left <= 1 || empty >= 2 || self.tempo.dealing { 1.0 }
            else if empty > 0 || (left <= 3 && down > 0) { 0.65 }
            else { 0.35 };
        stats.budget_us = ((cap_us as f64 * importance) as u64).max(1);
        if g.suits == 1 {
            cfg = LineConfig::rollout(1);
            if left == 0 && stats.budget_us >= 2_000 { cfg.max_steps=4; cfg.expect_steps=2; }
            if stats.budget_us < 1_000 { cfg=LineConfig::fast(1); }
            stats.tier = if left==0 { 2 } else { 1 };
        } else {
            let nodes = stats.budget_us as f64 / self.us_per_node.max(0.1);
            if nodes < 1_500.0 {
                cfg = LineConfig::fast(g.suits);
                stats.tier=1;
            } else if nodes < 9_000.0 {
                cfg=LineConfig::rollout(g.suits);
                cfg.replan=4;
                stats.tier=2;
            } else if g.suits==4 && nodes >= 30_000.0 {
                // The upstream README experiments found a wide beam and long
                // lines useful with four suits. Price actual flips with one-step
                // expectimax, then replan after four human-sized steps.
                cfg.max_steps=20;
                cfg.beam=if nodes >= 110_000.0 {600} else {300};
                cfg.expect_steps=1;
                stats.tier=4;
            } else {
                stats.tier=3;
            }
        }
        stats.beam=cfg.beam as u32;
        stats.depth=cfg.max_steps as u32;
        cfg
    }

    fn choose(&mut self, obs: Game, mode: u32, cap_us: u64, action: &mut Action, stats: &mut Stats) -> i32 {
        if let Some((expected,m))=self.tail.pop() {
            if same_board(&expected,&obs) && legal(&obs,m) {
                *action=to_action(&obs,m); stats.cached=1; return 1
            }
            // An external move or undo invalidates the plan even if the board
            // is in the same column-permutation class.
            self.reset();
        }
        let progress=lines::progress(&obs);
        if self.last_progress!=Some(progress) { self.tempo=Tempo::default(); self.idle=0; }
        else {self.idle+=1;}
        self.last_progress=Some(progress);
        let mut cfg=if mode!=0 { self.config(&obs,cap_us,stats) } else {
            let cfg=LineConfig::for_suits(obs.suits);
            stats.beam=cfg.beam as u32;stats.depth=cfg.max_steps as u32;cfg
        };
        let ranked=matches!(mode,2|3);
        if ranked && obs.suits>1 && cap_us>=100_000 {
            // Preserve the measured baseline at normal budgets. Spend the
            // optional extra work comparing mature four-suit positions.
            cfg=LineConfig::for_suits(obs.suits);
            stats.beam=cfg.beam as u32;stats.depth=cfg.max_steps as u32;stats.tier=3;
        }
        if mode==3 && obs.suits==4 && obs.deals_remaining()>=2 && cap_us>=100_000 {
            cfg=LineConfig::rollout(4);
            cfg.max_steps=20;
            cfg.replan=4;
            cfg.deal_splits=3;
            cfg.beam=if stats.budget_us>=250_000 {600} else {300};
            stats.beam=cfg.beam as u32;stats.depth=cfg.max_steps as u32;stats.tier=6;
        }
        self.seen.insert(lines::masked_hash(&obs));
        let started=Instant::now();
        let (decision,work)=if ranked && obs.suits==4 && obs.deals_remaining()<=1 && stats.budget_us>=40_000 {
            let Some(net)=RANKER.get() else {return -3;};
            let mut options=PimcConfig::for_suits(obs.suits);
            options.base=cfg; options.from=1; options.net=Some(net); options.net_margin=0.04;
            let (pick,detail)=pimc::decide(&obs,obs.deals_remaining(),&self.seen,self.idle,&mut self.tempo,&options);
            stats.tier=5;stats.candidates=detail.candidates as u32;stats.changed=(detail.chosen!=0) as u32;
            (match pick {Some(Cand::Line(m))=>Decision::Play(m),Some(Cand::Deal)=>Decision::Deal,None=>Decision::Stuck},detail.work as usize)
        } else {
            lines::decide(&obs,obs.deals_remaining(),&self.seen,&mut self.tempo,&cfg)
        };
        let cost=started.elapsed().as_secs_f64()*1e6;
        stats.work=work as u64;
        if work>=20 {
            let observed=(cost/work as f64).clamp(0.15,30.);
            self.us_per_node=0.8*self.us_per_node+0.2*observed;
        }
        let line=match decision {
            Decision::Deal=>vec![Move::Deal], Decision::Play(moves)=>moves, Decision::Stuck=>return 0,
        };
        if line.is_empty() { return 0; }
        let mut predicted=obs.clone();
        let mut pending=Vec::new();
        for m in line {
            if matches!(m,Move::Deal) && predicted.columns.iter().any(|c| c.len()>=MAX_COLUMN) { break; }
            if let Move::Move{from,to,count}=m {
                if predicted.columns[to].len()+count>MAX_COLUMN || predicted.check_move(from,to,count).is_err() { break; }
            }
            let before=lines::progress(&predicted);
            let snapshot=predicted.clone();
            if predicted.apply(m).is_err() {break;}
            pending.push((snapshot,m));
            // The reference can finish redistributing a mixed-suit sequence
            // after a flip. That entire sequence was chosen before the reveal.
            // The adaptive player replans at that information boundary.
            if mode==1 && lines::progress(&predicted)!=before { break; }
        }
        if pending.is_empty() {return 0;}
        pending.reverse();
        let (_,m)=pending.pop().unwrap();
        self.tail=pending;
        *action=to_action(&obs,m);
        1
    }
}

#[no_mangle]
pub extern "C" fn z_version()->u32 { 3 }
#[no_mangle]
pub unsafe extern "C" fn z_load_ranker(path:*const u8,length:usize)->i32 {
    if path.is_null() || length==0 {return 0;}
    let Ok(s)=std::str::from_utf8(std::slice::from_raw_parts(path,length)) else {return 0;};
    catch_unwind(AssertUnwindSafe(||{RANKER.get_or_init(||AdvNet::load(s));1})).unwrap_or(0)
}
#[no_mangle]
pub extern "C" fn z_new()->*mut Player {
    Box::into_raw(Box::new(Player{seen:HashSet::new(),tempo:Tempo::default(),tail:Vec::new(),last_progress:None,us_per_node:2.0,idle:0}))
}
#[no_mangle]
pub unsafe extern "C" fn z_free(p:*mut Player) { if !p.is_null(){drop(Box::from_raw(p));} }
#[no_mangle]
pub unsafe extern "C" fn z_choose(p:*mut Player,b:*const Board,dynamic:u32,cap:u64,a:*mut Action,stats:*mut Stats)->i32 {
    if p.is_null() || b.is_null() || a.is_null() || stats.is_null(){return -1;}
    let start=Instant::now();
    *stats=Stats::default();
    let r=catch_unwind(AssertUnwindSafe(||match observation(&*b) {
        Some(g)=>(*p).choose(g,dynamic,cap,&mut *a,&mut *stats),
        None=>-2,
    })).unwrap_or(-1);
    (*stats).elapsed_us=start.elapsed().as_micros() as u64;
    r
}

#[no_mangle]
pub unsafe extern "C" fn z_opening(suits:u8,seed:u64,out:*mut Board)->i32 {
    if out.is_null() || ![1,2,4].contains(&suits) {return 0;}
    let g=Game::new(suits,seed);
    let mut b:Board=std::mem::zeroed();
    b.suits=suits;b.stock_n=g.stock.len() as u8;
    for c in 0..COLS {
        b.len[c]=g.columns[c].len() as u8;b.hidden[c]=g.face_down[c] as u8;
        for (i,card) in g.columns[c].iter().enumerate(){b.cards[c][i]=translate(card.0);}
    }
    for (i,card) in g.stock.iter().enumerate(){b.stock[i]=translate(card.0);}
    out.write(b);1
}

// An independently played full game, for benchmarking the upstream algorithm.
// Neither this function nor z_opening is ever called by the decision callback.
#[no_mangle]
pub unsafe extern "C" fn z_reference(suits:u8,seed:u64,max_moves:usize,out:*mut Action,won:*mut i32,sets:*mut i32)->i32 {
    if out.is_null() || won.is_null() || sets.is_null() || ![1,2,4].contains(&suits){return -1;}
    catch_unwind(AssertUnwindSafe(||{
        let mut g=Game::new(suits,seed);
        let result=lines::play(&g,&LineConfig::for_suits(suits));
        let n=result.moves.len().min(max_moves);
        for (i,&m) in result.moves.iter().take(n).enumerate() {
            out.add(i).write(to_action(&g,m)); g.apply(m).expect("illegal upstream action");
        }
        *won=g.is_won() as i32;*sets=g.completed.len() as i32;n as i32
    })).unwrap_or(-1)
}
