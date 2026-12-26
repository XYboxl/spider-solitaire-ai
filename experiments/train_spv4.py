"""SPV4-Joint PyTorch trainer, fp16 binary exporter, and NumPy<->Rust AVX2 parity checker."""
import argparse
import glob
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

EMPTY_ID = 55
GLOBAL_ID = 56
MAXC = 48
NUM_COLS = 10
BLANK = 255
SPV4_VERSION = 1
SPV4_FLAG_POLICY = 1 << 0
SPV4_FLAG_FP16 = 1 << 1
SPV4_GLOBAL_DIM = 60
SPV4_POL_SCALARS = 8
SPV4_TABLES = [57, 48, 10, 6, 6, 13, 13, 2, 6, 9, 5, 7, 8]

# Feature indices
F_CODE = 0
F_ROW = 1
F_COL = 2
F_REL_ABOVE = 3
F_REL_BELOW = 4
F_RUN_ABOVE = 5
F_RUN_BELOW = 6
F_WHOLE = 7
F_DEALS = 8
F_COMPLETED = 9
F_SUITS = 10
F_NEXT = 11
F_COL_HIDDEN = 12


def suit_slot(suits: int) -> int:
    if suits == 1:
        return 0
    if suits == 2:
        return 1
    return 2


def compute_unseen_and_global(obs: dict) -> np.ndarray:
    suits = int(obs['suits'])
    stock_n = int(obs['stock_n'])
    done = [int(x) for x in obs['done']]
    cols = obs['cols']

    max_sets = 8 // max(1, suits)
    rem = np.zeros(52, dtype=np.int32)
    for su in range(min(4, suits)):
        copies = max(0, max_sets - done[su])
        rem[su * 13 : (su + 1) * 13] = copies

    total_hidden = 0
    empties = 0
    exposed_rank = [False] * 13
    for col in cols:
        down = int(col[0])
        cards = col[1:]
        n = len(cards)
        total_hidden += down
        if n == 0:
            empties += 1
        elif n > down:
            tail = int(cards[n - 1])
            if tail < 52:
                exposed_rank[tail % 13] = True
        for i in range(down, n):
            card = int(cards[i])
            if card < 52:
                rem[card] -= 1
    rem = np.maximum(0, rem)

    unseen_rank = [any(rem[su * 13 + r] > 0 for su in range(min(4, suits))) for r in range(13)]
    dead = 0
    for col in cols:
        down = int(col[0])
        cards = col[1:]
        n = len(cards)
        if n > down:
            tail = int(cards[n - 1])
            if tail < 52 and (tail % 13) < 12:
                nr = (tail % 13) + 1
                if not exposed_rank[nr] and not unseen_rank[nr]:
                    dead += 1

    gf = np.zeros(SPV4_GLOBAL_DIM, dtype=np.float32)
    for su in range(4):
        gf[su] = done[su] / 8.0
    gf[4:56] = rem.astype(np.float32) / 8.0
    gf[56] = total_hidden / 44.0
    gf[57] = empties / 10.0
    gf[58] = stock_n / 50.0
    gf[59] = dead / 10.0
    return gf


def encode_obs_tokens(obs: dict):
    """Build `(tok_idx [T, 13], is_global [T], gf [60])` matching `NetWeights::tokens_v4` bit-for-bit."""
    suits = int(obs['suits'])
    stock_n = int(obs['stock_n'])
    deals_left = stock_n // NUM_COLS
    done = [int(x) for x in obs['done']]
    done_total = sum(done)
    nk = int(obs['nk'])
    cols = obs['cols']

    gf = compute_unseen_and_global(obs)
    rows = [[GLOBAL_ID, 0, 0, 0, 0, 0, 0, 0, min(deals_left, 5), min(done_total, 8), suits, nk, 0]]
    is_glob = [True]

    for c in range(NUM_COLS):
        col = cols[c]
        down = int(col[0])
        cards = col[1:]
        n = min(len(cards), MAXC)
        col_hid = min(down, n)
        if n == 0:
            rows.append([EMPTY_ID, 0, c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            is_glob.append(False)
            continue
        codes = []
        face_up = 0
        for r in range(n):
            if r < col_hid:
                codes.append(1)
            else:
                card = int(cards[r])
                face_up += 1
                codes.append(2 if card == BLANK else 3 + card)
        rel = [0] * n
        for r in range(n):
            a = codes[r]
            b = codes[r + 1] if r + 1 < n else 0
            if b == 0:
                rel[r] = 0
            elif a == 1 or b == 1:
                rel[r] = 1
            elif a == 2 or b == 2:
                rel[r] = 5
            elif (a - 3) % 13 != (b - 3) % 13 + 1:
                rel[r] = 4
            elif (a - 3) // 13 == (b - 3) // 13:
                rel[r] = 2
            else:
                rel[r] = 3
        above = [0] * n
        for r in range(1, n):
            above[r] = above[r - 1] + 1 if rel[r - 1] == 2 else 0
        below = [0] * n
        for r in range(n - 2, -1, -1):
            below[r] = below[r + 1] + 1 if rel[r] == 2 else 0
        whole = 1 if (codes[n - 1] >= 3 and above[n - 1] + 1 == face_up) else 0
        hid_bucket = min(col_hid, 7)
        for r in range(col_hid, n):
            rows.append([
                codes[r],
                r,
                c,
                rel[r - 1] if r > 0 else 0,
                rel[r],
                min(above[r], 12),
                min(below[r], 12),
                whole,
                0,
                0,
                0,
                0,
                hid_bucket,
            ])
            is_glob.append(False)

    return np.array(rows, dtype=np.int64), np.array(is_glob, dtype=bool), gf


def init_random_spv4_weights(seed=42, d=80, n_layers=4, heads=4, ff=320, pol_d=64):
    rng = np.random.default_rng(seed)

    def f16(arr):
        return arr.astype(np.float16)

    def norm_w(shape, scale=0.02):
        return f16(rng.normal(0.0, scale, size=shape))

    w = {
        'd': d,
        'n_layers': n_layers,
        'heads': heads,
        'ff': ff,
        'pol_d': pol_d,
        'emb': [norm_w((n, d), 0.03) for n in SPV4_TABLES],
        'global_proj_w': norm_w((d, SPV4_GLOBAL_DIM), 0.05),
        'global_proj_b': f16(np.zeros((d,), dtype=np.float32)),
        'layers': [],
        'norm_w': f16(np.ones((d,), dtype=np.float32)),
        'norm_b': f16(np.zeros((d,), dtype=np.float32)),
        'head_w': norm_w((9, d), 0.05),
        'head_b': f16(rng.normal(0.0, 0.02, size=(9,))),
        'pol_w1': norm_w((pol_d, 2 * d + SPV4_POL_SCALARS), 0.05),
        'pol_b1': f16(np.zeros((pol_d,), dtype=np.float32)),
        'pol_w2': norm_w((3, pol_d), 0.05),
        'pol_b2': f16(rng.normal(0.0, 0.02, size=(3,))),
    }
    for _ in range(n_layers):
        w['layers'].append({
            'in_w': norm_w((3 * d, d), 0.04),
            'in_b': f16(np.zeros((3 * d,), dtype=np.float32)),
            'out_w': norm_w((d, d), 0.04),
            'out_b': f16(np.zeros((d,), dtype=np.float32)),
            'w1': norm_w((ff, d), 0.04),
            'b1': f16(np.zeros((ff,), dtype=np.float32)),
            'w2': norm_w((d, ff), 0.04),
            'b2': f16(np.zeros((d,), dtype=np.float32)),
            'n1w': f16(np.ones((d,), dtype=np.float32)),
            'n1b': f16(np.zeros((d,), dtype=np.float32)),
            'n2w': f16(np.ones((d,), dtype=np.float32)),
            'n2b': f16(np.zeros((d,), dtype=np.float32)),
        })
    return w


def export_spv4_bin(w: dict, out_path: Path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    d = int(w['d'])
    n_layers = int(w['n_layers'])
    heads = int(w['heads'])
    ff = int(w['ff'])
    pol_d = int(w['pol_d'])
    flags = SPV4_FLAG_POLICY | SPV4_FLAG_FP16

    def to_bytes(arr):
        return np.ascontiguousarray(arr, dtype='<f2').tobytes()

    with out_path.open('wb') as f:
        f.write(struct.pack('<4s6I', b'SPV4', SPV4_VERSION, d, n_layers, heads, ff, flags))
        for tb in w['emb']:
            f.write(to_bytes(tb))
        f.write(to_bytes(w['global_proj_w']))
        f.write(to_bytes(w['global_proj_b']))
        for lyr in w['layers']:
            for k in ('in_w', 'in_b', 'out_w', 'out_b', 'w1', 'b1', 'w2', 'b2', 'n1w', 'n1b', 'n2w', 'n2b'):
                f.write(to_bytes(lyr[k]))
        f.write(to_bytes(w['norm_w']))
        f.write(to_bytes(w['norm_b']))
        f.write(to_bytes(w['head_w']))
        f.write(to_bytes(w['head_b']))
        f.write(struct.pack('<I', pol_d))
        f.write(to_bytes(w['pol_w1']))
        f.write(to_bytes(w['pol_b1']))
        f.write(to_bytes(w['pol_w2']))
        f.write(to_bytes(w['pol_b2']))

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return sha


def _layer_norm_np(x, w, b):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + 1e-5) * w + b


def numpy_encode_hidden(w_f32: dict, obs: dict) -> np.ndarray:
    tok_idx, is_glob, gf = encode_obs_tokens(obs)
    d = w_f32['d']
    heads = w_f32['heads']
    dh = d // heads
    t_n = tok_idx.shape[0]
    x = np.zeros((t_n, d), dtype=np.float32)

    glob_tables = (F_CODE, F_DEALS, F_COMPLETED, F_SUITS, F_NEXT, F_COL_HIDDEN)
    board_tables = (F_CODE, F_ROW, F_COL, F_REL_ABOVE, F_REL_BELOW, F_RUN_ABOVE, F_RUN_BELOW, F_WHOLE, F_COL_HIDDEN)
    for t in range(t_n):
        tables = glob_tables if is_glob[t] else board_tables
        for tbl in tables:
            x[t] += w_f32['emb'][tbl][tok_idx[t, tbl]]
    x[0] += w_f32['global_proj_w'] @ gf + w_f32['global_proj_b']

    n_layers = w_f32['n_layers']
    scale = 1.0 / math.sqrt(dh)
    for li, lyr in enumerate(w_f32['layers']):
        q_n = 1 if li == n_layers - 1 else t_n
        n1 = _layer_norm_np(x, lyr['n1w'], lyr['n1b'])
        qkv = n1 @ lyr['in_w'].T + lyr['in_b']
        att = np.zeros((q_n, d), dtype=np.float32)
        for h in range(heads):
            q = qkv[:q_n, h * dh : (h + 1) * dh]
            k = qkv[:, d + h * dh : d + (h + 1) * dh]
            v = qkv[:, 2 * d + h * dh : 2 * d + (h + 1) * dh]
            scores = (q @ k.T) * scale
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / probs.sum(axis=-1, keepdims=True)
            att[:, h * dh : (h + 1) * dh] = probs @ v
        proj = att @ lyr['out_w'].T + lyr['out_b']
        x = x[:q_n] + proj
        n2 = _layer_norm_np(x, lyr['n2w'], lyr['n2b'])
        hid = np.maximum(0.0, n2 @ lyr['w1'].T + lyr['b1'])
        x = x + (hid @ lyr['w2'].T + lyr['b2'])

    hn = _layer_norm_np(x[:1], w_f32['norm_w'], w_f32['norm_b'])
    return hn[0]


def weights_to_f32(w: dict) -> dict:
    return {
        'd': w['d'],
        'n_layers': w['n_layers'],
        'heads': w['heads'],
        'ff': w['ff'],
        'pol_d': w['pol_d'],
        'emb': [t.astype(np.float32) for t in w['emb']],
        'global_proj_w': w['global_proj_w'].astype(np.float32),
        'global_proj_b': w['global_proj_b'].astype(np.float32),
        'layers': [{k: v.astype(np.float32) for k, v in lyr.items()} for lyr in w['layers']],
        'norm_w': w['norm_w'].astype(np.float32),
        'norm_b': w['norm_b'].astype(np.float32),
        'head_w': w['head_w'].astype(np.float32),
        'head_b': w['head_b'].astype(np.float32),
        'pol_w1': w['pol_w1'].astype(np.float32),
        'pol_b1': w['pol_b1'].astype(np.float32),
        'pol_w2': w['pol_w2'].astype(np.float32),
        'pol_b2': w['pol_b2'].astype(np.float32),
    }


def run_numpy_parity_check():
    bench_name = 'spider_bench.exe' if os.name == 'nt' else 'spider_bench'
    bench_bin = ROOT / 'build' / 'Release' / bench_name
    if not bench_bin.is_file():
        raise FileNotFoundError(f'Missing {bench_bin}; build engine_rs first')

    w_f16 = init_random_spv4_weights(seed=2026)
    w_f32 = weights_to_f32(w_f16)
    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / 'spv4_parity_test.bin'
        export_spv4_bin(w_f16, bin_path)
        out = subprocess.check_output(
            [str(bench_bin), 'spv4-parity', '--value-net', str(bin_path)],
            cwd=str(ROOT),
            text=True,
        )
    data = json.loads(out)
    max_val_diff = 0.0
    max_pol_diff = 0.0
    total_cands = 0
    for case in data['cases']:
        obs = case['obs']
        suits = int(obs['suits'])
        slot = suit_slot(suits)
        h_root = numpy_encode_hidden(w_f32, obs)
        row = slot * 3
        z = float(w_f32['head_b'][row] + np.dot(w_f32['head_w'][row], h_root))
        p_np = 1.0 / (1.0 + math.exp(-z))
        max_val_diff = max(max_val_diff, abs(p_np - float(case['win_prob'])))

        for cand in case['cands']:
            if not cand['ok']:
                continue
            h_end = h_root if cand['is_deal'] else numpy_encode_hidden(w_f32, cand['end'])
            sc = np.array(cand['sc'], dtype=np.float32)
            pol_in = np.concatenate([h_root, h_end, sc])
            hid = np.maximum(0.0, w_f32['pol_w1'] @ pol_in + w_f32['pol_b1'])
            logit_np = float(w_f32['pol_b2'][slot] + np.dot(w_f32['pol_w2'][slot], hid))
            max_pol_diff = max(max_pol_diff, abs(logit_np - float(cand['logit'])))
            total_cands += 1

    rust_avx_diff = float(data['avx2_vs_scalar_max_diff'])
    result = {
        'cases': len(data['cases']),
        'cands': total_cands,
        'rust_avx2_vs_scalar_max_diff': rust_avx_diff,
        'numpy_vs_rust_value_max_diff': max_val_diff,
        'numpy_vs_rust_policy_max_diff': max_pol_diff,
    }
    print(json.dumps(result))
    assert rust_avx_diff < 1e-5, f'Rust AVX2 vs scalar drift too large: {rust_avx_diff}'
    assert max_val_diff < 1e-4, f'NumPy vs Rust value diff too large: {max_val_diff}'
    assert max_pol_diff < 1e-4, f'NumPy vs Rust policy diff too large: {max_pol_diff}'


# ---------------------------------------------------------------------------
# PyTorch SPV4-Joint Training Pipeline (for Google Colab L4 GPU)
# ---------------------------------------------------------------------------

def build_torch_module(torch, nn, F, d=80, n_layers=4, heads=4, ff=320, pol_d=64):
    class Spv4Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1 = nn.LayerNorm(d, eps=1e-5)
            self.in_proj = nn.Linear(d, 3 * d)
            self.out_proj = nn.Linear(d, d)
            self.n2 = nn.LayerNorm(d, eps=1e-5)
            self.w1 = nn.Linear(d, ff)
            self.w2 = nn.Linear(ff, d)

        def forward(self, x, pad_mask, q_first_only=False):
            # x: [B, T, d], pad_mask: [B, T] (True where padded)
            n1 = self.n1(x)
            qkv = self.in_proj(n1)
            b, t, _ = qkv.shape
            dh = d // heads
            q_len = 1 if q_first_only else t
            q = qkv[:, :q_len, :d].view(b, q_len, heads, dh).transpose(1, 2)
            k = qkv[:, :, d : 2 * d].view(b, t, heads, dh).transpose(1, 2)
            v = qkv[:, :, 2 * d :].view(b, t, heads, dh).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(dh))
            scores = scores.masked_fill(pad_mask[:, None, None, :], -1e9)
            attn = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, q_len, d)
            x_base = x[:, :q_len, :] + self.out_proj(ctx)
            n2 = self.n2(x_base)
            hid = F.relu(self.w1(n2))
            return x_base + self.w2(hid)

    class SPV4JointNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = d
            self.n_layers = n_layers
            self.heads = heads
            self.ff = ff
            self.pol_d = pol_d
            self.emb = nn.ModuleList([nn.Embedding(n, d) for n in SPV4_TABLES])
            self.global_proj = nn.Linear(SPV4_GLOBAL_DIM, d)
            self.layers = nn.ModuleList([Spv4Layer() for _ in range(n_layers)])
            self.norm = nn.LayerNorm(d, eps=1e-5)
            self.head = nn.Linear(d, 9)
            self.pol_w1 = nn.Linear(2 * d + SPV4_POL_SCALARS, pol_d)
            self.pol_w2 = nn.Linear(pol_d, 3)

            for m in self.modules():
                if isinstance(m, nn.Embedding):
                    nn.init.normal_(m.weight, std=0.02)
                elif isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        def encode_hidden(self, tok_idx, pad_mask, gf):
            # tok_idx: [B, T, 13], pad_mask: [B, T], gf: [B, 60]
            b, t, _ = tok_idx.shape
            x = self.emb[F_CODE](tok_idx[:, :, F_CODE]) + self.emb[F_COL_HIDDEN](tok_idx[:, :, F_COL_HIDDEN])
            # Board-only tables (t >= 1)
            board_sum = (
                self.emb[F_ROW](tok_idx[:, 1:, F_ROW])
                + self.emb[F_COL](tok_idx[:, 1:, F_COL])
                + self.emb[F_REL_ABOVE](tok_idx[:, 1:, F_REL_ABOVE])
                + self.emb[F_REL_BELOW](tok_idx[:, 1:, F_REL_BELOW])
                + self.emb[F_RUN_ABOVE](tok_idx[:, 1:, F_RUN_ABOVE])
                + self.emb[F_RUN_BELOW](tok_idx[:, 1:, F_RUN_BELOW])
                + self.emb[F_WHOLE](tok_idx[:, 1:, F_WHOLE])
            )
            glob_sum = (
                self.emb[F_DEALS](tok_idx[:, :1, F_DEALS])
                + self.emb[F_COMPLETED](tok_idx[:, :1, F_COMPLETED])
                + self.emb[F_SUITS](tok_idx[:, :1, F_SUITS])
                + self.emb[F_NEXT](tok_idx[:, :1, F_NEXT])
                + self.global_proj(gf).unsqueeze(1)
            )
            x_board = x[:, 1:, :] + board_sum
            x_glob = x[:, :1, :] + glob_sum
            x = torch.cat([x_glob, x_board], dim=1)
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)

            for li, lyr in enumerate(self.layers):
                x = lyr(x, pad_mask, q_first_only=(li == self.n_layers - 1))
            return self.norm(x[:, 0, :])

        def forward_value(self, tok_idx, pad_mask, gf, suit_slots):
            h = self.encode_hidden(tok_idx, pad_mask, gf)
            all_out = self.head(h).view(-1, 3, 3)  # [B, 3_suits, 3_outputs]
            idx = suit_slots.view(-1, 1, 1).expand(-1, 1, 3)
            out = all_out.gather(1, idx).squeeze(1)
            return out, h

        def forward_policy_pairs(self, h_root, h_end, scalars, suit_slots):
            # h_root: [M, d], h_end: [M, d], scalars: [M, 8], suit_slots: [M]
            inp = torch.cat([h_root, h_end, scalars], dim=-1)
            hid = F.relu(self.pol_w1(inp))
            logits = self.pol_w2(hid)  # [M, 3]
            return logits.gather(1, suit_slots.view(-1, 1)).squeeze(1)

    return SPV4JointNet()


def extract_torch_weights(model) -> dict:
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    w = {
        'd': model.d,
        'n_layers': model.n_layers,
        'heads': model.heads,
        'ff': model.ff,
        'pol_d': model.pol_d,
        'emb': [sd[f'emb.{i}.weight'].astype(np.float16) for i in range(len(SPV4_TABLES))],
        'global_proj_w': sd['global_proj.weight'].astype(np.float16),
        'global_proj_b': sd['global_proj.bias'].astype(np.float16),
        'layers': [],
        'norm_w': sd['norm.weight'].astype(np.float16),
        'norm_b': sd['norm.bias'].astype(np.float16),
        'head_w': sd['head.weight'].astype(np.float16),
        'head_b': sd['head.bias'].astype(np.float16),
        'pol_w1': sd['pol_w1.weight'].astype(np.float16),
        'pol_b1': sd['pol_w1.bias'].astype(np.float16),
        'pol_w2': sd['pol_w2.weight'].astype(np.float16),
        'pol_b2': sd['pol_w2.bias'].astype(np.float16),
    }
    for li in range(model.n_layers):
        p = f'layers.{li}'
        w['layers'].append({
            'in_w': sd[f'{p}.in_proj.weight'].astype(np.float16),
            'in_b': sd[f'{p}.in_proj.bias'].astype(np.float16),
            'out_w': sd[f'{p}.out_proj.weight'].astype(np.float16),
            'out_b': sd[f'{p}.out_proj.bias'].astype(np.float16),
            'w1': sd[f'{p}.w1.weight'].astype(np.float16),
            'b1': sd[f'{p}.w1.bias'].astype(np.float16),
            'w2': sd[f'{p}.w2.weight'].astype(np.float16),
            'b2': sd[f'{p}.w2.bias'].astype(np.float16),
            'n1w': sd[f'{p}.n1.weight'].astype(np.float16),
            'n1b': sd[f'{p}.n1.bias'].astype(np.float16),
            'n2w': sd[f'{p}.n2.weight'].astype(np.float16),
            'n2b': sd[f'{p}.n2.bias'].astype(np.float16),
        })
    return w


def _collate_obs_batch(torch, obs_list):
    max_t = max(o[0].shape[0] for o in obs_list)
    b = len(obs_list)
    tok = np.zeros((b, max_t, 13), dtype=np.int64)
    pad = np.ones((b, max_t), dtype=bool)
    gf = np.zeros((b, SPV4_GLOBAL_DIM), dtype=np.float32)
    for i, (t_arr, _, g_arr) in enumerate(obs_list):
        tl = t_arr.shape[0]
        tok[i, :tl] = t_arr
        pad[i, :tl] = False
        gf[i] = g_arr
    return torch.from_numpy(tok), torch.from_numpy(pad), torch.from_numpy(gf)


def run_train(args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training SPV4-Joint on {device}', flush=True)

    r1_files = sorted(glob.glob(str(args.data_dir / '**/*.jsonl'), recursive=True))
    r2_files = sorted(glob.glob(str(args.r2_dir / '**/*.jsonl'), recursive=True)) if args.r2_dir else []
    assert r1_files, f'No .jsonl training shards found in {args.data_dir}'

    records = []
    for path in r1_files:
        with open(path, 'r', encoding='utf8') as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    rec['_weight'] = 1.0
                    records.append(rec)
    for path in r2_files:
        with open(path, 'r', encoding='utf8') as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    rec['_weight'] = float(args.r2_weight)
                    records.append(rec)

    # Deterministic seed split (95% train, 5% val by seed hash)
    train_recs, val_recs = [], []
    for r in records:
        if (int(r['seed']) * 2654435761) % 20 == 0:
            val_recs.append(r)
        else:
            train_recs.append(r)
    if not val_recs:
        val_recs = train_recs[: min(512, len(train_recs))]
    print(f'Loaded {len(train_recs)} train / {len(val_recs)} val samples (R1 files={len(r1_files)}, R2 files={len(r2_files)})', flush=True)

    model = build_torch_module(torch, nn, F, d=args.d, n_layers=args.layers, heads=args.heads, ff=args.ff, pol_d=args.pol_d).to(device)
    if args.init_checkpoint and args.init_checkpoint.is_file():
        ckpt = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(ckpt['model'])
        print(f'Initialized from checkpoint {args.init_checkpoint}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, (len(train_recs) // args.batch_size) * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and amp_dtype == torch.float16))

    rng = np.random.default_rng(args.seed)
    best_brier = 1e9
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out.with_suffix('.pt')

    def eval_val():
        model.eval()
        tot_brier = 0.0
        tot_bce = 0.0
        tot_n = 0
        with torch.no_grad():
            for i in range(0, len(val_recs), args.batch_size):
                batch = val_recs[i : i + args.batch_size]
                obs_enc = [encode_obs_tokens(r['obs']) for r in batch]
                tok, pad, gf = _collate_obs_batch(torch, obs_enc)
                slots = torch.tensor([suit_slot(int(r['obs']['suits'])) for r in batch], dtype=torch.long)
                won = torch.tensor([float(r['won']) for r in batch], dtype=torch.float32)
                tok, pad, gf, slots, won = tok.to(device), pad.to(device), gf.to(device), slots.to(device), won.to(device)
                with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                    out, _ = model.forward_value(tok, pad, gf, slots)
                    logit = out[:, 0]
                prob = torch.sigmoid(logit.float())
                tot_brier += float(((prob - won) ** 2).sum().item())
                tot_bce += float(F.binary_cross_entropy_with_logits(logit.float(), won, reduction='sum').item())
                tot_n += len(batch)
        return tot_brier / max(1, tot_n), tot_bce / max(1, tot_n)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_recs))
        ep_loss = 0.0
        steps_ep = 0
        for i in range(0, len(order), args.batch_size):
            idxs = order[i : i + args.batch_size]
            batch = [train_recs[int(j)] for j in idxs]
            obs_enc = [encode_obs_tokens(r['obs']) for r in batch]
            tok, pad, gf = _collate_obs_batch(torch, obs_enc)
            slots = torch.tensor([suit_slot(int(r['obs']['suits'])) for r in batch], dtype=torch.long)
            won = torch.tensor([float(r['won']) for r in batch], dtype=torch.float32)
            sets_t = torch.tensor([float(r['final_sets']) / 8.0 for r in batch], dtype=torch.float32)
            hid_t = torch.tensor([float(r['final_hidden_rem']) / 44.0 for r in batch], dtype=torch.float32)
            w_t = torch.tensor([float(r['_weight']) for r in batch], dtype=torch.float32)

            # Gather candidate policy pairs present in this batch
            pair_root_idx, pair_end_enc, pair_sc, pair_slots, pair_groups = [], [], [], [], []
            for bi, r in enumerate(batch):
                cands = r.get('cands')
                if not cands or len(cands) < 2:
                    continue
                qs = [float(c['q']) for c in cands]
                if max(qs) - min(qs) < 1e-4:
                    continue
                slot = suit_slot(int(r['obs']['suits']))
                start_m = len(pair_sc)
                for c in cands:
                    pair_root_idx.append(bi)
                    pair_end_enc.append(encode_obs_tokens(r['obs'] if c.get('is_deal') else c['end']))
                    pair_sc.append(c['sc'])
                    pair_slots.append(slot)
                pair_groups.append((start_m, len(pair_sc), qs))

            tok, pad, gf = tok.to(device), pad.to(device), gf.to(device)
            slots, won, sets_t, hid_t, w_t = slots.to(device), won.to(device), sets_t.to(device), hid_t.to(device), w_t.to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                out, h_root = model.forward_value(tok, pad, gf, slots)
                bce = F.binary_cross_entropy_with_logits(out[:, 0], won, reduction='none')
                mse_sets = (torch.sigmoid(out[:, 1]) - sets_t) ** 2
                mse_hid = (torch.sigmoid(out[:, 2]) - hid_t) ** 2
                loss_val = ((bce + 0.25 * mse_sets + 0.15 * mse_hid) * w_t).mean()

                loss_pol = torch.tensor(0.0, device=device)
                if pair_groups:
                    etok, epad, egf = _collate_obs_batch(torch, pair_end_enc)
                    etok, epad, egf = etok.to(device), epad.to(device), egf.to(device)
                    h_end = model.encode_hidden(etok, epad, egf)
                    r_idx = torch.tensor(pair_root_idx, dtype=torch.long, device=device)
                    sc_t = torch.tensor(pair_sc, dtype=torch.float32, device=device)
                    pslot_t = torch.tensor(pair_slots, dtype=torch.long, device=device)
                    p_logits = model.forward_policy_pairs(h_root[r_idx], h_end, sc_t, pslot_t)
                    kl_sum = 0.0
                    for s0, s1, qs in pair_groups:
                        q_t = torch.tensor(qs, dtype=torch.float32, device=device)
                        target_p = torch.softmax((q_t - q_t.mean()) / 0.08, dim=0)
                        log_p = F.log_softmax(p_logits[s0:s1].float(), dim=0)
                        kl_sum = kl_sum - (target_p * log_p).sum()
                    loss_pol = kl_sum / len(pair_groups)
                loss = loss_val + 0.5 * loss_pol

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ep_loss += float(loss.item())
            steps_ep += 1

        val_brier, val_bce = eval_val()
        print(
            f'Epoch {epoch}/{args.epochs}: train_loss={ep_loss/max(1,steps_ep):.4f} '
            f'val_brier={val_brier:.5f} val_bce={val_bce:.4f}',
            flush=True,
        )
        if val_brier < best_brier:
            best_brier = val_brier
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'val_brier': val_brier}, ckpt_path)
            sha = export_spv4_bin(extract_torch_weights(model), args.out)
            print(f'  -> Saved best {args.out} (sha256={sha[:12]}... val_brier={val_brier:.5f})', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--numpy-parity-check', action='store_true')
    sub = cli.add_subparsers(dest='cmd')

    tr = sub.add_parser('train')
    tr.add_argument('--data-dir', type=Path, required=True)
    tr.add_argument('--r2-dir', type=Path, default=None)
    tr.add_argument('--r2-weight', type=float, default=2.0)
    tr.add_argument('--init-checkpoint', type=Path, default=None)
    tr.add_argument('--out', type=Path, required=True)
    tr.add_argument('--epochs', type=int, default=12)
    tr.add_argument('--batch-size', type=int, default=256)
    tr.add_argument('--lr', type=float, default=4e-4)
    tr.add_argument('--d', type=int, default=80)
    tr.add_argument('--layers', type=int, default=4)
    tr.add_argument('--heads', type=int, default=4)
    tr.add_argument('--ff', type=int, default=320)
    tr.add_argument('--pol-d', type=int, default=64)
    tr.add_argument('--seed', type=int, default=42)

    args = cli.parse_args()
    if args.numpy_parity_check:
        run_numpy_parity_check()
        return
    if args.cmd == 'train':
        run_train(args)
        return
    cli.print_help()
    sys.exit(2)


if __name__ == '__main__':
    main()
