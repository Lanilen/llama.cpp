#!/usr/bin/env python3
"""A learned predictor of an answer's next experts, against the simple rules the cache would use without it.

  MOE_PRED_WORK=work python train.py --hid-last-only --save pred.pt [--sim 1.7]

docs/moe-predictor.md explains the model and its training in detail.

Sample: answer a, probe t (its first t tokens generated, t = 0 right after the prompt), horizon H. Target: the
distribution of each layer's expert uses over the answer's tokens [t, t + H). Inputs, built on the GPU per batch:
  count maps [9, L, E] (L MoE layers of E experts), each turned into a per-layer distribution:
    live (half-life 64 over the context and the answer so far), half-life 512, all context, the turn's prompt, the
    previous answer, the answer so far (counts, half-life 32, half-life 8), and the static prior
  hidden states (the inputs of the traced hidden layers, every 16 tokens): the newest row before t, the mean of the up
    to 8 rows before the answer, the mean of the answer's rows before t
Model per horizon:
  v1: logits[l, e] = sum_f w[f, l, bucket(t)] * logp_f[l, e] + bias[l, e] + z . V[l, e]
  v2 (default): adds dual basis [log(p + eps), sqrt(p)], count-map stats (mass, nonempty, entropy, pairwise
    Bhattacharyya overlaps), low-rank cross-expert routing encoder route_u on unit-sphere sqrt(p)/sqrt(NL) of
    [live64, turn, prev_answer, answer8], wider MLP (768) with dropout (0.1), and input-conditioned dynamic map
    gating dw(z) added to the bucket weights w[b].
Loss: per-layer cross entropy against the target distribution. Reports top-S hit rates on held-out traces next to rules.
"""
import argparse, hashlib, math, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--arch", choices=("v1", "v2"), default="v2", help="predictor architecture version (default: v2)")
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--rank", type=int, default=128)
ap.add_argument("--mlp-width", type=int, default=0, help="MLP hidden width (0 = arch default: 768 for v2, 512 for v1)")
ap.add_argument("--route-dim", type=int, default=-1, help="v2 cross-expert routing encoder dim (-1 = arch default: 64 for v2, 0 for v1)")
ap.add_argument("--dropout", type=float, default=-1.0, help="MLP dropout (-1 = arch default: 0.1 for v2, 0.0 for v1)")
ap.add_argument("--no-hidden", action="store_true")
ap.add_argument("--no-counts", action="store_true")
ap.add_argument("--hid-last-only", action="store_true", help="only the newest hidden row, no means")
ap.add_argument("--hid-layer", type=int, default=-1, help="only the i-th hidden layer's input (an ablation; the others are zeroed)")
ap.add_argument("--horizons", default="128,512")
ap.add_argument("--probes", default="0,16,32,48,64,96,128,192,256,384,512,768,1024")
ap.add_argument("--eval-probes", default="0,32,64,128,256,512")
ap.add_argument("--save", default="")
ap.add_argument("--answers-map", action="store_true", help="also the counts over all previous answers (map answers_all)")
ap.add_argument("--load", default="", help="a saved model: skip the training")
ap.add_argument("--init", default="", help="a saved model to start from (fine-tuning, e.g. on another quant's routing); it keeps that model's prior")
ap.add_argument("--switch-weight", type=float, default=0.0, help="weight samples by 1 + this x their switch size (the "
                "distance of the target from the live score), normalised to mean 1: training for large swaps")
ap.add_argument("--by-source", action="store_true", help="hit rates of the model and the live rule per source of the held-out traces")
ap.add_argument("--source-input", action="store_true", help="also the answer's source as a one-hot input to the MLP (an "
                "oracle selector: how much would knowing the kind of conversation add?)")
ap.add_argument("--layer-weight", choices=("runs", "equal"), default="runs", help="the loss's weight of each layer: the "
                "layers that run its experts (a looped layer's passes, else 1), or 1 for all (before 11-22)")
ap.add_argument("--no-align-hidden", action="store_true", help="keep probes at fixed p instead of snapping p > 0 to hpos + 1 (lag 1)")
ap.add_argument("--horizon-mask", action="store_true", help="mask long horizon (H > 128) loss to samples with remaining tokens >= H (opt-in; unmasked wins on replay)")
ap.add_argument("--target-decay", type=float, default=0.0, help="exponential half-life (tokens) for training target counts (0 = flat window [t, t+H))")
ap.add_argument("--answer-weight", choices=("none", "inv_sqrt", "inv"), default="none", help="per-sample balancing across answer lengths")
ap.add_argument("--val-frac", type=float, default=0.0, help="fraction of training traces held out for per-epoch validation and best-epoch selection (0 = off)")
ap.add_argument("--every", type=int, default=16, help="prediction cadence (tokens) stored in checkpoint metadata")
ap.add_argument("--sim", default="", help="swap budgets per token for replays of the held-out answers, e.g. 1.7,8.4")
args = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NH = len(HID_LAYERS)
if NH == 0 and not args.no_hidden:
    raise SystemExit("the traces hold no hidden rows (LLAMA_MOE_TRACE_HIDDEN when tracing): train with --no-hidden")
torch.manual_seed(0); np.random.seed(0)
HS = [int(h) for h in args.horizons.split(",")]
PROBES = [int(p) for p in args.probes.split(",")]
EPROBES = [int(p) for p in args.eval_probes.split(",")]
BUCKETS = sorted(set(PROBES) | set(EPROBES))
# the count maps, in order (the names the predictor file uses)
MAPS = ["live64", "ctx512", "context", "turn", "prev_answer", "answer", "answer32", "answer8", "prior"]
if args.answers_map:
    MAPS.insert(5, "answers_all")
NF = len(MAPS)

V2_ROUTE_NAMES = ("live64", "turn", "prev_answer", "answer8")
V2_OVERLAP_NAMES = (
    ("turn", "prev_answer"),
    ("turn", "context"),
    ("live64", "ctx512"),
    ("answer", "turn"),
    ("answer8", "answer"),
    ("answer8", "live64"),
    ("live64", "prior"),
    ("turn", "prior"),
)
ROUTE_MAPS = [MAPS.index(n) for n in V2_ROUTE_NAMES if n in MAPS]
OVERLAP_PAIRS = [(MAPS.index(a), MAPS.index(b)) for a, b in V2_OVERLAP_NAMES if a in MAPS and b in MAPS]
INV_LOG_NE = 1.0 / math.log(float(NE))
INV_SQRT_NL = 1.0 / math.sqrt(float(NL))


def resolve_arch_cfg(arch, mlp_width=0, route_dim=-1, dropout=-1.0, overlap_pairs=None, route_maps=None):
    is_v2 = arch == "v2"
    return {
        "arch": arch,
        "mlp_width": mlp_width if mlp_width > 0 else (768 if is_v2 else 512),
        "route_dim": route_dim if route_dim >= 0 else (64 if is_v2 else 0),
        "dropout": dropout if dropout >= 0.0 else (0.1 if is_v2 else 0.0),
        "dual_basis": is_v2,
        "map_stats": is_v2,
        "dyn_gate": is_v2,
        "overlap_pairs": list(OVERLAP_PAIRS if overlap_pairs is None else overlap_pairs) if is_v2 else [],
        "route_maps": list(ROUTE_MAPS if route_maps is None else route_maps) if is_v2 else [],
    }


def take(mm, idx):
    """rows of a memory-mapped array as a tensor on the device"""
    return torch.from_numpy(np.array(mm[idx.cpu().numpy()])).to(dev)


def load(names):
    """the small indices on the device; ctx, ids and hid stay on disk (common.store) and are read per batch"""
    S = store(names)
    tn = lambda x: torch.from_numpy(np.array(x)).to(dev)
    D = {"ctx": S["ctx"], "ids": S["ids"], "hid": S["hid"], "store": S,
         "lens": tn(S["lens"]), "hpos": tn(S["hid_pos"]), "hans": tn(S["hid_ans"])}
    na = len(D["lens"])
    D["off"] = torch.cumsum(D["lens"], 0) - D["lens"]
    # rows of each answer: they are stored in order of answer and position
    D["hoff"] = torch.searchsorted(D["hans"].contiguous(), torch.arange(na, device=dev))
    D["hcnt"] = torch.bincount(D["hans"], minlength=na)
    D["src"] = [source(n) for n in names for _ in range(int(np.load(f"{WORK}/{n}.npz")["lens"].shape[0]))]
    return D


LAYER = torch.tensor(LAYER_OF, device=dev).view(1, NS, 1) * NE   # each column's row (a looped layer's passes share one)
RW = torch.tensor(RUNS, device=dev)                               # [NL] the layers that run each row (common.RUNS)
SRCS = []   # with --source-input: the sources, in the order of their one-hot input


def src_of(D, a):
    """[B] the index in SRCS of each answer's source (None without --source-input)"""
    if not SRCS:
        return None
    if "src_idx" not in D:
        D["src_idx"] = torch.tensor([SRCS.index(x) for x in D["src"]], device=dev)
    return D["src_idx"][a]


def scatter(D, a, t0, t1, w_fn):
    """[B, NL*NE] sum over the tokens [t0, t1) of answer a (per sample) of w_fn(k, start, end) * one-hot"""
    B = len(a)
    n = (t1 - t0).clamp(min=0)
    tot = int(n.sum())
    out = torch.zeros(B, NL * NE, device=dev)
    if tot == 0:
        return out
    b = torch.repeat_interleave(torch.arange(B, device=dev), n)
    first = torch.cumsum(n, 0) - n
    k = torch.arange(tot, device=dev) - first[b] + t0[b]
    rows = D["off"][a][b] + k
    ix = take(D["ids"], rows).long() + LAYER                      # [tot, S, K]
    w = w_fn(k, t0[b], t1[b]).view(-1, 1, 1).expand_as(ix).float()
    out.view(-1).index_add_(0, (ix + (b * NL * NE).view(-1, 1, 1)).reshape(-1), w.reshape(-1))
    return out


def compute_map_inputs(maps, dual_basis=False, map_stats=False, overlap_pairs=(), route_maps=()):
    """Turn raw count maps [B, NF, NL, NE] into (basis, stats_feat, route_in)."""
    B, nf, nl, ne = maps.shape
    sums = maps.sum(-1, keepdim=True)
    has_cnt = sums > 0
    p_raw = maps / sums.clamp(min=1e-9)
    p = torch.where(has_cnt, p_raw, torch.full_like(p_raw, 1.0 / ne))
    logp = torch.log(p + 1e-4)
    need_sqrtp = dual_basis or bool(overlap_pairs)
    sqrtp = torch.sqrt(p) if need_sqrtp else None
    if dual_basis:
        assert sqrtp is not None
        basis = torch.cat([logp, sqrtp], dim=1)
    else:
        basis = logp

    stats_feat = None
    if map_stats or overlap_pairs:
        mean_mass = sums.squeeze(-1).mean(-1) / float(K)          # [B, nf]
        parts = []
        if map_stats:
            ent = -(p * torch.log(p.clamp(min=1e-9))).sum(-1).mean(-1) * INV_LOG_NE
            parts.extend([torch.log1p(mean_mass) / 8.0, (mean_mass > 0).float(), ent])
        if overlap_pairs:
            assert sqrtp is not None
            ovs = []
            for fa, fb in overlap_pairs:
                both_on = ((mean_mass[:, fa] > 0) & (mean_mass[:, fb] > 0)).float()
                ovs.append((sqrtp[:, fa] * sqrtp[:, fb]).sum(-1).mean(-1) * both_on)
            parts.append(torch.stack(ovs, dim=1))
        stats_feat = torch.cat(parts, dim=1)

    route_in = None
    if route_maps:
        p_zero = torch.where(has_cnt, torch.sqrt(p_raw.clamp(min=0.0)) * INV_SQRT_NL, torch.zeros_like(p_raw))
        route_in = p_zero[:, list(route_maps)].reshape(B, len(route_maps), nl * ne)
    return basis, stats_feat, route_in


def features(D, a, t, prior, cfg=None):
    B = len(a)
    zero = torch.zeros_like(t)
    dec = lambda hl: (lambda k, start, end: 0.5 ** ((end - 1 - k).float() / hl))
    nc = D["ctx"].shape[1]
    ctx = take(D["ctx"], a).float().view(B, nc, NL * NE)
    live = ctx[:, 0] * (0.5 ** (t.float() / 64)).view(-1, 1) + scatter(D, a, zero, t, dec(64))
    c512 = ctx[:, 1] * (0.5 ** (t.float() / 512)).view(-1, 1) + scatter(D, a, zero, t, dec(512))
    gen = scatter(D, a, zero, t, lambda k, start, end: torch.ones_like(k, dtype=torch.float))
    g32 = scatter(D, a, zero, t, dec(32))
    g8 = scatter(D, a, zero, t, dec(8))
    extra = [ctx[:, 5]] if args.answers_map else []
    maps = torch.stack([live, c512, ctx[:, 2], ctx[:, 3], ctx[:, 4]] + extra + [gen, g32, g8, prior.view(1, -1).expand(B, -1)], 1)
    maps = maps.view(B, NF, NL, NE)
    if cfg is None or cfg["arch"] == "v1":
        basis, _, _ = compute_map_inputs(maps, dual_basis=False, map_stats=False)
        return basis, maps
    basis, stats_feat, route_in = compute_map_inputs(
        maps,
        dual_basis=cfg["dual_basis"],
        map_stats=cfg["map_stats"],
        overlap_pairs=cfg["overlap_pairs"],
        route_maps=cfg["route_maps"],
    )
    return (basis, stats_feat, route_in), maps


def hidden(D, a, t):
    """[B, 3, NH, n_embd]: newest row before t, mean of the rows before the answer, mean of the answer's rows before t"""
    B = len(a)
    out = torch.zeros(B, 3, NH, N_EMBD, device=dev)
    # small loops over the batch: up to ~140 rows each
    for i in range(B):
        o, c = int(D["hoff"][a[i]]), int(D["hcnt"][a[i]])
        pos = D["hpos"][o:o + c]
        avail = pos < int(t[i])
        if avail.any():
            out[i, 0] = torch.from_numpy(np.array(D["hid"][o + int(avail.nonzero()[-1, 0])])).to(dev).float()
        if args.hid_last_only:
            continue
        h = torch.from_numpy(np.array(D["hid"][o:o + c])).to(dev).float()
        before = pos < 0
        known = (pos >= 0) & (pos < int(t[i]))
        if before.any():
            out[i, 1] = h[before].mean(0)
        if known.any():
            out[i, 2] = h[known].mean(0)
    if args.hid_last_only:
        out = out[:, :1].contiguous()
    if args.hid_layer >= 0:
        keep = out[:, :, args.hid_layer].clone()
        out.zero_()
        out[:, :, args.hid_layer] = keep
    return out


def target(D, a, t, H, decay_hl=0.0):
    if decay_hl > 0.0:
        span = max(H, int(4 * decay_hl))
        e = torch.minimum(t + span, D["lens"][a])
        w_fn = lambda k, start, end: 0.5 ** ((k - start).float() / decay_hl)
    else:
        e = torch.minimum(t + H, D["lens"][a])
        w_fn = lambda k, start, end: torch.ones_like(k, dtype=torch.float)
    c = scatter(D, a, t, e, w_fn).view(len(a), NL, NE)
    return c


class Model(nn.Module):
    w_mask: torch.Tensor

    def __init__(self, prior, cfg=None):
        super().__init__()
        self.cfg = resolve_arch_cfg("v1") if cfg is None else dict(cfg)
        nb = len(BUCKETS)
        n_chan = NF * (2 if self.cfg["dual_basis"] else 1)
        self.n_chan = n_chan
        self.w = nn.ParameterDict({str(H): nn.Parameter(torch.zeros(n_chan, NL, nb)) for H in HS})
        self.bias = nn.ParameterDict({str(H): nn.Parameter(torch.log(prior + 1e-4).clone()) for H in HS})
        with torch.no_grad():
            for H in HS:
                self.w[str(H)][0] = 1.0   # start from the live rule
        # answer / answer32 / answer8 are identically empty at t = 0: zero their static weights at bucket 0 so they cannot absorb noise
        mask = torch.ones(n_chan, 1, nb)
        if 0 in BUCKETS:
            b0 = BUCKETS.index(0)
            for mname in ("answer", "answer32", "answer8"):
                if mname in MAPS:
                    idx = MAPS.index(mname)
                    mask[idx, 0, b0] = 0.0
                    if self.cfg["dual_basis"]:
                        mask[NF + idx, 0, b0] = 0.0
        self.register_buffer("w_mask", mask, persistent=False)
        self.n_slots = 1 if args.hid_last_only else 3
        d_hid = self.n_slots * NH * N_EMBD
        self.norm = nn.LayerNorm(d_hid)
        d_extra = 0
        if self.cfg["map_stats"]:
            d_extra += 3 * NF
        d_extra += len(self.cfg["overlap_pairs"])
        if self.cfg["route_dim"] > 0 and self.cfg["route_maps"]:
            self.route_u = nn.Linear(NL * NE, self.cfg["route_dim"], bias=False)
            nn.init.normal_(self.route_u.weight, std=1.0 / math.sqrt(self.cfg["route_dim"]))
            d_extra += len(self.cfg["route_maps"]) * self.cfg["route_dim"]
        else:
            self.route_u = None
        F_w = self.cfg["mlp_width"]
        self.mlp = nn.Sequential(
            nn.Linear(d_hid + nb + d_extra + len(SRCS), F_w),
            nn.GELU(),
            nn.Linear(F_w, args.rank),
        )
        self.drop = nn.Dropout(self.cfg["dropout"]) if self.cfg["dropout"] > 0 else nn.Identity()
        self.V = nn.ParameterDict({str(H): nn.Parameter(torch.zeros(NL * NE, args.rank)) for H in HS})
        if self.cfg["dyn_gate"]:
            # Output layout is (NL, n_chan) with n_chan contiguous — exact match for ggml [n_chan, 1, NL]
            self.dw = nn.ModuleDict()
            for H in HS:
                lin = nn.Linear(args.rank, NL * n_chan)
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
                self.dw[str(H)] = lin
        else:
            self.dw = None

    def zero_masked_weights_(self):
        with torch.no_grad():
            for H in HS:
                self.w[str(H)].mul_(self.w_mask)

    def forward(self, feat, hid, bucket, H, src=None):
        if isinstance(feat, tuple):
            basis, stats_feat, route_in = feat
        else:
            basis, stats_feat, route_in = feat, None, None
        B = basis.shape[0]
        out = self.bias[str(H)].view(1, NL, NE).expand(B, -1, -1)
        z = None
        if not args.no_hidden:
            oh = F.one_hot(bucket, len(BUCKETS)).float()
            parts = [self.norm(hid.view(B, -1)), oh]
            if stats_feat is not None:
                parts.append(stats_feat)
            if self.route_u is not None and route_in is not None:
                parts.append(self.route_u(route_in).reshape(B, -1))
            if SRCS:
                assert src is not None  # the answer's source (--source-input)
                parts.append(F.one_hot(src, len(SRCS)).float())
            y = self.drop(self.mlp[1](self.mlp[0](torch.cat(parts, 1))))
            z = self.mlp[2](y)
        if not args.no_counts:
            w = (self.w[str(H)] * self.w_mask)[:, :, bucket].permute(2, 0, 1)   # [B, n_chan, NL]
            if self.dw is not None and z is not None:
                dw = self.dw[str(H)](z).view(B, NL, self.n_chan).permute(0, 2, 1)  # [B, n_chan, NL]
                w = w + dw
            out = out + (w.unsqueeze(-1) * basis).sum(1)
        if z is not None:
            out = out + (z @ self.V[str(H)].t()).view(B, NL, NE)
        return out


def samples(D, probes, H_min=32, align=False):
    lens = D["lens"].cpu().numpy()
    if not align:
        s = [(a, p) for a in range(len(lens)) for p in probes if p + H_min <= lens[a]]
        return np.array(s, dtype=np.int64).reshape(-1, 2)
    hoff = D["hoff"].cpu().numpy()
    hcnt = D["hcnt"].cpu().numpy()
    hpos = D["hpos"].cpu().numpy()
    out, seen = [], set()
    for a in range(len(lens)):
        la = int(lens[a])
        o, c = int(hoff[a]), int(hcnt[a])
        pos = hpos[o:o + c] if c > 0 else np.zeros(0, dtype=np.int64)
        cand = pos[(pos >= 0) & (pos + 1 + H_min <= la)]
        for p in probes:
            if p + H_min > la:
                continue
            if p > 0 and len(cand) > 0:
                best = int(cand[int(np.argmin(np.abs((cand + 1) - p)))])
                t = best + 1
            else:
                t = p
            key = (a, t)
            if key not in seen:
                seen.add(key)
                out.append(key)
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def mean_hid_lag(D, S_arr):
    """average token lag (t - hpos) of the newest hidden row before t across samples S_arr"""
    if len(S_arr) == 0:
        return 0.0
    hoff = D["hoff"].cpu().numpy()
    hcnt = D["hcnt"].cpu().numpy()
    hpos = D["hpos"].cpu().numpy()
    lags = []
    for a, t in S_arr:
        o, c = int(hoff[a]), int(hcnt[a])
        pos = hpos[o:o + c]
        av = pos[pos < t]
        if len(av):
            lags.append(int(t) - int(av[-1]))
    return float(np.mean(lags)) if lags else 0.0


def nearest_buckets(t_list, bidx):
    return torch.tensor([bidx[min(BUCKETS, key=lambda x: abs(x - t))] for t in t_list], device=dev)


def split_train_val(tr_names, val_frac):
    """deterministic per-source validation split carved out of tr_names only (never touches held-out test traces)"""
    if val_frac <= 0.0 or len(tr_names) < 10:
        return tr_names, []
    by = {}
    for n in sorted(tr_names):
        by.setdefault(source(n), []).append(n)
    val = set()
    for v in by.values():
        if len(v) < 4:
            continue
        ordered = sorted(v, key=lambda n: hashlib.sha1((n + ":val").encode()).hexdigest())
        nv = max(1, round(len(ordered) * val_frac))
        val.update(ordered[:nv])
    if not val:
        return tr_names, []
    return sorted(set(tr_names) - val), sorted(val)


def topk_hits(score, tgt, S):
    idx = score.topk(S, dim=-1).indices
    return tgt.gather(-1, idx).sum()


if __name__ == "__main__":
    tr_names, te_names = split(names())
    t0 = time.time()
    TE = load(te_names)
    bidx = {p: i for i, p in enumerate(BUCKETS)}
    ck = torch.load(args.load or args.init, map_location=dev) if args.load or args.init else None
    if ck is not None:
        prior = ck["prior"].to(dev).view(-1)        # the prior is part of the model
        cfg = resolve_arch_cfg(
            ck.get("arch", "v1"),
            mlp_width=ck.get("mlp_width", 512 if ck.get("arch", "v1") == "v1" else 768),
            route_dim=ck.get("route_dim", 0 if ck.get("arch", "v1") == "v1" else 64),
            dropout=args.dropout if args.dropout >= 0.0 else (0.0 if args.load else (0.1 if ck.get("arch", "v1") == "v2" else 0.0)),
            overlap_pairs=ck.get("overlap_pairs"),
            route_maps=ck.get("route_maps"),
        )
    else:
        cfg = resolve_arch_cfg(args.arch, args.mlp_width, args.route_dim, args.dropout)
    fit_names, val_names = (tr_names, []) if args.load or args.epochs <= 1 else split_train_val(tr_names, args.val_frac)
    TR = None
    VA = None
    if not args.load:
        TR = load(fit_names)
        VA = load(val_names) if val_names else None
        if ck is None:
            # the static prior: expert use over the training answers
            prior = torch.zeros(NL * NE, device=dev)
            for i in range(0, len(TR["ids"]), 65536):
                ids = torch.from_numpy(np.array(TR["ids"][i:i + 65536])).to(dev)
                prior.index_add_(0, (ids.long() + LAYER).reshape(-1), torch.ones(ids.numel(), device=dev))
            prior = (prior.view(NL, NE) / prior.view(NL, NE).sum(1, keepdim=True)).view(-1)
    n_tr_ans = 0 if TR is None else len(TR["lens"])
    n_va_ans = 0 if VA is None else len(VA["lens"])
    print(f"loaded {n_tr_ans} train / {n_va_ans} val / {len(TE['lens'])} test answers in {time.time() - t0:.0f} s, "
          f"{dev.type}, arch={cfg['arch']} (F={cfg['mlp_width']}, R={args.rank}, route={cfg['route_dim']}, drop={cfg['dropout']:g})", flush=True)
    if args.source_input:
        all_srcs = set(TE["src"]) | (set(TR["src"]) if TR is not None else set()) | (set(VA["src"]) if VA is not None else set())
        SRCS.extend(ck["sources"] if ck is not None and "sources" in ck else sorted(all_srcs))
    model = Model(prior.view(NL, NE), cfg=cfg).to(dev)
    if ck is not None:
        model.load_state_dict(ck["state"] if "state" in ck else ck)
    align_hid = (not args.no_hidden) and (not args.no_align_hidden)
    use_hmask = {}
    ans_wt = None
    S_tr = np.zeros((0, 2), dtype=np.int64)
    S_va = np.zeros((0, 2), dtype=np.int64)
    if not args.load:
        assert TR is not None
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        S_tr = samples(TR, PROBES, align=align_hid)
        lens_tr = TR["lens"].cpu().numpy()
        for H in HS:
            n_full = int(((lens_tr[S_tr[:, 0]] - S_tr[:, 1]) >= H).sum()) if len(S_tr) else 0
            # opt-in masking of long horizons (H > 128) to full-length targets (off by default: unmasked wins on replay)
            use_hmask[H] = args.horizon_mask and (H > 128) and (n_full >= max(args.batch, 16))
        if len(S_tr) and all(use_hmask[H] for H in HS):
            # drop samples too short for every masked horizon so no minibatch is empty
            S_tr = S_tr[(lens_tr[S_tr[:, 0]] - S_tr[:, 1]) >= min(HS)]
        if len(S_tr):
            cnt_a = np.bincount(S_tr[:, 0], minlength=len(lens_tr)).astype(np.float32)
            if args.answer_weight == "inv":
                w_arr = 1.0 / np.maximum(cnt_a[S_tr[:, 0]], 1.0)
            elif args.answer_weight == "inv_sqrt":
                w_arr = 1.0 / np.sqrt(np.maximum(cnt_a[S_tr[:, 0]], 1.0))
            else:
                w_arr = np.ones(len(S_tr), dtype=np.float32)
            ans_wt = torch.from_numpy(w_arr).to(dev)
        if not args.no_hidden and len(S_tr):
            hinfo = ", ".join(f"H={H}:{'mask' if use_hmask[H] else 'all'}" for H in HS)
            print(f"train samples: {len(S_tr)} (mean hid lag {mean_hid_lag(TR, S_tr):.2f} tok, {hinfo}, "
                  f"answer_weight={args.answer_weight}, target_decay={args.target_decay:g})", flush=True)
        if VA is not None:
            S_va = samples(VA, EPROBES, align=align_hid)
        steps = max(1, args.epochs * math.ceil(max(1, len(S_tr)) / args.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    def eval_val(D_va, S_v):
        model.eval()
        vloss, vn = 0.0, 0
        h0_hits, h0_tot = 0.0, 0.0
        S_main = next(iter(SLOTS.values()))
        lw = RW if args.layer_weight == "runs" else torch.ones_like(RW)
        with torch.no_grad():
            for i in range(0, len(S_v), 64):
                s = torch.from_numpy(S_v[i:i + 64]).to(dev)
                a, t = s[:, 0], s[:, 1]
                feat, _ = features(D_va, a, t, prior, cfg=cfg)
                hid = hidden(D_va, a, t) if not args.no_hidden else None
                bucket = nearest_buckets(t.tolist(), bidx)
                rem = D_va["lens"][a] - t
                bloss = 0.0
                for H in HS:
                    tgt = target(D_va, a, t, H, args.target_decay)
                    q = tgt / tgt.sum(-1, keepdim=True).clamp(min=1)
                    logits = model(feat, hid, bucket, H, src_of(D_va, a))
                    ce = -(q * F.log_softmax(logits, -1)).sum(-1)
                    ce = (ce * lw).sum(-1) / lw.sum()
                    m = (rem >= H) if use_hmask.get(H, False) else torch.ones_like(rem, dtype=torch.bool)
                    if m.any():
                        bloss += float(ce[m].mean())
                    if H == HS[0]:
                        p0 = (t == 0) & (rem >= H)
                        if p0.any():
                            tgt0 = target(D_va, a[p0], t[p0], H, 0.0)
                            sc0 = F.softmax(logits[p0], -1) * RW.view(1, NL, 1)
                            h0_hits += float(topk_hits(sc0.reshape(len(sc0), -1), tgt0.reshape(len(tgt0), -1), S_main * NL))
                            h0_tot += float(tgt0.sum())
                vloss += bloss
                vn += 1
        model.train()
        return (vloss / max(1, vn)), (100.0 * h0_hits / h0_tot if h0_tot > 0 else 0.0)

    best_val = float("inf")
    best_ep = -1
    best_state = None
    step = 0
    for ep in range(0 if args.load else args.epochs):
        assert TR is not None
        model.train()
        perm = np.random.permutation(len(S_tr))
        tl, tn = 0.0, 0
        lw = RW if args.layer_weight == "runs" else torch.ones_like(RW)
        for i in range(0, len(perm), args.batch):
            idx_np = perm[i:i + args.batch]
            s = torch.from_numpy(S_tr[idx_np]).to(dev)
            a, t = s[:, 0], s[:, 1]
            feat, maps = features(TR, a, t, prior, cfg=cfg)
            hid = hidden(TR, a, t) if not args.no_hidden else None
            bucket = nearest_buckets(t.tolist(), bidx)
            rem = TR["lens"][a] - t
            w_base = ans_wt[torch.from_numpy(idx_np).to(dev)] if ans_wt is not None else torch.ones(len(a), device=dev)
            loss = torch.zeros((), device=dev)
            for H in HS:
                tgt = target(TR, a, t, H, args.target_decay)
                q = tgt / tgt.sum(-1, keepdim=True).clamp(min=1)
                ce = -(q * F.log_softmax(model(feat, hid, bucket, H, src_of(TR, a)), -1)).sum(-1)            # [B, NL]
                ce = (ce * lw).sum(-1) / lw.sum()                                                             # [B]
                wt = w_base
                if args.switch_weight:
                    live = maps[:, 0] / maps[:, 0].sum(-1, keepdim=True).clamp(min=1e-9)
                    tv = 0.5 * (q - live).abs().sum(-1).mean(-1)                                              # 0..1 per sample
                    wt = wt * (1 + args.switch_weight * tv / tv.mean().clamp(min=1e-6))
                m = (rem >= H) if use_hmask.get(H, False) else torch.ones_like(rem, dtype=torch.bool)
                if m.any():
                    wm = wt[m]
                    loss = loss + (ce[m] * wm).sum() / wm.sum().clamp(min=1e-9)
            if not loss.requires_grad:
                sched.step(); step += 1
                continue
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            tl += float(loss.detach()); tn += 1
        tr_loss = tl / max(1, tn)
        if not math.isfinite(tr_loss):
            sys.exit(f"epoch {ep}: the loss is not finite: an input carries inf or nan (the records' counts?), nothing saved")
        if VA is not None and len(S_va) > 0:
            vl, vh0 = eval_val(VA, S_va)
            mark = ""
            if vl < best_val:
                best_val, best_ep = vl, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " *"
            print(f"epoch {ep}: train {tr_loss:.4f} | val {vl:.4f} (p0/p {vh0:.2f}%){mark} ({time.time() - t0:.0f} s)", flush=True)
        else:
            print(f"epoch {ep}: loss {tr_loss:.4f} ({time.time() - t0:.0f} s)", flush=True)
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        print(f"restored best validation epoch {best_ep} (val loss {best_val:.4f})", flush=True)
    model.zero_masked_weights_()

    # held-out: the model and the rules at each probe and horizon, micro-averaged hit rates
    model.eval()
    rules = {"live": 0, "gen": MAPS.index("answer"), "gen32": MAPS.index("answer32")}
    res = {}
    with torch.no_grad():
        for H in HS:
            for p in EPROBES:
                S_te = samples(TE, [p], H_min=H, align=align_hid)
                for i in range(0, len(S_te), 64):
                    s = torch.from_numpy(S_te[i:i + 64]).to(dev)
                    a, t = s[:, 0], s[:, 1]
                    feat, maps = features(TE, a, t, prior, cfg=cfg)
                    hid = hidden(TE, a, t) if not args.no_hidden else None
                    bucket = nearest_buckets(t.tolist(), bidx)
                    tgt = target(TE, a, t, H, 0.0)
                    sc = {"model": model(feat, hid, bucket, H, src_of(TE, a)), "oracle": tgt}
                    tie = prior.view(1, NL, NE) * 1e-6
                    for r, f in rules.items():
                        m = maps[:, f] if p > 0 or r == "live" else maps[:, 0]
                        sc[r] = m + tie
                    # one pool of S x NL slots, as the cache: the model's distributions times the layers that run them
                    # (the counts of the rules and the oracle add the passes up already)
                    pool = {"live": sc["live"], "model": F.softmax(sc["model"], -1) * RW.view(1, NL, 1), "oracle": tgt}
                    def hits_of(name, x, tgt, S):
                        if not name.endswith("/p"):
                            return topk_hits(x, tgt, S)
                        return topk_hits(x.reshape(len(x), -1), tgt.reshape(len(x), -1), S * NL)
                    for name, x in list(sc.items()) + [(n + "/p", v) for n, v in pool.items()]:
                        for sn, S in SLOTS.items():
                            k = (H, p, name, sn)
                            r0 = res.setdefault(k, [0.0, 0.0])
                            r0[0] += float(hits_of(name, x, tgt, S)); r0[1] += float(tgt.sum())
                            if args.by_source and sn == "q4" and name in ("live", "model", "oracle", "live/p", "model/p", "oracle/p"):
                                for j in range(len(a)):
                                    kk = (H, p, name, TE["src"][int(a[j])])
                                    r1 = res.setdefault(kk, [0.0, 0.0])
                                    r1[0] += float(hits_of(name, x[j:j + 1], tgt[j:j + 1], S)); r1[1] += float(tgt[j].sum())
    if args.by_source:
        h_rep = 128 if 128 in HS else HS[0]
        for suf, what in (("", "per layer"), ("/p", "shared by all layers, as the cache")):
            print(f"=== q4 by source, H {h_rep}, slots {what}: live / model / oracle at probes " + ", ".join(map(str, EPROBES)))
            for src in sorted(set(TE["src"])):
                cells = []
                for p in EPROBES:
                    if (h_rep, p, "oracle" + suf, src) in res:
                        cells.append(f"{p}: " + "/".join(f"{100 * res[(h_rep, p, c + suf, src)][0] / res[(h_rep, p, c + suf, src)][1]:.0f}" for c in ("live", "model", "oracle")))
                print(f"  {src:16s} " + "  ".join(cells))
    cols = ["live", "gen", "gen32", "model", "oracle", "live/p", "model/p", "oracle/p"]
    for sn, S in SLOTS.items():
        print(f"=== {sn}: {S} per layer (/p: {S * NL} shared by all layers, as the cache), held-out hit rates, model {cfg['arch']} {'counts' if not args.no_counts else ''}"
              f"{'+' if not (args.no_counts or args.no_hidden) else ''}{'hidden' if not args.no_hidden else ''}")
        print(f"{'H':>5s} {'probe':>6s} {'tokens':>8s} " + " ".join(f"{c:>7s}" for c in cols))
        for H in HS:
            for p in EPROBES:
                if (H, p, "oracle", sn) not in res:
                    continue
                n = res[(H, p, "oracle", sn)][1] / NS / K
                print(f"{H:5d} {p:6d} {n:8.0f} " + " ".join(f"{100 * res[(H, p, c, sn)][0] / res[(H, p, c, sn)][1]:6.1f}%" for c in cols))
    if args.save:
        # with what an exporter needs (export_predictor.py)
        torch.save({
            "state": model.state_dict(), "prior": prior.view(NL, NE).cpu(), "buckets": BUCKETS, "horizons": HS,
            "slots": ["last"] if args.hid_last_only else ["last", "prompt_mean", "answer_mean"],
            "rank": args.rank, "hid_layers": HID_LAYERS, "n_embd": N_EMBD, "n_expert_used": K, "maps": MAPS,
            "no_hidden": args.no_hidden, "moe_layers": MODEL.get("moe_layers"), "looped": NS != NL, "every": args.every,
            "arch": cfg["arch"], "mlp_width": cfg["mlp_width"], "route_dim": cfg["route_dim"],
            "dual_basis": cfg["dual_basis"], "map_stats": cfg["map_stats"], "dyn_gate": cfg["dyn_gate"],
            "overlap_pairs": cfg["overlap_pairs"], "route_maps": cfg["route_maps"],
            **({"sources": SRCS} if SRCS else {}),
        }, args.save)

    if args.sim:
        # swap-limited replays of a third of the held-out answers (their first 512 tokens): the live rule with the
        # refill at 64 tokens (today's cache), the model with priority by the first horizon, the last horizon,
        # or a mix; and the model with a full refresh at 64 tokens too
        from sim import replay
        tie = prior.view(NL, NE) * 1e-6
        lens = TE["lens"].cpu().numpy()
        budgets = [float(x) for x in args.sim.split(",")]
        h0_lbl, h1_lbl = f"model {HS[0]}", f"model {HS[-1]}"
        kinds = ["live+refill64", h0_lbl, "mix+full64"] if len(HS) == 1 else ["live+refill64", h0_lbl, "model mix", h1_lbl, "mix+full64"]
        tot = {}
        t_start = time.time()
        with torch.no_grad():
            for a in range(0, len(lens), 3):
                L = min(int(lens[a]), 512)
                if L < 64:
                    continue
                grid = list(range(0, L, 16))
                aa = torch.full((len(grid),), a, device=dev); tt = torch.tensor(grid, device=dev)
                feat, maps = features(TE, aa, tt, prior, cfg=cfg)
                hid = hidden(TE, aa, tt) if not args.no_hidden else None
                b = nearest_buckets(grid, bidx)
                p = {H: F.softmax(model(feat, hid, b, H, src_of(TE, aa)), -1) * RW.view(1, NL, 1) for H in HS}
                live = maps[:, 0] + tie
                gen = maps[:, MAPS.index("answer")] + tie
                mix = 0.5 * p[HS[0]] + 0.5 * p[HS[-1]]
                sc = {"live+refill64": (live, gen), h0_lbl: (p[HS[0]], None), "model mix": (mix, None),
                      h1_lbl: (p[HS[-1]], None), "mix+full64": (mix, mix)}
                ids = torch.from_numpy(np.array(TE["ids"][int(TE["off"][a]):int(TE["off"][a]) + L])).to(dev).long()
                for kind in kinds:
                    s, full = sc[kind]
                    at = lambda t, s=s, full=full: (full[t // 16], True) if full is not None and t == 64 else (s[t // 16], False)
                    for sn, S in SLOTS.items():
                        for bud in budgets:
                            for pooled in (False, True):
                                r = replay(ids, S, at, bud, 16, L, LAYER.view(-1) // NE, pooled)
                                x = tot.setdefault((sn + ("/p" if pooled else ""), bud, kind), [0, 0, 0])
                                x[0] += r[0]; x[1] += r[1]; x[2] += r[2]
        print(f"replays: {time.time() - t_start:.0f} s")
        for sn in [s + x for s in SLOTS for x in ("", "/p")]:
            for bud in budgets:
                print(f"replay {sn} budget {bud:5.1f} swaps/tok: " + " | ".join(
                    f"{k} {100 * tot[(sn, bud, k)][0] / tot[(sn, bud, k)][1]:5.1f}% ({tot[(sn, bud, k)][2] / (tot[(sn, bud, k)][1] / NS / K):4.1f}/tok)"
                    for k in kinds), flush=True)
