#!/usr/bin/env python3
"""A start predictor that runs before the turn's prompt is processed: from what the cache knows then, the experts of
the answer's first H tokens. Inputs:
  count maps   decayed (half-life 64 and 512) and plain counts up to the turn's start, the previous answer, the prior
  hidden       the newest hidden row before the turn (the end of the previous answer), inputs of the hidden layers
  text         the mean of the model's token embeddings over the turn's tokens (a lookup: no model pass; prep.py
               --tok-embd)
--no-text / --no-hidden drop an input. Same split, loss and hit rates as train.py at answer position 0; it also
reports the end-of-prompt model (train.py --load) on the same answers, and how many of the end-of-prompt set's experts
the text set already holds (what is left to upload once the prompt is processed).

  MOE_PRED_WORK=work python train_pre.py --end pred.pt --no-hidden --save start.pt

(--no-hidden is the live start predictor's form: llama.cpp gives it the counts and the turn's text only.)
"""
import argparse, math, sys, time
from typing import Any
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--end", required=True, help="the end-of-prompt model (train.py --save, --hid-last-only)")
ap.add_argument("--arch", choices=("v1", "v2"), default="v2", help="predictor architecture version (default: v2)")
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--rank", type=int, default=128)
ap.add_argument("--mlp-width", type=int, default=0, help="MLP hidden width (0 = default 512)")
ap.add_argument("--route-dim", type=int, default=-1, help="v2 cross-expert routing encoder dim (-1 = arch default: 64 for v2, 0 for v1)")
ap.add_argument("--dropout", type=float, default=0.0, help="MLP dropout (default: 0.0)")
ap.add_argument("--no-text", action="store_true")
ap.add_argument("--no-hidden", action="store_true")
ap.add_argument("--no-eval", action="store_true", help="skip held-out evaluation (used by export_start.py)")
ap.add_argument("--save", default="")
ap.add_argument("--horizons", default="", help="horizons to train (default: the end-of-prompt checkpoint's horizons)")
ap.add_argument("--horizon-mask", action="store_true", help="mask long horizon (H > 128) loss to answers of length >= H (opt-in)")
ap.add_argument("--target-decay", type=float, default=0.0, help="exponential half-life (tokens) for training target counts (0 = flat)")
ap.add_argument("--val-frac", type=float, default=0.0, help="fraction of training traces held out for best-epoch selection (0 = off)")
ap.add_argument("--layer-weight", choices=("runs", "equal"), default="runs", help="as train.py's")
args = ap.parse_args()
ck = torch.load(args.end, map_location="cpu")
argv = sys.argv
sys.argv = [sys.argv[0], "--hid-last-only", "--arch", ck.get("arch", "v1"),
            "--rank", str(ck["rank"]), "--horizons", ",".join(map(str, ck["horizons"])),
            "--probes", ",".join(map(str, ck["buckets"])), "--layer-weight", args.layer_weight]
import train as T
from common import split, names, NL, NE, K, Trace, SLOTS, MODEL, N_EMBD, HID_LAYERS
sys.argv = argv
dev = T.dev
torch.manual_seed(0)
HS = [int(h) for h in args.horizons.split(",")] if args.horizons else [int(h) for h in ck["horizons"]]
PRE_MAPS = ["live64", "ctx512", "context", "prev_answer", "prior"]
NF = len(PRE_MAPS)
PRE_ROUTE_MAPS = [0, 2, 3]  # live64, context, prev_answer
PRE_OVERLAP_PAIRS = [(0, 1), (0, 2), (2, 3), (0, 3), (0, 4), (3, 4)]

is_v2 = args.arch == "v2"
PRE_CFG: dict[str, Any] = {
    "arch": args.arch,
    "mlp_width": args.mlp_width if args.mlp_width > 0 else 512,
    "route_dim": args.route_dim if args.route_dim >= 0 else (64 if is_v2 else 0),
    "dropout": args.dropout,
    "dual_basis": is_v2,
    "map_stats": is_v2,
    "dyn_gate": is_v2,
    "overlap_pairs": list(PRE_OVERLAP_PAIRS) if is_v2 else [],
    "route_maps": list(PRE_ROUTE_MAPS) if is_v2 else [],
}

tr_n, te_n = split(names())
fit_n, val_n = (tr_n, []) if args.epochs <= 1 else T.split_train_val(tr_n, args.val_frac)
TR = T.load(fit_n) if args.epochs > 0 else None
TE = T.load(te_n)
VA = T.load(val_n) if (args.epochs > 0 and val_n) else None
PTR = TR["store"] if TR is not None else None
PTE = TE["store"]
PVA = VA["store"] if VA is not None else None
prior = ck["prior"].to(dev).view(-1)


def pre_inputs(D, P, a, cfg=PRE_CFG):
    B = len(a)
    ctx = T.take(D["ctx"], a).float().view(B, -1, NL * NE)
    cp = T.take(P["ctx_pre"], a).float().view(B, 3, NL * NE)
    maps = torch.stack([cp[:, 0], cp[:, 1], cp[:, 2], ctx[:, 4], prior.view(1, -1).expand(B, -1)], 1).view(B, NF, NL, NE)
    basis, stats_feat, route_in = T.compute_map_inputs(
        maps,
        dual_basis=cfg["dual_basis"],
        map_stats=cfg["map_stats"],
        overlap_pairs=cfg["overlap_pairs"],
        route_maps=cfg["route_maps"],
    )
    parts = []
    if not args.no_hidden:
        parts.append(T.take(P["hid_pre"], a).float().view(B, -1))
    if not args.no_text:
        parts.append(T.take(P["turn_emb"], a).float() * 100.0)          # the embeddings are small (mean |x| ~ 0.007)
    x = torch.cat(parts, 1) if parts else None
    feat = (basis, stats_feat, route_in) if cfg["arch"] == "v2" else basis
    return feat, x


class Pre(nn.Module):
    def __init__(self, d_in, cfg=PRE_CFG):
        super().__init__()
        self.cfg = dict(cfg)
        n_chan = NF * (2 if self.cfg["dual_basis"] else 1)
        self.n_chan = n_chan
        self.w = nn.ParameterDict({str(H): nn.Parameter(torch.zeros(n_chan, NL)) for H in HS})
        self.bias = nn.ParameterDict({str(H): nn.Parameter(torch.log(prior.view(NL, NE) + 1e-4).clone()) for H in HS})
        with torch.no_grad():
            for H in HS:
                self.w[str(H)][0] = 1.0
        self.d_in = d_in
        if d_in:
            self.norm = nn.LayerNorm(d_in)
            d_extra = (3 * NF if self.cfg["map_stats"] else 0) + len(self.cfg["overlap_pairs"])
            if self.cfg["route_dim"] > 0 and self.cfg["route_maps"]:
                self.route_u = nn.Linear(NL * NE, self.cfg["route_dim"], bias=False)
                nn.init.normal_(self.route_u.weight, std=1.0 / math.sqrt(self.cfg["route_dim"]))
                d_extra += len(self.cfg["route_maps"]) * self.cfg["route_dim"]
            else:
                self.route_u = None
            F_w = self.cfg["mlp_width"]
            self.mlp = nn.Sequential(nn.Linear(d_in + d_extra, F_w), nn.GELU(), nn.Linear(F_w, args.rank))
            self.drop = nn.Dropout(self.cfg["dropout"]) if self.cfg["dropout"] > 0 else nn.Identity()
            self.V = nn.ParameterDict({str(H): nn.Parameter(torch.zeros(NL * NE, args.rank)) for H in HS})
            if self.cfg["dyn_gate"]:
                self.dw = nn.ModuleDict()
                for H in HS:
                    lin = nn.Linear(args.rank, NL * n_chan)
                    nn.init.zeros_(lin.weight)
                    nn.init.zeros_(lin.bias)
                    self.dw[str(H)] = lin
            else:
                self.dw = None
        else:
            self.route_u = None
            self.dw = None

    def forward(self, feat, x, H):
        if isinstance(feat, tuple):
            basis, stats_feat, route_in = feat
        else:
            basis, stats_feat, route_in = feat, None, None
        B = basis.shape[0]
        z = None
        if self.d_in:
            parts = [self.norm(x)]
            if stats_feat is not None:
                parts.append(stats_feat)
            if self.route_u is not None and route_in is not None:
                parts.append(self.route_u(route_in).reshape(B, -1))
            y = self.drop(self.mlp[1](self.mlp[0](torch.cat(parts, 1))))
            z = self.mlp[2](y)
        w = self.w[str(H)].view(1, self.n_chan, NL)
        if self.dw is not None and z is not None:
            dw = self.dw[str(H)](z).view(B, NL, self.n_chan).permute(0, 2, 1)
            w = w + dw
        out = self.bias[str(H)].unsqueeze(0) + (w.unsqueeze(-1) * basis).sum(1)
        if z is not None:
            out = out + (z @ self.V[str(H)].t()).view(B, NL, NE)
        return out


if not args.no_text and not MODEL.get("tok_embd"):
    raise SystemExit("the records have no token embeddings (prep.py --tok-embd): train with --no-text, or prep again")
d_in = (0 if args.no_hidden else len(HID_LAYERS) * N_EMBD) + (0 if args.no_text else N_EMBD)
model = Pre(d_in, cfg=PRE_CFG).to(dev)

if args.epochs > 0:
    assert TR is not None and PTR is not None
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    a_tr = np.array([a for a in range(len(TR["lens"])) if int(TR["lens"][a]) >= 32])
    lens_tr = TR["lens"].cpu().numpy()
    use_hmask = {H: args.horizon_mask and (H > 128) and int((lens_tr[a_tr] >= H).sum()) >= 32 for H in HS}
    if len(a_tr) and all(use_hmask[H] for H in HS):
        a_tr = a_tr[lens_tr[a_tr] >= min(HS)]
    a_va = np.array([a for a in range(len(VA["lens"])) if int(VA["lens"][a]) >= 32]) if VA is not None else np.zeros(0, dtype=np.int64)
    steps = max(1, args.epochs * ((len(a_tr) + 31) // 32))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    lw = T.RW if args.layer_weight == "runs" else torch.ones_like(T.RW)   # as train.py's --layer-weight
    best_val, best_ep, best_state = float("inf"), -1, None
    for ep in range(args.epochs):
        model.train()
        perm = np.random.permutation(a_tr); tl = 0.0
        for i in range(0, len(perm), 32):
            a = torch.from_numpy(perm[i:i + 32]).to(dev)
            z0 = torch.zeros_like(a)
            feat, x = pre_inputs(TR, PTR, a)
            rem = TR["lens"][a]
            loss = torch.zeros((), device=dev)
            for H in HS:
                tgt = T.target(TR, a, z0, H, args.target_decay)
                q = tgt / tgt.sum(-1, keepdim=True).clamp(min=1)
                ce = -((q * F.log_softmax(model(feat, x, H), -1)).sum(-1) * lw).sum(-1) / lw.sum()
                m = (rem >= H) if use_hmask[H] else torch.ones_like(rem, dtype=torch.bool)
                if m.any():
                    loss = loss + ce[m].mean()
            if not loss.requires_grad:
                sched.step()
                continue
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += float(loss.detach())
        tr_loss = tl / max(1, (len(perm) + 31) // 32)
        if not math.isfinite(tr_loss):
            sys.exit(f"epoch {ep}: the loss is not finite: an input carries inf or nan, nothing saved")
        if VA is not None and PVA is not None and len(a_va) > 0:
            model.eval()
            vl, vn = 0.0, 0
            with torch.no_grad():
                for i in range(0, len(a_va), 64):
                    a = torch.from_numpy(a_va[i:i + 64]).to(dev); z0 = torch.zeros_like(a)
                    feat, x = pre_inputs(VA, PVA, a)
                    rem = VA["lens"][a]
                    bl = 0.0
                    for H in HS:
                        tgt = T.target(VA, a, z0, H, args.target_decay)
                        q = tgt / tgt.sum(-1, keepdim=True).clamp(min=1)
                        ce = -((q * F.log_softmax(model(feat, x, H), -1)).sum(-1) * lw).sum(-1) / lw.sum()
                        m = (rem >= H) if use_hmask[H] else torch.ones_like(rem, dtype=torch.bool)
                        if m.any():
                            bl += float(ce[m].mean())
                    vl += bl; vn += 1
            vl /= max(1, vn)
            mark = ""
            if vl < best_val:
                best_val, best_ep = vl, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " *"
            print(f"epoch {ep}: train {tr_loss:.4f} | val {vl:.4f}{mark} ({time.time() - t0:.0f} s)", flush=True)
        else:
            print(f"epoch {ep}: loss {tr_loss:.4f} ({time.time() - t0:.0f} s)", flush=True)
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        print(f"restored best validation epoch {best_ep} (val loss {best_val:.4f})", flush=True)

if not args.no_eval:
    # held-out: the text set, the end-of-prompt set, the set the counts alone give, and their overlap
    end_cfg = T.resolve_arch_cfg(
        ck.get("arch", "v1"),
        mlp_width=ck.get("mlp_width", 512 if ck.get("arch", "v1") == "v1" else 768),
        route_dim=ck.get("route_dim", 0 if ck.get("arch", "v1") == "v1" else 64),
        dropout=0.0,
        overlap_pairs=ck.get("overlap_pairs"),
        route_maps=ck.get("route_maps"),
    )
    endm = T.Model(prior.view(NL, NE), cfg=end_cfg).to(dev); endm.load_state_dict(ck["state"]); endm.eval(); model.eval()
    bidx = {q: i for i, q in enumerate(ck["buckets"])}
    S = next(iter(SLOTS.values()))
    res = {}
    def add(k, v):
        res[k] = res.get(k, 0.0) + float(v)
    short = PTE["turn_len"]
    H_eval = 128 if 128 in HS else HS[0]
    with torch.no_grad():
        for H in (H_eval,):
            a_te = np.array([a for a in range(len(TE["lens"])) if int(TE["lens"][a]) >= H])
            for i in range(0, len(a_te), 64):
                a = torch.from_numpy(a_te[i:i + 64]).to(dev); z0 = torch.zeros_like(a)
                tgt = T.target(TE, a, z0, H)
                feat, x = pre_inputs(TE, PTE, a)
                pp = sum(F.softmax(model(feat, x, h), -1) for h in HS) * T.RW.view(1, NL, 1)   # times the layers that run each row
                end_feat, maps = T.features(TE, a, z0, prior, cfg=end_cfg)
                hid = T.hidden(TE, a, z0)
                b = torch.full_like(a, bidx[0])
                pe = sum(F.softmax(endm(end_feat, hid, b, h), -1) for h in ck["horizons"]) * T.RW.view(1, NL, 1)
                # shared slots, as the live cache: the S x L experts with the most expected uses
                def sset(p):
                    f = p.view(len(a), -1)
                    return torch.zeros_like(f, dtype=torch.bool).scatter_(-1, f.topk(S * NL, -1).indices, True).view_as(tgt)
                ms, me = sset(pp), sset(pe)
                mc = sset(maps[:, 0] + 1e-6 * prior.view(1, NL, NE))        # the live score at the answer's start (counts only)
                cp = T.take(PTE["ctx_pre"], a).float()
                mpre = sset(cp[:, 0] + 1e-6 * prior.view(1, NL, NE))         # the live score before the turn: what the cache has
                for j in range(len(a)):
                    grp = "short" if short[int(a[j])] <= 256 else "long"
                    for g in (grp, "all"):
                        add((g, "u"), tgt[j].sum()); add((g, "n"), 1)
                        add((g, "text"), tgt[j][ms[j]].sum()); add((g, "end"), tgt[j][me[j]].sum())
                        add((g, "live"), tgt[j][mc[j]].sum()); add((g, "before"), tgt[j][mpre[j]].sum())
                        add((g, "left_text"), (me[j] & ~ms[j]).sum()); add((g, "left_before"), (me[j] & ~mpre[j]).sum())
                        # the end set, from the text set, best gain first: how many swaps reach most of its hits
                        add((g, "overlap"), (me[j] & ms[j]).sum())
    inp = "+".join(x for x, off in (("counts", False), ("hidden", args.no_hidden), ("text", args.no_text)) if not off)
    print(f"=== the answer's first {H_eval} tokens, {S * NL} shared slots, held-out answers; start predictor {args.arch} from {inp}")
    for g in ("all", "short", "long"):
        if (g, "n") not in res:
            continue
        u, n = res[(g, "u")], res[(g, "n")]
        print(f"  {g:5s} ({int(n)} answers{', turn <= 256 tokens' if g == 'short' else ', turn > 256' if g == 'long' else ''}): "
              f"before the turn (the cache now) {100 * res[(g, 'before')] / u:.1f}%, live score at the start {100 * res[(g, 'live')] / u:.1f}%, "
              f"text start {100 * res[(g, 'text')] / u:.1f}%, end of prompt {100 * res[(g, 'end')] / u:.1f}%; "
              f"swaps left to reach the end-of-prompt set: from the cache {res[(g, 'left_before')] / n:.0f}, from the text set {res[(g, 'left_text')] / n:.0f}")
if args.save:
    torch.save({
        "state": model.state_dict(), "no_text": args.no_text, "no_hidden": args.no_hidden, "rank": args.rank,
        "horizons": HS, "n_embd": N_EMBD, "n_expert_used": K, "arch": PRE_CFG["arch"],
        "mlp_width": PRE_CFG["mlp_width"], "route_dim": PRE_CFG["route_dim"],
        "dual_basis": PRE_CFG["dual_basis"], "map_stats": PRE_CFG["map_stats"], "dyn_gate": PRE_CFG["dyn_gate"],
        "overlap_pairs": PRE_CFG["overlap_pairs"], "route_maps": PRE_CFG["route_maps"],
    }, args.save)
