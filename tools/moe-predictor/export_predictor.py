#!/usr/bin/env python3
"""Write a trained predictor (train.py --save) as a predictor file for llama.cpp (--moe-cache-predictor), and test
vectors for llama-moe-predictor-check.

  MOE_PRED_WORK=work python export_predictor.py pred.pt pred.gguf [--vectors pred.vec] [--name NAME]

Supports both moe_predictor.version 1 (v1 checkpoints) and version 2 (v2 checkpoints with dual basis, map stats,
cross-expert routing encoder, and input-conditioned dynamic map gating).
"""
import argparse, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gguf-py"))   # this checkout's gguf-py
import gguf

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("out")
ap.add_argument("--vectors", default="", help="also write test vectors from the held-out traces to this file")
ap.add_argument("--n-vectors", type=int, default=24)
ap.add_argument("--every", type=int, default=0, help="prediction cadence (tokens) written to GGUF (0 = checkpoint default, 16)")
ap.add_argument("--name", default="expert predictor", help="general.name of the file")
args = ap.parse_args()

ck = torch.load(args.checkpoint, map_location="cpu")
if ck.get("no_hidden"):
    raise SystemExit("a predictor trained with --no-hidden has no exported form (the GGUF format reads hidden rows)")
arch = ck.get("arch", "v1")
version = 2 if arch == "v2" else 1
N_EMBD, KU = ck["n_embd"], ck["n_expert_used"]
st = {k: v.float().cpu().numpy() for k, v in ck["state"].items()}
NL, NE = ck["prior"].shape
B, HS, R = ck["buckets"], ck["horizons"], ck["rank"]
maps, slots, layers = ck["maps"], ck["slots"], ck["hid_layers"]
dual_basis = bool(ck.get("dual_basis", False))
map_stats = bool(ck.get("map_stats", False))
dyn_gate = bool(ck.get("dyn_gate", False))
overlap_pairs = [int(x) for pair in ck.get("overlap_pairs", []) for x in pair]
route_maps = [int(x) for x in ck.get("route_maps", [])] if ck.get("route_dim", 0) > 0 else []

w = gguf.GGUFWriter(args.out, "moe-predictor")
w.add_name(args.name)
a = "moe_predictor."
w.add_uint32(a + "version", version)
w.add_uint32(a + "n_layer", NL); w.add_uint32(a + "n_expert", NE); w.add_uint32(a + "n_expert_used", KU)
w.add_uint32(a + "n_embd", N_EMBD)
w.add_array(a + "hidden_layers", [int(x) for x in layers])
# the model's layer of each MoE layer, where they aren't simply all of the model's layers (GLM-5.3: 3-44 of 45), and
# always for a looped model: its file's layers are the physical ones, fewer than the model's cache slots
ML = ck.get("moe_layers")
if ML and ([int(x) for x in ML] != list(range(NL)) or ck.get("looped")):
    w.add_array(a + "layers", [int(x) for x in ML])
w.add_array(a + "hidden_slots", list(slots))
w.add_array(a + "maps", list(maps))
w.add_array(a + "buckets", [int(x) for x in B])
w.add_array(a + "horizons", [int(x) for x in HS])
w.add_uint32(a + "every", int(args.every or ck.get("every", 16)))
w.add_float32(a + "norm_eps", 1e-5)
w.add_float32(a + "map_eps", 1e-4)
if version >= 2:
    w.add_array(a + "basis", ["logp", "sqrtp"] if dual_basis else ["logp"])
    w.add_uint32(a + "map_stats", 1 if map_stats else 0)
    w.add_uint32(a + "dyn_gate", 1 if dyn_gate else 0)
    if overlap_pairs:
        w.add_array(a + "overlap_pairs", overlap_pairs)
    if route_maps:
        w.add_array(a + "route_maps", route_maps)

f32 = lambda x: np.ascontiguousarray(x, dtype=np.float32)
w.add_tensor("prior", f32(ck["prior"].numpy()))                      # (NL, NE) -> ggml [NE, NL]
w.add_tensor("norm.weight", f32(st["norm.weight"]))
w.add_tensor("norm.bias", f32(st["norm.bias"]))
w.add_tensor("mlp.0.weight", f32(st["mlp.0.weight"]))                # (F, D_in) -> [D_in, F]
w.add_tensor("mlp.0.bias", f32(st["mlp.0.bias"]))
w.add_tensor("mlp.2.weight", f32(st["mlp.2.weight"]))                # (R, F) -> [F, R]
w.add_tensor("mlp.2.bias", f32(st["mlp.2.bias"]))
if route_maps:
    w.add_tensor("route.weight", f32(st["route_u.weight"]))          # (R_c, NL*NE) -> [NL*NE, R_c]
for H in HS:
    w.add_tensor(f"head.{H}.w", f32(st[f"w.{H}"].transpose(1, 0, 2)))   # (NC, NL, nb) -> (NL, NC, nb) -> [nb, NC, NL]
    if dyn_gate:
        w.add_tensor(f"head.{H}.dw.weight", f32(st[f"dw.{H}.weight"]))  # (NL*NC, R) -> [R, NC*NL]
        w.add_tensor(f"head.{H}.dw.bias", f32(st[f"dw.{H}.bias"]))      # (NL*NC,) -> [NC*NL]
    w.add_tensor(f"head.{H}.bias", f32(st[f"bias.{H}"].reshape(NL, NE)))
    w.add_tensor(f"head.{H}.v", f32(st[f"V.{H}"]))                    # (NL*NE, R) -> [R, NL*NE]
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f"wrote {args.out}: v{version}, {os.path.getsize(args.out) / 2**20:.1f} MiB, {len(maps)} maps, horizons {HS}, buckets {B}")

if args.vectors:
    # held-out answers at a few positions: the raw count maps as the cache keeps them, the newest hidden row, the
    # answer position, and the torch model's predictions (softmax per layer) for each horizon
    sys.argv = [sys.argv[0], "--hid-last-only", "--arch", arch, "--rank", str(R),
                "--horizons", ",".join(map(str, HS)), "--probes", ",".join(map(str, B))]
    import train as T
    from common import split, names
    _, te = split(names())
    D = T.load(te[:4])
    prior = ck["prior"].to(T.dev).view(-1)
    cfg = T.resolve_arch_cfg(
        arch,
        mlp_width=ck.get("mlp_width", 512 if arch == "v1" else 768),
        route_dim=ck.get("route_dim", 0 if arch == "v1" else 64),
        dropout=0.0,
        overlap_pairs=ck.get("overlap_pairs"),
        route_maps=ck.get("route_maps"),
    )
    model = T.Model(prior.view(NL, NE), cfg=cfg).to(T.dev)
    model.load_state_dict(ck["state"]); model.eval()
    bidx = {p: i for i, p in enumerate(B)}
    rng = np.random.default_rng(0)
    lens = D["lens"].cpu().numpy()
    picks = []
    while len(picks) < args.n_vectors:
        a_i = int(rng.integers(len(lens)))
        t = int(rng.choice([p for p in [0, 5, 16, 37, 64, 100, 128, 300] if p < lens[a_i]]))
        picks.append((a_i, t))
    with open(args.vectors, "wb") as f:
        # header: n, n_layer, n_expert, n_maps, n_embd, hidden layers, reads the turn embedding, horizons
        np.array([len(picks), NL, NE, len(maps), N_EMBD, len(layers), 0, len(HS)], np.int32).tofile(f)
        with torch.no_grad():
            for a_i, t in picks:
                aa = torch.tensor([a_i], device=T.dev); tt = torch.tensor([t], device=T.dev)
                feat, raw = T.features(D, aa, tt, prior, cfg=cfg)
                hid = T.hidden(D, aa, tt)
                b = torch.tensor([bidx[min(B, key=lambda x: abs(x - t))]], device=T.dev)
                np.array([t], np.int32).tofile(f)
                f32(raw[0].cpu().numpy()).tofile(f)                    # [NF, NL, NE]
                f32(hid[0, 0].cpu().numpy()).tofile(f)                 # [hidden layers, n_embd]
                for H in HS:
                    f32(torch.softmax(model(feat, hid, b, H)[0], -1).cpu().numpy()).tofile(f)   # [NL, NE]
    print(f"wrote {len(picks)} test vectors to {args.vectors}")
