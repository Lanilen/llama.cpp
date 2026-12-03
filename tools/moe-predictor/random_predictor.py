#!/usr/bin/env python3
"""A predictor file with random weights for any model shape, to test the llama.cpp side (not to predict anything):
random_predictor.py [--v2] OUT.gguf N_LAYER N_EXPERT N_EMBD HIDDEN_LAYERS(comma-separated, or "start" for a start predictor) [LAYERS]
LAYERS: the model's layer of each of the file's N_LAYER, comma-separated (moe_predictor.layers), for a model whose every
layer isn't a MoE layer; without it the file is for a model of N_LAYER layers"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gguf-py"))   # this checkout's gguf-py
import gguf

argv = sys.argv[1:]
V2 = False
if argv and argv[0] == "--v2":
    V2 = True
    argv = argv[1:]

out, NL, NE, NEMB = argv[0], int(argv[1]), int(argv[2]), int(argv[3])
START = argv[4] == "start"
HL = [] if START else [int(x) for x in argv[4].split(",")]
LAYERS = [int(x) for x in argv[5].split(",")] if len(argv) > 5 else None
assert LAYERS is None or len(LAYERS) == NL, "LAYERS must name N_LAYER layers"
maps = ["live64", "ctx512", "context", "prev_answer", "prior"] if START else \
       ["live64", "ctx512", "context", "turn", "prev_answer", "answer", "answer32", "answer8", "prior"]
B, HS, F, R = ([0] if START else [0, 16, 32, 64, 128]), [128, 512], 64, 16
D, NF, NB = (NEMB if START else len(HL) * NEMB), len(maps), len(B)
NC = NF * (2 if V2 else 1)
ROUTE_MAPS = ([0, 2, 3] if START else [0, 3, 4, 7]) if V2 else []
OVERLAP_PAIRS = ([0, 1, 0, 2, 2, 3, 0, 3, 0, 4, 3, 4] if START else [3, 4, 3, 2, 0, 1, 5, 3, 7, 5, 7, 0, 0, 8, 3, 8]) if V2 else []
RC = 8 if V2 else 0
D_EXTRA = (3 * NF + len(OVERLAP_PAIRS) // 2 + len(ROUTE_MAPS) * RC) if V2 else 0

rng = np.random.default_rng(0)
f32 = lambda *s: rng.normal(0, 0.05, s).astype(np.float32)
w = gguf.GGUFWriter(out, "moe-predictor")
a = "moe_predictor."
w.add_uint32(a + "version", 2 if V2 else 1)
for k, v in (("n_layer", NL), ("n_expert", NE), ("n_expert_used", 4), ("n_embd", NEMB), ("every", 16)):
    w.add_uint32(a + k, v)
if START:
    w.add_string(a + "role", "start"); w.add_array(a + "hidden_slots", ["turn_embd_mean"]); w.add_float32(a + "turn_embd_scale", 100.0)
else:
    w.add_array(a + "hidden_layers", HL); w.add_array(a + "hidden_slots", ["last"])
if LAYERS is not None:
    w.add_array(a + "layers", LAYERS)
w.add_array(a + "maps", maps)
w.add_array(a + "buckets", B); w.add_array(a + "horizons", HS)
w.add_float32(a + "norm_eps", 1e-5); w.add_float32(a + "map_eps", 1e-4)
if V2:
    w.add_array(a + "basis", ["logp", "sqrtp"])
    w.add_uint32(a + "map_stats", 1)
    w.add_uint32(a + "dyn_gate", 1)
    w.add_array(a + "overlap_pairs", OVERLAP_PAIRS)
    w.add_array(a + "route_maps", ROUTE_MAPS)
prior = rng.random((NL, NE)).astype(np.float32); prior /= prior.sum(1, keepdims=True)
w.add_tensor("prior", prior)
w.add_tensor("norm.weight", np.ones(D, np.float32)); w.add_tensor("norm.bias", np.zeros(D, np.float32))
w.add_tensor("mlp.0.weight", f32(F, D + NB + D_EXTRA)); w.add_tensor("mlp.0.bias", f32(F))
w.add_tensor("mlp.2.weight", f32(R, F)); w.add_tensor("mlp.2.bias", f32(R))
if V2:
    w.add_tensor("route.weight", f32(RC, NL * NE))
for H in HS:
    wh = np.zeros((NL, NC, NB), np.float32); wh[:, 0, :] = 1.0   # mostly the live map ([NB, NC, NL] in ggml order)
    w.add_tensor(f"head.{H}.w", wh + f32(NL, NC, NB))
    if V2:
        w.add_tensor(f"head.{H}.dw.weight", f32(NL * NC, R))
        w.add_tensor(f"head.{H}.dw.bias", f32(NL * NC))
    w.add_tensor(f"head.{H}.bias", np.log(prior + 1e-4))
    w.add_tensor(f"head.{H}.v", f32(NL * NE, R))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f"wrote {out} (v{2 if V2 else 1})")
