"""Export a trained `looper` recurrent-depth adapter (`adapter-*.safetensors` + `.json`)
to a standalone GGUF v3 sidecar (`general.architecture = "recurrent-loop"`).

Architecture-parameterized: works identically for Qwen3.5-0.8B (24L, core 8..16),
Qwen3.5-9B (32L, core 12..20), or any other backbone/split supported by `looper`.
Zero external dependencies beyond `torch` + `safetensors`.

Usage:
    python tools/recurrent-loop/export_loop_gguf.py \
        --adapter /mnt/md0/looper-runs/qwen35-08b/rlvr_drgrpo_shared_gdn/adapter-best.safetensors \
        --out /mnt/md0/looper-runs/qwen35-08b/rlvr_drgrpo_shared_gdn/qwen35-0.8b-loop-shared-gdn.gguf \
        --base-name Qwen3.5-0.8B
"""
from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

# Map HuggingFace Qwen3.5 projection names -> canonical llama.cpp tensor stems
_PROJ_MAP = {
    "self_attn.q_proj":          "attn_q",
    "self_attn.k_proj":          "attn_k",
    "self_attn.v_proj":          "attn_v",
    "self_attn.o_proj":          "attn_output",
    "linear_attn.in_proj_qkv":   "attn_qkv",
    "linear_attn.in_proj_a":     "ssm_alpha",
    "linear_attn.in_proj_b":     "ssm_beta",
    "linear_attn.out_proj":      "ssm_out",
    "mlp.up_proj":               "ffn_up",
    "mlp.down_proj":             "ffn_down",
    "mlp.gate_proj":             "ffn_gate",
}

_LORA_RE = re.compile(r"^base\.model\.layers\.(\d+)\.([a-z_]+\.[a-z_]+)\.(lora_a|lora_b|pass_delta|rem_delta)$")


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class _GGUFWriter:
    def __init__(self) -> None:
        self.kvs: list[tuple[str, int, Any]] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_u32(self, k: str, v: int) -> None:
        self.kvs.append((k, GGUF_TYPE_UINT32, int(v)))

    def add_i32(self, k: str, v: int) -> None:
        self.kvs.append((k, GGUF_TYPE_INT32, int(v)))

    def add_f32(self, k: str, v: float) -> None:
        self.kvs.append((k, GGUF_TYPE_FLOAT32, float(v)))

    def add_bool(self, k: str, v: bool) -> None:
        self.kvs.append((k, GGUF_TYPE_BOOL, bool(v)))

    def add_str(self, k: str, v: str) -> None:
        self.kvs.append((k, GGUF_TYPE_STRING, str(v)))

    def add_tensor(self, name: str, t: torch.Tensor) -> None:
        arr = t.detach().cpu().contiguous().to(torch.float32)
        ggml_dims = tuple(reversed(arr.shape))
        self.tensors.append((name, ggml_dims, GGML_TYPE_F32, arr.numpy().tobytes()))

    def _encode_kv(self, k: str, vt: int, val: Any) -> bytes:
        buf = bytearray(_pack_str(k))
        buf += struct.pack("<I", vt)
        if vt == GGUF_TYPE_UINT32:
            buf += struct.pack("<I", val)
        elif vt == GGUF_TYPE_INT32:
            buf += struct.pack("<i", val)
        elif vt == GGUF_TYPE_FLOAT32:
            buf += struct.pack("<f", val)
        elif vt == GGUF_TYPE_BOOL:
            buf += struct.pack("<?", val)
        elif vt == GGUF_TYPE_STRING:
            buf += _pack_str(val)
        else:
            raise ValueError(vt)
        return bytes(buf)

    def write(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        hdr = bytearray(GGUF_MAGIC)
        hdr += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kvs))
        for k, vt, val in self.kvs:
            hdr += self._encode_kv(k, vt, val)
        offset = 0
        for name, dims, gtype, raw in self.tensors:
            hdr += _pack_str(name)
            hdr += struct.pack("<I", len(dims))
            for d in dims:
                hdr += struct.pack("<Q", int(d))
            hdr += struct.pack("<IQ", gtype, offset)
            offset += ((len(raw) + GGUF_ALIGN - 1) // GGUF_ALIGN) * GGUF_ALIGN
        pad_hdr = (GGUF_ALIGN - (len(hdr) % GGUF_ALIGN)) % GGUF_ALIGN
        hdr += b"\x00" * pad_hdr
        with open(out, "wb") as f:
            f.write(hdr)
            for _, _, _, raw in self.tensors:
                f.write(raw)
                pad = (GGUF_ALIGN - (len(raw) % GGUF_ALIGN)) % GGUF_ALIGN
                if pad:
                    f.write(b"\x00" * pad)
        return out


def export_loop_gguf(adapter_path: str | Path, out_path: str | Path, *, base_name: str = "Qwen3.5") -> dict:
    ap = Path(adapter_path)
    cfg_path = ap.with_suffix(".json")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Expected sidecar config JSON alongside safetensors: {cfg_path}")
    with open(cfg_path) as f:
        cfg = json.load(f)

    sd = load_file(str(ap))
    d_model = int(sd["entry.norm_s"].shape[0])
    core_start = int(cfg["core_start"])
    core_end = int(cfg["core_end"])
    t_max = int(cfg.get("t_max", 4))
    slots = max(1, t_max - 1)
    lora_rank = int(cfg.get("lora_rank", 4))
    coda_lora_rank = int(cfg["coda_lora_rank"]) if cfg.get("coda_lora_rank") is not None else lora_rank

    w = _GGUFWriter()
    w.add_str("general.architecture", "recurrent-loop")
    w.add_str("general.name", f"Recurrent-Depth Loop sidecar for {base_name}")
    w.add_u32("loop.version", 1)
    w.add_i32("loop.d_model", d_model)
    w.add_i32("loop.core_start", core_start)
    w.add_i32("loop.core_end", core_end)
    w.add_i32("loop.t_max", t_max)
    w.add_i32("loop.slots", slots)
    w.add_i32("loop.entry_rank", int(cfg.get("entry_rank", 64)))
    w.add_i32("loop.mixer_rank", int(cfg.get("mixer_rank", 64)))
    w.add_i32("loop.lora_rank", lora_rank)
    w.add_f32("loop.lora_alpha", float(cfg.get("lora_alpha", 2.0 * lora_rank)))
    w.add_i32("loop.coda_lora_rank", coda_lora_rank)
    w.add_i32("loop.coda_lora_layers", int(cfg.get("coda_lora_layers", 4)))
    w.add_bool("loop.use_rem", bool(cfg.get("use_rem", False)))
    w.add_bool("loop.momentum", bool(cfg.get("momentum", False)))
    w.add_bool("loop.has_halt_head", bool(cfg.get("halt_head", False)) and ("halt.fc1.weight" in sd))
    w.add_i32("loop.halt_hidden", int(cfg.get("halt_hidden", 64)))
    w.add_bool("loop.has_skip_gate", bool(cfg.get("skip_gate", False)) and ("skip.fc1.weight" in sd))
    w.add_i32("loop.skip_hidden", int(cfg.get("skip_hidden", 64)))
    w.add_bool("loop.shared_gdn", bool(cfg.get("shared_gdn", True)))

    n_lora_tensors = 0
    for k in sorted(sd.keys()):
        v = sd[k]
        m = _LORA_RE.match(k)
        if m:
            il, hf_proj, part = int(m.group(1)), m.group(2), m.group(3)
            if hf_proj not in _PROJ_MAP:
                raise KeyError(f"Unmapped LoRA projection '{hf_proj}' in key '{k}'")
            llama_proj = _PROJ_MAP[hf_proj]
            w.add_tensor(f"lora.{il}.{llama_proj}.{part}", v)
            n_lora_tensors += 1
        else:
            w.add_tensor(k, v)

    saved = w.write(out_path)
    return {
        "out": str(saved),
        "bytes": saved.stat().st_size,
        "n_tensors": len(w.tensors),
        "n_lora_tensors": n_lora_tensors,
        "d_model": d_model,
        "core": [core_start, core_end],
        "t_max": t_max,
        "shared_gdn": bool(cfg.get("shared_gdn", True)),
        "has_skip_gate": bool(cfg.get("skip_gate", False)),
        "has_halt_head": bool(cfg.get("halt_head", False)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-name", default="Qwen3.5-0.8B")
    a = ap.parse_args()
    print(json.dumps(export_loop_gguf(a.adapter, a.out, base_name=a.base_name), indent=2))


if __name__ == "__main__":
    main()
