# Pantheon + Delphi Metacognitive Sidecar

Branch: `pantheon` (branched off `polaris`, zero changes to model graph builders or `llama-context.cpp`).

## Overview

Pantheon is a tiny (`~2.8M` stored / `~1.0M` active parameters, `< 0.15 ms/token` on CPU) sidecar loaded from a
standalone GGUF v3 file (`general.architecture = "pantheon"`). It provides:

1. **2-stage backtrack supervision (`strict_pre` + `onset`):** Always-on generalist GRU stem (`Olympus`) plus
   prompt-routed residual domain specialists (`Dodekatheon`, `top_k = 2`) with learned rewind depth (`head_depth`).
2. **Continuous thinking-effort oracle (`Delphi`):** Pre-`</think>` convergence detector with data-driven per-domain
   `p10` minimum think floors routed from the prompt anchor (`--pantheon-effort low|medium|high|off`).
3. **Backend-agnostic KV + GDN rewind-with-context (`llama_recr_*` API in `include/llama.h`):** Truncates attention KV
   back to thought boundary `t0`, hard-restores conv state `r_l` to `t0`, and transplants a Frobenius-norm-preserved
   per-head gated blend `(1 - alpha) * S(t0) + alpha * S(t2)` using `GDNHeadGates` across CUDA, ROCm, Vulkan, Metal,
   and CPU.

## Exporting a Bundle to GGUF

```bash
python -m pantheon.export_gguf \
    --bundle /path/to/bundle_shared_gdn_v2 \
    --out qwen35-0.8b-pantheon-v2.gguf \
    --anchor-layer 7 --monitor-layer 15
```

For `Qwen3.5-9B` (32 layers), pass `--anchor-layer 10 --monitor-layer 21` (or the trained bundle's prelude/core ends).

## Building & Testing

```bash
cmake -B build-vk -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON \
    -DVulkan_GLSLC_EXECUTABLE=$HOME/miniconda3/envs/localcoder/bin/glslc
cmake --build build-vk --target test-pantheon -j 6
./build-vk/bin/test-pantheon --gguf /path/to/qwen35-0.8b-pantheon-v2.gguf
```
