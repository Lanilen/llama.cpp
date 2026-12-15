# Recurrent-Depth Loop Integration (`recurrent-loop`)

Native `llama.cpp` support for Recurrent-Depth Loop sidecars (`general.architecture = "recurrent-loop"`) trained by `looper`.

This branch is intentionally separated from the `pantheon` branch so `recurrent-loop` can be reviewed, modified, and validated independently for both `Qwen3.5-0.8B` (`24L`, core `[8, 16)`) and `Qwen3.5-9B` (`32L`, core `[12, 20)`).

## Architecture Overview

Every hyperparameter (`d_model`, `core_start`, `core_end`, `t_max`, `slots`, `entry_rank`, `mixer_rank`, `lora_rank`, `lora_alpha`, `coda_lora_rank`, `coda_lora_layers`, `shared_gdn`, `has_skip_gate`, `has_halt_head`) is read directly from GGUF metadata — zero hardcoded `0.8B` or `9B` constants.

Per-token recurrent execution flow (split-phase in `src/models/qwen35.cpp`):

1. **Pass 0 (`LLAMA_LOOP_PHASE_PRELUDE_AND_P0`):**
   Runs frozen layers `[0, core_end)` (`pi = -1`, `coda_on = false`), exposing `anchor = t_layer_inp[core_start]` and `m0 = t_embd`.
2. **Pass-0 SkipGate (`llama_loop::eval_skip_gate`):**
   If `has_skip_gate` and `sigmoid(SkipGateHead(m0, anchor)) >= skip_thr` (using separate `--loop-skip-thr-think` and `--loop-skip-thr-answer` thresholds, supporting both `0.8B` and state-guarded `9B` checkpoints), skip passes `1..T-1` and route `m0` directly to coda with `coda_on = true`.
3. **Recurrent Core Passes `p = 1..T-1` (`LLAMA_LOOP_PHASE_CORE_PASS`):**
   - `WorkspaceEntry(m_prev, anchor, pi, ri)` (RMS-matched state injection + low-rank delta).
   - Per-layer `Mixer[k](x, m_prev, pi, ri)` before each core layer `il in [core_start, core_end)`.
   - Per-pass `PassLoRA` deltas applied automatically inside `llm_graph_context::build_lora_mm` (automatically adapting unfused `attn_qkv` / `ssm_beta` / `ssm_alpha` LoRAs to fused `wqkv_z` / `ssm_beta_alpha_cat` Qwen3.5 GGUFs).
   - Optional `HaltingHead(m_p, m_{p-1}, pi)` early exit when `prob >= --loop-halt-thr`.
4. **Optional LoopCD Readout Nudge (`llama_loop::eval_loopcd`):**
   RMS-matched extrapolation `h = m_last + omega * (m_last - m_ref)`.
5. **Coda (`LLAMA_LOOP_PHASE_CODA`):**
   Runs layers `[core_end, n_layer)` with static `CodaLoRA` on `[core_end, core_end + coda_lora_layers)` followed by final RMSNorm and LM head.
6. **Zero overhead when disabled:**
   When `loop == nullptr` (or `phase == LLAMA_LOOP_PHASE_FULL`), `qwen35.cpp` executes the stock untouched graph.

## Exporting a `looper` Adapter to GGUF

```bash
python tools/recurrent-loop/export_loop_gguf.py \
    --adapter /path/to/adapter-best.safetensors \
    --out /path/to/qwen35-loop.gguf
```

## CLI Flags (`common/arg.cpp`)

| Flag | Default | Description |
| --- | --- | --- |
| `--loop-adapter FNAME` | `""` | Path to recurrent-loop GGUF sidecar |
| `--loop-passes N` | `-1` | Max recurrent passes `T` (`< 0` uses sidecar `t_max`) |
| `--loop-halt-thr F` | `0.92` | `HaltingHead` early-exit threshold (`<= 0` disables) |
| `--loop-skip-thr-think F` | `0.95` | `SkipGateHead` threshold inside `<think>` (e.g. `0.99` for 9B state-guarded) |
| `--loop-skip-thr-answer F` | `0.95` | `SkipGateHead` threshold outside `<think>` (e.g. `0.85` for 9B state-guarded) |
| `--loop-omega F` | `0.00` | LoopCD readout nudge inside `<think>` |

## Notes for 9B Review

- **Separate think / answer SkipGate thresholds** are first-class (`llama_loop_config::skip_thr_think`, `skip_thr_answer`, and CLI flags) so state-guarded `SkipGateHead` checkpoints work without code edits.
- **`use_rem` / `momentum`:** CPU evaluators support `use_rem = true` directly; if 9B enables `use_rem` or learned `momentum` in GPU graphs, `attach_model` can be extended to pre-bake `(pi, ri)` tables and add `mom_base + mom_pass[pi]` before `build_workspace_entry`.
- **Single Committed GDN State (`shared_gdn = true`):** Pass `0` and passes `1..T-1` each read the pre-token core GDN/KV state and commit only the winning pass's state before advancing to the next token.
