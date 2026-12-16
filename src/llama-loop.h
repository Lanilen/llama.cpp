#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_model;

// Recurrent-Depth Loop sidecar (`general.architecture = "recurrent-loop"`).
//
// Parameterized entirely by GGUF metadata (works identically for Qwen3.5-0.8B [24L: 8..16],
// Qwen3.5-9B [32L: 12..20], or any other backbone/split trained by `looper`):
//   - Pass 0: stock prelude [0, core_start) -> `anchor`, stock core [core_start, core_end) -> `m0`.
//   - Optional SkipGateHead(m0, anchor): if sigmoid >= skip_thr (separate think / answer thresholds),
//     skip passes 1..T-1 and route m0 directly to coda with `coda_lora = true`.
//   - Passes p = 1..T-1 (`pi = min(p - 1, slots - 1)`, `ri = min(max(T - 1 - p, 0), slots - 1)`):
//       WorkspaceEntry(m_prev, anchor, pi, ri) -> per-layer Mixer(k, x, m_prev, pi, ri) +
//       PassLoRA(il, proj, pi, ri) across [core_start, core_end).
//   - Optional HaltingHead(m_p, m_{p-1}, pi): early-exit when sigmoid >= halt_thr.
//   - Optional LoopCD readout nudge: h = m_last + omega * (m_last - m_ref), RMS-matched to m_last.
//   - Coda [core_end, n_layer) with static CodaLoRA on [core_end, core_end + coda_lora_layers).
//   - Single Committed GDN State (`shared_gdn = true`): commit only the winning pass's core GDN state.

enum llama_loop_phase {
    LLAMA_LOOP_PHASE_FULL           = 0, // stock untouched full pass
    LLAMA_LOOP_PHASE_PRELUDE_AND_P0 = 1, // layers [0, core_end) producing anchor & m0
    LLAMA_LOOP_PHASE_CORE_PASS      = 2, // layers [core_start, core_end) for pass p >= 1
    LLAMA_LOOP_PHASE_CODA           = 3, // layers [core_end, n_layer) + norm + lm_head
};

struct llama_loop_config {
    int32_t T               = -1;    // < 0 -> use sidecar's t_max
    float   halt_thr        = 0.92f; // <= 0 -> disable early exit
    float   skip_thr_think  = 0.95f; // <= 0 -> disable SkipGate inside <think> (9B state-guarded: ~0.99)
    float   skip_thr_answer = 0.95f; // <= 0 -> disable SkipGate outside <think> (9B state-guarded: ~0.85)
    float   omega           = 0.0f;  // LoopCD readout nudge inside <think>
};

struct llama_loop_exec_state {
    llama_loop_phase phase   = LLAMA_LOOP_PHASE_FULL;
    int32_t          pi      = -1;    // -1 -> no PassLoRA; 0..slots-1 -> pass p = pi + 1
    int32_t          ri      = 0;     // remaining-pass slot (used only when use_rem == true)
    bool             coda_on = false; // true -> apply CodaLoRA on [core_end, core_end + coda_lora_layers)
    ggml_tensor *    anchor  = nullptr;
    ggml_tensor *    m_prev  = nullptr;
};

struct llama_loop_halt_out {
    float prob      = 0.0f;
    float step_norm = 0.0f;
};

class llama_loop {
public:
    static std::unique_ptr<llama_loop> load(const std::string & path);
    ~llama_loop();

    int32_t d_model()          const;
    int32_t core_start()       const;
    int32_t core_end()         const;
    int32_t t_max()            const;
    int32_t slots()            const;
    int32_t entry_rank()       const;
    int32_t mixer_rank()       const;
    int32_t lora_rank()        const;
    float   lora_alpha()       const;
    int32_t coda_lora_rank()   const;
    int32_t coda_lora_layers() const;
    bool    use_rem()          const;
    bool    has_momentum()     const;
    bool    has_halt_head()    const;
    bool    has_skip_gate()    const;
    bool    shared_gdn()       const;
    size_t  n_lora_entries()   const;

    // Optional GGUF-baked recommended inference defaults (`loop.default.*`; fall back to built-in values on older GGUFs).
    int32_t default_passes()          const;
    float   default_halt_thr()        const;
    float   default_skip_thr_think()  const;
    float   default_skip_thr_answer() const;
    float   default_omega()           const;

    // Upload sidecar weights to the target backend and build fast tensor-name LoRA lookup
    // (when `model != nullptr`, automatically adapts unfused attn_qkv / ssm_beta / ssm_alpha
    // LoRAs to fused wqkv_z / ssm_beta_alpha_cat tensors when present on `model`).
    bool attach_model(const llama_model * model = nullptr, ggml_backend_t backend = nullptr);

    // ---- Exact CPU evaluators (zero GPU sync overhead for B=1 control flow & unit tests) ----

    // Pass-0 T=1 skip probability sigmoid(SkipGateHead(m0, anchor)).
    float eval_skip_gate(const float * m0, const float * anchor) const;

    // Pass p >= 1 early-exit probability and relative step norm.
    llama_loop_halt_out eval_halt_head(const float * m_p, const float * m_prev, int32_t pi) const;

    // WorkspaceEntry(m_prev, anchor, pi, ri) -> out[d_model].
    void eval_workspace_entry(const float * m_prev, const float * anchor, int32_t pi, int32_t ri, float * out) const;

    // Mixer[k](x, m_prev, pi, ri) -> out[d_model], k = il - core_start.
    void eval_mixer(int32_t k, const float * x, const float * m_prev, int32_t pi, int32_t ri, float * out) const;

    // LoopCD readout nudge: h = m_last + omega * (m_last - m_ref), RMS-matched to m_last.
    static void eval_loopcd(const float * m_last, const float * m_ref, int32_t d, float omega, float * out);

    // Evaluate a single core PassLoRA (`pi >= 0`) or coda CodaLoRA (`coda = true`) delta on CPU.
    // Returns false if no LoRA is registered for `(il, proj)`.
    bool eval_lora_delta(
            int32_t il,
            const std::string & proj,
            const float * x,
            int32_t pi,
            int32_t ri,
            bool coda,
            std::vector<float> & out_delta) const;

    // ---- GGML graph builders (run natively on CUDA / ROCm / Vulkan / Metal / CPU) ----

    // Build WorkspaceEntry(m_prev, anchor, pi, ri) in `ctx0`.
    ggml_tensor * build_workspace_entry(
            ggml_context * ctx0,
            ggml_tensor * m_prev,
            ggml_tensor * anchor,
            int32_t pi,
            int32_t ri) const;

    // Build Mixer[k](x, m_prev, pi, ri) in `ctx0` (k = il - core_start).
    ggml_tensor * build_mixer(
            ggml_context * ctx0,
            int32_t k,
            ggml_tensor * x,
            ggml_tensor * m_prev,
            int32_t pi,
            int32_t ri) const;

    // Apply active PassLoRA or CodaLoRA delta for base weight tensor `w` onto `res = w @ cur`.
    // Returns `res` unchanged if no loop LoRA targets `w` in the current `state`.
    ggml_tensor * build_lora_delta(
            ggml_context * ctx0,
            ggml_tensor * w,
            ggml_tensor * cur,
            ggml_tensor * res,
            const llama_loop_exec_state & state) const;

private:
    llama_loop();
    struct impl;
    std::unique_ptr<impl> pimpl;
};
