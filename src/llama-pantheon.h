#pragma once

#include "llama.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Pantheon + Delphi metacognitive sidecar for closed-loop reasoning supervision.
//
// Loaded from a standalone GGUF v3 sidecar (`general.architecture = "pantheon"`, exported by
// `pantheon.export_gguf`), running on CPU in < 0.15 ms/token with zero base-model weight changes.
// Works across CUDA, ROCm, Vulkan, Metal, and CPU on both pure-KV and hybrid KV+GDN models:
//   - Reads `anchor` (`l_out[anchor_layer]` via `llama_get_embeddings_layer_inp(ctx, anchor_layer + 1)`)
//     and `h_t` (`l_out[monitor_layer]` via `llama_get_embeddings_layer_inp(ctx, monitor_layer + 1)`).
//   - Optional 4 * N_linear recurrent/GDN dynamics features via `llama_recr_state_features()`.
//   - 2-stage backtrack supervision (`strict_pre` + `onset` Olympus/Dodekatheon MoE + learned rewind depth)
//     with KV truncation + norm-preserved per-head GDN matrix carry-over (`GDNHeadGates`).
//   - Continuous thinking-effort knob (`Delphi` convergence oracle with data-driven per-domain `p10` floors).

enum llama_pantheon_effort {
    LLAMA_PANTHEON_EFFORT_OFF    = 0,
    LLAMA_PANTHEON_EFFORT_LOW    = 1,
    LLAMA_PANTHEON_EFFORT_MEDIUM = 2,
    LLAMA_PANTHEON_EFFORT_HIGH   = 3,
};

struct llama_pantheon_step_scalars {
    int32_t tokens_since_t0 = 0;
    float   entropy         = 0.0f;
    float   top1_prob       = 0.0f;
    float   margin          = 0.0f;
    float   halt_prob       = 0.0f;
    float   step_norm       = 0.0f;
};

struct llama_pantheon_eval_out {
    float   pre_prob       = 0.0f;
    int32_t pre_depth      = 0;
    float   onset_prob     = 0.0f;
    float   delphi_prob    = 0.0f;
    bool    pre_triggered  = false;
    bool    onset_triggered = false;
    bool    delphi_triggered = false;
};

class llama_pantheon {
public:
    static std::unique_ptr<llama_pantheon> load(const std::string & path);
    ~llama_pantheon();

    int32_t d_model()         const;
    int32_t gdn_dim()         const;
    int32_t scalar_dim()      const;
    int32_t anchor_layer()    const;
    int32_t monitor_layer()   const;
    int32_t min_unit_tokens() const;
    bool    has_trained_depth() const;
    bool    has_onset()       const;
    bool    has_delphi()      const;
    bool    has_gdn_gates()   const;

    const std::vector<std::string> & experts() const;
    const std::vector<int32_t>     & domain_p10() const;
    const std::vector<int32_t>     & domain_max_rewinds() const;
    const std::vector<float>       & gdn_alphas() const; // sigmoid(alpha_logits), flat [n_linear * n_heads]

    // Configure hidden-state layer taps on a llama_context (`anchor_layer + 1` and `monitor_layer + 1`).
    void attach_taps(llama_context * ctx) const;

    // Stateful online session for one generation sequence.
    struct session {
        std::unique_ptr<struct session_impl> impl;
        session();
        ~session();
        session(session &&) noexcept;
        session & operator=(session &&) noexcept;
    };

    session new_session(llama_pantheon_effort effort = LLAMA_PANTHEON_EFFORT_MEDIUM) const;

    // Reset session with prompt anchor (`d_model` floats) and compute top-k domain routing + Delphi floor.
    void reset_session(session & sess, const float * prompt_anchor) const;

    // Clear transient GRU & streak state after a rewind (preserves prompt routing & Delphi floor).
    void on_rewind(session & sess) const;

    // Query prompt routing weights, effective min_think floor, and max_rewinds for this session.
    const std::vector<float> & route_weights(const session & sess) const;
    int32_t top_domain_idx(const session & sess) const;
    int32_t eff_min_think_tokens(const session & sess) const;
    int32_t eff_max_rewinds(const session & sess) const;

    // Step `strict_pre`, optional `onset`, and optional `Delphi` supervisors on one token.
    // `h_t`, `h_t0`: `[d_model]` floats; `gdn_feat`: `[gdn_dim]` floats or nullptr if `gdn_dim == 0`.
    llama_pantheon_eval_out step(
            session & sess,
            const float * h_t,
            const float * h_t0,
            const float * gdn_feat,
            const llama_pantheon_step_scalars & sc,
            bool in_think = true) const;

    // Pure host math helper for unit tests: norm-preserved per-head blend of two `[n_heads, head_elems]` matrices.
    static void blend_gdn_norm_preserved(
            const float * s_t0,
            const float * s_t2,
            const float * head_alphas,
            int32_t n_heads,
            int32_t head_elems,
            float default_alpha,
            bool norm_preserve,
            float * out);

    // Lexical helpers matching Python `pantheon.boundaries`.
    static bool detect_strict_contradiction(const std::string & text);
    static bool detect_lexical_backtrack(const std::string & text);
    static bool has_substantive_realization(const std::string & text, int min_content_tokens = 4);
    static const char * classify_boundary(const std::string & prev_tail, const std::string & new_piece);

private:
    llama_pantheon();
    struct impl;
    std::unique_ptr<impl> pimpl;
};
