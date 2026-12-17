#pragma once

#include "llama.h"

#include <cstdint>
#include <functional>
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

enum llama_pantheon_rw_temp_mode {
    LLAMA_PANTHEON_RW_TEMP_OFF      = 0,
    LLAMA_PANTHEON_RW_TEMP_WINDOW   = 1, // bump temp when >= rw_temp_min_rw rewinds occur within rw_temp_window fwd steps
    LLAMA_PANTHEON_RW_TEMP_STEP     = 2, // escalate per rewind: 0.1 -> 0.2 -> rw_temp_val (0.4 cap)
    LLAMA_PANTHEON_RW_TEMP_BURST    = 3, // bump temp for clamp(round(rw_temp_burst_frac * rw_len), 16, 128) tokens after each rewind
    LLAMA_PANTHEON_RW_TEMP_PANTHEON = 4, // domain-linked think-only heat: eff_max_rewinds==0 -> baseline heat, else 0.25/0.50/1.00*rw_temp_val stepwise; cools to cfg.temp after </think>
};

// Optional GGUF-baked recommended inference defaults (`pantheon.default.*`).
// Absent keys keep `has_* == false` so legacy sidecar GGUFs retain 100% backwards-compatible behavior.
struct llama_pantheon_defaults {
    bool                        has_effort                   = false;
    llama_pantheon_effort       effort                       = LLAMA_PANTHEON_EFFORT_MEDIUM;
    bool                        has_temp                     = false;
    float                       temp                         = 0.0f;
    bool                        has_rw_temp_mode             = false;
    llama_pantheon_rw_temp_mode rw_temp_mode                 = LLAMA_PANTHEON_RW_TEMP_OFF;
    bool                        has_rw_temp_val              = false;
    float                       rw_temp_val                  = 0.4f;
    bool                        has_rw_temp_window           = false;
    int32_t                     rw_temp_window               = 1024;
    bool                        has_rw_temp_min_rw           = false;
    int32_t                     rw_temp_min_rw               = 3;
    bool                        has_rw_temp_burst_frac       = false;
    float                       rw_temp_burst_frac           = 0.25f;
    bool                        has_rw_temp_cooloff_mult     = false;
    float                       rw_temp_cooloff_mult         = 0.0f;
    bool                        has_rw_temp_step_offset      = false;
    int32_t                     rw_temp_step_offset          = 0;
    bool                        has_norw_think_temp          = false;
    float                       norw_think_temp              = -1.0f;
    bool                        has_rw_temp_cool_after_think = false;
    bool                        rw_temp_cool_after_think     = false;
    bool                        has_code_struct_boundaries   = false;
    bool                        code_struct_boundaries       = false;
    bool                        has_code_splice              = false;
    bool                        code_splice                  = false;
    bool                        has_code_splice_only         = false;
    bool                        code_splice_only             = false;
    bool                        has_code_strict_guard        = false;
    bool                        code_strict_guard            = false;
    bool                        has_code_max_rewinds         = false;
    int32_t                     code_max_rewinds             = -1;
    bool                        has_code_rewind_alpha        = false;
    float                       code_rewind_alpha            = -1.0f;
    bool                        has_thanatos                 = false;
    bool                        thanatos                     = false;
    bool                        has_thanatos_kmer_len        = false;
    int32_t                     thanatos_kmer_len            = 16;
    bool                        has_thanatos_window          = false;
    int32_t                     thanatos_window              = 4096;
    bool                        has_thanatos_kmer_repeats    = false;
    int32_t                     thanatos_kmer_repeats        = 12;
    bool                        has_thanatos_min_span        = false;
    int32_t                     thanatos_min_span            = 48;
    bool                        has_thanatos_sat_ratio       = false;
    float                       thanatos_sat_ratio           = 0.30f;
    bool                        has_thanatos_max_escapes     = false;
    int32_t                     thanatos_max_escapes         = 3;
    bool                        has_thanatos_temp            = false;
    float                       thanatos_temp                = 0.8f;
    bool                        has_thanatos_temp_tokens     = false;
    int32_t                     thanatos_temp_tokens         = 100;
    bool                        has_thanatos_min_think_after_escape = false;
    int32_t                     thanatos_min_think_after_escape     = 48;
    bool                        has_thanatos_rollback_step   = false;
    int32_t                     thanatos_rollback_step       = 0;

    bool has_any() const {
        return has_effort || has_temp || has_rw_temp_mode || has_rw_temp_val ||
               has_rw_temp_window || has_rw_temp_min_rw || has_rw_temp_burst_frac ||
               has_rw_temp_cooloff_mult || has_rw_temp_step_offset || has_norw_think_temp ||
               has_rw_temp_cool_after_think || has_code_struct_boundaries || has_code_splice ||
               has_code_splice_only || has_code_strict_guard || has_code_max_rewinds ||
               has_code_rewind_alpha || has_thanatos || has_thanatos_kmer_len ||
               has_thanatos_window || has_thanatos_kmer_repeats || has_thanatos_min_span ||
               has_thanatos_sat_ratio || has_thanatos_max_escapes || has_thanatos_temp ||
               has_thanatos_temp_tokens || has_thanatos_min_think_after_escape ||
               has_thanatos_rollback_step;
    }
};

struct llama_pantheon_gen_config;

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
    const std::vector<std::string> & thanatos_phrases() const; // optional GGUF-baked Thanatos escape phrases
    const llama_pantheon_defaults  & defaults() const;         // optional GGUF-baked inference defaults (`pantheon.default.*`)
    void apply_defaults(llama_pantheon_gen_config & cfg) const;
    static const std::vector<std::string> & default_thanatos_phrases();
    static std::vector<std::string> resolve_thanatos_phrases(
            const llama_pantheon * pantheon,
            const std::vector<std::string> & cli_phrases,
            const std::string & legacy_phrase,
            const std::vector<std::string> & slot_overrides);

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

    // Override per-session strict_pre / onset firing thresholds (negative = keep GGUF/default).
    void set_thresholds(session & sess, float pre_thr, float onset_thr) const;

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

    // Tail k-mer / periodic doomloop detector (pure token-ID check, <5 us).
    struct doomloop_match {
        bool         detected       = false;
        int32_t      loop_start_idx = -1;
        int32_t      period         = 0;
        int32_t      repeats        = 0;
        float        unique_ratio   = 1.0f;
        const char * reason         = "";
    };
    static doomloop_match detect_tail_doomloop(
            const std::vector<llama_token> & gen_ids,
            int32_t floor_idx        = 0,
            int32_t kmer_len         = 16,
            int32_t window           = 4096,
            int32_t min_kmer_repeats = 12,
            int32_t min_span         = 48,
            float   sat_ratio        = 0.30f);

private:
    llama_pantheon();
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// End-to-end closed-loop generation driver (exact parity with Python `pantheon.engine`).
// Works both with `pantheon != nullptr` (Pantheon + Delphi) and `pantheon == nullptr` (apples-to-apples baseline).
struct llama_pantheon_gen_config {
    llama_pantheon_effort       effort               = LLAMA_PANTHEON_EFFORT_MEDIUM;
    int32_t                     max_new              = 4096;
    bool                        thinking             = true;
    float                       temp                 = 0.0f;
    float                       top_p                = 0.95f;
    int32_t                     top_k                = 20;
    float                       presence_penalty     = 0.0f;
    uint32_t                    seed                 = 42;
    llama_pantheon_rw_temp_mode rw_temp_mode             = LLAMA_PANTHEON_RW_TEMP_OFF;
    float                       rw_temp_val              = 0.4f;
    int32_t                     rw_temp_window           = 1024;
    int32_t                     rw_temp_min_rw           = 3;
    float                       rw_temp_burst_frac       = 0.25f;
    float                       rw_temp_cooloff_mult     = 0.0f;  // >0: cool back to cfg.temp after mult * max_rw_len emitted tokens since last rewind
    int32_t                     rw_temp_step_offset      = 0;     // shift step ladder (e.g. 1 => rw=1 stays 0.0, rw=2->0.1, rw=3->0.2, rw>=4->0.4)
    float                       norw_think_temp          = -1.0f; // <0 defaults to rw_temp_val for eff_max_rewinds==0 domains in PANTHEON mode
    bool                        rw_temp_cool_after_think = false;
    float                       delphi_veto_thr          = -1.0f;
    int32_t                     delphi_veto_max          = 2;
    int32_t                     delphi_veto_max_tok      = 4096;
    float                       delphi_veto_temp_bump    = 0.0f;
    std::string                 delphi_veto_text         = "\nDelphi demands I double-check my thinking.\n";
    bool                        code_struct_boundaries   = false; // Code-Aware Structural BoundaryStack v2 (zero mid-code checkpoints, atomic code blocks)
    bool                        code_splice              = false; // Deferred Code-Block Splice: arm on post-code detection, replace v1 with v2 if revised block follows
    bool                        code_splice_only         = false; // Suppress all pre-code rewinds on code domains (only allow deferred code_splice once a code block exists)
    bool                        code_strict_guard        = false; // Ignore benign "Wait, but how/what..." design questions and protect cp0 prompt from depth=2 wipes
    int32_t                     code_max_rewinds         = -1;    // >=0 overrides eff_max_rewinds==0 (artemis/hephaestus)
    float                       code_rewind_alpha        = -1.0f; // >=0 overrides GDN rewind alpha across code blocks (e.g. 1.0 = pure snap restore)
    float                       pre_thr                  = -1.0f; // >=0 overrides strict_pre trigger threshold (else GGUF/0.72 default)
    float                       onset_thr                = -1.0f; // >=0 overrides onset trigger threshold (else GGUF/0.65 default)
    // Thanatos tail k-mer doomloop catcher (hard truncate + escalating high-entropy steering phrases + high-temp burst, close </think> after max escapes)
    bool                        doom_catch               = false;
    int32_t                     doom_kmer_len            = 16;
    int32_t                     doom_window              = 4096;
    int32_t                     doom_kmer_repeats        = 12;
    int32_t                     doom_min_span            = 48;
    float                       doom_sat_ratio           = 0.30f;
    int32_t                     doom_max_escapes         = 3;
    float                       doom_temp                = 0.8f;
    int32_t                     doom_temp_tokens         = 100;
    int32_t                     doom_min_think_after_escape = 48; // suppress </think> & Delphi close for N tokens after an escape so small models rethink instead of panic-closing
    int32_t                     doom_rollback_step       = 0;     // optional: extra checkpoints to step back per escape strike (0 = onset/anti-stack only)
    std::string                 doom_phrase              = ""; // legacy single-phrase override (use thanatos_phrases / thanatos_phrase_slots)
    std::vector<std::string>    thanatos_phrases;              // CLI full-bank override (--thanatos-phrase repeated); empty => GGUF or built-in 3
    std::vector<std::string>    thanatos_phrase_slots;         // optional per-slot overrides [0..2] (--thanatos-phrase-1/2/3); empty string keeps baked-in default
    int32_t                     max_checkpoints          = 32;
    int32_t                     min_rewind_tokens    = 20;
    int32_t                     max_rewinds_per_unit = 2;
    int32_t                     cooldown_tokens      = 24;
    int32_t                     min_crystal_tokens   = 12;
    int32_t                     max_crystal_tokens   = 48;
    float                       default_gdn_alpha    = 0.85f;
    bool                        norm_preserve        = true;
    bool                        require_confirm      = true;
    bool                        require_substantive  = true;
    std::function<void(bool)> on_think_changed;
    std::function<void(int32_t &, bool &)> on_step_telemetry;
    std::function<void(int32_t &, bool &, float &, float &)> on_step_telemetry_full;
    // Optional streaming callback: `event == nullptr` for normal tokens (`in_think` indicates reasoning vs. answer),
    // or a lifecycle tag ("rewind", "code_splice", "thanatos_escape", "thanatos_close", "delphi_close", "thanatos_ans_stop").
    // Return false to abort generation early (e.g., client disconnected).
    std::function<bool(const std::string & piece, bool in_think, const char * event)> on_piece;
};

struct llama_pantheon_gen_result {
    std::vector<llama_token> tokens;
    std::string              text;
    std::string              finish_reason;
    std::string              top_domain;
    int32_t                  eff_min_think     = 0;
    int32_t                  eff_max_rewinds   = 0;
    int32_t                  n_temp_bump_steps = 0;
    int32_t                  n_rewinds        = 0;
    int32_t                  total_fwd_steps  = 0;
    int32_t                  peak_kv          = 0;
    int32_t                  sum_passes       = 0;
    int32_t                  n_t1_skips       = 0;
    bool                     closed_by_delphi  = false;
    bool                     closed_think      = false;
    float                    close_delphi_prob     = -1.0f;
    int32_t                  n_delphi_vetoes       = 0;
    std::vector<float>       delphi_veto_probs;
    int32_t                  n_mid_code_suppressed = 0;
    int32_t                  n_code_splices        = 0;
    float                    max_pre_prob          = 0.0f;
    float                    max_onset_prob        = 0.0f;
    int32_t                  n_pre_triggers        = 0;
    int32_t                  n_onset_triggers      = 0;
    int32_t                  n_doom_escapes             = 0;
    bool                     closed_by_doomloop         = false;
    bool                     stopped_by_thanatos_answer = false;
    std::vector<std::string> rewind_kinds;
    double                   elapsed_ms            = 0.0;
};

llama_pantheon_gen_result llama_pantheon_generate(
        llama_context * ctx,
        const llama_model * model,
        const llama_pantheon * pantheon,
        const std::vector<llama_token> & prompt_tokens,
        const llama_pantheon_gen_config & cfg);
