#include "llama-pantheon.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

static void test_gdn_norm_preserved_blend() {
    const int32_t n_heads = 2;
    const int32_t elems   = 4;
    const float s0[8]     = { 3.0f, 4.0f, 0.0f, 0.0f,  1.0f, 2.0f, 2.0f, 0.0f }; // head norms: 5.0, 3.0
    const float s2[8]     = { 0.0f, 0.0f, 6.0f, 8.0f, -2.0f, 0.0f, 0.0f, 0.0f };
    const float alphas[2] = { 0.0f, 0.85f };
    float out[8]          = {};

    llama_pantheon::blend_gdn_norm_preserved(s0, s2, alphas, n_heads, elems, 0.5f, true, out);

    // Head 0 (alpha=0): exact copy of s0
    for (int i = 0; i < 4; ++i) {
        CHECK(std::fabs(out[i] - s0[i]) < 1e-6f);
    }
    // Head 1 (alpha=0.85): Frobenius norm strictly preserved to norm(s0[4..7]) == 3.0
    double sq = 0.0;
    for (int i = 4; i < 8; ++i) {
        sq += (double) out[i] * (double) out[i];
    }
    CHECK(std::fabs(std::sqrt(sq) - 3.0) < 1e-5);
    std::printf("  [PASS] test_gdn_norm_preserved_blend\n");
}

static void test_lexical_helpers() {
    CHECK(llama_pantheon::detect_strict_contradiction("Wait, no, that gives 12 instead of 7."));
    CHECK(!llama_pantheon::detect_strict_contradiction("Let me double-check the arithmetic."));
    CHECK(llama_pantheon::detect_lexical_backtrack("Let me double-check the arithmetic."));
    CHECK(llama_pantheon::has_substantive_realization("Wait, no, x = 12 + 5 * 3 gives 27."));
    CHECK(!llama_pantheon::has_substantive_realization("Wait, hold on, let me think carefully again."));
    CHECK(std::strcmp(llama_pantheon::classify_boundary("foo\n", "\n"), "paragraph") == 0);
    CHECK(std::strcmp(llama_pantheon::classify_boundary("foo", "\n"), "newline") == 0);
    CHECK(std::strcmp(llama_pantheon::classify_boundary("end.", " "), "sentence") == 0);
    std::printf("  [PASS] test_lexical_helpers\n");
}

static void test_doomloop_detector() {
    // 1. Clean non-repeating reasoning stream: zero false positives
    {
        std::vector<llama_token> toks;
        for (int i = 0; i < 400; ++i) {
            toks.push_back((llama_token) (1000 + i));
        }
        auto m = llama_pantheon::detect_tail_doomloop(toks, 0);
        CHECK(!m.detected);
    }
    // 2. Short periodic tail loop (P=8 repeated 6 times = 48 tokens)
    {
        std::vector<llama_token> toks;
        for (int i = 0; i < 100; ++i) toks.push_back((llama_token) (100 + i));
        for (int r = 0; r < 6; ++r) {
            for (int j = 0; j < 8; ++j) toks.push_back((llama_token) (5000 + j));
        }
        auto m = llama_pantheon::detect_tail_doomloop(toks, 0);
        CHECK(m.detected);
        CHECK(m.period == 8);
        CHECK(m.loop_start_idx == 100);
        CHECK(std::strcmp(m.reason, "periodic") == 0);
    }
    // 3. Long paragraph periodic tail loop (P=60 repeated 3 times = 180 tokens)
    {
        std::vector<llama_token> toks;
        for (int i = 0; i < 80; ++i) toks.push_back((llama_token) (200 + i));
        for (int r = 0; r < 3; ++r) {
            for (int j = 0; j < 60; ++j) toks.push_back((llama_token) (7000 + j));
        }
        auto m = llama_pantheon::detect_tail_doomloop(toks, 0);
        CHECK(m.detected);
        CHECK(m.period == 60);
        CHECK(m.loop_start_idx == 80);
    }
    // 4. Drifting non-periodic k-mer loop (16-mer repeated 12 times with varying glue between)
    {
        std::vector<llama_token> toks;
        for (int i = 0; i < 60; ++i) toks.push_back((llama_token) (300 + i));
        for (int r = 0; r < 12; ++r) {
            for (int j = 0; j < 18; ++j) toks.push_back((llama_token) (9000 + j));
            for (int g = 0; g < 20 + r * 2; ++g) toks.push_back((llama_token) (10000 + r * 100 + g));
        }
        auto m = llama_pantheon::detect_tail_doomloop(toks, 0);
        CHECK(m.detected);
        CHECK(m.loop_start_idx == 60);
        CHECK(std::strcmp(m.reason, "kmer_repeat") == 0);
    }
    // 5. Stale old repetition far before tail (>512 fresh tokens since last repeat): should NOT fire
    {
        std::vector<llama_token> toks;
        for (int r = 0; r < 12; ++r) {
            for (int j = 0; j < 18; ++j) toks.push_back((llama_token) (9000 + j));
            for (int g = 0; g < 15; ++g) toks.push_back((llama_token) (11000 + r * 50 + g));
        }
        for (int i = 0; i < 600; ++i) toks.push_back((llama_token) (20000 + i));
        auto m = llama_pantheon::detect_tail_doomloop(toks, 0);
        CHECK(!m.detected);
    }
    // 6. floor_idx isolation: repetition strictly before floor_idx must not re-trigger
    {
        std::vector<llama_token> toks;
        for (int r = 0; r < 6; ++r) {
            for (int j = 0; j < 12; ++j) toks.push_back((llama_token) (5000 + j));
        }
        const int32_t floor_idx = (int32_t) toks.size();
        for (int i = 0; i < 120; ++i) toks.push_back((llama_token) (30000 + i));
        auto m = llama_pantheon::detect_tail_doomloop(toks, floor_idx);
        CHECK(!m.detected);
    }
    // 7. Long ~250-token incrementing-label scenario loop (e.g. Scenario A..L): caught inside 4096 window
    {
        std::vector<llama_token> toks;
        for (int i = 0; i < 100; ++i) toks.push_back((llama_token) (100 + i));
        for (int r = 0; r < 12; ++r) {
            toks.push_back((llama_token) (40000 + r)); // incrementing Scenario label
            for (int j = 0; j < 20; ++j) toks.push_back((llama_token) (45000 + j)); // shared boilerplate 16-mer
            for (int g = 0; g < 230; ++g) toks.push_back((llama_token) (50000 + r * 300 + g)); // varying body
        }
        auto m = llama_pantheon::detect_tail_doomloop(toks, 0);
        CHECK(m.detected);
        CHECK(m.loop_start_idx == 101);
        CHECK(std::strcmp(m.reason, "kmer_repeat") == 0);
    }
    // 8. Medium ~60-token drifting saturation loop over 512-token window (9 repeats, below kmer_repeats=12)
    {
        std::vector<llama_token> toks;
        for (int i = 0; i < 60; ++i) toks.push_back((llama_token) (100 + i));
        for (int r = 0; r < 9; ++r) {
            for (int j = 0; j < 60; ++j) toks.push_back((llama_token) (60000 + j));
            if (r % 2 == 0) toks.push_back((llama_token) (70000 + r)); // breaks exact periodicity
        }
        auto m = llama_pantheon::detect_tail_doomloop(toks, 0);
        CHECK(m.detected);
        CHECK(std::strcmp(m.reason, "kmer_saturation") == 0);
        CHECK(m.unique_ratio < 0.30f);
    }
    std::printf("  [PASS] test_doomloop_detector\n");
}

static void test_thanatos_phrase_resolution() {
    // 1. Default 3 baked-in distinct phrases when no GGUF and no CLI overrides
    {
        auto p = llama_pantheon::resolve_thanatos_phrases(nullptr, {}, "", {});
        CHECK(p.size() == 3);
        CHECK(p[0] != p[1] && p[1] != p[2] && p[0] != p[2]);
    }
    // 2. Partial per-slot override (--thanatos-phrase-2) preserves baked-in slots 1 & 3
    {
        auto defs = llama_pantheon::default_thanatos_phrases();
        auto p = llama_pantheon::resolve_thanatos_phrases(nullptr, {}, "", { "", "CUSTOM_2", "" });
        CHECK(p.size() == 3);
        CHECK(p[0] == defs[0]);
        CHECK(p[1] == "CUSTOM_2");
        CHECK(p[2] == defs[2]);
    }
    // 3. Repeatable --thanatos-phrase overrides full bank, and slot override applies on top
    {
        auto p = llama_pantheon::resolve_thanatos_phrases(nullptr, { "A", "B" }, "", { "", "", "C" });
        CHECK(p.size() == 3);
        CHECK(p[0] == "A");
        CHECK(p[1] == "B");
        CHECK(p[2] == "C");
    }
    // 4. Legacy single --doom-phrase override
    {
        auto p = llama_pantheon::resolve_thanatos_phrases(nullptr, {}, "LEGACY", {});
        CHECK(p.size() == 1);
        CHECK(p[0] == "LEGACY");
    }
    std::printf("  [PASS] test_thanatos_phrase_resolution\n");
}

// Optional exact numerical parity test against PyTorch `pantheon` on a real exported GGUF sidecar.
// Binary reference layout (little-endian):
//   int32_t d_model, gdn_dim, n_steps, n_experts
//   float   anchor[d_model]
//   float   ref_route_w[n_experts]
//   int32_t ref_min_think_med, ref_max_rewinds
//   For each step t in 0..n_steps-1:
//     float   h_t[d_model], h_t0[d_model], gdn_feat[gdn_dim], scalars[6]
//     float   ref_pre_prob, ref_onset_prob, ref_delphi_prob
//     int32_t ref_pre_depth
static void test_gguf_parity(const std::string & gguf_path, const std::string & ref_path) {
    auto pan = llama_pantheon::load(gguf_path);
    CHECK(pan != nullptr);

    if (ref_path.empty()) {
        const auto & defs = pan->defaults();
        std::printf("  [PASS] loaded GGUF '%s' (experts=%zu, gdn_gates=%zu, thanatos_phrases=%zu, baked_defaults=%d)\n",
            gguf_path.c_str(), pan->experts().size(), pan->gdn_alphas().size(),
            pan->thanatos_phrases().size(), (int) defs.has_any());
        if (!pan->thanatos_phrases().empty()) {
            auto r_def = llama_pantheon::resolve_thanatos_phrases(pan.get(), {}, "", {});
            CHECK(r_def == pan->thanatos_phrases());
            auto r_cli = llama_pantheon::resolve_thanatos_phrases(pan.get(), {}, "", { "", "OVERRIDE_2", "" });
            CHECK(r_cli.size() >= 2 && r_cli[0] == pan->thanatos_phrases()[0] && r_cli[1] == "OVERRIDE_2");
        }
        llama_pantheon_gen_config gcfg;
        pan->apply_defaults(gcfg);
        if (defs.has_effort)                   CHECK(gcfg.effort == defs.effort);
        if (defs.has_temp)                     CHECK(std::fabs(gcfg.temp - defs.temp) < 1e-6f);
        if (defs.has_rw_temp_mode)             CHECK(gcfg.rw_temp_mode == defs.rw_temp_mode);
        if (defs.has_rw_temp_val)              CHECK(std::fabs(gcfg.rw_temp_val - defs.rw_temp_val) < 1e-6f);
        if (defs.has_rw_temp_step_offset)      CHECK(gcfg.rw_temp_step_offset == defs.rw_temp_step_offset);
        if (defs.has_rw_temp_cooloff_mult)     CHECK(std::fabs(gcfg.rw_temp_cooloff_mult - defs.rw_temp_cooloff_mult) < 1e-6f);
        if (defs.has_rw_temp_cool_after_think) CHECK(gcfg.rw_temp_cool_after_think == defs.rw_temp_cool_after_think);
        if (defs.has_code_splice_only)         CHECK(gcfg.code_splice_only == defs.code_splice_only);
        if (defs.has_code_strict_guard)        CHECK(gcfg.code_strict_guard == defs.code_strict_guard);
        if (defs.has_code_max_rewinds)         CHECK(gcfg.code_max_rewinds == defs.code_max_rewinds);
        if (defs.has_code_rewind_alpha)        CHECK(std::fabs(gcfg.code_rewind_alpha - defs.code_rewind_alpha) < 1e-6f);
        if (defs.has_thanatos)                 CHECK(gcfg.doom_catch == defs.thanatos);
        if (defs.has_thanatos_kmer_len)        CHECK(gcfg.doom_kmer_len == defs.thanatos_kmer_len);
        if (defs.has_thanatos_window)          CHECK(gcfg.doom_window == defs.thanatos_window);
        if (defs.has_thanatos_kmer_repeats)    CHECK(gcfg.doom_kmer_repeats == defs.thanatos_kmer_repeats);
        if (defs.has_thanatos_sat_ratio)       CHECK(std::fabs(gcfg.doom_sat_ratio - defs.thanatos_sat_ratio) < 1e-6f);
        if (defs.has_thanatos_max_escapes)     CHECK(gcfg.doom_max_escapes == defs.thanatos_max_escapes);
        if (defs.has_thanatos_temp)            CHECK(std::fabs(gcfg.doom_temp - defs.thanatos_temp) < 1e-6f);
        if (defs.has_thanatos_temp_tokens)     CHECK(gcfg.doom_temp_tokens == defs.thanatos_temp_tokens);
        if (defs.has_thanatos_min_think_after_escape) CHECK(gcfg.doom_min_think_after_escape == defs.thanatos_min_think_after_escape);
        if (defs.has_any()) {
            std::printf("  [PASS] verified pantheon.default.* application (effort=%d temp=%.2f rw_mode=%d code_splice_only=%d thanatos=%d)\n",
                (int) gcfg.effort, gcfg.temp, (int) gcfg.rw_temp_mode, (int) gcfg.code_splice_only, (int) gcfg.doom_catch);
        }
        return;
    }

    FILE * fp = std::fopen(ref_path.c_str(), "rb");
    CHECK(fp != nullptr);
    int32_t hdr[4] = {};
    CHECK(std::fread(hdr, sizeof(int32_t), 4, fp) == 4);
    const int32_t d_model   = hdr[0];
    const int32_t gdn_dim   = hdr[1];
    const int32_t n_steps   = hdr[2];
    const int32_t n_experts = hdr[3];
    CHECK(d_model == pan->d_model());
    CHECK(gdn_dim == pan->gdn_dim());
    CHECK(n_experts == (int32_t) pan->experts().size());

    std::vector<float> anchor((size_t) d_model);
    std::vector<float> ref_rw((size_t) n_experts);
    int32_t ref_meta[2] = {};
    CHECK(std::fread(anchor.data(), sizeof(float), (size_t) d_model, fp) == (size_t) d_model);
    CHECK(std::fread(ref_rw.data(), sizeof(float), (size_t) n_experts, fp) == (size_t) n_experts);
    CHECK(std::fread(ref_meta, sizeof(int32_t), 2, fp) == 2);

    auto sess = pan->new_session(LLAMA_PANTHEON_EFFORT_MEDIUM);
    pan->reset_session(sess, anchor.data());

    float max_rw_diff = 0.0f;
    for (int32_t i = 0; i < n_experts; ++i) {
        max_rw_diff = std::max(max_rw_diff, std::fabs(pan->route_weights(sess)[(size_t) i] - ref_rw[(size_t) i]));
    }
    CHECK(max_rw_diff < 1e-4f);
    CHECK(pan->eff_min_think_tokens(sess) == ref_meta[0]);
    CHECK(pan->eff_max_rewinds(sess) == ref_meta[1]);

    float max_pre_diff = 0.0f, max_onset_diff = 0.0f, max_delphi_diff = 0.0f;
    std::vector<float> h_t((size_t) d_model), h_t0((size_t) d_model), gdn((size_t) gdn_dim);
    float sc_raw[6] = {};
    for (int32_t t = 0; t < n_steps; ++t) {
        CHECK(std::fread(h_t.data(), sizeof(float), (size_t) d_model, fp) == (size_t) d_model);
        CHECK(std::fread(h_t0.data(), sizeof(float), (size_t) d_model, fp) == (size_t) d_model);
        if (gdn_dim > 0) {
            CHECK(std::fread(gdn.data(), sizeof(float), (size_t) gdn_dim, fp) == (size_t) gdn_dim);
        }
        CHECK(std::fread(sc_raw, sizeof(float), 6, fp) == 6);
        float ref_probs[3] = {};
        int32_t ref_depth  = 0;
        CHECK(std::fread(ref_probs, sizeof(float), 3, fp) == 3);
        CHECK(std::fread(&ref_depth, sizeof(int32_t), 1, fp) == 1);

        llama_pantheon_step_scalars sc;
        sc.tokens_since_t0 = (int32_t) std::lround(std::expm1(sc_raw[0]));
        sc.entropy         = sc_raw[1];
        sc.top1_prob       = sc_raw[2];
        sc.margin          = sc_raw[3];
        sc.halt_prob       = sc_raw[4];
        sc.step_norm       = sc_raw[5];

        const auto out = pan->step(sess, h_t.data(), h_t0.data(), gdn_dim > 0 ? gdn.data() : nullptr, sc, true);
        max_pre_diff    = std::max(max_pre_diff,    std::fabs(out.pre_prob    - ref_probs[0]));
        max_onset_diff  = std::max(max_onset_diff,  std::fabs(out.onset_prob  - ref_probs[1]));
        max_delphi_diff = std::max(max_delphi_diff, std::fabs(out.delphi_prob - ref_probs[2]));
        CHECK(out.pre_depth == ref_depth);
    }
    std::fclose(fp);

    CHECK(max_pre_diff < 1e-4f);
    CHECK(max_onset_diff < 1e-4f);
    CHECK(max_delphi_diff < 1e-4f);
    std::printf("  [PASS] test_gguf_parity (%d steps): max_diff route=%.2e pre=%.2e onset=%.2e delphi=%.2e\n",
        n_steps, max_rw_diff, max_pre_diff, max_onset_diff, max_delphi_diff);
}

int main(int argc, char ** argv) {
    test_gdn_norm_preserved_blend();
    test_lexical_helpers();
    test_doomloop_detector();
    test_thanatos_phrase_resolution();

    std::string gguf_path;
    std::string ref_path;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--gguf") == 0) {
            gguf_path = argv[++i];
        } else if (std::strcmp(argv[i], "--ref") == 0) {
            ref_path = argv[++i];
        }
    }
    if (!gguf_path.empty()) {
        test_gguf_parity(gguf_path, ref_path);
    }
    std::printf("test-pantheon: ALL PASSED\n");
    return 0;
}
