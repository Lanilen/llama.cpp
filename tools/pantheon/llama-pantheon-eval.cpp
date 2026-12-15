#include "arg.h"
#include "common.h"
#include <nlohmann/json.hpp>
#include "llama-pantheon.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

using json = nlohmann::json;

static llama_pantheon_effort parse_effort(const std::string & s) {
    if (s == "off" || s == "none" || s == "0") return LLAMA_PANTHEON_EFFORT_OFF;
    if (s == "low")                            return LLAMA_PANTHEON_EFFORT_LOW;
    if (s == "high")                           return LLAMA_PANTHEON_EFFORT_HIGH;
    return LLAMA_PANTHEON_EFFORT_MEDIUM;
}

static std::vector<llama_token> tokenize_prompt(const llama_vocab * vocab, const std::string & text) {
    int32_t cap = (int32_t) text.size() + 32;
    std::vector<llama_token> toks((size_t) cap);
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), cap, false, true);
    if (n < 0) {
        toks.resize((size_t) (-n));
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), -n, false, true);
    }
    if (n < 0) {
        return {};
    }
    toks.resize((size_t) n);
    return toks;
}

static llama_pantheon_rw_temp_mode parse_rw_temp_mode(const std::string & s) {
    if (s == "window")   return LLAMA_PANTHEON_RW_TEMP_WINDOW;
    if (s == "step")     return LLAMA_PANTHEON_RW_TEMP_STEP;
    if (s == "burst")    return LLAMA_PANTHEON_RW_TEMP_BURST;
    if (s == "pantheon") return LLAMA_PANTHEON_RW_TEMP_PANTHEON;
    return LLAMA_PANTHEON_RW_TEMP_OFF;
}

int main(int argc, char ** argv) {
    std::string prompts_path;
    std::string out_path;
    int32_t     override_max_new = -1;
    std::string rw_temp_mode_str = "off";
    float       rw_temp_val      = 0.4f;
    int32_t     rw_temp_window   = 1024;
    int32_t     rw_temp_min_rw   = 3;
    float       rw_temp_burst_fr       = 0.25f;
    float       rw_temp_cooloff_mult   = 0.0f;
    int32_t     rw_temp_step_offset    = 0;
    float       norw_think_temp        = -1.0f;
    bool        rw_temp_cool_think   = false;
    float       delphi_veto_thr      = -1.0f;
    int32_t     delphi_veto_max      = 2;
    int32_t     delphi_veto_max_tok  = 4096;
    float       delphi_veto_temp       = 0.0f;
    std::string delphi_veto_text       = "\nDelphi demands I double-check my thinking.\n";
    bool        code_struct_boundaries = false;
    bool        code_splice            = false;
    bool        code_splice_only       = false;
    bool        code_strict_guard      = false;
    int32_t     code_max_rewinds       = -1;
    float       code_rewind_alpha      = -1.0f;
    float       pantheon_pre_thr       = -1.0f;
    float       pantheon_onset_thr     = -1.0f;
    bool        doom_catch             = false;
    int32_t     doom_kmer_len          = 16;
    int32_t     doom_window            = 4096;
    int32_t     doom_kmer_repeats      = 12;
    int32_t     doom_min_span          = 48;
    float       doom_sat_ratio         = 0.30f;
    int32_t     doom_max_escapes       = 3;
    float       doom_temp              = 0.8f;
    int32_t     doom_temp_tokens       = 100;
    int32_t     doom_min_think_after   = 48;
    int32_t     doom_rollback_step     = 0;
    std::vector<std::string> thanatos_phrases;
    std::vector<std::string> thanatos_phrase_slots(3);

    std::vector<char *> fwd_argv;
    fwd_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--prompts") == 0 && i + 1 < argc) {
            prompts_path = argv[++i];
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--max-new") == 0 && i + 1 < argc) {
            override_max_new = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--rw-temp-mode") == 0 && i + 1 < argc) {
            rw_temp_mode_str = argv[++i];
        } else if (std::strcmp(argv[i], "--rw-temp-val") == 0 && i + 1 < argc) {
            rw_temp_val = (float) std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--rw-temp-window") == 0 && i + 1 < argc) {
            rw_temp_window = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--rw-temp-min-rw") == 0 && i + 1 < argc) {
            rw_temp_min_rw = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--rw-temp-burst-frac") == 0 && i + 1 < argc) {
            rw_temp_burst_fr = (float) std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--rw-temp-cooloff-mult") == 0 && i + 1 < argc) {
            rw_temp_cooloff_mult = (float) std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--rw-temp-step-offset") == 0 && i + 1 < argc) {
            rw_temp_step_offset = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--norw-think-temp") == 0 && i + 1 < argc) {
            norw_think_temp = (float) std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--rw-temp-cool-after-think") == 0) {
            rw_temp_cool_think = true;
        } else if (std::strcmp(argv[i], "--delphi-veto-thr") == 0 && i + 1 < argc) {
            delphi_veto_thr = (float) std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--delphi-veto-max") == 0 && i + 1 < argc) {
            delphi_veto_max = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--delphi-veto-max-tok") == 0 && i + 1 < argc) {
            delphi_veto_max_tok = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--delphi-veto-temp-bump") == 0 && i + 1 < argc) {
            delphi_veto_temp = (float) std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--delphi-veto-text") == 0 && i + 1 < argc) {
            delphi_veto_text = argv[++i];
        } else if (std::strcmp(argv[i], "--code-struct-boundaries") == 0) {
            code_struct_boundaries = true;
        } else if (std::strcmp(argv[i], "--code-splice") == 0) {
            code_splice = true;
        } else if (std::strcmp(argv[i], "--code-splice-only") == 0) {
            code_splice_only = true;
        } else if (std::strcmp(argv[i], "--code-strict-guard") == 0) {
            code_strict_guard = true;
        } else if (std::strcmp(argv[i], "--code-max-rewinds") == 0 && i + 1 < argc) {
            code_max_rewinds = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--code-rewind-alpha") == 0 && i + 1 < argc) {
            code_rewind_alpha = (float) std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--pantheon-pre-thr") == 0 && i + 1 < argc) {
            pantheon_pre_thr = (float) std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--pantheon-onset-thr") == 0 && i + 1 < argc) {
            pantheon_onset_thr = (float) std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--thanatos") == 0 || std::strcmp(argv[i], "--doom-catch") == 0) {
            doom_catch = true;
        } else if ((std::strcmp(argv[i], "--thanatos-kmer") == 0 || std::strcmp(argv[i], "--doom-kmer") == 0) && i + 1 < argc) {
            doom_kmer_len = std::atoi(argv[++i]);
        } else if ((std::strcmp(argv[i], "--thanatos-window") == 0 || std::strcmp(argv[i], "--doom-window") == 0) && i + 1 < argc) {
            doom_window = std::atoi(argv[++i]);
        } else if ((std::strcmp(argv[i], "--thanatos-kmer-repeats") == 0 || std::strcmp(argv[i], "--doom-kmer-repeats") == 0) && i + 1 < argc) {
            doom_kmer_repeats = std::atoi(argv[++i]);
        } else if ((std::strcmp(argv[i], "--thanatos-min-span") == 0 || std::strcmp(argv[i], "--doom-min-span") == 0) && i + 1 < argc) {
            doom_min_span = std::atoi(argv[++i]);
        } else if ((std::strcmp(argv[i], "--thanatos-sat-ratio") == 0 || std::strcmp(argv[i], "--doom-sat-ratio") == 0) && i + 1 < argc) {
            doom_sat_ratio = (float) std::atof(argv[++i]);
        } else if ((std::strcmp(argv[i], "--thanatos-max-escapes") == 0 || std::strcmp(argv[i], "--doom-max-escapes") == 0) && i + 1 < argc) {
            doom_max_escapes = std::atoi(argv[++i]);
        } else if ((std::strcmp(argv[i], "--thanatos-temp") == 0 || std::strcmp(argv[i], "--doom-temp") == 0) && i + 1 < argc) {
            doom_temp = (float) std::atof(argv[++i]);
        } else if ((std::strcmp(argv[i], "--thanatos-temp-tokens") == 0 || std::strcmp(argv[i], "--doom-temp-tokens") == 0) && i + 1 < argc) {
            doom_temp_tokens = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--thanatos-min-think-after-escape") == 0 && i + 1 < argc) {
            doom_min_think_after = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--thanatos-rollback-step") == 0 && i + 1 < argc) {
            doom_rollback_step = std::atoi(argv[++i]);
        } else if ((std::strcmp(argv[i], "--thanatos-phrase") == 0 || std::strcmp(argv[i], "--doom-phrase") == 0) && i + 1 < argc) {
            thanatos_phrases.emplace_back(argv[++i]);
        } else if (std::strcmp(argv[i], "--thanatos-phrase-1") == 0 && i + 1 < argc) {
            thanatos_phrase_slots[0] = argv[++i];
        } else if (std::strcmp(argv[i], "--thanatos-phrase-2") == 0 && i + 1 < argc) {
            thanatos_phrase_slots[1] = argv[++i];
        } else if (std::strcmp(argv[i], "--thanatos-phrase-3") == 0 && i + 1 < argc) {
            thanatos_phrase_slots[2] = argv[++i];
        } else {
            fwd_argv.push_back(argv[i]);
        }
    }

    if (prompts_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m MODEL.gguf --prompts IN.jsonl --out OUT.jsonl [--pantheon SIDECAR.gguf --pantheon-effort medium] [llama args...]\n", argv[0]);
        return 1;
    }

    common_params params;
    params.warmup = false;
    if (!common_params_parse((int) fwd_argv.size(), fwd_argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    // Optional Pantheon sidecar
    std::unique_ptr<llama_pantheon> pantheon;
    const llama_pantheon_effort effort = parse_effort(params.pantheon_effort);
    if (!params.pantheon_path.empty() && effort != LLAMA_PANTHEON_EFFORT_OFF) {
        pantheon = llama_pantheon::load(params.pantheon_path);
        if (!pantheon) {
            std::fprintf(stderr, "error: failed to load pantheon sidecar '%s'\n", params.pantheon_path.c_str());
            return 1;
        }
        std::fprintf(stderr, "[pantheon-eval] loaded pantheon '%s' (effort=%s, anchor_L=%d, monitor_L=%d, gdn_dim=%d)\n",
                params.pantheon_path.c_str(), params.pantheon_effort.c_str(),
                pantheon->anchor_layer(), pantheon->monitor_layer(), pantheon->gdn_dim());
    }

    auto llama_init = common_init_from_params(params);
    llama_model *   model = llama_init->model();
    llama_context * ctx   = llama_init->context();
    if (!model || !ctx) {
        std::fprintf(stderr, "error: failed to load model/context\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // Load already-completed IDs for item-level resume
    std::unordered_set<std::string> done_ids;
    {
        std::ifstream existing(out_path);
        std::string line;
        while (std::getline(existing, line)) {
            if (line.empty()) continue;
            try {
                auto j = json::parse(line);
                if (j.contains("id")) {
                    done_ids.insert(j["id"].is_string() ? j["id"].get<std::string>() : j["id"].dump());
                }
            } catch (...) {}
        }
    }

    std::ifstream in(prompts_path);
    if (!in.good()) {
        std::fprintf(stderr, "error: cannot open prompts file '%s'\n", prompts_path.c_str());
        return 1;
    }
    std::ofstream out(out_path, std::ios::app);
    if (!out.good()) {
        std::fprintf(stderr, "error: cannot open output file '%s'\n", out_path.c_str());
        return 1;
    }

    int n_run = 0, n_skip = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        json item = json::parse(line);
        const std::string id_str = item["id"].is_string() ? item["id"].get<std::string>() : item["id"].dump();
        if (done_ids.count(id_str) > 0) {
            n_skip++;
            continue;
        }

        const std::string prompt_str = item.at("prompt").get<std::string>();
        const auto prompt_toks = tokenize_prompt(vocab, prompt_str);

        llama_pantheon_gen_config gcfg;
        gcfg.effort           = effort;
        gcfg.max_new          = (override_max_new > 0) ? override_max_new : item.value("max_new", params.n_predict > 0 ? params.n_predict : 4096);
        gcfg.thinking         = item.value("thinking", true);
        gcfg.temp             = item.value("temp", params.sampling.temp);
        gcfg.top_p            = item.value("top_p", params.sampling.top_p);
        gcfg.top_k            = item.value("top_k", params.sampling.top_k);
        gcfg.presence_penalty   = item.value("presence_penalty", params.sampling.penalty_present);
        gcfg.seed               = (uint32_t) item.value("seed", (int) params.sampling.seed);
        gcfg.rw_temp_mode             = parse_rw_temp_mode(rw_temp_mode_str);
        gcfg.rw_temp_val              = rw_temp_val;
        gcfg.rw_temp_window           = rw_temp_window;
        gcfg.rw_temp_min_rw           = rw_temp_min_rw;
        gcfg.rw_temp_burst_frac       = rw_temp_burst_fr;
        gcfg.rw_temp_cooloff_mult     = rw_temp_cooloff_mult;
        gcfg.rw_temp_step_offset      = rw_temp_step_offset;
        gcfg.norw_think_temp          = norw_think_temp;
        gcfg.rw_temp_cool_after_think = rw_temp_cool_think;
        gcfg.delphi_veto_thr          = delphi_veto_thr;
        gcfg.delphi_veto_max          = delphi_veto_max;
        gcfg.delphi_veto_max_tok      = delphi_veto_max_tok;
        gcfg.delphi_veto_temp_bump    = delphi_veto_temp;
        gcfg.delphi_veto_text         = delphi_veto_text;
        gcfg.code_struct_boundaries   = code_struct_boundaries;
        gcfg.code_splice              = code_splice;
        gcfg.code_splice_only         = code_splice_only;
        gcfg.code_strict_guard        = code_strict_guard;
        gcfg.code_max_rewinds         = code_max_rewinds;
        gcfg.code_rewind_alpha        = code_rewind_alpha;
        gcfg.pre_thr                  = pantheon_pre_thr;
        gcfg.onset_thr                = pantheon_onset_thr;
        gcfg.doom_catch               = doom_catch;
        gcfg.doom_kmer_len            = doom_kmer_len;
        gcfg.doom_window              = doom_window;
        gcfg.doom_kmer_repeats        = doom_kmer_repeats;
        gcfg.doom_min_span            = doom_min_span;
        gcfg.doom_sat_ratio           = doom_sat_ratio;
        gcfg.doom_max_escapes         = doom_max_escapes;
        gcfg.doom_temp                   = doom_temp;
        gcfg.doom_temp_tokens            = doom_temp_tokens;
        gcfg.doom_min_think_after_escape = doom_min_think_after;
        gcfg.doom_rollback_step          = doom_rollback_step;
        gcfg.thanatos_phrases            = thanatos_phrases;
        gcfg.thanatos_phrase_slots    = thanatos_phrase_slots;

        if (!params.loop_adapter_path.empty()) {
            gcfg.on_think_changed = [ctx](bool in_think) {
                llama_loop_set_in_think(ctx, in_think);
            };
            gcfg.on_step_telemetry_full = [ctx](int32_t & passes, bool & skipped, float & halt_prob, float & step_norm) {
                passes    = llama_loop_last_passes(ctx);
                skipped   = llama_loop_last_skipped(ctx);
                halt_prob = llama_loop_last_halt_prob(ctx);
                step_norm = llama_loop_last_step_norm(ctx);
            };
        }

        const auto gres = llama_pantheon_generate(ctx, model, pantheon.get(), prompt_toks, gcfg);
        const double tok_s = gres.elapsed_ms > 0.0 ? (1000.0 * (double) gres.total_fwd_steps / gres.elapsed_ms) : 0.0;
        const double avg_p = gres.total_fwd_steps > 0 ? ((double) gres.sum_passes / (double) gres.total_fwd_steps) : 1.0;

        json rec;
        rec["id"]               = item["id"];
        if (item.contains("suite")) rec["suite"] = item["suite"];
        if (item.contains("idx"))   rec["idx"]   = item["idx"];
        rec["text"]             = gres.text;
        rec["finish_reason"]    = gres.finish_reason;
        rec["n_tokens"]         = (int) gres.tokens.size();
        rec["prompt_tokens"]    = (int) prompt_toks.size();
        rec["total_fwd"]        = gres.total_fwd_steps;
        rec["peak_kv"]          = gres.peak_kv;
        rec["n_rewinds"]        = gres.n_rewinds;
        rec["temp_bump_steps"]  = gres.n_temp_bump_steps;
        rec["closed_think"]      = gres.closed_think;
        rec["closed_by_delphi"]  = gres.closed_by_delphi;
        rec["close_delphi_prob"] = gres.close_delphi_prob;
        rec["n_delphi_vetoes"]   = gres.n_delphi_vetoes;
        if (!gres.delphi_veto_probs.empty()) {
            rec["delphi_veto_probs"] = gres.delphi_veto_probs;
        }
        rec["mid_code_suppressed"] = gres.n_mid_code_suppressed;
        rec["code_splices"]        = gres.n_code_splices;
        rec["max_pre_prob"]        = gres.max_pre_prob;
        rec["max_onset_prob"]      = gres.max_onset_prob;
        rec["n_pre_triggers"]      = gres.n_pre_triggers;
        rec["n_onset_triggers"]    = gres.n_onset_triggers;
        rec["doom_escapes"]               = gres.n_doom_escapes;
        rec["closed_by_doomloop"]         = gres.closed_by_doomloop;
        rec["stopped_by_thanatos_answer"] = gres.stopped_by_thanatos_answer;
        if (!gres.rewind_kinds.empty()) {
            rec["rewind_kinds"] = gres.rewind_kinds;
        }
        rec["top_domain"]        = gres.top_domain;
        rec["eff_min_think"]    = gres.eff_min_think;
        rec["eff_max_rewinds"]  = gres.eff_max_rewinds;
        rec["avg_passes"]       = avg_p;
        rec["t1_skips"]         = gres.n_t1_skips;
        rec["elapsed_ms"]       = gres.elapsed_ms;
        rec["tok_per_s"]        = tok_s;

        out << rec.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
        out.flush();
        n_run++;

        std::fprintf(stderr, "[pantheon-eval] #%d id=%s tok=%d fwd=%d rw=%d doom=%d/%d delphi=%d veto=%d dprob=%.2f dom=%s avgP=%.2f %.1f tok/s\n",
                n_run + n_skip, id_str.c_str(), (int) gres.tokens.size(), gres.total_fwd_steps,
                gres.n_rewinds, gres.n_doom_escapes, (int) gres.closed_by_doomloop,
                (int) gres.closed_by_delphi, gres.n_delphi_vetoes, gres.close_delphi_prob,
                gres.top_domain.c_str(), avg_p, tok_s);
    }

    std::fprintf(stderr, "[pantheon-eval] done: ran=%d skipped=%d\n", n_run, n_skip);
    llama_backend_free();
    return 0;
}
