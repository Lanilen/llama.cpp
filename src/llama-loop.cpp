#include "llama-loop.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <regex>
#include <unordered_map>

namespace {

inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float fast_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

float rms_val(const float * x, int32_t d, float eps = 1e-6f) {
    double sq = 0.0;
    for (int32_t i = 0; i < d; ++i) {
        sq += (double) x[i] * (double) x[i];
    }
    return (float) std::sqrt(sq / (double) d + (double) eps);
}

void rmsnorm_vec(const float * x, const float * w, int32_t d, float * out, float eps = 1e-5f) {
    double sq = 0.0;
    for (int32_t i = 0; i < d; ++i) {
        sq += (double) x[i] * (double) x[i];
    }
    const float inv = (float) (1.0 / std::sqrt(sq / (double) d + (double) eps));
    for (int32_t i = 0; i < d; ++i) {
        out[i] = x[i] * inv * w[i];
    }
}

// W is row-major [out_dim, in_dim]
void linear_vec(const float * __restrict__ x, const float * __restrict__ W, const float * __restrict__ b, int32_t in_dim, int32_t out_dim, float * __restrict__ out) {
    for (int32_t o = 0; o < out_dim; ++o) {
        const float * __restrict__ wrow = W + (size_t) o * (size_t) in_dim;
        float a0 = b ? b[o] : 0.0f;
        float a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int32_t i = 0;
        const int32_t n4 = in_dim & ~3;
        for (; i < n4; i += 4) {
            a0 += wrow[i + 0] * x[i + 0];
            a1 += wrow[i + 1] * x[i + 1];
            a2 += wrow[i + 2] * x[i + 2];
            a3 += wrow[i + 3] * x[i + 3];
        }
        float acc = (a0 + a1) + (a2 + a3);
        for (; i < in_dim; ++i) {
            acc += wrow[i] * x[i];
        }
        out[o] = acc;
    }
}

int32_t kv_i32(const gguf_context * g, const char * key, int32_t def) {
    const int64_t id = gguf_find_key(g, key);
    return id >= 0 ? gguf_get_val_i32(g, id) : def;
}

float kv_f32(const gguf_context * g, const char * key, float def) {
    const int64_t id = gguf_find_key(g, key);
    return id >= 0 ? gguf_get_val_f32(g, id) : def;
}

bool kv_bool(const gguf_context * g, const char * key, bool def) {
    const int64_t id = gguf_find_key(g, key);
    return id >= 0 ? gguf_get_val_bool(g, id) : def;
}

bool load_tensor_f32(
        const gguf_context * gctx,
        FILE * fp,
        size_t data_off,
        const std::string & name,
        std::vector<float> & out,
        int64_t * out_ne0 = nullptr,
        int64_t * out_ne1 = nullptr,
        bool required = true) {
    const int64_t tid = gguf_find_tensor(gctx, name.c_str());
    if (tid < 0) {
        if (required) {
            LLAMA_LOG_ERROR("recurrent-loop: missing required tensor '%s'\n", name.c_str());
        }
        return false;
    }
    const size_t nbytes = gguf_get_tensor_size(gctx, tid);
    const ggml_type tt  = gguf_get_tensor_type(gctx, tid);
    const size_t off    = data_off + gguf_get_tensor_offset(gctx, tid);
    if (std::fseek(fp, (long) off, SEEK_SET) != 0) {
        return false;
    }
    if (tt == GGML_TYPE_F32) {
        out.resize(nbytes / sizeof(float));
        if (std::fread(out.data(), 1, nbytes, fp) != nbytes) {
            return false;
        }
    } else if (tt == GGML_TYPE_F16) {
        const size_t n = nbytes / sizeof(ggml_fp16_t);
        std::vector<ggml_fp16_t> tmp(n);
        if (std::fread(tmp.data(), 1, nbytes, fp) != nbytes) {
            return false;
        }
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = ggml_fp16_to_fp32(tmp[i]);
        }
    } else {
        LLAMA_LOG_ERROR("recurrent-loop: unsupported tensor type %d for '%s'\n", (int) tt, name.c_str());
        return false;
    }
    if (out_ne0 || out_ne1) {
        // gguf_context doesn't expose raw ne without meta ctx; caller infers dims when needed or via meta ctx
        (void) out_ne0;
        (void) out_ne1;
    }
    return true;
}

struct lora_entry {
    int32_t     layer   = -1;
    std::string proj;
    bool        is_coda = false;
    int32_t     rank    = 0;
    int32_t     in_dim  = 0;
    int32_t     out_dim = 0;
    float       scale   = 1.0f;

    std::vector<float> a;          // [rank, in_dim]
    std::vector<float> b;          // [out_dim, rank]
    std::vector<float> pass_delta; // [slots, rank] (core only)
    std::vector<float> rem_delta;  // [slots, rank] (core + use_rem only)
};

struct device_lora_binding {
    bool is_coda = false;
    ggml_tensor * a = nullptr;                // [in_dim, rank]
    ggml_tensor * b_coda = nullptr;           // [rank, out_dim] (pre-scaled by scale)
    std::vector<ggml_tensor *> b_pass;        // [slots] each [rank, out_dim] pre-scaled by scale * (1 + pass_delta[pi])
};

struct mixer_weights {
    std::vector<float> norm;
    std::vector<float> mix_a;       // [mixer_rank, d_model]
    std::vector<float> mix_b;       // [d_model, mixer_rank]
    std::vector<float> gamma;       // [d_model]
    std::vector<float> delta_kappa; // [d_model]
    std::vector<float> gamma_pass;  // [slots, d_model]
    std::vector<float> dkappa_pass; // [slots, d_model]
    std::vector<float> gamma_rem;   // [slots, d_model] (optional)
    std::vector<float> dkappa_rem;  // [slots, d_model] (optional)
};

} // namespace

struct llama_loop::impl {
    int32_t d_model          = 0;
    int32_t core_start       = 0;
    int32_t core_end         = 0;
    int32_t t_max            = 4;
    int32_t slots            = 3;
    int32_t entry_rank       = 64;
    int32_t mixer_rank       = 64;
    int32_t lora_rank        = 4;
    float   lora_alpha       = 8.0f;
    int32_t coda_lora_rank   = 4;
    int32_t coda_lora_layers = 4;
    bool    use_rem          = false;
    bool    has_momentum     = false;
    bool    has_halt_head    = false;
    int32_t halt_hidden      = 64;
    bool    has_skip_gate    = false;
    int32_t skip_hidden      = 64;
    bool    shared_gdn       = true;

    // Optional GGUF-baked inference defaults (`loop.default.*`)
    int32_t default_passes          = 4;
    float   default_halt_thr        = 0.92f;
    float   default_skip_thr_think  = 0.95f;
    float   default_skip_thr_answer = 0.95f;
    float   default_omega           = 0.0f;

    // WorkspaceEntry
    std::vector<float> e_norm_s, e_norm_a;
    std::vector<float> e_entry_a, e_entry_b;
    std::vector<float> e_g_state_base, e_g_mix_base;
    std::vector<float> e_g_state_pass, e_g_mix_pass;
    std::vector<float> e_g_state_rem,  e_g_mix_rem;

    // Per-core-layer Mixers
    std::vector<mixer_weights> mixers;

    // HaltingHead
    std::vector<float> h_norm_m, h_norm_d;
    std::vector<float> h_fc1_w, h_fc1_b, h_fc2_w, h_fc2_b, h_pass_bias;

    // SkipGateHead
    std::vector<float> s_norm_m, s_norm_d;
    std::vector<float> s_fc1_w, s_fc1_b, s_fc2_w, s_fc2_b;

    // Optional momentum
    std::vector<float> mom_base, mom_pass;

    // Host LoRA table keyed by "il:proj"
    std::unordered_map<std::string, lora_entry> loras;

    // Device ggml tensors uploaded by attach_model()
    ggml_context_ptr        dev_ctx;
    ggml_backend_buffer_ptr dev_buf;
    ggml_tensor * dev_e_norm_s = nullptr;
    ggml_tensor * dev_e_norm_a = nullptr;
    ggml_tensor * dev_e_entry_a = nullptr;
    ggml_tensor * dev_e_entry_b = nullptr;
    std::vector<ggml_tensor *> dev_e_gs_pass; // pre-summed tanh(g_state_base + g_state_pass[pi])
    std::vector<ggml_tensor *> dev_e_gm_pass; // pre-summed g_mix_base + g_mix_pass[pi]

    struct dev_mixer {
        ggml_tensor * norm  = nullptr;
        ggml_tensor * mix_a = nullptr;
        ggml_tensor * mix_b = nullptr;
        std::vector<ggml_tensor *> g_pass;  // gamma + gamma_pass[pi]
        std::vector<ggml_tensor *> dk_pass; // 1 + delta_kappa + dkappa_pass[pi]
    };
    std::vector<dev_mixer> dev_mixers;

    // Mapped by base weight tensor name (e.g. "blk.8.attn_qkv_gate.weight" or "blk.11.attn_q.weight")
    std::unordered_map<std::string, device_lora_binding> dev_loras;
};

llama_loop::llama_loop() : pimpl(new impl()) {}
llama_loop::~llama_loop() = default;

int32_t llama_loop::d_model()          const { return pimpl->d_model; }
int32_t llama_loop::core_start()       const { return pimpl->core_start; }
int32_t llama_loop::core_end()         const { return pimpl->core_end; }
int32_t llama_loop::t_max()            const { return pimpl->t_max; }
int32_t llama_loop::default_passes()          const { return pimpl->default_passes; }
float   llama_loop::default_halt_thr()        const { return pimpl->default_halt_thr; }
float   llama_loop::default_skip_thr_think()  const { return pimpl->default_skip_thr_think; }
float   llama_loop::default_skip_thr_answer() const { return pimpl->default_skip_thr_answer; }
float   llama_loop::default_omega()           const { return pimpl->default_omega; }
int32_t llama_loop::slots()            const { return pimpl->slots; }
int32_t llama_loop::entry_rank()       const { return pimpl->entry_rank; }
int32_t llama_loop::mixer_rank()       const { return pimpl->mixer_rank; }
int32_t llama_loop::lora_rank()        const { return pimpl->lora_rank; }
float   llama_loop::lora_alpha()       const { return pimpl->lora_alpha; }
int32_t llama_loop::coda_lora_rank()   const { return pimpl->coda_lora_rank; }
int32_t llama_loop::coda_lora_layers() const { return pimpl->coda_lora_layers; }
bool    llama_loop::use_rem()          const { return pimpl->use_rem; }
bool    llama_loop::has_momentum()     const { return pimpl->has_momentum; }
bool    llama_loop::has_halt_head()    const { return pimpl->has_halt_head; }
bool    llama_loop::has_skip_gate()    const { return pimpl->has_skip_gate; }
bool    llama_loop::shared_gdn()       const { return pimpl->shared_gdn; }
size_t  llama_loop::n_lora_entries()   const { return pimpl->loras.size(); }

std::unique_ptr<llama_loop> llama_loop::load(const std::string & path) {
    ggml_context * ctx_meta = nullptr;
    gguf_context_ptr gctx(gguf_init_from_file(path.c_str(), { /*no_alloc=*/ true, /*ctx=*/ &ctx_meta }));
    ggml_context_ptr meta_guard(ctx_meta);
    if (!gctx || !ctx_meta) {
        LLAMA_LOG_ERROR("%s: failed to open loop GGUF '%s'\n", __func__, path.c_str());
        return nullptr;
    }
    const int64_t arch_id = gguf_find_key(gctx.get(), "general.architecture");
    if (arch_id < 0 || std::strcmp(gguf_get_val_str(gctx.get(), arch_id), "recurrent-loop") != 0) {
        LLAMA_LOG_ERROR("%s: '%s' is not general.architecture='recurrent-loop'\n", __func__, path.c_str());
        return nullptr;
    }

    FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        return nullptr;
    }
    const size_t data_off = gguf_get_data_offset(gctx.get());

    std::unique_ptr<llama_loop> res(new llama_loop());
    auto & m = *res->pimpl;
    m.d_model          = kv_i32(gctx.get(), "loop.d_model", 1024);
    m.core_start       = kv_i32(gctx.get(), "loop.core_start", 8);
    m.core_end         = kv_i32(gctx.get(), "loop.core_end", 16);
    m.t_max            = kv_i32(gctx.get(), "loop.t_max", 4);
    m.slots            = kv_i32(gctx.get(), "loop.slots", std::max(1, m.t_max - 1));
    m.entry_rank       = kv_i32(gctx.get(), "loop.entry_rank", 64);
    m.mixer_rank       = kv_i32(gctx.get(), "loop.mixer_rank", 64);
    m.lora_rank        = kv_i32(gctx.get(), "loop.lora_rank", 4);
    m.lora_alpha       = kv_f32(gctx.get(), "loop.lora_alpha", 8.0f);
    m.coda_lora_rank   = kv_i32(gctx.get(), "loop.coda_lora_rank", m.lora_rank);
    m.coda_lora_layers = kv_i32(gctx.get(), "loop.coda_lora_layers", 4);
    m.use_rem          = kv_bool(gctx.get(), "loop.use_rem", false);
    m.has_momentum     = kv_bool(gctx.get(), "loop.momentum", false);
    m.has_halt_head    = kv_bool(gctx.get(), "loop.has_halt_head", false);
    m.halt_hidden      = kv_i32(gctx.get(), "loop.halt_hidden", 64);
    m.has_skip_gate    = kv_bool(gctx.get(), "loop.has_skip_gate", false);
    m.skip_hidden      = kv_i32(gctx.get(), "loop.skip_hidden", 64);
    m.shared_gdn       = kv_bool(gctx.get(), "loop.shared_gdn", true);
    m.default_passes          = kv_i32(gctx.get(), "loop.default.passes", m.t_max);
    m.default_halt_thr        = kv_f32(gctx.get(), "loop.default.halt_thr", 0.92f);
    m.default_skip_thr_think  = kv_f32(gctx.get(), "loop.default.skip_thr_think", 0.95f);
    m.default_skip_thr_answer = kv_f32(gctx.get(), "loop.default.skip_thr_answer", 0.95f);
    m.default_omega           = kv_f32(gctx.get(), "loop.default.omega", 0.0f);

    bool ok = true;
    ok &= load_tensor_f32(gctx.get(), fp, data_off, "entry.norm_s",       m.e_norm_s);
    ok &= load_tensor_f32(gctx.get(), fp, data_off, "entry.norm_a",       m.e_norm_a);
    ok &= load_tensor_f32(gctx.get(), fp, data_off, "entry.entry_a",      m.e_entry_a);
    ok &= load_tensor_f32(gctx.get(), fp, data_off, "entry.entry_b",      m.e_entry_b);
    ok &= load_tensor_f32(gctx.get(), fp, data_off, "entry.g_state_base", m.e_g_state_base);
    ok &= load_tensor_f32(gctx.get(), fp, data_off, "entry.g_mix_base",   m.e_g_mix_base);
    ok &= load_tensor_f32(gctx.get(), fp, data_off, "entry.g_state_pass", m.e_g_state_pass);
    ok &= load_tensor_f32(gctx.get(), fp, data_off, "entry.g_mix_pass",   m.e_g_mix_pass);
    if (m.use_rem) {
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "entry.g_state_rem", m.e_g_state_rem);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "entry.g_mix_rem",   m.e_g_mix_rem);
    }

    const int32_t core_len = m.core_end - m.core_start;
    m.mixers.resize((size_t) core_len);
    for (int32_t k = 0; k < core_len; ++k) {
        const std::string pfx = "mixers." + std::to_string(k) + ".";
        auto & mx = m.mixers[(size_t) k];
        ok &= load_tensor_f32(gctx.get(), fp, data_off, pfx + "norm",        mx.norm);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, pfx + "mix_a",       mx.mix_a);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, pfx + "mix_b",       mx.mix_b);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, pfx + "gamma",       mx.gamma);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, pfx + "delta_kappa", mx.delta_kappa);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, pfx + "gamma_pass",  mx.gamma_pass);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, pfx + "dkappa_pass", mx.dkappa_pass);
        if (m.use_rem) {
            ok &= load_tensor_f32(gctx.get(), fp, data_off, pfx + "gamma_rem",  mx.gamma_rem);
            ok &= load_tensor_f32(gctx.get(), fp, data_off, pfx + "dkappa_rem", mx.dkappa_rem);
        }
    }

    if (m.has_halt_head) {
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "halt.norm_m",     m.h_norm_m);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "halt.norm_d",     m.h_norm_d);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "halt.fc1.weight", m.h_fc1_w);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "halt.fc1.bias",   m.h_fc1_b);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "halt.fc2.weight", m.h_fc2_w);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "halt.fc2.bias",   m.h_fc2_b);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "halt.pass_bias",  m.h_pass_bias);
    }

    if (m.has_skip_gate) {
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "skip.norm_m",     m.s_norm_m);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "skip.norm_d",     m.s_norm_d);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "skip.fc1.weight", m.s_fc1_w);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "skip.fc1.bias",   m.s_fc1_b);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "skip.fc2.weight", m.s_fc2_w);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "skip.fc2.bias",   m.s_fc2_b);
    }

    if (m.has_momentum) {
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "mom_base", m.mom_base);
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "mom_pass", m.mom_pass);
    }

    // Discover and load all LoRA tensors (`lora.<il>.<proj>.<part>`)
    static const std::regex lora_re(R"(^lora\.(\d+)\.([a-z_]+)\.(lora_a|lora_b|pass_delta|rem_delta)$)");
    const int64_t n_tensors = gguf_get_n_tensors(gctx.get());
    for (int64_t i = 0; i < n_tensors; ++i) {
        const std::string tname = gguf_get_tensor_name(gctx.get(), i);
        std::smatch sm;
        if (!std::regex_match(tname, sm, lora_re)) {
            continue;
        }
        const int32_t il = std::stoi(sm[1].str());
        const std::string proj = sm[2].str();
        const std::string part = sm[3].str();
        const std::string key  = std::to_string(il) + ":" + proj;
        auto & le = m.loras[key];
        le.layer   = il;
        le.proj    = proj;
        le.is_coda = (il >= m.core_end);
        le.rank    = le.is_coda ? m.coda_lora_rank : m.lora_rank;
        le.scale   = m.lora_alpha / (float) std::max(1, le.rank);

        ggml_tensor * mt = ggml_get_tensor(ctx_meta, tname.c_str());
        if (part == "lora_a") {
            ok &= load_tensor_f32(gctx.get(), fp, data_off, tname, le.a);
            if (mt) {
                le.in_dim = (int32_t) mt->ne[0];
                le.rank   = (int32_t) mt->ne[1];
                le.scale  = m.lora_alpha / (float) std::max(1, le.rank);
            }
        } else if (part == "lora_b") {
            ok &= load_tensor_f32(gctx.get(), fp, data_off, tname, le.b);
            if (mt) {
                le.out_dim = (int32_t) mt->ne[1];
            }
        } else if (part == "pass_delta") {
            ok &= load_tensor_f32(gctx.get(), fp, data_off, tname, le.pass_delta);
        } else if (part == "rem_delta") {
            ok &= load_tensor_f32(gctx.get(), fp, data_off, tname, le.rem_delta);
        }
    }

    std::fclose(fp);
    if (!ok) {
        return nullptr;
    }

    LLAMA_LOG_INFO("%s: loaded '%s' (d=%d, core=[%d,%d), T=%d, shared_gdn=%d, skip=%d, halt=%d, loras=%zu)\n",
        __func__, path.c_str(), m.d_model, m.core_start, m.core_end, m.t_max,
        (int) m.shared_gdn, (int) m.has_skip_gate, (int) m.has_halt_head, m.loras.size());
    return res;
}

// ============================================================================
// Exact CPU evaluators (bit-parity with `looper/model.py`)
// ============================================================================

float llama_loop::eval_skip_gate(const float * m0, const float * anchor) const {
    const auto & m = *pimpl;
    if (!m.has_skip_gate) {
        return 0.0f;
    }
    const int32_t d = m.d_model;
    thread_local std::vector<float> dm, feat, h;
    dm.resize((size_t) d);
    double m_sq = 0.0, a_sq = 0.0, d_sq = 0.0, dot = 0.0;
    for (int32_t i = 0; i < d; ++i) {
        const double mv = m0[i];
        const double av = anchor[i];
        const double dv = mv - av;
        dm[(size_t) i] = (float) dv;
        m_sq += mv * mv;
        a_sq += av * av;
        d_sq += dv * dv;
        dot  += mv * av;
    }
    const double m_norm    = std::max(1e-6, std::sqrt(m_sq));
    const double a_norm    = std::max(1e-6, std::sqrt(a_sq));
    const double rel_shift = std::sqrt(d_sq) / m_norm;
    const double cos_v     = dot / (m_norm * a_norm);
    const double rms_m     = std::sqrt(m_sq / (double) d + 1e-6);

    feat.resize((size_t) (2 * d + 3));
    rmsnorm_vec(m0,        m.s_norm_m.data(), d, feat.data());
    rmsnorm_vec(dm.data(), m.s_norm_d.data(), d, feat.data() + d);
    feat[(size_t) (2 * d + 0)] = (float) std::log(rel_shift + 1e-4);
    feat[(size_t) (2 * d + 1)] = (float) cos_v;
    feat[(size_t) (2 * d + 2)] = (float) std::log(rms_m + 1e-4);

    h.resize((size_t) m.skip_hidden);
    linear_vec(feat.data(), m.s_fc1_w.data(), m.s_fc1_b.data(), 2 * d + 3, m.skip_hidden, h.data());
    for (int32_t i = 0; i < m.skip_hidden; ++i) {
        h[(size_t) i] = fast_silu(h[(size_t) i]);
    }
    float logit = 0.0f;
    linear_vec(h.data(), m.s_fc2_w.data(), m.s_fc2_b.data(), m.skip_hidden, 1, &logit);
    return fast_sigmoid(logit);
}

llama_loop_halt_out llama_loop::eval_halt_head(const float * m_p, const float * m_prev, int32_t pi) const {
    const auto & m = *pimpl;
    llama_loop_halt_out out;
    const int32_t d = m.d_model;
    thread_local std::vector<float> dm, feat, h;
    dm.resize((size_t) d);
    double mp_sq = 0.0, d_sq = 0.0;
    for (int32_t i = 0; i < d; ++i) {
        const double mv = m_p[i];
        const double dv = mv - (double) m_prev[i];
        dm[(size_t) i] = (float) dv;
        mp_sq += mv * mv;
        d_sq  += dv * dv;
    }
    const double sn = std::sqrt(d_sq) / std::max(1e-6, std::sqrt(mp_sq));
    out.step_norm = (float) sn;
    if (!m.has_halt_head) {
        return out;
    }
    const int32_t slot = std::clamp(pi, 0, m.slots - 1);
    feat.resize((size_t) (2 * d + 1));
    rmsnorm_vec(m_p,       m.h_norm_m.data(), d, feat.data());
    rmsnorm_vec(dm.data(), m.h_norm_d.data(), d, feat.data() + d);
    feat[(size_t) (2 * d)] = (float) std::log(sn + 1e-4);

    h.resize((size_t) m.halt_hidden);
    linear_vec(feat.data(), m.h_fc1_w.data(), m.h_fc1_b.data(), 2 * d + 1, m.halt_hidden, h.data());
    for (int32_t i = 0; i < m.halt_hidden; ++i) {
        h[(size_t) i] = fast_silu(h[(size_t) i]);
    }
    float logit = 0.0f;
    linear_vec(h.data(), m.h_fc2_w.data(), m.h_fc2_b.data(), m.halt_hidden, 1, &logit);
    logit += m.h_pass_bias[(size_t) slot];
    out.prob = fast_sigmoid(logit);
    return out;
}

void llama_loop::eval_workspace_entry(const float * m_prev, const float * anchor, int32_t pi, int32_t ri, float * out) const {
    const auto & m = *pimpl;
    const int32_t d  = m.d_model;
    const int32_t ps = std::clamp(pi, 0, m.slots - 1);
    const int32_t rs = std::clamp(ri, 0, m.slots - 1);

    std::vector<float> ns_na((size_t) (2 * d));
    rmsnorm_vec(m_prev, m.e_norm_s.data(), d, ns_na.data());
    rmsnorm_vec(anchor, m.e_norm_a.data(), d, ns_na.data() + d);

    const float rms_ratio = rms_val(anchor, d, 1e-6f) / rms_val(ns_na.data(), d, 1e-6f);

    std::vector<float> mid((size_t) m.entry_rank), delta((size_t) d);
    linear_vec(ns_na.data(), m.e_entry_a.data(), nullptr, 2 * d, m.entry_rank, mid.data());
    linear_vec(mid.data(),   m.e_entry_b.data(), nullptr, m.entry_rank, d, delta.data());

    for (int32_t i = 0; i < d; ++i) {
        float gs = m.e_g_state_base[(size_t) i] + m.e_g_state_pass[(size_t) ps * (size_t) d + (size_t) i];
        float gm = m.e_g_mix_base[(size_t) i]   + m.e_g_mix_pass[(size_t) ps * (size_t) d + (size_t) i];
        if (m.use_rem) {
            gs += m.e_g_state_rem[(size_t) rs * (size_t) d + (size_t) i];
            gm += m.e_g_mix_rem[(size_t) rs * (size_t) d + (size_t) i];
        }
        const float s_hat = ns_na[(size_t) i] * rms_ratio;
        out[i] = anchor[i] + std::tanh(gs) * (s_hat - anchor[i]) + gm * delta[(size_t) i];
    }
}

void llama_loop::eval_mixer(int32_t k, const float * x, const float * m_prev, int32_t pi, int32_t ri, float * out) const {
    const auto & m  = *pimpl;
    const auto & mx = m.mixers[(size_t) k];
    const int32_t d  = m.d_model;
    const int32_t ps = std::clamp(pi, 0, m.slots - 1);
    const int32_t rs = std::clamp(ri, 0, m.slots - 1);

    std::vector<float> nm((size_t) d), mid((size_t) m.mixer_rank), dlt((size_t) d);
    rmsnorm_vec(m_prev, mx.norm.data(), d, nm.data());
    linear_vec(nm.data(),  mx.mix_a.data(), nullptr, d, m.mixer_rank, mid.data());
    linear_vec(mid.data(), mx.mix_b.data(), nullptr, m.mixer_rank, d, dlt.data());

    for (int32_t i = 0; i < d; ++i) {
        float g  = mx.gamma[(size_t) i]       + mx.gamma_pass[(size_t) ps * (size_t) d + (size_t) i];
        float dk = mx.delta_kappa[(size_t) i] + mx.dkappa_pass[(size_t) ps * (size_t) d + (size_t) i];
        if (m.use_rem) {
            g  += mx.gamma_rem[(size_t) rs * (size_t) d + (size_t) i];
            dk += mx.dkappa_rem[(size_t) rs * (size_t) d + (size_t) i];
        }
        out[i] = x[i] + dk * x[i] + g * dlt[(size_t) i];
    }
}

void llama_loop::eval_loopcd(const float * m_last, const float * m_ref, int32_t d, float omega, float * out) {
    if (omega == 0.0f) {
        std::memcpy(out, m_last, (size_t) d * sizeof(float));
        return;
    }
    for (int32_t i = 0; i < d; ++i) {
        out[i] = m_last[i] + omega * (m_last[i] - m_ref[i]);
    }
    const float ratio = rms_val(m_last, d, 1e-6f) / rms_val(out, d, 1e-6f);
    for (int32_t i = 0; i < d; ++i) {
        out[i] *= ratio;
    }
}

bool llama_loop::eval_lora_delta(
        int32_t il,
        const std::string & proj,
        const float * x,
        int32_t pi,
        int32_t ri,
        bool coda,
        std::vector<float> & out_delta) const {
    const auto & m = *pimpl;
    const std::string key = std::to_string(il) + ":" + proj;
    auto it = m.loras.find(key);
    if (it == m.loras.end()) {
        return false;
    }
    const auto & le = it->second;
    if (le.is_coda && !coda) {
        return false;
    }
    if (!le.is_coda && pi < 0) {
        return false;
    }

    std::vector<float> r((size_t) le.rank);
    linear_vec(x, le.a.data(), nullptr, le.in_dim, le.rank, r.data());
    if (!le.is_coda) {
        const int32_t ps = std::clamp(pi, 0, m.slots - 1);
        const int32_t rs = std::clamp(ri, 0, m.slots - 1);
        for (int32_t j = 0; j < le.rank; ++j) {
            float gate = 1.0f;
            if (!le.pass_delta.empty()) {
                gate += le.pass_delta[(size_t) ps * (size_t) le.rank + (size_t) j];
            }
            if (m.use_rem && !le.rem_delta.empty()) {
                gate += le.rem_delta[(size_t) rs * (size_t) le.rank + (size_t) j];
            }
            r[(size_t) j] *= gate;
        }
    }
    out_delta.resize((size_t) le.out_dim);
    linear_vec(r.data(), le.b.data(), nullptr, le.rank, le.out_dim, out_delta.data());
    for (float & v : out_delta) {
        v *= le.scale;
    }
    return true;
}

// ============================================================================
// Device weight upload + GGML graph builders (CUDA / ROCm / Vulkan / CPU)
// ============================================================================

bool llama_loop::attach_model(const llama_model * model, ggml_backend_t backend) {
    auto & m = *pimpl;
    const int32_t d = m.d_model;
    const int32_t core_len = m.core_end - m.core_start;
    const int32_t S = m.slots;

    // Count tensors needed in dev_ctx
    const size_t n_tensors_est =
        (size_t) (4 + 2 * S + core_len * (3 + 2 * S)) + m.loras.size() * (size_t) (2 + S) + 64;
    ggml_init_params gp = {
        /*mem_size=*/   n_tensors_est * ggml_tensor_overhead(),
        /*mem_buffer=*/ nullptr,
        /*no_alloc=*/   true,
    };
    m.dev_ctx.reset(ggml_init(gp));
    if (!m.dev_ctx) {
        return false;
    }
    ggml_context * ctx = m.dev_ctx.get();

    struct upload_job {
        ggml_tensor * dst;
        std::vector<float> data_f32;
        std::vector<ggml_fp16_t> data_f16;
    };
    std::vector<upload_job> jobs;
    auto make_1d = [&](const std::vector<float> & v) -> ggml_tensor * {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) v.size());
        jobs.push_back({ t, v, {} });
        return t;
    };
    auto make_2d = [&](int64_t ne0, int64_t ne1, const std::vector<float> & v) -> ggml_tensor * {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ne0, ne1);
        std::vector<ggml_fp16_t> v16(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            v16[i] = ggml_fp32_to_fp16(v[i]);
        }
        jobs.push_back({ t, {}, std::move(v16) });
        return t;
    };

    // WorkspaceEntry tensors
    m.dev_e_norm_s  = make_1d(m.e_norm_s);
    m.dev_e_norm_a  = make_1d(m.e_norm_a);
    m.dev_e_entry_a = make_2d(2 * d, m.entry_rank, m.e_entry_a);
    m.dev_e_entry_b = make_2d(m.entry_rank, d, m.e_entry_b);
    m.dev_e_gs_pass.resize((size_t) S);
    m.dev_e_gm_pass.resize((size_t) S);
    for (int32_t pi = 0; pi < S; ++pi) {
        std::vector<float> gs((size_t) d), gm((size_t) d);
        for (int32_t i = 0; i < d; ++i) {
            gs[(size_t) i] = std::tanh(m.e_g_state_base[(size_t) i] + m.e_g_state_pass[(size_t) pi * (size_t) d + (size_t) i]);
            gm[(size_t) i] = m.e_g_mix_base[(size_t) i] + m.e_g_mix_pass[(size_t) pi * (size_t) d + (size_t) i];
        }
        m.dev_e_gs_pass[(size_t) pi] = make_1d(gs);
        m.dev_e_gm_pass[(size_t) pi] = make_1d(gm);
    }

    // Per-core-layer Mixer tensors
    m.dev_mixers.resize((size_t) core_len);
    for (int32_t k = 0; k < core_len; ++k) {
        const auto & mx = m.mixers[(size_t) k];
        auto & dm       = m.dev_mixers[(size_t) k];
        dm.norm  = make_1d(mx.norm);
        dm.mix_a = make_2d(d, m.mixer_rank, mx.mix_a);
        dm.mix_b = make_2d(m.mixer_rank, d, mx.mix_b);
        dm.g_pass.resize((size_t) S);
        dm.dk_pass.resize((size_t) S);
        for (int32_t pi = 0; pi < S; ++pi) {
            std::vector<float> gv((size_t) d), dkv((size_t) d);
            for (int32_t i = 0; i < d; ++i) {
                gv[(size_t) i]  = mx.gamma[(size_t) i] + mx.gamma_pass[(size_t) pi * (size_t) d + (size_t) i];
                dkv[(size_t) i] = 1.0f + mx.delta_kappa[(size_t) i] + mx.dkappa_pass[(size_t) pi * (size_t) d + (size_t) i];
            }
            dm.g_pass[(size_t) pi]  = make_1d(gv);
            dm.dk_pass[(size_t) pi] = make_1d(dkv);
        }
    }

    // Bind LoRAs to the exact base tensor names on `model` (handling fused wqkv_z and ssm_beta_alpha_cat)
    m.dev_loras.clear();
    auto register_lora = [&](const std::string & tensor_name, const lora_entry & le, int32_t pad_out_dim = 0) {
        const int32_t out_d = pad_out_dim > le.out_dim ? pad_out_dim : le.out_dim;
        device_lora_binding bind;
        bind.is_coda = le.is_coda;
        bind.a = make_2d(le.in_dim, le.rank, le.a);

        auto bake_b = [&](int32_t pi) -> std::vector<float> {
            // Note: ggml_mul_mat(b, a_cur) requires b to have ne[0] = rank, ne[1] = out_d (matches row-major [out_d, rank]).
            std::vector<float> bout((size_t) out_d * (size_t) le.rank, 0.0f);
            for (int32_t o = 0; o < le.out_dim; ++o) {
                for (int32_t r = 0; r < le.rank; ++r) {
                    float g = le.scale;
                    if (!le.is_coda && pi >= 0 && !le.pass_delta.empty()) {
                        g *= (1.0f + le.pass_delta[(size_t) pi * (size_t) le.rank + (size_t) r]);
                    }
                    bout[(size_t) o * (size_t) le.rank + (size_t) r] = le.b[(size_t) o * (size_t) le.rank + (size_t) r] * g;
                }
            }
            return bout;
        };

        if (le.is_coda) {
            bind.b_coda = make_2d(le.rank, out_d, bake_b(-1));
        } else {
            bind.b_pass.resize((size_t) S);
            for (int32_t pi = 0; pi < S; ++pi) {
                bind.b_pass[(size_t) pi] = make_2d(le.rank, out_d, bake_b(pi));
            }
        }
        m.dev_loras[tensor_name] = std::move(bind);
    };

    for (const auto & kv : m.loras) {
        const auto & le = kv.second;
        const int32_t il = le.layer;
        if (model != nullptr) {
            if (il < 0 || il >= (int32_t) model->layers.size()) {
                continue;
            }
            const auto & layer = model->layers[(size_t) il];
            if (le.proj == "attn_qkv" && layer.wqkv_z != nullptr) {
                // Fused wqkv_z = [qkv, z]: pad lora_b with zeros for the z rows
                register_lora(layer.wqkv_z->name, le, (int32_t) layer.wqkv_z->ne[1]);
                continue;
            }
            if ((le.proj == "ssm_beta" || le.proj == "ssm_alpha") && layer.ssm_beta_alpha_cat != nullptr) {
                // Handled together below once per layer
                continue;
            }
        }
        const std::string tname = "blk." + std::to_string(il) + "." + le.proj + ".weight";
        register_lora(tname, le, 0);
    }

    // Handle fused ssm_beta_alpha_cat = [beta (0..nv), alpha (nv..2*nv)] by stacking rank-r + rank-r -> rank-2r
    if (model != nullptr) for (int32_t il = m.core_start; il < (int32_t) model->layers.size(); ++il) {
        const auto & layer = model->layers[(size_t) il];
        if (!layer.ssm_beta_alpha_cat) {
            continue;
        }
        auto it_b = m.loras.find(std::to_string(il) + ":ssm_beta");
        auto it_a = m.loras.find(std::to_string(il) + ":ssm_alpha");
        if (it_b == m.loras.end() && it_a == m.loras.end()) {
            continue;
        }
        const auto & ref = (it_b != m.loras.end()) ? it_b->second : it_a->second;
        const int32_t nv = (int32_t) (layer.ssm_beta_alpha_cat->ne[1] / 2);
        const int32_t rb = (it_b != m.loras.end()) ? it_b->second.rank : 0;
        const int32_t ra = (it_a != m.loras.end()) ? it_a->second.rank : 0;
        const int32_t rt = rb + ra;

        std::vector<float> a_cat((size_t) rt * (size_t) ref.in_dim, 0.0f);
        if (it_b != m.loras.end()) {
            std::memcpy(a_cat.data(), it_b->second.a.data(), it_b->second.a.size() * sizeof(float));
        }
        if (it_a != m.loras.end()) {
            std::memcpy(a_cat.data() + (size_t) rb * (size_t) ref.in_dim, it_a->second.a.data(), it_a->second.a.size() * sizeof(float));
        }

        device_lora_binding bind;
        bind.is_coda = ref.is_coda;
        bind.a = make_2d(ref.in_dim, rt, a_cat);
        auto bake_cat = [&](int32_t pi) -> std::vector<float> {
            std::vector<float> b_cat((size_t) (2 * nv) * (size_t) rt, 0.0f);
            if (it_b != m.loras.end()) {
                const auto & lb = it_b->second;
                for (int32_t o = 0; o < std::min(nv, lb.out_dim); ++o) {
                    for (int32_t r = 0; r < rb; ++r) {
                        float g = lb.scale;
                        if (!lb.is_coda && pi >= 0 && !lb.pass_delta.empty()) {
                            g *= (1.0f + lb.pass_delta[(size_t) pi * (size_t) rb + (size_t) r]);
                        }
                        b_cat[(size_t) o * (size_t) rt + (size_t) r] = lb.b[(size_t) o * (size_t) rb + (size_t) r] * g;
                    }
                }
            }
            if (it_a != m.loras.end()) {
                const auto & la = it_a->second;
                for (int32_t o = 0; o < std::min(nv, la.out_dim); ++o) {
                    for (int32_t r = 0; r < ra; ++r) {
                        float g = la.scale;
                        if (!la.is_coda && pi >= 0 && !la.pass_delta.empty()) {
                            g *= (1.0f + la.pass_delta[(size_t) pi * (size_t) ra + (size_t) r]);
                        }
                        b_cat[(size_t) (nv + o) * (size_t) rt + (size_t) (rb + r)] = la.b[(size_t) o * (size_t) ra + (size_t) r] * g;
                    }
                }
            }
            return b_cat;
        };
        if (ref.is_coda) {
            bind.b_coda = make_2d(rt, 2 * nv, bake_cat(-1));
        } else {
            bind.b_pass.resize((size_t) S);
            for (int32_t pi = 0; pi < S; ++pi) {
                bind.b_pass[(size_t) pi] = make_2d(rt, 2 * nv, bake_cat(pi));
            }
        }
        m.dev_loras[layer.ssm_beta_alpha_cat->name] = std::move(bind);
    }

    ggml_backend_buffer_type_t buft = backend ? ggml_backend_get_default_buffer_type(backend) : ggml_backend_cpu_buffer_type();
    m.dev_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft));
    if (!m.dev_buf) {
        return false;
    }
    for (const auto & j : jobs) {
        if (!j.data_f16.empty()) {
            ggml_backend_tensor_set(j.dst, j.data_f16.data(), 0, j.data_f16.size() * sizeof(ggml_fp16_t));
        } else {
            ggml_backend_tensor_set(j.dst, j.data_f32.data(), 0, j.data_f32.size() * sizeof(float));
        }
    }
    return true;
}

ggml_tensor * llama_loop::build_workspace_entry(
        ggml_context * ctx0,
        ggml_tensor * m_prev,
        ggml_tensor * anchor,
        int32_t pi,
        int32_t /*ri*/) const {
    const auto & m = *pimpl;
    const int32_t ps = std::clamp(pi, 0, m.slots - 1);

    ggml_tensor * ns = ggml_mul(ctx0, ggml_rms_norm(ctx0, m_prev, 1e-5f), m.dev_e_norm_s);
    ggml_tensor * na = ggml_mul(ctx0, ggml_rms_norm(ctx0, anchor, 1e-5f), m.dev_e_norm_a);

    // Exact RMS-matched projection via unit-RMS normalization:
    // rms(x) = ||x||_2 / sqrt(d) -> s_hat = rms_norm(ns, 1e-6) * sqrt(mean(anchor^2))
    ggml_tensor * ns_unit  = ggml_rms_norm(ctx0, ns, 1e-6f);
    ggml_tensor * a_sq_m   = ggml_mean(ctx0, ggml_sqr(ctx0, anchor));
    ggml_tensor * a_rms    = ggml_sqrt(ctx0, a_sq_m);
    ggml_tensor * s_hat    = ggml_mul(ctx0, ns_unit, a_rms);

    ggml_tensor * ns_na    = ggml_concat(ctx0, ns, na, 0);
    ggml_tensor * delta    = ggml_mul_mat(ctx0, m.dev_e_entry_b, ggml_mul_mat(ctx0, m.dev_e_entry_a, ns_na));
    ggml_tensor * s_term   = ggml_mul(ctx0, ggml_sub(ctx0, s_hat, anchor), m.dev_e_gs_pass[(size_t) ps]);
    ggml_tensor * m_term   = ggml_mul(ctx0, delta, m.dev_e_gm_pass[(size_t) ps]);
    return ggml_add(ctx0, ggml_add(ctx0, anchor, s_term), m_term);
}

ggml_tensor * llama_loop::build_mixer(
        ggml_context * ctx0,
        int32_t k,
        ggml_tensor * x,
        ggml_tensor * m_prev,
        int32_t pi,
        int32_t /*ri*/) const {
    const auto & m  = *pimpl;
    const auto & dm = m.dev_mixers[(size_t) k];
    const int32_t ps = std::clamp(pi, 0, m.slots - 1);

    ggml_tensor * nm  = ggml_mul(ctx0, ggml_rms_norm(ctx0, m_prev, 1e-5f), dm.norm);
    ggml_tensor * dlt = ggml_mul_mat(ctx0, dm.mix_b, ggml_mul_mat(ctx0, dm.mix_a, nm));
    ggml_tensor * xs  = ggml_mul(ctx0, x, dm.dk_pass[(size_t) ps]);
    ggml_tensor * gs  = ggml_mul(ctx0, dlt, dm.g_pass[(size_t) ps]);
    return ggml_add(ctx0, xs, gs);
}

ggml_tensor * llama_loop::build_lora_delta(
        ggml_context * ctx0,
        ggml_tensor * w,
        ggml_tensor * cur,
        ggml_tensor * res,
        const llama_loop_exec_state & state) const {
    if (!w) {
        return res;
    }
    const auto & m = *pimpl;
    auto it = m.dev_loras.find(w->name);
    if (it == m.dev_loras.end()) {
        return res;
    }
    const auto & bind = it->second;
    ggml_tensor * b = nullptr;
    if (bind.is_coda) {
        if (!state.coda_on) {
            return res;
        }
        b = bind.b_coda;
    } else {
        if (state.pi < 0) {
            return res;
        }
        const int32_t ps = std::clamp(state.pi, 0, m.slots - 1);
        b = bind.b_pass[(size_t) ps];
    }
    if (!b || !bind.a) {
        return res;
    }
    ggml_tensor * delta = ggml_mul_mat(ctx0, b, ggml_mul_mat(ctx0, bind.a, cur));
    return ggml_add(ctx0, res, delta);
}
