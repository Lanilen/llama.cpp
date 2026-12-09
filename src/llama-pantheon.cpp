#include "llama-pantheon.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <regex>
#include <unordered_map>
#include <unordered_set>
#include <unordered_map>

// ============================================================================
// Recurrent / GDN host snapshot, features, and norm-preserved gated rewind API
// ============================================================================

struct llama_recr_snap {
    struct layer_snap {
        int32_t layer_idx  = -1;
        int32_t n_heads    = 0;
        int32_t head_elems = 0;
        std::vector<uint8_t> r_bytes; // raw conv state bytes for the sequence cell
        std::vector<float>   s_f32;   // float32 matrix state [n_heads * head_elems]
    };
    std::vector<layer_snap> layers;
};

static llama_memory_recurrent * get_recr_mem(const llama_context * ctx, llama_kv_cache ** out_attn = nullptr) {
    if (out_attn) {
        *out_attn = nullptr;
    }
    if (!ctx) {
        return nullptr;
    }
    llama_memory_t mem = ctx->get_memory();
    if (!mem) {
        return nullptr;
    }
    if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
        if (out_attn) {
            *out_attn = hyb->get_mem_attn();
        }
        return hyb->get_mem_recr();
    }
    return dynamic_cast<llama_memory_recurrent *>(mem);
}

static int32_t find_seq_cell(const llama_memory_recurrent * mr, llama_seq_id seq_id) {
    if (!mr) {
        return -1;
    }
    for (uint32_t c = 0; c < mr->cells.size(); ++c) {
        if (mr->cells[c].has_seq_id(seq_id)) {
            return (int32_t) c;
        }
    }
    return -1;
}

static void read_tensor_row_f32(ggml_tensor * t, int32_t row, int64_t n_elems, std::vector<float> & dst) {
    dst.resize((size_t) n_elems);
    const size_t row_bytes = ggml_row_size(t->type, n_elems);
    const size_t offset    = (size_t) row * t->nb[1];
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst.data(), offset, row_bytes);
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t) n_elems);
        ggml_backend_tensor_get(t, tmp.data(), offset, row_bytes);
        for (int64_t i = 0; i < n_elems; ++i) {
            dst[(size_t) i] = ggml_fp16_to_fp32(tmp[(size_t) i]);
        }
    } else {
        std::fill(dst.begin(), dst.end(), 0.0f);
    }
}

static void write_tensor_row_f32(ggml_tensor * t, int32_t row, const std::vector<float> & src) {
    const int64_t n_elems  = (int64_t) src.size();
    const size_t row_bytes = ggml_row_size(t->type, n_elems);
    const size_t offset    = (size_t) row * t->nb[1];
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, src.data(), offset, row_bytes);
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t) n_elems);
        for (int64_t i = 0; i < n_elems; ++i) {
            tmp[(size_t) i] = ggml_fp32_to_fp16(src[(size_t) i]);
        }
        ggml_backend_tensor_set(t, tmp.data(), offset, row_bytes);
    }
}

int32_t llama_recr_n_layers(const struct llama_context * ctx) {
    const llama_memory_recurrent * mr = get_recr_mem(ctx);
    if (!mr) {
        return 0;
    }
    int32_t n = 0;
    for (ggml_tensor * s : mr->s_l) {
        if (s != nullptr) {
            ++n;
        }
    }
    return n;
}

int32_t llama_recr_n_heads(const struct llama_context * ctx) {
    if (!ctx || llama_recr_n_layers(ctx) == 0) {
        return 0;
    }
    const auto & hp = ctx->get_model().hparams;
    return hp.ssm_dt_rank > 0 ? (int32_t) hp.ssm_dt_rank : 1;
}

struct llama_recr_snap * llama_recr_snap_capture(struct llama_context * ctx, llama_seq_id seq_id) {
    llama_memory_recurrent * mr = get_recr_mem(ctx);
    if (!mr) {
        return nullptr;
    }
    ctx->synchronize();
    const int32_t cell = find_seq_cell(mr, seq_id);
    if (cell < 0) {
        return nullptr;
    }
    const auto & hp        = ctx->get_model().hparams;
    const int32_t n_heads  = hp.ssm_dt_rank > 0 ? (int32_t) hp.ssm_dt_rank : 1;
    const int64_t n_embd_s = hp.n_embd_s();
    const int32_t h_elems  = n_heads > 0 ? (int32_t) (n_embd_s / n_heads) : (int32_t) n_embd_s;

    auto * snap = new llama_recr_snap();
    for (size_t il = 0; il < mr->s_l.size(); ++il) {
        ggml_tensor * s = mr->s_l[il];
        ggml_tensor * r = mr->r_l[il];
        if (!s && !r) {
            continue;
        }
        llama_recr_snap::layer_snap ls;
        ls.layer_idx  = (int32_t) il;
        ls.n_heads    = n_heads;
        ls.head_elems = h_elems;
        if (r) {
            const size_t r_bytes = r->nb[1];
            ls.r_bytes.resize(r_bytes);
            ggml_backend_tensor_get(r, ls.r_bytes.data(), (size_t) cell * r_bytes, r_bytes);
        }
        if (s) {
            read_tensor_row_f32(s, cell, n_embd_s, ls.s_f32);
        }
        snap->layers.push_back(std::move(ls));
    }
    return snap;
}

void llama_recr_snap_free(struct llama_recr_snap * snap) {
    delete snap;
}

void llama_pantheon::blend_gdn_norm_preserved(
        const float * s_t0,
        const float * s_t2,
        const float * head_alphas,
        int32_t n_heads,
        int32_t head_elems,
        float default_alpha,
        bool norm_preserve,
        float * out) {
    for (int32_t h = 0; h < n_heads; ++h) {
        const float a = head_alphas ? head_alphas[h] : default_alpha;
        const float one_m_a = 1.0f - a;
        const float * p0 = s_t0 + (size_t) h * (size_t) head_elems;
        const float * p2 = s_t2 ? (s_t2 + (size_t) h * (size_t) head_elems) : nullptr;
        float * dst = out + (size_t) h * (size_t) head_elems;

        if (!p2) {
            std::memcpy(dst, p0, (size_t) head_elems * sizeof(float));
            continue;
        }

        double orig_sq = 0.0;
        double new_sq  = 0.0;
        for (int32_t i = 0; i < head_elems; ++i) {
            const float v0 = p0[i];
            const float vn = one_m_a * v0 + a * p2[i];
            dst[i] = vn;
            orig_sq += (double) v0 * (double) v0;
            new_sq  += (double) vn * (double) vn;
        }

        if (norm_preserve) {
            const double orig_norm = std::sqrt(orig_sq);
            const double new_norm  = std::sqrt(new_sq);
            if (orig_norm > 1e-6 && new_norm > 1e-6) {
                const float scale = (float) (orig_norm / new_norm);
                for (int32_t i = 0; i < head_elems; ++i) {
                    dst[i] *= scale;
                }
            }
        }
    }
}

bool llama_recr_rewind_blend(
              struct llama_context * ctx,
                      llama_seq_id   seq_id,
                         llama_pos   target_pos_end,
        const struct llama_recr_snap * snap_t0,
        const struct llama_recr_snap * snap_t2,
                       const float * per_head_alpha,
                           int32_t   n_alphas,
                             float   default_alpha,
                              bool   norm_preserve) {
    if (!ctx) {
        return false;
    }
    ctx->synchronize();
    llama_kv_cache * attn = nullptr;
    llama_memory_recurrent * mr = get_recr_mem(ctx, &attn);

    // Pure-KV model: standard sequence truncation.
    if (!mr) {
        llama_memory_t mem = ctx->get_memory();
        return mem ? mem->seq_rm(seq_id, target_pos_end, -1) : false;
    }

    // Hybrid model: truncate attention KV cache to [0, target_pos_end).
    if (attn) {
        if (!attn->seq_rm(seq_id, target_pos_end, -1)) {
            return false;
        }
    }

    if (!snap_t0) {
        return false;
    }
    const int32_t cell = find_seq_cell(mr, seq_id);
    if (cell < 0) {
        return false;
    }

    std::vector<float> blended;
    for (size_t li = 0; li < snap_t0->layers.size(); ++li) {
        const auto & l0 = snap_t0->layers[li];
        const auto * l2 = (snap_t2 && li < snap_t2->layers.size() && snap_t2->layers[li].layer_idx == l0.layer_idx)
                              ? &snap_t2->layers[li]
                              : nullptr;
        const int32_t il = l0.layer_idx;
        if (il < 0 || (size_t) il >= mr->s_l.size()) {
            continue;
        }
        // Conv state strictly hard-restored to t0 (preserves local token syntax at splice).
        if (mr->r_l[il] && !l0.r_bytes.empty()) {
            const size_t r_bytes = mr->r_l[il]->nb[1];
            if (l0.r_bytes.size() == r_bytes) {
                ggml_backend_tensor_set(mr->r_l[il], l0.r_bytes.data(), (size_t) cell * r_bytes, r_bytes);
            }
        }
        // Matrix state: norm-preserved per-head gated blend (1 - a) * S(t0) + a * S(t2).
        if (mr->s_l[il] && !l0.s_f32.empty()) {
            blended.resize(l0.s_f32.size());
            const float * alphas_l = nullptr;
            const int32_t offset_a = (int32_t) li * l0.n_heads;
            if (per_head_alpha && offset_a + l0.n_heads <= n_alphas) {
                alphas_l = per_head_alpha + offset_a;
            }
            llama_pantheon::blend_gdn_norm_preserved(
                l0.s_f32.data(),
                (l2 && l2->s_f32.size() == l0.s_f32.size()) ? l2->s_f32.data() : nullptr,
                alphas_l,
                l0.n_heads,
                l0.head_elems,
                default_alpha,
                norm_preserve,
                blended.data());
            write_tensor_row_f32(mr->s_l[il], cell, blended);
        }
    }

    mr->cells[(size_t) cell].pos     = target_pos_end - 1;
    mr->cells[(size_t) cell].rs_max  = 0;
    mr->cells[(size_t) cell].rs_pend = 0;
    mr->cells[(size_t) cell].rs_rep  = 0;
    return true;
}

int32_t llama_recr_state_features(
              struct llama_context * ctx,
                      llama_seq_id   seq_id,
        const struct llama_recr_snap * snap_t0,
             struct llama_recr_snap ** prev_s_inout,
                             float * out_feat,
                           int32_t   max_feat) {
    llama_memory_recurrent * mr = get_recr_mem(ctx);
    if (!mr) {
        return 0;
    }
    auto * cur = llama_recr_snap_capture(ctx, seq_id);
    if (!cur) {
        return 0;
    }
    const llama_recr_snap * prev = prev_s_inout ? *prev_s_inout : nullptr;
    int32_t written = 0;

    for (size_t li = 0; li < cur->layers.size(); ++li) {
        if (written + 4 > max_feat) {
            break;
        }
        const auto & lc = cur->layers[li];
        const size_t n  = lc.s_f32.size();
        double s_sq = 0.0;
        for (size_t i = 0; i < n; ++i) {
            s_sq += (double) lc.s_f32[i] * (double) lc.s_f32[i];
        }
        const double s_norm = std::max(1e-6, std::sqrt(s_sq));
        const float log_norm = (float) std::log1p(s_norm);

        float drift = 0.0f;
        float rot   = 0.0f;
        if (snap_t0 && li < snap_t0->layers.size() && snap_t0->layers[li].s_f32.size() == n) {
            const auto & s0 = snap_t0->layers[li].s_f32;
            double s0_sq = 0.0, d_sq = 0.0, dot = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double a = lc.s_f32[i];
                const double b = s0[i];
                const double d = a - b;
                s0_sq += b * b;
                d_sq  += d * d;
                dot   += a * b;
            }
            const double s0_norm = std::max(1e-6, std::sqrt(s0_sq));
            drift = (float) (std::sqrt(d_sq) / s0_norm);
            const double cos_v = std::clamp(dot / (s_norm * s0_norm), -1.0, 1.0);
            rot = (float) (1.0 - cos_v);
        }

        float shock = 0.0f;
        if (prev && li < prev->layers.size() && prev->layers[li].s_f32.size() == n) {
            const auto & sp = prev->layers[li].s_f32;
            double d_sq = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double d = (double) lc.s_f32[i] - (double) sp[i];
                d_sq += d * d;
            }
            shock = (float) (std::sqrt(d_sq) / s_norm);
        }

        out_feat[written++] = log_norm;
        out_feat[written++] = drift;
        out_feat[written++] = rot;
        out_feat[written++] = shock;
    }

    if (prev_s_inout) {
        delete *prev_s_inout;
        *prev_s_inout = cur;
    } else {
        delete cur;
    }
    return written;
}

// ============================================================================
// Pure CPU neural math matching `pantheon.model` (`Expert`, `PantheonMoE`, `Delphi`)
// ============================================================================

namespace {

inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float fast_silu(float x) {
    return x / (1.0f + std::exp(-x));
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

void layernorm_vec(const float * x, const float * w, const float * b, int32_t d, float * out, float eps = 1e-5f) {
    double sum = 0.0;
    for (int32_t i = 0; i < d; ++i) {
        sum += (double) x[i];
    }
    const double mean = sum / (double) d;
    double var = 0.0;
    for (int32_t i = 0; i < d; ++i) {
        const double diff = (double) x[i] - mean;
        var += diff * diff;
    }
    const float inv = (float) (1.0 / std::sqrt(var / (double) d + (double) eps));
    for (int32_t i = 0; i < d; ++i) {
        out[i] = (float) (((double) x[i] - mean) * (double) inv) * w[i] + b[i];
    }
}

// W is row-major [out_dim, in_dim]
void linear_vec(const float * x, const float * W, const float * b, int32_t in_dim, int32_t out_dim, float * out) {
    for (int32_t o = 0; o < out_dim; ++o) {
        const float * wrow = W + (size_t) o * (size_t) in_dim;
        float acc = b ? b[o] : 0.0f;
        for (int32_t i = 0; i < in_dim; ++i) {
            acc += wrow[i] * x[i];
        }
        out[o] = acc;
    }
}

struct expert_weights {
    int32_t d_model    = 0;
    int32_t gdn_dim    = 0;
    int32_t scalar_dim = 6;
    int32_t bottleneck = 64;
    int32_t hidden     = 96;
    int32_t n_depth    = 3;
    bool    has_gru    = true;

    std::vector<float> norm_h;
    std::vector<float> norm_dh;
    std::vector<float> proj_h_w, proj_h_b;
    std::vector<float> proj_dh_w, proj_dh_b;
    std::vector<float> norm_gdn_w, norm_gdn_b;
    std::vector<float> norm_sc_w, norm_sc_b;
    std::vector<float> fc1_w, fc1_b;
    std::vector<float> gru_w_ih, gru_w_hh, gru_b_ih, gru_b_hh;
    std::vector<float> head_pull_w, head_pull_b;
    std::vector<float> head_depth_w, head_depth_b;

    void step(
            const float * h_t,
            const float * h_t0,
            const float * gdn_feat,
            const float * sc_feat,
            std::vector<float> & gru_h,
            float & out_pull_logit,
            std::vector<float> & out_depth_logits) const {
        std::vector<float> dh((size_t) d_model);
        for (int32_t i = 0; i < d_model; ++i) {
            dh[(size_t) i] = h_t[i] - h_t0[i];
        }

        std::vector<float> nh((size_t) d_model), ndh((size_t) d_model);
        rmsnorm_vec(h_t, norm_h.data(), d_model, nh.data());
        rmsnorm_vec(dh.data(), norm_dh.data(), d_model, ndh.data());

        const int32_t in_dim = 2 * bottleneck + gdn_dim + scalar_dim;
        std::vector<float> feat((size_t) in_dim, 0.0f);
        linear_vec(nh.data(),  proj_h_w.data(),  proj_h_b.data(),  d_model, bottleneck, feat.data());
        linear_vec(ndh.data(), proj_dh_w.data(), proj_dh_b.data(), d_model, bottleneck, feat.data() + bottleneck);

        int32_t off = 2 * bottleneck;
        if (gdn_dim > 0) {
            std::vector<float> gzero;
            const float * gsrc = gdn_feat;
            if (!gsrc) {
                gzero.assign((size_t) gdn_dim, 0.0f);
                gsrc = gzero.data();
            }
            layernorm_vec(gsrc, norm_gdn_w.data(), norm_gdn_b.data(), gdn_dim, feat.data() + off);
            off += gdn_dim;
        }
        layernorm_vec(sc_feat, norm_sc_w.data(), norm_sc_b.data(), scalar_dim, feat.data() + off);

        std::vector<float> x((size_t) hidden);
        linear_vec(feat.data(), fc1_w.data(), fc1_b.data(), in_dim, hidden, x.data());
        for (int32_t i = 0; i < hidden; ++i) {
            x[(size_t) i] = fast_silu(x[(size_t) i]);
        }

        if (has_gru) {
            if ((int32_t) gru_h.size() != hidden) {
                gru_h.assign((size_t) hidden, 0.0f);
            }
            const int32_t H = hidden;
            std::vector<float> gi((size_t) (3 * H)), gh((size_t) (3 * H));
            linear_vec(x.data(),     gru_w_ih.data(), gru_b_ih.data(), H, 3 * H, gi.data());
            linear_vec(gru_h.data(), gru_w_hh.data(), gru_b_hh.data(), H, 3 * H, gh.data());
            for (int32_t i = 0; i < H; ++i) {
                const float r = fast_sigmoid(gi[(size_t) i] + gh[(size_t) i]);
                const float z = fast_sigmoid(gi[(size_t) (H + i)] + gh[(size_t) (H + i)]);
                const float n = std::tanh(gi[(size_t) (2 * H + i)] + r * gh[(size_t) (2 * H + i)]);
                const float h_new = (1.0f - z) * n + z * gru_h[(size_t) i];
                gru_h[(size_t) i] = h_new;
                x[(size_t) i]     = h_new;
            }
        }

        float pl = 0.0f;
        linear_vec(x.data(), head_pull_w.data(), head_pull_b.data(), hidden, 1, &pl);
        out_pull_logit = pl;

        out_depth_logits.resize((size_t) n_depth);
        linear_vec(x.data(), head_depth_w.data(), head_depth_b.data(), hidden, n_depth, out_depth_logits.data());
    }
};

struct moe_weights {
    int32_t top_k          = 2;
    float   residual_scale = 0.15f;
    bool    has_olympus    = true;
    expert_weights olympus;
    std::vector<expert_weights> experts;
    std::vector<float> router_norm;
    std::vector<float> router_w; // [n_experts, d_model]
    std::vector<float> router_b; // [n_experts]

    void route(const float * prompt_anchor, int32_t d_model, std::vector<float> & weights) const {
        const int32_t n = (int32_t) experts.size();
        weights.assign((size_t) n, 0.0f);
        if (n == 0) {
            return;
        }
        if (n == 1 || !prompt_anchor) {
            std::fill(weights.begin(), weights.end(), 1.0f / (float) n);
            return;
        }
        std::vector<float> normed((size_t) d_model);
        rmsnorm_vec(prompt_anchor, router_norm.data(), d_model, normed.data());
        std::vector<float> logits((size_t) n);
        linear_vec(normed.data(), router_w.data(), router_b.data(), d_model, n, logits.data());

        std::vector<int32_t> order((size_t) n);
        for (int32_t i = 0; i < n; ++i) {
            order[(size_t) i] = i;
        }
        const int32_t k = std::min(top_k, n);
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
            return logits[(size_t) a] > logits[(size_t) b];
        });

        float max_v = logits[(size_t) order[0]];
        double sum  = 0.0;
        for (int32_t j = 0; j < k; ++j) {
            const int32_t idx = order[(size_t) j];
            const double e = std::exp((double) (logits[(size_t) idx] - max_v));
            weights[(size_t) idx] = (float) e;
            sum += e;
        }
        for (int32_t j = 0; j < k; ++j) {
            weights[(size_t) order[(size_t) j]] /= (float) sum;
        }
    }
};

bool load_tensor_f32(
        const gguf_context * gctx,
        FILE * fp,
        size_t data_off,
        const std::string & name,
        std::vector<float> & out,
        bool required = true) {
    const int64_t tid = gguf_find_tensor(gctx, name.c_str());
    if (tid < 0) {
        if (required) {
            LLAMA_LOG_ERROR("pantheon: missing required tensor '%s'\n", name.c_str());
        }
        return false;
    }
    const size_t nbytes = gguf_get_tensor_size(gctx, tid);
    const ggml_type tt  = gguf_get_tensor_type(gctx, tid);
    const size_t off    = data_off + gguf_get_tensor_offset(gctx, tid);
    if (std::fseek(fp, (long) off, SEEK_SET) != 0) {
        LLAMA_LOG_ERROR("pantheon: fseek failed for '%s'\n", name.c_str());
        return false;
    }
    if (tt == GGML_TYPE_F32) {
        out.resize(nbytes / sizeof(float));
        if (std::fread(out.data(), 1, nbytes, fp) != nbytes) {
            return false;
        }
        return true;
    }
    if (tt == GGML_TYPE_F16) {
        const size_t n = nbytes / sizeof(ggml_fp16_t);
        std::vector<ggml_fp16_t> tmp(n);
        if (std::fread(tmp.data(), 1, nbytes, fp) != nbytes) {
            return false;
        }
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = ggml_fp16_to_fp32(tmp[i]);
        }
        return true;
    }
    LLAMA_LOG_ERROR("pantheon: unsupported tensor type %d for '%s'\n", (int) tt, name.c_str());
    return false;
}

bool load_expert(
        const gguf_context * gctx,
        FILE * fp,
        size_t data_off,
        const std::string & pfx,
        int32_t d_model,
        int32_t gdn_dim,
        int32_t scalar_dim,
        int32_t bottleneck,
        int32_t hidden,
        int32_t n_depth,
        expert_weights & e) {
    e.d_model    = d_model;
    e.gdn_dim    = gdn_dim;
    e.scalar_dim = scalar_dim;
    e.bottleneck = bottleneck;
    e.hidden     = hidden;
    e.n_depth    = n_depth;

    bool ok = true;
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".norm_h",           e.norm_h);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".norm_dh",          e.norm_dh);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".proj_h.weight",    e.proj_h_w);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".proj_h.bias",      e.proj_h_b);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".proj_dh.weight",   e.proj_dh_w);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".proj_dh.bias",     e.proj_dh_b);
    if (gdn_dim > 0) {
        ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".norm_gdn.weight", e.norm_gdn_w);
        ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".norm_gdn.bias",   e.norm_gdn_b);
    }
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".norm_sc.weight",   e.norm_sc_w);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".norm_sc.bias",     e.norm_sc_b);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".fc1.weight",       e.fc1_w);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".fc1.bias",         e.fc1_b);
    e.has_gru = load_tensor_f32(gctx, fp, data_off, pfx + ".gru.weight_ih_l0", e.gru_w_ih, false);
    if (e.has_gru) {
        ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".gru.weight_hh_l0", e.gru_w_hh);
        ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".gru.bias_ih_l0",   e.gru_b_ih);
        ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".gru.bias_hh_l0",   e.gru_b_hh);
    }
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".head_pull.weight",  e.head_pull_w);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".head_pull.bias",    e.head_pull_b);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".head_depth.weight", e.head_depth_w);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".head_depth.bias",   e.head_depth_b);
    return ok;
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

bool load_moe(
        const gguf_context * gctx,
        FILE * fp,
        size_t data_off,
        const std::string & pfx,
        const std::vector<std::string> & names,
        int32_t d_model,
        int32_t gdn_dim,
        int32_t scalar_dim,
        int32_t n_depth,
        moe_weights & moe) {
    moe.top_k          = kv_i32(gctx, ("pantheon." + pfx + ".top_k").c_str(), 2);
    moe.residual_scale = kv_f32(gctx, ("pantheon." + pfx + ".residual_scale").c_str(), 0.15f);
    moe.has_olympus    = kv_bool(gctx, ("pantheon." + pfx + ".has_olympus").c_str(), true);

    bool ok = true;
    if (moe.has_olympus) {
        const int32_t ob = kv_i32(gctx, ("pantheon." + pfx + ".olympus.bottleneck").c_str(), 64);
        const int32_t oh = kv_i32(gctx, ("pantheon." + pfx + ".olympus.hidden").c_str(), 96);
        ok &= load_expert(gctx, fp, data_off, pfx + ".olympus", d_model, gdn_dim, scalar_dim, ob, oh, n_depth, moe.olympus);
    }
    const int32_t eb = kv_i32(gctx, ("pantheon." + pfx + ".expert.bottleneck").c_str(), 32);
    const int32_t eh = kv_i32(gctx, ("pantheon." + pfx + ".expert.hidden").c_str(), 48);
    moe.experts.resize(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        ok &= load_expert(gctx, fp, data_off, pfx + ".expert." + names[i], d_model, gdn_dim, scalar_dim, eb, eh, n_depth, moe.experts[i]);
    }
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".router_norm",   moe.router_norm);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".router.weight", moe.router_w);
    ok &= load_tensor_f32(gctx, fp, data_off, pfx + ".router.bias",   moe.router_b);
    return ok;
}

} // namespace

struct llama_pantheon::impl {
    int32_t d_model         = 0;
    int32_t gdn_dim         = 0;
    int32_t scalar_dim      = 6;
    int32_t max_depth       = 3;
    int32_t anchor_layer    = 7;
    int32_t monitor_layer   = 15;
    int32_t min_unit_tokens = 16;
    bool    has_trained_depth = false;
    bool    has_onset       = false;
    bool    has_delphi      = false;
    bool    has_gdn_gates   = false;
    float   default_pre_thr   = 0.72f;
    float   default_onset_thr = 0.65f;

    std::vector<std::string> experts;
    std::vector<int32_t>     domain_p10;
    std::vector<int32_t>     domain_max_rewinds;
    std::vector<float>       gdn_alphas; // sigmoid(alpha_logits)

    moe_weights    strict_pre;
    moe_weights    onset;
    expert_weights delphi;
};

struct session_impl {
    llama_pantheon_effort effort = LLAMA_PANTHEON_EFFORT_MEDIUM;
    float   pre_thr         = 0.72f;
    float   onset_thr       = 0.65f;
    float   delphi_thr      = 0.80f;
    bool    delphi_enabled  = true;
    int32_t eff_min_think   = 80;
    int32_t eff_max_rewinds = 8;
    int32_t top_dom         = 0;

    int32_t pre_streak    = 0;
    int32_t onset_streak  = 0;
    int32_t delphi_streak = 0;

    std::vector<float> route_w_pre;
    std::vector<float> route_w_onset;

    std::vector<float>              pre_oly_h;
    std::vector<std::vector<float>> pre_exp_h;
    std::vector<float>              onset_oly_h;
    std::vector<std::vector<float>> onset_exp_h;
    std::vector<float>              delphi_h;
};

llama_pantheon::session::session() : impl(new session_impl()) {}
llama_pantheon::session::~session() = default;
llama_pantheon::session::session(session &&) noexcept = default;
llama_pantheon::session & llama_pantheon::session::operator=(session &&) noexcept = default;

llama_pantheon::llama_pantheon() : pimpl(new impl()) {}
llama_pantheon::~llama_pantheon() = default;

int32_t llama_pantheon::d_model()         const { return pimpl->d_model; }
int32_t llama_pantheon::gdn_dim()         const { return pimpl->gdn_dim; }
int32_t llama_pantheon::scalar_dim()      const { return pimpl->scalar_dim; }
int32_t llama_pantheon::anchor_layer()    const { return pimpl->anchor_layer; }
int32_t llama_pantheon::monitor_layer()   const { return pimpl->monitor_layer; }
int32_t llama_pantheon::min_unit_tokens() const { return pimpl->min_unit_tokens; }
bool    llama_pantheon::has_trained_depth() const { return pimpl->has_trained_depth; }
bool    llama_pantheon::has_onset()       const { return pimpl->has_onset; }
bool    llama_pantheon::has_delphi()      const { return pimpl->has_delphi; }
bool    llama_pantheon::has_gdn_gates()   const { return pimpl->has_gdn_gates; }

const std::vector<std::string> & llama_pantheon::experts()            const { return pimpl->experts; }
const std::vector<int32_t>     & llama_pantheon::domain_p10()         const { return pimpl->domain_p10; }
const std::vector<int32_t>     & llama_pantheon::domain_max_rewinds() const { return pimpl->domain_max_rewinds; }
const std::vector<float>       & llama_pantheon::gdn_alphas()         const { return pimpl->gdn_alphas; }

std::unique_ptr<llama_pantheon> llama_pantheon::load(const std::string & path) {
    gguf_context_ptr gctx(gguf_init_from_file(path.c_str(), { /*no_alloc=*/ true, /*ctx=*/ nullptr }));
    if (!gctx) {
        LLAMA_LOG_ERROR("%s: failed to open pantheon GGUF '%s'\n", __func__, path.c_str());
        return nullptr;
    }
    const int64_t arch_id = gguf_find_key(gctx.get(), "general.architecture");
    if (arch_id < 0 || std::strcmp(gguf_get_val_str(gctx.get(), arch_id), "pantheon") != 0) {
        LLAMA_LOG_ERROR("%s: '%s' is not a general.architecture='pantheon' GGUF\n", __func__, path.c_str());
        return nullptr;
    }

    FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        LLAMA_LOG_ERROR("%s: fopen failed on '%s'\n", __func__, path.c_str());
        return nullptr;
    }
    const size_t data_off = gguf_get_data_offset(gctx.get());

    std::unique_ptr<llama_pantheon> res(new llama_pantheon());
    auto & m = *res->pimpl;
    m.d_model           = kv_i32(gctx.get(), "pantheon.d_model", 1024);
    m.gdn_dim           = kv_i32(gctx.get(), "pantheon.gdn_dim", 0);
    m.scalar_dim        = kv_i32(gctx.get(), "pantheon.scalar_dim", 6);
    m.max_depth         = kv_i32(gctx.get(), "pantheon.max_depth_classes", 3);
    m.anchor_layer      = kv_i32(gctx.get(), "pantheon.anchor_layer", 7);
    m.monitor_layer     = kv_i32(gctx.get(), "pantheon.monitor_layer", 15);
    m.min_unit_tokens   = kv_i32(gctx.get(), "pantheon.min_unit_tokens", 16);
    m.has_trained_depth = kv_bool(gctx.get(), "pantheon.has_trained_depth", false);
    m.has_onset         = kv_bool(gctx.get(), "pantheon.has_onset", false);
    m.has_delphi        = kv_bool(gctx.get(), "pantheon.has_delphi", false);
    m.has_gdn_gates     = kv_bool(gctx.get(), "pantheon.has_gdn_gates", false);
    m.default_pre_thr   = kv_f32(gctx.get(), "pantheon.strict_pre.thr", 0.72f);
    m.default_onset_thr = kv_f32(gctx.get(), "pantheon.onset.thr", 0.65f);

    const int64_t exp_id = gguf_find_key(gctx.get(), "pantheon.experts");
    if (exp_id < 0) {
        std::fclose(fp);
        LLAMA_LOG_ERROR("%s: missing pantheon.experts array\n", __func__);
        return nullptr;
    }
    const size_t n_exp = gguf_get_arr_n(gctx.get(), exp_id);
    m.experts.resize(n_exp);
    for (size_t i = 0; i < n_exp; ++i) {
        m.experts[i] = gguf_get_arr_str(gctx.get(), exp_id, i);
    }

    m.domain_max_rewinds.assign(n_exp, 8);
    const int64_t dmr_id = gguf_find_key(gctx.get(), "pantheon.domain_max_rewinds");
    if (dmr_id >= 0 && gguf_get_arr_n(gctx.get(), dmr_id) == n_exp) {
        const auto * arr = (const int32_t *) gguf_get_arr_data(gctx.get(), dmr_id);
        for (size_t i = 0; i < n_exp; ++i) {
            m.domain_max_rewinds[i] = arr[i];
        }
    }

    bool ok = load_moe(gctx.get(), fp, data_off, "strict_pre", m.experts, m.d_model, m.gdn_dim, m.scalar_dim, m.max_depth, m.strict_pre);
    if (m.has_onset) {
        ok &= load_moe(gctx.get(), fp, data_off, "onset", m.experts, m.d_model, m.gdn_dim, m.scalar_dim, m.max_depth, m.onset);
    }
    if (m.has_delphi) {
        const int32_t db = kv_i32(gctx.get(), "pantheon.delphi.bottleneck", 64);
        const int32_t dh = kv_i32(gctx.get(), "pantheon.delphi.hidden", 96);
        ok &= load_expert(gctx.get(), fp, data_off, "delphi", m.d_model, m.gdn_dim, m.scalar_dim, db, dh, m.max_depth, m.delphi);
        m.domain_p10.assign(n_exp, 96);
        const int64_t p10_id = gguf_find_key(gctx.get(), "pantheon.delphi.domain_p10");
        if (p10_id >= 0 && gguf_get_arr_n(gctx.get(), p10_id) == n_exp) {
            const auto * arr = (const int32_t *) gguf_get_arr_data(gctx.get(), p10_id);
            for (size_t i = 0; i < n_exp; ++i) {
                m.domain_p10[i] = arr[i];
            }
        }
    }
    if (m.has_gdn_gates) {
        std::vector<float> logits;
        ok &= load_tensor_f32(gctx.get(), fp, data_off, "gdn_gates.alpha_logits", logits);
        m.gdn_alphas.resize(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) {
            m.gdn_alphas[i] = fast_sigmoid(logits[i]);
        }
    }

    std::fclose(fp);
    if (!ok) {
        return nullptr;
    }

    LLAMA_LOG_INFO("%s: loaded '%s' (d=%d, gdn_dim=%d, experts=%zu, depth=%d, delphi=%d, gdn_gates=%zu, pre_thr=%.4f, onset_thr=%.4f)\n",
        __func__, path.c_str(), m.d_model, m.gdn_dim, m.experts.size(),
        (int) m.has_trained_depth, (int) m.has_delphi, m.gdn_alphas.size(),
        m.default_pre_thr, m.default_onset_thr);
    return res;
}

void llama_pantheon::attach_taps(llama_context * ctx) const {
    if (!ctx) {
        return;
    }
    // `embd_layer_inp[il]` captures the input to layer `il`, which is `l_out[il - 1]`.
    llama_set_embeddings_layer_inp(ctx, (uint32_t) (pimpl->anchor_layer + 1), true);
    llama_set_embeddings_layer_inp(ctx, (uint32_t) (pimpl->monitor_layer + 1), true);
}

llama_pantheon::session llama_pantheon::new_session(llama_pantheon_effort effort) const {
    session s;
    auto & si = *s.impl;
    si.effort    = effort;
    si.pre_thr   = pimpl->default_pre_thr;
    si.onset_thr = pimpl->default_onset_thr;
    switch (effort) {
        case LLAMA_PANTHEON_EFFORT_OFF:
            si.delphi_enabled = false;
            si.eff_min_think  = 96;
            break;
        case LLAMA_PANTHEON_EFFORT_LOW:
            si.delphi_enabled = true;
            si.delphi_thr     = 0.35f;
            si.eff_min_think  = 48;
            break;
        case LLAMA_PANTHEON_EFFORT_MEDIUM:
            si.delphi_enabled = true;
            si.delphi_thr     = 0.80f;
            si.eff_min_think  = 80;
            break;
        case LLAMA_PANTHEON_EFFORT_HIGH:
            si.delphi_enabled = true;
            si.delphi_thr     = 0.98f;
            si.eff_min_think  = 160;
            break;
    }
    si.pre_exp_h.resize(pimpl->experts.size());
    si.onset_exp_h.resize(pimpl->experts.size());
    return s;
}

void llama_pantheon::set_thresholds(session & sess, float pre_thr, float onset_thr) const {
    auto & si = *sess.impl;
    if (pre_thr >= 0.0f) {
        si.pre_thr = pre_thr;
    }
    if (onset_thr >= 0.0f) {
        si.onset_thr = onset_thr;
    }
}

void llama_pantheon::reset_session(session & sess, const float * prompt_anchor) const {
    auto & si = *sess.impl;
    on_rewind(sess);

    pimpl->strict_pre.route(prompt_anchor, pimpl->d_model, si.route_w_pre);
    if (pimpl->has_onset) {
        pimpl->onset.route(prompt_anchor, pimpl->d_model, si.route_w_onset);
    }

    int32_t top_i = 0;
    float top_w = -1.0f;
    for (size_t i = 0; i < si.route_w_pre.size(); ++i) {
        if (si.route_w_pre[i] > top_w) {
            top_w = si.route_w_pre[i];
            top_i = (int32_t) i;
        }
    }
    si.top_dom = top_i;
    si.eff_max_rewinds = (top_i >= 0 && (size_t) top_i < pimpl->domain_max_rewinds.size())
                             ? pimpl->domain_max_rewinds[(size_t) top_i]
                             : 8;

    // Data-driven routed Delphi minimum think floor from empirical domain p10 quantiles.
    float floor_scale = 1.0f;
    int32_t preset_floor = 80;
    if (si.effort == LLAMA_PANTHEON_EFFORT_LOW) {
        floor_scale = 0.5f;
        preset_floor = 48;
    } else if (si.effort == LLAMA_PANTHEON_EFFORT_MEDIUM) {
        floor_scale = 0.8f;
        preset_floor = 80;
    } else if (si.effort == LLAMA_PANTHEON_EFFORT_HIGH) {
        floor_scale = 1.0f;
        preset_floor = 160;
    } else {
        preset_floor = 96;
    }
    if (!pimpl->domain_p10.empty() && pimpl->domain_p10.size() == si.route_w_pre.size()) {
        double wsum = 0.0, acc = 0.0;
        for (size_t i = 0; i < si.route_w_pre.size(); ++i) {
            const double w = si.route_w_pre[i];
            if (w > 0.0) {
                const int32_t df = std::max(preset_floor, (int32_t) std::lround((double) floor_scale * (double) pimpl->domain_p10[i]));
                acc  += w * (double) df;
                wsum += w;
            }
        }
        si.eff_min_think = wsum > 0.0 ? std::max(preset_floor, (int32_t) std::lround(acc / wsum)) : preset_floor;
    } else {
        si.eff_min_think = preset_floor;
    }
}

void llama_pantheon::on_rewind(session & sess) const {
    auto & si = *sess.impl;
    si.pre_streak    = 0;
    si.onset_streak  = 0;
    si.delphi_streak = 0;
    si.pre_oly_h.clear();
    si.onset_oly_h.clear();
    si.delphi_h.clear();
    for (auto & v : si.pre_exp_h) {
        v.clear();
    }
    for (auto & v : si.onset_exp_h) {
        v.clear();
    }
}

const std::vector<float> & llama_pantheon::route_weights(const session & sess) const { return sess.impl->route_w_pre; }
int32_t llama_pantheon::top_domain_idx(const session & sess) const { return sess.impl->top_dom; }
int32_t llama_pantheon::eff_min_think_tokens(const session & sess) const { return sess.impl->eff_min_think; }
int32_t llama_pantheon::eff_max_rewinds(const session & sess) const { return sess.impl->eff_max_rewinds; }

static void step_moe(
        const moe_weights & moe,
        const std::vector<float> & route_w,
        const float * h_t,
        const float * h_t0,
        const float * gdn_feat,
        const float * sc_feat,
        std::vector<float> & oly_h,
        std::vector<std::vector<float>> & exp_h,
        int32_t n_depth,
        float & out_pl,
        std::vector<float> & out_dl) {
    float pull_acc = 0.0f;
    out_dl.assign((size_t) n_depth, 0.0f);
    std::vector<float> tmp_dl;
    for (size_t i = 0; i < moe.experts.size(); ++i) {
        const float wi = i < route_w.size() ? route_w[i] : 0.0f;
        if (wi == 0.0f) {
            continue;
        }
        float epl = 0.0f;
        moe.experts[i].step(h_t, h_t0, gdn_feat, sc_feat, exp_h[i], epl, tmp_dl);
        pull_acc += wi * epl;
        for (int32_t d = 0; d < n_depth; ++d) {
            out_dl[(size_t) d] += wi * tmp_dl[(size_t) d];
        }
    }
    if (moe.has_olympus) {
        float opl = 0.0f;
        moe.olympus.step(h_t, h_t0, gdn_feat, sc_feat, oly_h, opl, tmp_dl);
        pull_acc = opl + moe.residual_scale * pull_acc;
        for (int32_t d = 0; d < n_depth; ++d) {
            out_dl[(size_t) d] = tmp_dl[(size_t) d] + moe.residual_scale * out_dl[(size_t) d];
        }
    }
    out_pl = pull_acc;
}

llama_pantheon_eval_out llama_pantheon::step(
        session & sess,
        const float * h_t,
        const float * h_t0,
        const float * gdn_feat,
        const llama_pantheon_step_scalars & sc,
        bool in_think) const {
    auto & si = *sess.impl;
    const float sc_arr[6] = {
        std::log1p((float) std::max(0, sc.tokens_since_t0)),
        sc.entropy,
        sc.top1_prob,
        sc.margin,
        sc.halt_prob,
        sc.step_norm,
    };

    llama_pantheon_eval_out out;
    std::vector<float> dl;

    // 1. strict_pre MoE
    float pre_pl = 0.0f;
    step_moe(pimpl->strict_pre, si.route_w_pre, h_t, h_t0, gdn_feat, sc_arr, si.pre_oly_h, si.pre_exp_h, pimpl->max_depth, pre_pl, dl);
    out.pre_prob = fast_sigmoid(pre_pl);
    if (pimpl->has_trained_depth && !dl.empty()) {
        out.pre_depth = (int32_t) (std::max_element(dl.begin(), dl.end()) - dl.begin());
    } else {
        out.pre_depth = 0;
    }
    if (out.pre_prob >= si.pre_thr) {
        si.pre_streak += 1;
        if (si.pre_streak >= 2) {
            si.pre_streak = 0;
            out.pre_triggered = true;
        }
    } else {
        si.pre_streak = 0;
    }

    // 2. onset MoE (kept synchronized every step so its GRU stays warm)
    if (pimpl->has_onset) {
        float onset_pl = 0.0f;
        step_moe(pimpl->onset, si.route_w_onset, h_t, h_t0, gdn_feat, sc_arr, si.onset_oly_h, si.onset_exp_h, pimpl->max_depth, onset_pl, dl);
        out.onset_prob = fast_sigmoid(onset_pl);
        if (out.onset_prob >= si.onset_thr) {
            si.onset_streak += 1;
            if (si.onset_streak >= 2) {
                si.onset_streak = 0;
                out.onset_triggered = true;
            }
        } else {
            si.onset_streak = 0;
        }
    }

    // 3. Delphi convergence oracle (strictly inside <think>)
    if (pimpl->has_delphi && si.delphi_enabled && in_think) {
        float dpl = 0.0f;
        pimpl->delphi.step(h_t, h_t0, gdn_feat, sc_arr, si.delphi_h, dpl, dl);
        out.delphi_prob = fast_sigmoid(dpl);
        if (out.delphi_prob >= si.delphi_thr) {
            si.delphi_streak += 1;
            if (si.delphi_streak >= 3) {
                si.delphi_streak = 0;
                out.delphi_triggered = true;
            }
        } else {
            si.delphi_streak = 0;
        }
    }

    return out;
}

// ============================================================================
// Lexical boundary & contradiction helpers (parity with pantheon/boundaries.py)
// ============================================================================

bool llama_pantheon::detect_strict_contradiction(const std::string & text) {
    static const std::regex pats[] = {
        std::regex(R"(\bwait[,!.:]?\s+(?:no|but|that'?s\s+(?:not|wrong|incorrect)|this\s+is\s+(?:not|wrong)|actually|it'?s\s+not)\b)", std::regex::icase),
        std::regex(R"(\bactually[,\s]+(?:no|wait|that'?s|it'?s\s+not|we\s+need|i\s+(?:made|missed|forgot|misread)))", std::regex::icase),
        std::regex(R"((?:^|\n|[.!?]\s+)no[,!]\s+(?:wait|that|actually|it)\b)", std::regex::icase),
        std::regex(R"(\b(?:that'?s|this\s+is|that\s+is)\s+(?:not\s+(?:quite\s+)?right|wrong|incorrect|impossible|a\s+mistake|backwards)\b)", std::regex::icase),
        std::regex(R"(\b(?:oops|my\s+bad|i\s+made\s+a\s+mistake|i\s+misread|i\s+miscalculated|contradiction)\b)", std::regex::icase),
        std::regex(R"(\b(?:doesn'?t|does\s+not|won'?t|cannot|can'?t)\s+(?:work|match|make\s+sense|hold|satisfy|handle)\b)", std::regex::icase),
        std::regex(R"(\bhold\s+on\b)", std::regex::icase),
    };
    for (const auto & p : pats) {
        if (std::regex_search(text, p)) {
            return true;
        }
    }
    return false;
}

bool llama_pantheon::detect_lexical_backtrack(const std::string & text) {
    if (detect_strict_contradiction(text)) {
        return true;
    }
    static const std::regex pats[] = {
        std::regex(R"((?:^|\n|[.!?]\s+)wait[,!]\s+)", std::regex::icase),
        std::regex(R"(\blet\s+(?:me|us)\s+(?:re-?check|re-?read|re-?think|recalculate|recompute|start\s+over|try\s+again|double[- ]check)\b)", std::regex::icase),
        std::regex(R"(\bhmm+[,.!?\s]+(?:no|wait|that|actually|but|why)\b)", std::regex::icase),
    };
    for (const auto & p : pats) {
        if (std::regex_search(text, p)) {
            return true;
        }
    }
    return false;
}

bool llama_pantheon::has_substantive_realization(const std::string & text, int min_content_tokens) {
    static const std::regex filler(
        R"(\b(?:wait|hold\s+on|actually|no|oops|hmm+|that'?s|this\s+is|that\s+is|not\s+(?:quite\s+)?right|wrong|incorrect|let\s+(?:me|us)|i\s+need\s+to|i\s+should|think|reconsider|re-?read|re-?check|check\s+again|carefully|again|the|this|that|it|is|be|to|of|in|on|for|a|an|so|and|but|or)\b)",
        std::regex::icase);
    static const std::regex tok_re(R"([A-Za-z_][A-Za-z0-9_]{1,}|-?\d+(?:\.\d+)?|[+\-*/=<>!%]+)");
    const std::string cleaned = std::regex_replace(text, filler, " ");
    int count = 0;
    for (auto it = std::sregex_iterator(cleaned.begin(), cleaned.end(), tok_re); it != std::sregex_iterator(); ++it) {
        if (++count >= min_content_tokens) {
            return true;
        }
    }
    return false;
}

const char * llama_pantheon::classify_boundary(const std::string & prev_tail, const std::string & new_piece) {
    if (new_piece.empty()) {
        return nullptr;
    }
    if (new_piece.find("<think>") != std::string::npos) {
        return "think_open";
    }
    const std::string combined = (prev_tail.size() > 8 ? prev_tail.substr(prev_tail.size() - 8) : prev_tail) + new_piece;
    const size_t tail_len = new_piece.size() + 2;
    const std::string recent = combined.size() > tail_len ? combined.substr(combined.size() - tail_len) : combined;
    if (recent.find("\n\n") != std::string::npos) {
        return "paragraph";
    }
    if (new_piece.find('\n') != std::string::npos) {
        return "newline";
    }
    static const std::regex sent_re(R"(([^0-9]|^)[.!?]\s+$)");
    if (std::regex_search(combined, sent_re)) {
        return "sentence";
    }
    return nullptr;
}

// ============================================================================
// End-to-end closed-loop generation driver (parity with pantheon/engine.py)
// ============================================================================

namespace {

struct recr_snap_guard {
    llama_recr_snap * ptr = nullptr;
    recr_snap_guard() = default;
    explicit recr_snap_guard(llama_recr_snap * p) : ptr(p) {}
    ~recr_snap_guard() { if (ptr) llama_recr_snap_free(ptr); }
    recr_snap_guard(const recr_snap_guard &) = delete;
    recr_snap_guard & operator=(const recr_snap_guard &) = delete;
    recr_snap_guard(recr_snap_guard && o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    recr_snap_guard & operator=(recr_snap_guard && o) noexcept {
        if (this != &o) {
            if (ptr) llama_recr_snap_free(ptr);
            ptr = o.ptr;
            o.ptr = nullptr;
        }
        return *this;
    }
    void reset(llama_recr_snap * p = nullptr) {
        if (ptr) llama_recr_snap_free(ptr);
        ptr = p;
    }
};

enum cp_kind : int32_t {
    CP_PROMPT     = 0,
    CP_PROSE_PARA = 1,
    CP_PROSE_UNIT = 2,
    CP_CODE_ENTRY = 3,
    CP_CODE_EXIT  = 4,
};

static const char * cp_kind_name(cp_kind k) {
    switch (k) {
        case CP_PROMPT:     return "prompt";
        case CP_PROSE_PARA: return "prose_para";
        case CP_PROSE_UNIT: return "prose_unit";
        case CP_CODE_ENTRY: return "code_entry";
        case CP_CODE_EXIT:  return "code_exit";
    }
    return "unknown";
}

struct boundary_cp {
    int32_t            unit_id      = 0;
    int32_t            gen_idx      = 0;
    llama_pos          abs_seq_len  = 0;
    llama_token        reentry_tok  = LLAMA_TOKEN_NULL;
    int32_t            rewind_count = 0;
    cp_kind            kind         = CP_PROSE_UNIT;
    recr_snap_guard    snap;
    std::vector<float> hidden_anchor;
};

struct code_block_tracker {
    bool        in_fence                = false;
    bool        in_inline               = false;
    int32_t     brace_depth             = 0;
    std::string cur_line;
    bool        entered_code_on_piece   = false;
    bool        exited_code_on_piece    = false;
    bool        top_level_decl_on_piece = false;

    bool in_code() const { return in_fence || in_inline; }

    void reset() {
        in_fence                = false;
        in_inline               = false;
        brace_depth             = 0;
        cur_line.clear();
        entered_code_on_piece   = false;
        exited_code_on_piece    = false;
        top_level_decl_on_piece = false;
    }

    static bool starts_with(const std::string & s, const char * pfx) {
        const size_t n = std::strlen(pfx);
        return s.size() >= n && s.compare(0, n, pfx) == 0;
    }

    static std::string trim_copy(const std::string & s, int32_t & out_indent) {
        size_t i = 0;
        int32_t ind = 0;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) {
            ind += (s[i] == '\t') ? 4 : 1;
            ++i;
        }
        out_indent = ind;
        size_t j = s.size();
        while (j > i && (s[j - 1] == ' ' || s[j - 1] == '\t' || s[j - 1] == '\r')) {
            --j;
        }
        return s.substr(i, j - i);
    }

    static int32_t net_braces(const std::string & s) {
        int32_t d = 0;
        bool in_sq = false, in_dq = false, esc = false;
        for (char c : s) {
            if (esc) { esc = false; continue; }
            if (c == '\\') { esc = true; continue; }
            if (c == '\'' && !in_dq) { in_sq = !in_sq; continue; }
            if (c == '"'  && !in_sq) { in_dq = !in_dq; continue; }
            if (!in_sq && !in_dq) {
                if (c == '{') d += 1;
                else if (c == '}') d -= 1;
            }
        }
        return d;
    }

    static bool is_prose_start(const std::string & t) {
        static const char * kProse[] = {
            "Okay", "So ", "So,", "Wait", "Actually", "Let ", "Let'", "Now ", "Now,",
            "First", "Second", "Third", "Then", "Next", "Finally", "However", "But ",
            "Note ", "Note:", "Here ", "Here'", "The ", "This ", "That ", "These ",
            "If the ", "If we ", "If a ", "If it ", "If you ", "For example", "In Python",
            "We ", "I ", "Another ", "Testing", "Check ", "Checking", "Therefore", "Thus",
            "Yes", "No,", "No!", "Hmm", "Oops", "Hold ", "Maybe", "Alternatively",
        };
        for (const char * p : kProse) {
            if (starts_with(t, p)) {
                return true;
            }
        }
        return false;
    }

    static bool is_top_level_decl(const std::string & t) {
        static const char * kDecl[] = {
            "def ", "async def ", "class ", "fn ", "pub fn ", "struct ", "impl ", "enum ",
            "function ", "async function ", "export function ", "int ", "void ", "double ",
            "float ", "bool ", "char ", "std::", "public ", "private ", "static ",
        };
        for (const char * p : kDecl) {
            if (starts_with(t, p)) {
                return true;
            }
        }
        return false;
    }

    static bool is_code_opener(const std::string & t) {
        if (is_top_level_decl(t)) {
            return true;
        }
        static const char * kOpen[] = {
            "import ", "from ", "for ", "while ", "if ", "elif ", "else:", "try:", "except",
            "finally:", "with ", "return", "assert ", "@", "#include", "const ", "let ", "var ",
            "SELECT ", "CREATE ",
        };
        for (const char * p : kOpen) {
            if (starts_with(t, p)) {
                return true;
            }
        }
        return false;
    }

    void finish_line(const std::string & raw) {
        int32_t ind = 0;
        const std::string t = trim_copy(raw, ind);
        if (starts_with(t, "```")) {
            if (!in_fence) {
                in_fence = true;
                brace_depth = 0;
                entered_code_on_piece = true;
            } else {
                in_fence = false;
                in_inline = false;
                brace_depth = 0;
                exited_code_on_piece = true;
            }
            return;
        }
        if (in_fence) {
            if (ind == 0 && brace_depth == 0 && is_top_level_decl(t)) {
                top_level_decl_on_piece = true;
            }
            brace_depth = std::max<int32_t>(0, brace_depth + net_braces(t));
            return;
        }
        if (t.empty()) {
            if (in_inline && brace_depth == 0) {
                in_inline = false;
                exited_code_on_piece = true;
            }
            return;
        }
        const bool is_indented = (ind >= 2);
        const bool prose       = is_prose_start(t);
        const bool decl        = !prose && is_top_level_decl(t);
        const bool opener      = !prose && is_code_opener(t);
        if (in_inline) {
            if (ind == 0 && brace_depth == 0 && decl) {
                top_level_decl_on_piece = true;
                brace_depth = std::max<int32_t>(0, brace_depth + net_braces(t));
            } else if (is_indented || opener || brace_depth > 0 ||
                       t[0] == '#' || t[0] == ')' || t[0] == ']' || t[0] == '}' ||
                       starts_with(t, "//")) {
                brace_depth = std::max<int32_t>(0, brace_depth + net_braces(t));
            } else {
                in_inline = false;
                brace_depth = 0;
                exited_code_on_piece = true;
            }
        } else {
            if (decl || (!prose && (starts_with(t, "import ") || starts_with(t, "from ") ||
                                    starts_with(t, "for ") || starts_with(t, "while ") ||
                                    starts_with(t, "assert ") || starts_with(t, "#include")))) {
                in_inline = true;
                entered_code_on_piece = true;
                brace_depth = std::max<int32_t>(0, net_braces(t));
            }
        }
    }

    void feed_piece(const std::string & piece) {
        entered_code_on_piece   = false;
        exited_code_on_piece    = false;
        top_level_decl_on_piece = false;
        for (char c : piece) {
            if (c == '\n') {
                finish_line(cur_line);
                cur_line.clear();
            } else {
                cur_line.push_back(c);
            }
        }
        // Early entry detection on first tokens of a code line before its newline arrives
        if (!in_fence && !in_inline && cur_line.size() >= 3) {
            int32_t ind = 0;
            const std::string t = trim_copy(cur_line, ind);
            if (starts_with(t, "```") || (!is_prose_start(t) && is_top_level_decl(t))) {
                entered_code_on_piece = true;
            }
        }
    }

    void rebuild(const std::vector<std::string> & pieces) {
        reset();
        for (const auto & p : pieces) {
            feed_piece(p);
        }
    }
};

struct completed_code_block {
    int32_t                  entry_cp_gen_idx = -1;
    int32_t                  start_gen_idx    = 0;
    int32_t                  end_gen_idx      = 0;
    std::string              decl_name;
    std::string              norm_text;
    std::vector<llama_token> tokens;
    std::vector<std::string> pieces;
    bool                     balanced         = false;
};

static std::string extract_code_decl_name(const std::string & txt) {
    static const std::regex decl_re(
        R"((?:^|\n)\s*(?:async\s+def|def|class|pub\s+fn|fn|struct|impl|enum|async\s+function|export\s+function|function|(?:int|void|double|float|bool|char)\s+)\s*([A-Za-z_][A-Za-z0-9_]*))");
    std::smatch m;
    if (std::regex_search(txt, m, decl_re) && m.size() >= 2) {
        return m[1].str();
    }
    return "<anon>";
}

static std::string normalize_code_ws(const std::string & txt) {
    std::string out;
    out.reserve(txt.size());
    bool in_ws = true;
    for (char c : txt) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (!in_ws && !out.empty()) {
                out.push_back(' ');
                in_ws = true;
            }
        } else {
            out.push_back(c);
            in_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    return out;
}

static bool is_code_balanced(const std::string & txt) {
    int32_t par = 0, brk = 0, brc = 0;
    bool in_sq = false, in_dq = false, esc = false;
    for (char c : txt) {
        if (esc) { esc = false; continue; }
        if (c == '\\') { esc = true; continue; }
        if (c == '\'' && !in_dq) { in_sq = !in_sq; continue; }
        if (c == '"'  && !in_sq) { in_dq = !in_dq; continue; }
        if (in_sq || in_dq) continue;
        if      (c == '(') par += 1;
        else if (c == ')') { if (--par < 0) return false; }
        else if (c == '[') brk += 1;
        else if (c == ']') { if (--brk < 0) return false; }
        else if (c == '{') brc += 1;
        else if (c == '}') { if (--brc < 0) return false; }
    }
    return par == 0 && brk == 0 && brc == 0;
}

static bool is_benign_design_question(const std::string & txt) {
    // True if the realization contains a forward-planning "Wait, but [how/what/can/...]" question
    // WITHOUT any hard error phrase ("wrong", "mistake", "not right", "doesn't work", "wait, no", "actually, no").
    static const std::regex benign_re(
        R"(\bwait[,!.:]?\s+but\s+(?:how|what|can|could|do|does|should|if|is|are|will|would|where|when|why)\b)",
        std::regex::icase);
    static const std::regex hard_err_re(
        R"(\b(?:wait[,!.:]?\s+no|actually[,\s]+(?:no|that'?s|it'?s\s+not|i\s+(?:made|missed|forgot|misread))|not\s+(?:quite\s+)?right|wrong|incorrect|impossible|mistake|miscalculated|contradiction|doesn'?t\s+(?:work|match|make\s+sense|handle)|does\s+not\s+(?:work|match)|won'?t\s+work)\b)",
        std::regex::icase);
    return std::regex_search(txt, benign_re) && !std::regex_search(txt, hard_err_re);
}

std::string tok_to_piece_str(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    int32_t n = llama_token_to_piece(vocab, tok, buf, (int32_t) sizeof(buf), 0, true);
    if (n < 0) {
        std::string out((size_t) (-n), '\0');
        n = llama_token_to_piece(vocab, tok, out.data(), -n, 0, true);
        if (n > 0) {
            out.resize((size_t) n);
            return out;
        }
        return "";
    }
    return std::string(buf, (size_t) n);
}

std::vector<llama_token> encode_simple(const llama_vocab * vocab, const std::string & text) {
    int32_t cap = (int32_t) text.size() + 8;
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

void compute_logit_scalars(const float * logits, int32_t n_vocab, llama_pantheon_step_scalars & sc) {
    if (!logits || n_vocab <= 0) {
        return;
    }
    float m1 = -1e30f, m2 = -1e30f;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (v > m1) {
            m2 = m1;
            m1 = v;
        } else if (v > m2) {
            m2 = v;
        }
    }
    const float cutoff = m1 - 20.0f; // exp(-20) = 2.06e-9; skips >99% of 248K vocab with <1e-7 error
    double sum = 0.0;
    double sum_e_d = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (v > cutoff) {
            const double d = (double) v - (double) m1;
            const double e = std::exp(d);
            sum     += e;
            sum_e_d += e * d;
        }
    }
    const double inv_sum = 1.0 / std::max(1e-30, sum);
    const double ent     = std::log(std::max(1e-30, sum)) - sum_e_d * inv_sum;
    const double p1      = inv_sum;
    const double p2      = (m2 > cutoff) ? std::exp((double) m2 - (double) m1) * inv_sum : 0.0;
    sc.entropy   = (float) std::max(0.0, ent);
    sc.top1_prob = (float) p1;
    sc.margin    = (float) (p1 - p2);
}

// Fast on-GPU recurrent GDN state feature extractor (runs 18-layer reduction on GPU, transfers 288 bytes instead of 18 MB/tok).
struct recr_feat_gpu {
    ggml_backend_t             backend     = nullptr;
    llama_memory_recurrent *   mr          = nullptr;
    std::vector<int32_t>       layer_ids;
    int64_t                    n_embd_s    = 0;
    int32_t                    built_cell  = -1;
    bool                       has_prev    = false;
    const llama_recr_snap *    last_t0     = nullptr;
    std::vector<double>        t0_norms;

    ggml_context_ptr           state_ctx;
    ggml_backend_buffer_ptr    state_buf;
    std::vector<ggml_tensor *> dev_t0;
    std::vector<ggml_tensor *> dev_prev;

    ggml_context_ptr           graph_ctx;
    ggml_backend_buffer_ptr    graph_buf;
    ggml_cgraph *              gf          = nullptr;
    ggml_tensor *              out_scalars = nullptr;

    bool init(llama_context * ctx) {
        mr = get_recr_mem(ctx);
        if (!mr) {
            return false;
        }
        layer_ids.clear();
        for (size_t il = 0; il < mr->s_l.size(); ++il) {
            if (mr->s_l[il] != nullptr) {
                layer_ids.push_back((int32_t) il);
            }
        }
        if (layer_ids.empty()) {
            return false;
        }
        ggml_tensor * s0 = mr->s_l[(size_t) layer_ids[0]];
        if (!s0 || !s0->buffer || s0->type != GGML_TYPE_F32 || ggml_backend_buffer_is_host(s0->buffer)) {
            return false;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(s0->buffer));
        if (!dev) {
            return false;
        }
        // Verify all recurrent s_l tensors share this device and find matching backend in ctx->get_sched()
        for (int32_t il : layer_ids) {
            ggml_tensor * si = mr->s_l[(size_t) il];
            if (!si || !si->buffer || si->type != GGML_TYPE_F32 ||
                ggml_backend_buft_get_device(ggml_backend_buffer_get_type(si->buffer)) != dev) {
                return false;
            }
        }
        ggml_backend_sched_t sched = ctx->get_sched();
        const int n_b = ggml_backend_sched_get_n_backends(sched);
        for (int i = 0; i < n_b; ++i) {
            ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
            if (b && ggml_backend_get_device(b) == dev) {
                backend = b;
                break;
            }
        }
        if (!backend) {
            return false;
        }

        n_embd_s = ctx->get_model().hparams.n_embd_s();
        const size_t nL = layer_ids.size();
        ggml_init_params sp = {
            /*mem_size=*/   (2 * nL + 8) * ggml_tensor_overhead(),
            /*mem_buffer=*/ nullptr,
            /*no_alloc=*/   true,
        };
        state_ctx.reset(ggml_init(sp));
        if (!state_ctx) {
            return false;
        }
        dev_t0.resize(nL);
        dev_prev.resize(nL);
        t0_norms.assign(nL, 1e-6);
        for (size_t i = 0; i < nL; ++i) {
            dev_t0[i]   = ggml_new_tensor_1d(state_ctx.get(), GGML_TYPE_F32, n_embd_s);
            dev_prev[i] = ggml_new_tensor_1d(state_ctx.get(), GGML_TYPE_F32, n_embd_s);
        }
        state_buf.reset(ggml_backend_alloc_ctx_tensors(state_ctx.get(), backend));
        if (!state_buf) {
            return false;
        }
        // Zero-init dev_t0 and dev_prev
        std::vector<float> zeros((size_t) n_embd_s, 0.0f);
        for (size_t i = 0; i < nL; ++i) {
            ggml_backend_tensor_set(dev_t0[i],   zeros.data(), 0, zeros.size() * sizeof(float));
            ggml_backend_tensor_set(dev_prev[i], zeros.data(), 0, zeros.size() * sizeof(float));
        }
        return true;
    }

    bool rebuild_graph(int32_t cell) {
        const size_t nL = layer_ids.size();
        const size_t max_nodes = nL * 24 + 128;
        ggml_init_params gp = {
            /*mem_size=*/   max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false) + 65536,
            /*mem_buffer=*/ nullptr,
            /*no_alloc=*/   true,
        };
        graph_buf.reset();
        graph_ctx.reset(ggml_init(gp));
        if (!graph_ctx) {
            return false;
        }
        ggml_context * g = graph_ctx.get();
        gf = ggml_new_graph_custom(g, max_nodes, false);

        ggml_tensor * cat = nullptr;
        std::vector<ggml_tensor *> copy_ops;
        copy_ops.reserve(nL);

        auto fast_sum = [&](ggml_tensor * v) -> ggml_tensor * {
            // 2-stage parallel reduction: avoid 1-workgroup serial GGML_OP_SUM over 262K elements
            if (n_embd_s >= 1024 && (n_embd_s % 512) == 0) {
                ggml_tensor * v2d = ggml_reshape_2d(g, v, 512, n_embd_s / 512);
                return ggml_sum(g, ggml_sum_rows(g, v2d));
            }
            return ggml_sum(g, v);
        };

        for (size_t i = 0; i < nL; ++i) {
            ggml_tensor * s_full = mr->s_l[(size_t) layer_ids[i]];
            ggml_tensor * s_cur  = ggml_view_1d(g, s_full, n_embd_s, (size_t) cell * s_full->nb[1]);

            ggml_tensor * s_sq   = fast_sum(ggml_sqr(g, s_cur));
            ggml_tensor * d0_sq  = fast_sum(ggml_sqr(g, ggml_sub(g, s_cur, dev_t0[i])));
            ggml_tensor * dot0   = fast_sum(ggml_mul(g, s_cur, dev_t0[i]));
            ggml_tensor * dp_sq  = fast_sum(ggml_sqr(g, ggml_sub(g, s_cur, dev_prev[i])));

            ggml_tensor * p01 = ggml_concat(g, s_sq,  d0_sq, 0);
            ggml_tensor * p23 = ggml_concat(g, dot0,  dp_sq, 0);
            ggml_tensor * p4  = ggml_concat(g, p01,   p23,   0);
            cat = cat ? ggml_concat(g, cat, p4, 0) : p4;

            copy_ops.push_back(ggml_cpy(g, s_cur, dev_prev[i]));
        }

        out_scalars = cat;
        ggml_set_output(out_scalars);
        // Expand all scalar reductions FIRST, then copy s_cur -> dev_prev AFTER
        ggml_build_forward_expand(gf, out_scalars);
        for (ggml_tensor * op : copy_ops) {
            ggml_build_forward_expand(gf, op);
        }

        graph_buf.reset(ggml_backend_alloc_ctx_tensors(g, backend));
        if (!graph_buf) {
            return false;
        }
        built_cell = cell;
        return true;
    }

    void reset_prev() {
        has_prev = false;
    }

    int32_t compute(llama_context * ctx, llama_seq_id seq_id, const llama_recr_snap * snap_t0, float * out_feat, int32_t max_feat) {
        if (!backend || !mr) {
            return 0;
        }
        ctx->synchronize();
        const int32_t cell = find_seq_cell(mr, seq_id);
        if (cell < 0) {
            return 0;
        }
        if (cell != built_cell) {
            if (!rebuild_graph(cell)) {
                return 0;
            }
        }
        const size_t nL = layer_ids.size();
        if (snap_t0 != last_t0) {
            last_t0 = snap_t0;
            if (snap_t0 && snap_t0->layers.size() == nL) {
                for (size_t i = 0; i < nL; ++i) {
                    const auto & v = snap_t0->layers[i].s_f32;
                    if ((int64_t) v.size() == n_embd_s) {
                        ggml_backend_tensor_set(dev_t0[i], v.data(), 0, v.size() * sizeof(float));
                        double sq = 0.0;
                        for (float x : v) {
                            sq += (double) x * (double) x;
                        }
                        t0_norms[i] = std::max(1e-6, std::sqrt(sq));
                    }
                }
            }
        }

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            return 0;
        }
        std::vector<float> sc(nL * 4, 0.0f);
        ggml_backend_tensor_get(out_scalars, sc.data(), 0, sc.size() * sizeof(float));

        const bool have_t0 = (snap_t0 != nullptr && snap_t0->layers.size() == nL);
        int32_t written = 0;
        for (size_t i = 0; i < nL && written + 4 <= max_feat; ++i) {
            const double s_sq  = std::max(0.0, (double) sc[i * 4 + 0]);
            const double d0_sq = std::max(0.0, (double) sc[i * 4 + 1]);
            const double dot0  = (double) sc[i * 4 + 2];
            const double dp_sq = std::max(0.0, (double) sc[i * 4 + 3]);

            const double s_norm = std::max(1e-6, std::sqrt(s_sq));
            const float log_norm = (float) std::log1p(s_norm);
            float drift = 0.0f;
            float rot   = 0.0f;
            if (have_t0) {
                const double s0_norm = t0_norms[i];
                drift = (float) (std::sqrt(d0_sq) / s0_norm);
                const double cos_v = std::clamp(dot0 / (s_norm * s0_norm), -1.0, 1.0);
                rot = (float) (1.0 - cos_v);
            }
            const float shock = has_prev ? (float) (std::sqrt(dp_sq) / s_norm) : 0.0f;

            out_feat[written++] = log_norm;
            out_feat[written++] = drift;
            out_feat[written++] = rot;
            out_feat[written++] = shock;
        }
        has_prev = true;
        return written;
    }
};

int decode_one(llama_context * ctx, llama_token tok, llama_pos pos) {
    llama_batch b = llama_batch_init(1, 0, 1);
    b.n_tokens     = 1;
    b.token[0]     = tok;
    b.pos[0]       = pos;
    b.n_seq_id[0]  = 1;
    b.seq_id[0][0] = 0;
    b.logits[0]    = 1;
    const int rc   = llama_decode(ctx, b);
    llama_batch_free(b);
    return rc;
}

int decode_chunk(llama_context * ctx, const llama_token * toks, int32_t n_tok, llama_pos pos0, bool logits_last) {
    const int32_t n_batch = std::max<int32_t>(1, (int32_t) llama_n_batch(ctx));
    llama_batch b = llama_batch_init(n_batch, 0, 1);
    int rc = 0;
    for (int32_t off = 0; off < n_tok; off += n_batch) {
        const int32_t chunk = std::min(n_batch, n_tok - off);
        b.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            b.token[i]     = toks[off + i];
            b.pos[i]       = pos0 + off + i;
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = 0;
            b.logits[i]    = (logits_last && off + i == n_tok - 1) ? 1 : 0;
        }
        rc = llama_decode(ctx, b);
        if (rc != 0) {
            break;
        }
    }
    llama_batch_free(b);
    return rc;
}

std::string make_fingerprint(const std::string & txt) {
    std::string out;
    out.reserve(160);
    bool in_ws = true;
    for (char c : txt) {
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
            if (!in_ws && !out.empty()) {
                out.push_back(' ');
                in_ws = true;
            }
        } else {
            out.push_back(c);
            in_ws = false;
        }
        if (out.size() >= 160) {
            break;
        }
    }
    return out;
}

} // namespace

llama_pantheon_gen_result llama_pantheon_generate(
        llama_context * ctx,
        const llama_model * model,
        const llama_pantheon * pantheon,
        const std::vector<llama_token> & prompt_tokens,
        const llama_pantheon_gen_config & cfg) {
    const auto t_start = std::chrono::steady_clock::now();
    llama_pantheon_gen_result res;
    if (!ctx || !model || prompt_tokens.empty()) {
        res.finish_reason = "error";
        return res;
    }

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t       n_embd  = llama_model_n_embd(model);

    const bool use_pantheon = (pantheon != nullptr && cfg.effort != LLAMA_PANTHEON_EFFORT_OFF);
    if (use_pantheon) {
        pantheon->attach_taps(ctx);
    }

    // Resolve </think> token id and newline injection tokens
    llama_token think_end_id = LLAMA_TOKEN_NULL;
    {
        auto tt = encode_simple(vocab, "</think>");
        if (tt.size() == 1) {
            think_end_id = tt[0];
        }
    }
    auto nl2_toks = encode_simple(vocab, "\n\n");
    if (nl2_toks.empty()) {
        nl2_toks = encode_simple(vocab, "\n");
    }
    std::vector<llama_token> veto_toks;
    if (cfg.delphi_veto_thr > 0.0f && !cfg.delphi_veto_text.empty()) {
        veto_toks = encode_simple(vocab, cfg.delphi_veto_text);
    }

    // Build sampler chain helper (supports dynamic rewind-temperature switching without breaking penalties/RNG)
    auto make_sampler = [&](float t, uint32_t seed_val, const std::vector<llama_token> * replay_toks) -> llama_sampler * {
        llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
        llama_sampler * s = llama_sampler_chain_init(sparams);
        if (cfg.presence_penalty > 0.0f) {
            llama_sampler_chain_add(s, llama_sampler_init_penalties(
                /*n_vocab=*/         n_vocab,
                /*penalty_last_n=*/  -1,
                /*penalty_repeat=*/  1.0f,
                /*penalty_freq=*/    0.0f,
                /*penalty_present=*/ cfg.presence_penalty));
            if (replay_toks) {
                for (llama_token rt : *replay_toks) {
                    llama_sampler_accept(s, rt);
                }
            }
        }
        if (t <= 0.0f) {
            llama_sampler_chain_add(s, llama_sampler_init_greedy());
        } else {
            if (cfg.top_k > 0) {
                llama_sampler_chain_add(s, llama_sampler_init_top_k(cfg.top_k));
            }
            if (cfg.top_p < 1.0f) {
                llama_sampler_chain_add(s, llama_sampler_init_top_p(cfg.top_p, 1));
            }
            llama_sampler_chain_add(s, llama_sampler_init_temp(t));
            llama_sampler_chain_add(s, llama_sampler_init_dist(seed_val));
        }
        return s;
    };

    float    active_temp = cfg.temp;
    uint32_t seed_epoch  = 0;
    llama_sampler * smpl = make_sampler(active_temp, cfg.seed, nullptr);

    // Clear KV/recurrent cache for fresh sequence
    llama_memory_clear(llama_get_memory(ctx), true);
    if (cfg.on_think_changed) {
        cfg.on_think_changed(cfg.thinking);
    }

    // 1. Prefill prompt, leaving a clean re-entry snapshot before the last prompt token
    const int32_t prompt_len = (int32_t) prompt_tokens.size();
    recr_snap_guard snap_before_last;
    llama_pos cur_pos = 0;
    llama_pos abs_len_0 = 0;

    if (use_pantheon && prompt_len >= 2) {
        if (decode_chunk(ctx, prompt_tokens.data(), prompt_len - 1, 0, false) != 0) {
            llama_sampler_free(smpl);
            res.finish_reason = "decode_error";
            return res;
        }
        snap_before_last.reset(llama_recr_snap_capture(ctx, 0));
        abs_len_0 = prompt_len - 1;
        if (decode_one(ctx, prompt_tokens.back(), abs_len_0) != 0) {
            llama_sampler_free(smpl);
            res.finish_reason = "decode_error";
            return res;
        }
        cur_pos = prompt_len;
    } else {
        if (decode_chunk(ctx, prompt_tokens.data(), prompt_len, 0, true) != 0) {
            llama_sampler_free(smpl);
            res.finish_reason = "decode_error";
            return res;
        }
        if (use_pantheon) {
            snap_before_last.reset(llama_recr_snap_capture(ctx, 0));
        }
        abs_len_0 = prompt_len;
        cur_pos   = prompt_len;
    }
    res.peak_kv = (int32_t) cur_pos;

    // 2. Initialize Pantheon session & BoundaryStack
    llama_pantheon::session sess;
    std::vector<boundary_cp> stack;
    int32_t next_unit_id = 0;
    int32_t eff_min_think = 0;
    int32_t eff_max_rewinds = 0;
    int32_t min_unit_tokens = 16;
    std::vector<float> gdn_feat;
    recr_snap_guard prev_recr_state;
    recr_feat_gpu   gpu_feat;
    bool            use_gpu_feat = false;

    if (use_pantheon) {
        sess = pantheon->new_session(cfg.effort);
        pantheon->set_thresholds(sess, cfg.pre_thr, cfg.onset_thr);
        const float * anchor_ptr = llama_get_embeddings_layer_inp(ctx, (uint32_t) (pantheon->anchor_layer() + 1));
        const float * h0_ptr     = llama_get_embeddings_layer_inp(ctx, (uint32_t) (pantheon->monitor_layer() + 1));
        pantheon->reset_session(sess, anchor_ptr);
        eff_min_think   = pantheon->eff_min_think_tokens(sess);
        eff_max_rewinds = pantheon->eff_max_rewinds(sess);
        const bool is_code_domain_gguf = (eff_max_rewinds == 0);
        if (is_code_domain_gguf && cfg.code_max_rewinds >= 0) {
            eff_max_rewinds = cfg.code_max_rewinds;
        }
        min_unit_tokens = pantheon->min_unit_tokens();
        res.eff_min_think   = eff_min_think;
        res.eff_max_rewinds = eff_max_rewinds;
        const int32_t td = pantheon->top_domain_idx(sess);
        if (td >= 0 && td < (int32_t) pantheon->experts().size()) {
            res.top_domain = pantheon->experts()[(size_t) td];
        }
        if (pantheon->gdn_dim() > 0) {
            gdn_feat.resize((size_t) pantheon->gdn_dim(), 0.0f);
            use_gpu_feat = gpu_feat.init(ctx);
        }

        boundary_cp cp0;
        cp0.unit_id       = next_unit_id++;
        cp0.gen_idx       = 0;
        cp0.abs_seq_len   = abs_len_0;
        cp0.reentry_tok   = prompt_tokens.back();
        cp0.kind          = CP_PROMPT;
        cp0.snap          = std::move(snap_before_last);
        cp0.hidden_anchor.assign(h0_ptr, h0_ptr + n_embd);
        stack.push_back(std::move(cp0));
    }

    const bool is_code_domain  = use_pantheon && (pantheon->eff_max_rewinds(sess) == 0);
    const bool use_code_splice = cfg.code_splice || (cfg.code_splice_only && is_code_domain);
    const bool use_code_struct = cfg.code_struct_boundaries || use_code_splice;
    code_block_tracker code_trk;
    std::vector<completed_code_block> code_blocks;
    int32_t cur_code_entry_cp_gen_idx = -1;
    int32_t cur_code_start_idx        = -1;
    bool    revision_armed            = false;

    auto stack_can_push = [&](int32_t gen_idx, cp_kind kind) -> bool {
        if (stack.empty()) {
            return true;
        }
        const int32_t gap = gen_idx - stack.back().gen_idx;
        if (use_code_struct && kind == CP_CODE_EXIT) {
            return gap >= 4;
        }
        return gap >= min_unit_tokens;
    };

    auto stack_select_target = [&](int32_t cur_gen_idx, int32_t depth_back) -> boundary_cp * {
        std::vector<size_t> elig;
        const size_t start_i = (cfg.code_strict_guard && stack.size() > 1) ? 1 : 0;
        for (size_t i = start_i; i < stack.size(); ++i) {
            const int32_t max_rw_u = (use_code_struct && stack[i].kind == CP_CODE_EXIT)
                ? 1
                : cfg.max_rewinds_per_unit;
            if ((cur_gen_idx - stack[i].gen_idx) >= cfg.min_rewind_tokens &&
                stack[i].rewind_count < max_rw_u) {
                elig.push_back(i);
            }
        }
        if (elig.empty()) {
            return nullptr;
        }
        if (!use_code_struct) {
            const int32_t pick = std::clamp(depth_back, 0, (int32_t) elig.size() - 1);
            return &stack[elig[elig.size() - 1 - (size_t) pick]];
        }

        // Code-Aware Structural BoundaryStack v2 target selection:
        // 1. Inside an open code block -> snap atomically to latest eligible CP_CODE_ENTRY (or enclosing prose para)
        if (code_trk.in_code()) {
            std::vector<size_t> struct_elig;
            for (size_t idx : elig) {
                const cp_kind k = stack[idx].kind;
                if (k == CP_CODE_ENTRY || k == CP_PROSE_PARA || k == CP_PROMPT) {
                    struct_elig.push_back(idx);
                }
            }
            if (!struct_elig.empty()) {
                const int32_t pick = std::clamp(depth_back, 0, (int32_t) struct_elig.size() - 1);
                return &stack[struct_elig[struct_elig.size() - 1 - (size_t) pick]];
            }
        }

        // 2. Post-code dry-run guard: if a completed code block (CP_CODE_EXIT after CP_CODE_ENTRY) exists,
        //    first rewind to CP_CODE_EXIT (keep working draft, prune bad dry-run); once retried, escalate to CP_CODE_ENTRY.
        int32_t last_entry = -1, last_exit = -1;
        for (int32_t i = (int32_t) stack.size() - 1; i >= 0; --i) {
            if (last_exit  < 0 && stack[(size_t) i].kind == CP_CODE_EXIT)  last_exit  = i;
            if (last_entry < 0 && stack[(size_t) i].kind == CP_CODE_ENTRY) last_entry = i;
        }
        if (last_exit > last_entry && last_exit >= 0) {
            // If CP_CODE_EXIT is still eligible (first dry-run contradiction), land on it cleanly
            for (size_t idx : elig) {
                if ((int32_t) idx == last_exit) {
                    return &stack[idx];
                }
            }
            // Otherwise CP_CODE_EXIT already failed once -> escalate atomically to CP_CODE_ENTRY (full draft rewrite)
            for (int32_t j = (int32_t) elig.size() - 1; j >= 0; --j) {
                const size_t idx = elig[(size_t) j];
                if (stack[idx].kind == CP_CODE_ENTRY || stack[idx].kind == CP_PROSE_PARA || stack[idx].kind == CP_PROMPT) {
                    return &stack[idx];
                }
            }
        }

        // 3. Pre-code prose -> standard depth_back over clean prose checkpoints
        const int32_t pick = std::clamp(depth_back, 0, (int32_t) elig.size() - 1);
        return &stack[elig[elig.size() - 1 - (size_t) pick]];
    };

    std::vector<llama_token> gen_ids;
    std::vector<std::string> gen_pieces;
    gen_ids.reserve((size_t) std::min(cfg.max_new, 4096));
    gen_pieces.reserve((size_t) std::min(cfg.max_new, 4096));

    bool    in_think          = cfg.thinking;
    bool    close_think_armed = false;
    int32_t cooldown          = 0;
    bool    crystal_active    = false;
    bool    crystal_confirmed = false;
    int32_t crystal_t1_idx    = 0;
    int32_t crystal_depth     = 0;

    std::unordered_map<int32_t, int32_t> pos_rewind_counts;
    std::unordered_set<std::string>      pruned_fingerprints;
    std::vector<int32_t>                 rw_fwd_steps;
    int32_t                              burst_remaining  = 0;
    int32_t                              max_rw_len       = 0;
    int32_t                              last_rw_gen_idx  = -1;
    float                                last_delphi_prob = -1.0f;
    const bool                           dyn_temp_enabled = use_pantheon &&
        (cfg.rw_temp_mode != LLAMA_PANTHEON_RW_TEMP_OFF || cfg.delphi_veto_temp_bump > 0.0f);
    llama_pantheon_step_scalars          cur_sc;
    if (use_pantheon) {
        compute_logit_scalars(llama_get_logits_ith(ctx, -1), n_vocab, cur_sc);
    }

    res.finish_reason = "length";

    // 3. Autoregressive closed-loop generation
    while (res.total_fwd_steps < cfg.max_new && (int32_t) gen_ids.size() < cfg.max_new) {
        // Dynamic rewind-/veto-triggered temperature schedule (defaults to cfg.temp when OFF)
        if (dyn_temp_enabled) {
            float want_temp = cfg.temp;
            if (cfg.rw_temp_mode == LLAMA_PANTHEON_RW_TEMP_WINDOW) {
                int32_t rw_in_win = 0;
                for (int32_t s : rw_fwd_steps) {
                    if ((res.total_fwd_steps - s) <= cfg.rw_temp_window) {
                        rw_in_win += 1;
                    }
                }
                if (rw_in_win >= cfg.rw_temp_min_rw) {
                    want_temp = std::max(cfg.temp, cfg.rw_temp_val);
                }
            } else if (cfg.rw_temp_mode == LLAMA_PANTHEON_RW_TEMP_STEP) {
                const int32_t eff_rw = res.n_rewinds - cfg.rw_temp_step_offset;
                if (eff_rw == 1) {
                    want_temp = std::max(cfg.temp, std::min(0.1f, cfg.rw_temp_val));
                } else if (eff_rw == 2) {
                    want_temp = std::max(cfg.temp, std::min(0.2f, cfg.rw_temp_val));
                } else if (eff_rw >= 3) {
                    want_temp = std::max(cfg.temp, cfg.rw_temp_val);
                }
            } else if (cfg.rw_temp_mode == LLAMA_PANTHEON_RW_TEMP_BURST) {
                if (burst_remaining > 0) {
                    want_temp = std::max(cfg.temp, cfg.rw_temp_val);
                    burst_remaining -= 1;
                }
            } else if (cfg.rw_temp_mode == LLAMA_PANTHEON_RW_TEMP_PANTHEON) {
                if (in_think) {
                    const int32_t eff_rw = res.n_rewinds - cfg.rw_temp_step_offset;
                    if (eff_max_rewinds == 0) {
                        const float base_t = (cfg.norw_think_temp >= 0.0f) ? cfg.norw_think_temp : cfg.rw_temp_val;
                        want_temp = std::max(cfg.temp, base_t);
                    } else if (eff_rw == 1) {
                        want_temp = std::max(cfg.temp, 0.25f * cfg.rw_temp_val);
                    } else if (eff_rw == 2) {
                        want_temp = std::max(cfg.temp, 0.50f * cfg.rw_temp_val);
                    } else if (eff_rw >= 3) {
                        want_temp = std::max(cfg.temp, cfg.rw_temp_val);
                    }
                }
            }
            if (cfg.rw_temp_cooloff_mult > 0.0f && last_rw_gen_idx >= 0 && max_rw_len > 0) {
                const int32_t cooloff_tok = std::max<int32_t>(32, (int32_t) std::lround(cfg.rw_temp_cooloff_mult * (float) max_rw_len));
                if (((int32_t) gen_ids.size() - last_rw_gen_idx) >= cooloff_tok) {
                    want_temp = cfg.temp;
                }
            }
            if (res.n_delphi_vetoes > 0 && cfg.delphi_veto_temp_bump > 0.0f) {
                want_temp = std::max(want_temp, cfg.temp + cfg.delphi_veto_temp_bump);
            }
            if ((cfg.rw_temp_cool_after_think || cfg.rw_temp_mode == LLAMA_PANTHEON_RW_TEMP_PANTHEON) && !in_think) {
                want_temp = cfg.temp;
            }
            if (std::fabs(want_temp - active_temp) > 1e-4f) {
                llama_sampler_free(smpl);
                seed_epoch += 1;
                active_temp = want_temp;
                smpl = make_sampler(active_temp, cfg.seed + seed_epoch * 7919u, &gen_ids);
            }
            if (active_temp > cfg.temp + 1e-4f) {
                res.n_temp_bump_steps += 1;
            }
        }

        const llama_token nxt = llama_sampler_sample(smpl, ctx, -1);

        // Two-way Delphi veto: reject premature </think> when Delphi says thinking isn't done yet
        if (use_pantheon && pantheon->has_delphi() && in_think &&
            think_end_id != LLAMA_TOKEN_NULL && nxt == think_end_id &&
            cfg.delphi_veto_thr > 0.0f &&
            res.n_delphi_vetoes < cfg.delphi_veto_max &&
            (int32_t) gen_ids.size() < cfg.delphi_veto_max_tok &&
            last_delphi_prob >= 0.0f && last_delphi_prob < cfg.delphi_veto_thr &&
            !veto_toks.empty()) {
            res.n_delphi_vetoes += 1;
            res.delphi_veto_probs.push_back(last_delphi_prob);
            close_think_armed = false;
            cooldown = std::max(cooldown, cfg.cooldown_tokens);
            bool decode_err = false;
            for (llama_token vtok : veto_toks) {
                if (res.total_fwd_steps >= cfg.max_new || (int32_t) gen_ids.size() >= cfg.max_new) {
                    break;
                }
                gen_ids.push_back(vtok);
                gen_pieces.push_back(tok_to_piece_str(vocab, vtok));
                llama_sampler_accept(smpl, vtok);
                if (decode_one(ctx, vtok, cur_pos) != 0) {
                    res.finish_reason = "decode_error";
                    decode_err = true;
                    break;
                }
                cur_pos += 1;
                res.total_fwd_steps += 1;
                if ((int32_t) cur_pos > res.peak_kv) {
                    res.peak_kv = (int32_t) cur_pos;
                }
                if (cfg.on_step_telemetry) {
                    int32_t passes = 1;
                    bool    skipped = false;
                    cfg.on_step_telemetry(passes, skipped);
                    res.sum_passes += passes;
                    if (skipped) {
                        res.n_t1_skips += 1;
                    }
                } else {
                    res.sum_passes += 1;
                }
            }
            if (decode_err) {
                break;
            }
            continue;
        }

        llama_sampler_accept(smpl, nxt);

        if (llama_vocab_is_eog(vocab, nxt)) {
            res.finish_reason = "stop";
            break;
        }

        const std::string piece = tok_to_piece_str(vocab, nxt);
        std::string prev_tail;
        if (!gen_pieces.empty()) {
            for (int i = (int) gen_pieces.size() - 1; i >= 0 && prev_tail.size() < 12; --i) {
                prev_tail = gen_pieces[(size_t) i] + prev_tail;
            }
        }
        gen_ids.push_back(nxt);
        gen_pieces.push_back(piece);

        if (think_end_id != LLAMA_TOKEN_NULL && nxt == think_end_id) {
            in_think = false;
            res.closed_think = true;
            res.close_delphi_prob = last_delphi_prob;
            if (cfg.on_think_changed) {
                cfg.on_think_changed(false);
            }
        }

        bool code_block_just_finished = false;
        if (use_code_struct && use_pantheon && in_think) {
            const bool was_in_code = code_trk.in_code();
            code_trk.feed_piece(piece);
            if ((code_trk.entered_code_on_piece || code_trk.top_level_decl_on_piece) &&
                stack.size() > 1 && ((int32_t) gen_ids.size() - stack.back().gen_idx) <= 24) {
                stack.back().kind = CP_CODE_ENTRY;
            }
            if (use_code_splice) {
                if (!was_in_code && (code_trk.in_code() || code_trk.entered_code_on_piece) && cur_code_start_idx < 0) {
                    cur_code_entry_cp_gen_idx = stack.empty() ? 0 : stack.back().gen_idx;
                    cur_code_start_idx        = cur_code_entry_cp_gen_idx;
                } else if (was_in_code && !code_trk.in_code() && cur_code_start_idx >= 0) {
                    code_block_just_finished = true;
                }
            }
        }

        const char * b_reason = use_pantheon ? llama_pantheon::classify_boundary(prev_tail, piece) : nullptr;
        cp_kind push_kind = CP_PROSE_UNIT;
        bool suppress_cp = false;
        if (use_code_struct && use_pantheon && b_reason != nullptr) {
            if (code_trk.exited_code_on_piece) {
                push_kind = CP_CODE_EXIT;
            } else if (code_trk.in_code()) {
                suppress_cp = true;
                res.n_mid_code_suppressed += 1;
            } else if (std::strcmp(b_reason, "paragraph") == 0) {
                push_kind = CP_PROSE_PARA;
            } else {
                push_kind = CP_PROSE_UNIT;
            }
        }
        recr_snap_guard snap_before_nxt;
        if (use_pantheon && b_reason != nullptr && !suppress_cp && !crystal_active &&
            stack_can_push((int32_t) gen_ids.size(), push_kind)) {
            snap_before_nxt.reset(llama_recr_snap_capture(ctx, 0));
        }

        if (decode_one(ctx, nxt, cur_pos) != 0) {
            res.finish_reason = "decode_error";
            break;
        }
        cur_pos += 1;
        res.total_fwd_steps += 1;
        if ((int32_t) cur_pos > res.peak_kv) {
            res.peak_kv = (int32_t) cur_pos;
        }

        if (cfg.on_step_telemetry) {
            int32_t passes = 1;
            bool    skipped = false;
            cfg.on_step_telemetry(passes, skipped);
            res.sum_passes += passes;
            if (skipped) {
                res.n_t1_skips += 1;
            }
        } else {
            res.sum_passes += 1;
        }

        if (!use_pantheon) {
            continue;
        }

        const float * h_t = llama_get_embeddings_layer_inp(ctx, (uint32_t) (pantheon->monitor_layer() + 1));
        compute_logit_scalars(llama_get_logits_ith(ctx, -1), n_vocab, cur_sc);

        if (snap_before_nxt.ptr != nullptr && !crystal_active) {
            boundary_cp cp;
            cp.unit_id       = next_unit_id++;
            cp.gen_idx       = (int32_t) gen_ids.size();
            cp.abs_seq_len   = cur_pos - 1;
            cp.reentry_tok   = nxt;
            cp.rewind_count  = pos_rewind_counts[cp.gen_idx];
            cp.kind          = push_kind;
            cp.snap          = std::move(snap_before_nxt);
            cp.hidden_anchor.assign(h_t, h_t + n_embd);
            stack.push_back(std::move(cp));
            if ((int32_t) stack.size() > cfg.max_checkpoints) {
                stack.erase(stack.begin() + 1); // preserve cp0 prompt boundary
            }
        }

        const boundary_cp & latest_cp = stack.back();
        cur_sc.tokens_since_t0 = (int32_t) gen_ids.size() - latest_cp.gen_idx;

        const float * gdn_ptr = nullptr;
        if (!gdn_feat.empty()) {
            if (use_gpu_feat) {
                gpu_feat.compute(ctx, 0, latest_cp.snap.ptr, gdn_feat.data(), (int32_t) gdn_feat.size());
            } else {
                llama_recr_snap * ps = prev_recr_state.ptr;
                llama_recr_state_features(ctx, 0, latest_cp.snap.ptr, &ps, gdn_feat.data(), (int32_t) gdn_feat.size());
                if (ps != prev_recr_state.ptr) {
                    prev_recr_state.ptr = ps;
                }
            }
            gdn_ptr = gdn_feat.data();
        }

        if (cooldown > 0) {
            cooldown -= 1;
        }

        const auto ev = pantheon->step(sess, h_t, latest_cp.hidden_anchor.data(), gdn_ptr, cur_sc, in_think);
        if (ev.pre_prob > res.max_pre_prob) {
            res.max_pre_prob = ev.pre_prob;
        }
        if (ev.onset_prob > res.max_onset_prob) {
            res.max_onset_prob = ev.onset_prob;
        }
        if (ev.pre_triggered) {
            res.n_pre_triggers += 1;
        }
        if (ev.onset_triggered) {
            res.n_onset_triggers += 1;
        }
        if (ev.delphi_prob >= 0.0f) {
            last_delphi_prob = ev.delphi_prob;
        }

        // 3a-0. Deferred Code-Block Splice: finalize completed code block and replace v1 with v2 if revised
        if (use_code_splice && code_block_just_finished && cur_code_start_idx >= 0 &&
            cur_code_start_idx < (int32_t) gen_ids.size()) {
            completed_code_block blk;
            blk.entry_cp_gen_idx = cur_code_entry_cp_gen_idx;
            blk.start_gen_idx    = cur_code_start_idx;
            blk.end_gen_idx      = (int32_t) gen_ids.size();
            std::string raw_blk;
            for (int32_t i = blk.start_gen_idx; i < blk.end_gen_idx; ++i) {
                blk.tokens.push_back(gen_ids[(size_t) i]);
                blk.pieces.push_back(gen_pieces[(size_t) i]);
                raw_blk += gen_pieces[(size_t) i];
            }
            blk.decl_name = extract_code_decl_name(raw_blk);
            blk.norm_text = normalize_code_ws(raw_blk);
            blk.balanced  = is_code_balanced(raw_blk);
            cur_code_start_idx        = -1;
            cur_code_entry_cp_gen_idx = -1;

            bool spliced = false;
            if (revision_armed && !code_blocks.empty() && blk.balanced &&
                (int32_t) blk.tokens.size() >= 8 && (int32_t) blk.tokens.size() <= 512 &&
                res.n_rewinds < eff_max_rewinds) {
                // Match newest prior block with same declaration name and changed body
                for (int32_t bi = (int32_t) code_blocks.size() - 1; bi >= 0; --bi) {
                    const auto & v1 = code_blocks[(size_t) bi];
                    if (v1.decl_name != blk.decl_name) continue;
                    if (v1.norm_text == blk.norm_text) continue;
                    if ((int32_t) blk.tokens.size() < std::max<int32_t>(8, (int32_t) v1.tokens.size() / 2)) continue;
                    // Locate v1's entry checkpoint on stack (never overwrite cp0 prompt)
                    boundary_cp * target = nullptr;
                    for (size_t si = 1; si < stack.size(); ++si) {
                        if (stack[si].gen_idx == v1.entry_cp_gen_idx) {
                            target = &stack[si];
                            break;
                        }
                    }
                    if (!target) continue;
                    const std::string fp = "splice:" + std::to_string(target->gen_idx) + ":" + make_fingerprint(blk.norm_text);
                    if (pruned_fingerprints.count(fp) > 0) continue;
                    pruned_fingerprints.insert(fp);

                    recr_snap_guard snap_t2(llama_recr_snap_capture(ctx, 0));
                    const float splice_alpha = (cfg.code_rewind_alpha >= 0.0f) ? cfg.code_rewind_alpha : 1.0f;
                    const bool ok_rw = llama_recr_rewind_blend(
                        ctx, 0, target->abs_seq_len,
                        target->snap.ptr, snap_t2.ptr,
                        nullptr, 0, splice_alpha, cfg.norm_preserve);
                    if (ok_rw) {
                        const int32_t     t_gen_idx = target->gen_idx;
                        const int32_t     rw_len    = std::max<int32_t>(1, (int32_t) gen_ids.size() - t_gen_idx);
                        const llama_pos   t_abs_len = target->abs_seq_len;
                        const llama_token re_tok    = target->reentry_tok;
                        target->rewind_count += 1;
                        pos_rewind_counts[t_gen_idx] = target->rewind_count;

                        while (!stack.empty() && stack.back().gen_idx > t_gen_idx) {
                            stack.pop_back();
                        }
                        code_blocks.resize((size_t) bi);
                        gen_ids.resize((size_t) t_gen_idx);
                        gen_pieces.resize((size_t) t_gen_idx);
                        close_think_armed = false;
                        last_delphi_prob  = -1.0f;
                        revision_armed    = false;
                        prev_recr_state.reset();
                        gpu_feat.reset_prev();
                        pantheon->on_rewind(sess);

                        bool decode_err = false;
                        if (decode_one(ctx, re_tok, t_abs_len) != 0) {
                            res.finish_reason = "decode_error";
                            decode_err = true;
                        } else {
                            cur_pos = t_abs_len + 1;
                            res.total_fwd_steps += 1;
                            for (size_t k = 0; k < blk.tokens.size(); ++k) {
                                if (res.total_fwd_steps >= cfg.max_new || (int32_t) gen_ids.size() >= cfg.max_new) {
                                    break;
                                }
                                const llama_token rtok = blk.tokens[k];
                                gen_ids.push_back(rtok);
                                gen_pieces.push_back(blk.pieces[k]);
                                llama_sampler_accept(smpl, rtok);
                                if (decode_one(ctx, rtok, cur_pos) != 0) {
                                    res.finish_reason = "decode_error";
                                    decode_err = true;
                                    break;
                                }
                                cur_pos += 1;
                                res.total_fwd_steps += 1;
                                if ((int32_t) cur_pos > res.peak_kv) {
                                    res.peak_kv = (int32_t) cur_pos;
                                }
                                if (cfg.on_step_telemetry) {
                                    int32_t passes = 1;
                                    bool    skipped = false;
                                    cfg.on_step_telemetry(passes, skipped);
                                    res.sum_passes += passes;
                                    if (skipped) res.n_t1_skips += 1;
                                } else {
                                    res.sum_passes += 1;
                                }
                            }
                        }
                        code_trk.rebuild(gen_pieces);
                        blk.entry_cp_gen_idx = t_gen_idx;
                        blk.start_gen_idx    = t_gen_idx;
                        blk.end_gen_idx      = (int32_t) gen_ids.size();
                        code_blocks.push_back(std::move(blk));
                        res.n_rewinds += 1;
                        res.n_code_splices += 1;
                        res.rewind_kinds.push_back("code_splice");
                        rw_fwd_steps.push_back(res.total_fwd_steps);
                        max_rw_len      = std::max(max_rw_len, rw_len);
                        last_rw_gen_idx = (int32_t) gen_ids.size();
                        cooldown        = cfg.cooldown_tokens;
                        spliced         = true;
                        if (decode_err) {
                            break;
                        }
                    }
                    break;
                }
            }
            if (spliced) {
                if (res.finish_reason == "decode_error") {
                    break;
                }
                continue;
            }
            code_blocks.push_back(std::move(blk));
        }

        // 3a. Delphi continuous thinking-effort early closure
        if (pantheon->has_delphi() && in_think && !crystal_active &&
            think_end_id != LLAMA_TOKEN_NULL && (int32_t) gen_ids.size() >= eff_min_think) {
            if (ev.delphi_triggered) {
                close_think_armed = true;
            }
            if (close_think_armed && b_reason != nullptr &&
                (std::strcmp(b_reason, "newline") == 0 || std::strcmp(b_reason, "paragraph") == 0)) {
                in_think = false;
                res.closed_think = true;
                close_think_armed = false;
                res.closed_by_delphi = true;
                res.close_delphi_prob = last_delphi_prob;
                if (cfg.on_think_changed) {
                    cfg.on_think_changed(false);
                }

                std::vector<llama_token> inj;
                inj.push_back(think_end_id);
                inj.insert(inj.end(), nl2_toks.begin(), nl2_toks.end());
                for (llama_token itok : inj) {
                    if (res.total_fwd_steps >= cfg.max_new || (int32_t) gen_ids.size() >= cfg.max_new) {
                        break;
                    }
                    gen_ids.push_back(itok);
                    gen_pieces.push_back(tok_to_piece_str(vocab, itok));
                    llama_sampler_accept(smpl, itok);
                    if (decode_one(ctx, itok, cur_pos) != 0) {
                        res.finish_reason = "decode_error";
                        break;
                    }
                    cur_pos += 1;
                    res.total_fwd_steps += 1;
                    if ((int32_t) cur_pos > res.peak_kv) {
                        res.peak_kv = (int32_t) cur_pos;
                    }
                }
                continue;
            }
        }

        // 3b. Active t2 crystallization window -> confirm & rewind
        if (crystal_active) {
            const int32_t c_len = (int32_t) gen_ids.size() - crystal_t1_idx;
            std::string real_so_far;
            for (int32_t i = crystal_t1_idx; i < (int32_t) gen_pieces.size(); ++i) {
                real_so_far += gen_pieces[(size_t) i];
            }
            if (cfg.require_confirm && !crystal_confirmed) {
                const bool benign_q = cfg.code_strict_guard && is_benign_design_question(real_so_far);
                if (!benign_q && llama_pantheon::detect_strict_contradiction(real_so_far)) {
                    crystal_confirmed = true;
                } else if (!benign_q && ev.onset_triggered && llama_pantheon::detect_lexical_backtrack(real_so_far)) {
                    crystal_confirmed = true;
                }
            }

            const bool substantive_ok = !cfg.require_substantive || llama_pantheon::has_substantive_realization(real_so_far);
            const bool hit_boundary = c_len >= cfg.min_crystal_tokens && b_reason != nullptr &&
                (std::strcmp(b_reason, "sentence") == 0 ||
                 std::strcmp(b_reason, "newline")  == 0 ||
                 std::strcmp(b_reason, "paragraph") == 0);
            const bool c_end = (hit_boundary && (substantive_ok || (cfg.require_confirm && !crystal_confirmed && c_len >= 24)))
                            || (c_len >= cfg.max_crystal_tokens);
            if (c_end) {
                crystal_active = false;
                if ((cfg.require_confirm && !crystal_confirmed) || !substantive_ok) {
                    cooldown = cfg.cooldown_tokens;
                    continue;
                }
                // Deferred Code-Block Splice: once Draft v1 exists, arm revision instead of immediately wiping v1
                if (use_code_splice && !code_blocks.empty()) {
                    revision_armed = true;
                    cooldown = cfg.cooldown_tokens;
                    continue;
                }
                // Splice-only mode: zero pre-code rewinds on code domains (artemis/hephaestus) until a code block exists
                if (cfg.code_splice_only && is_code_domain && code_blocks.empty()) {
                    cooldown = cfg.cooldown_tokens;
                    continue;
                }
                boundary_cp * target = stack_select_target(crystal_t1_idx, crystal_depth);
                if (target != nullptr && res.n_rewinds < eff_max_rewinds) {
                    std::string pruned_txt;
                    for (int32_t i = target->gen_idx; i < crystal_t1_idx && i < (int32_t) gen_pieces.size(); ++i) {
                        pruned_txt += gen_pieces[(size_t) i];
                    }
                    const std::string fp = std::to_string(target->gen_idx) + ":" + make_fingerprint(pruned_txt);
                    if (pruned_fingerprints.count(fp) > 0) {
                        cooldown = cfg.cooldown_tokens;
                        continue;
                    }
                    pruned_fingerprints.insert(fp);

                    recr_snap_guard snap_t2(llama_recr_snap_capture(ctx, 0));
                    const auto & alphas = pantheon->gdn_alphas();
                    const bool across_code = use_code_struct &&
                        (target->kind == CP_CODE_ENTRY || code_trk.in_code());
                    const bool use_code_alpha = across_code && cfg.code_rewind_alpha >= 0.0f;
                    const bool ok_rw = llama_recr_rewind_blend(
                        ctx, 0, target->abs_seq_len,
                        target->snap.ptr, snap_t2.ptr,
                        (use_code_alpha || alphas.empty()) ? nullptr : alphas.data(),
                        (use_code_alpha || alphas.empty()) ? 0 : (int32_t) alphas.size(),
                        use_code_alpha ? cfg.code_rewind_alpha : cfg.default_gdn_alpha,
                        cfg.norm_preserve);
                    if (ok_rw) {
                        const int32_t     t_gen_idx   = target->gen_idx;
                        const int32_t     rw_len      = std::max<int32_t>(1, (int32_t) gen_ids.size() - t_gen_idx);
                        const llama_pos   t_abs_len   = target->abs_seq_len;
                        const llama_token re_tok      = target->reentry_tok;
                        const cp_kind     t_kind      = target->kind;
                        target->rewind_count += 1;
                        pos_rewind_counts[t_gen_idx] = target->rewind_count;

                        while (!stack.empty() && stack.back().gen_idx > t_gen_idx) {
                            stack.pop_back();
                        }
                        while (!code_blocks.empty() && code_blocks.back().end_gen_idx > t_gen_idx) {
                            code_blocks.pop_back();
                        }
                        if (cur_code_start_idx > t_gen_idx) {
                            cur_code_start_idx        = -1;
                            cur_code_entry_cp_gen_idx = -1;
                        }
                        gen_ids.resize((size_t) t_gen_idx);
                        gen_pieces.resize((size_t) t_gen_idx);
                        if (use_code_struct) {
                            code_trk.rebuild(gen_pieces);
                        }
                        close_think_armed = false;
                        last_delphi_prob  = -1.0f;
                        prev_recr_state.reset();
                        gpu_feat.reset_prev();
                        pantheon->on_rewind(sess);

                        if (decode_one(ctx, re_tok, t_abs_len) != 0) {
                            res.finish_reason = "decode_error";
                            break;
                        }
                        cur_pos = t_abs_len + 1;
                        res.total_fwd_steps += 1;
                        res.n_rewinds += 1;
                        res.rewind_kinds.push_back(cp_kind_name(t_kind));
                        rw_fwd_steps.push_back(res.total_fwd_steps);
                        max_rw_len      = std::max(max_rw_len, rw_len);
                        last_rw_gen_idx = t_gen_idx;
                        if (cfg.rw_temp_mode == LLAMA_PANTHEON_RW_TEMP_BURST) {
                            burst_remaining = std::clamp(
                                (int32_t) std::lround(cfg.rw_temp_burst_frac * (float) rw_len),
                                16, 128);
                        }
                        cooldown = cfg.cooldown_tokens;
                    }
                }
            }
            continue;
        }

        // 3c. Query primary strict_pre supervisor
        if (in_think && cooldown == 0 && res.n_rewinds < eff_max_rewinds && ev.pre_triggered) {
            crystal_active    = true;
            crystal_confirmed = false;
            crystal_t1_idx    = (int32_t) gen_ids.size();
            crystal_depth     = ev.pre_depth;
        }
    }

    llama_sampler_free(smpl);

    res.tokens = std::move(gen_ids);
    for (const auto & p : gen_pieces) {
        res.text += p;
    }
    const auto t_end = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return res;
}
