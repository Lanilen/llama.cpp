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
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__F16C__) && defined(__AVX2__)
#include <immintrin.h>
#endif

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

    // Optional on-GPU backing (eliminates 48 MiB GPU->CPU PCIe stalls on boundary checkpoints)
    bool                       on_gpu = false;
    ggml_context_ptr           dev_ctx;
    ggml_backend_buffer_ptr    dev_buf;
    std::vector<ggml_tensor *> dev_r;
    std::vector<ggml_tensor *> dev_s;
};

static llama_memory_recurrent * get_recr_mem(const llama_context * ctx, llama_kv_cache ** out_attn = nullptr);
static int32_t find_seq_cell(const llama_memory_recurrent * mr, llama_seq_id seq_id);

static void recr_snap_ensure_host(const llama_recr_snap * snap_c) {
    if (!snap_c || !snap_c->on_gpu) {
        return;
    }
    auto * snap = const_cast<llama_recr_snap *>(snap_c);
    for (size_t i = 0; i < snap->layers.size(); ++i) {
        auto & ls = snap->layers[i];
        if (i < snap->dev_r.size() && snap->dev_r[i] && ls.r_bytes.empty()) {
            const size_t nb = ggml_nbytes(snap->dev_r[i]);
            ls.r_bytes.resize(nb);
            ggml_backend_tensor_get(snap->dev_r[i], ls.r_bytes.data(), 0, nb);
        }
        if (i < snap->dev_s.size() && snap->dev_s[i] && ls.s_f32.empty()) {
            const size_t n_elems = (size_t) ggml_nelements(snap->dev_s[i]);
            ls.s_f32.resize(n_elems);
            ggml_backend_tensor_get(snap->dev_s[i], ls.s_f32.data(), 0, n_elems * sizeof(float));
        }
    }
}

static llama_recr_snap * recr_snap_capture_gpu(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_recr_snap * reuse = nullptr) {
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

    ggml_backend_buffer_type_t buft = nullptr;
    std::vector<int32_t> active_il;
    for (size_t il = 0; il < mr->s_l.size(); ++il) {
        ggml_tensor * s = mr->s_l[il];
        ggml_tensor * r = mr->r_l[il];
        if (!s && !r) {
            continue;
        }
        if (s && s->buffer && !ggml_backend_buffer_is_host(s->buffer) && s->type == GGML_TYPE_F32) {
            if (!buft) {
                buft = ggml_backend_buffer_get_type(s->buffer);
            } else if (ggml_backend_buffer_get_type(s->buffer) != buft) {
                return llama_recr_snap_capture(ctx, seq_id);
            }
        } else if (s) {
            return llama_recr_snap_capture(ctx, seq_id);
        }
        active_il.push_back((int32_t) il);
    }
    if (!buft || active_il.empty()) {
        return llama_recr_snap_capture(ctx, seq_id);
    }

    llama_recr_snap * snap = reuse;
    const bool can_reuse = (snap != nullptr && snap->on_gpu && snap->layers.size() == active_il.size() && snap->dev_buf != nullptr);
    if (!can_reuse) {
        delete snap;
        snap = new llama_recr_snap();
        snap->on_gpu = true;
        const size_t nL = active_il.size();
        ggml_init_params sp = {
            /*mem_size=*/   (2 * nL + 8) * ggml_tensor_overhead(),
            /*mem_buffer=*/ nullptr,
            /*no_alloc=*/   true,
        };
        snap->dev_ctx.reset(ggml_init(sp));
        if (!snap->dev_ctx) {
            delete snap;
            return llama_recr_snap_capture(ctx, seq_id);
        }
        snap->layers.resize(nL);
        snap->dev_r.assign(nL, nullptr);
        snap->dev_s.assign(nL, nullptr);
        for (size_t i = 0; i < nL; ++i) {
            const int32_t il = active_il[i];
            snap->layers[i].layer_idx  = il;
            snap->layers[i].n_heads    = n_heads;
            snap->layers[i].head_elems = h_elems;
            if (mr->r_l[(size_t) il]) {
                snap->dev_r[i] = ggml_new_tensor_1d(snap->dev_ctx.get(), mr->r_l[(size_t) il]->type, mr->r_l[(size_t) il]->ne[0]);
            }
            if (mr->s_l[(size_t) il]) {
                snap->dev_s[i] = ggml_new_tensor_1d(snap->dev_ctx.get(), GGML_TYPE_F32, n_embd_s);
            }
        }
        snap->dev_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(snap->dev_ctx.get(), buft));
        if (!snap->dev_buf) {
            delete snap;
            return llama_recr_snap_capture(ctx, seq_id);
        }
    } else {
        for (auto & ls : snap->layers) {
            ls.r_bytes.clear();
            ls.s_f32.clear();
        }
    }

    // Build temporary view tensors for the sequence cell and copy all layers in one batched GPU->GPU call
    const size_t nL = active_il.size();
    ggml_init_params vp = {
        /*mem_size=*/   (2 * nL + 8) * ggml_tensor_overhead(),
        /*mem_buffer=*/ nullptr,
        /*no_alloc=*/   true,
    };
    ggml_context_ptr vctx(ggml_init(vp));
    std::vector<const ggml_tensor *> srcs;
    std::vector<ggml_tensor *>       dsts;
    srcs.reserve(2 * nL);
    dsts.reserve(2 * nL);
    for (size_t i = 0; i < nL; ++i) {
        const int32_t il = active_il[i];
        if (snap->dev_r[i] && mr->r_l[(size_t) il]) {
            ggml_tensor * r_full = mr->r_l[(size_t) il];
            ggml_tensor * r_view = ggml_view_1d(vctx.get(), r_full, r_full->ne[0], (size_t) cell * r_full->nb[1]);
            srcs.push_back(r_view);
            dsts.push_back(snap->dev_r[i]);
        }
        if (snap->dev_s[i] && mr->s_l[(size_t) il]) {
            ggml_tensor * s_full = mr->s_l[(size_t) il];
            ggml_tensor * s_view = ggml_view_1d(vctx.get(), s_full, n_embd_s, (size_t) cell * s_full->nb[1]);
            srcs.push_back(s_view);
            dsts.push_back(snap->dev_s[i]);
        }
    }
    if (!srcs.empty()) {
        ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), srcs.size());
    }
    return snap;
}

static llama_memory_recurrent * get_recr_mem(const llama_context * ctx, llama_kv_cache ** out_attn) {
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
    recr_snap_ensure_host(snap_t0);
    recr_snap_ensure_host(snap_t2);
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

// F16 weight matvec [out_dim, in_dim] with AVX2+F16C+FMA (halves L3 footprint on d_model=4096)
void linear_vec_f16(const float * __restrict__ x, const ggml_fp16_t * __restrict__ W, const float * __restrict__ b, int32_t in_dim, int32_t out_dim, float * __restrict__ out) {
    for (int32_t o = 0; o < out_dim; ++o) {
        const ggml_fp16_t * __restrict__ wrow = W + (size_t) o * (size_t) in_dim;
        float acc = b ? b[o] : 0.0f;
        int32_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
        __m256 v0 = _mm256_setzero_ps();
        __m256 v1 = _mm256_setzero_ps();
        const int32_t n16 = in_dim & ~15;
        for (; i < n16; i += 16) {
            __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (wrow + i)));
            __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (wrow + i + 8)));
            __m256 x0 = _mm256_loadu_ps(x + i);
            __m256 x1 = _mm256_loadu_ps(x + i + 8);
#ifdef __FMA__
            v0 = _mm256_fmadd_ps(w0, x0, v0);
            v1 = _mm256_fmadd_ps(w1, x1, v1);
#else
            v0 = _mm256_add_ps(v0, _mm256_mul_ps(w0, x0));
            v1 = _mm256_add_ps(v1, _mm256_mul_ps(w1, x1));
#endif
        }
        v0 = _mm256_add_ps(v0, v1);
        __m128 lo = _mm256_castps256_ps128(v0);
        __m128 hi = _mm256_extractf128_ps(v0, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        acc += _mm_cvtss_f32(s4);
#endif
        for (; i < in_dim; ++i) {
            acc += ggml_fp16_to_fp32(wrow[i]) * x[i];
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
    std::vector<ggml_fp16_t> proj_h_w16, proj_dh_w16;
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
        thread_local std::vector<float> dh, nh, ndh, feat, gzero, x, gi, gh;
        dh.resize((size_t) d_model);
        for (int32_t i = 0; i < d_model; ++i) {
            dh[(size_t) i] = h_t[i] - h_t0[i];
        }

        nh.resize((size_t) d_model);
        ndh.resize((size_t) d_model);
        rmsnorm_vec(h_t, norm_h.data(), d_model, nh.data());
        rmsnorm_vec(dh.data(), norm_dh.data(), d_model, ndh.data());

        const int32_t in_dim = 2 * bottleneck + gdn_dim + scalar_dim;
        feat.resize((size_t) in_dim);
        if (!proj_h_w16.empty() && !proj_dh_w16.empty()) {
            linear_vec_f16(nh.data(),  proj_h_w16.data(),  proj_h_b.data(),  d_model, bottleneck, feat.data());
            linear_vec_f16(ndh.data(), proj_dh_w16.data(), proj_dh_b.data(), d_model, bottleneck, feat.data() + bottleneck);
        } else {
            linear_vec(nh.data(),  proj_h_w.data(),  proj_h_b.data(),  d_model, bottleneck, feat.data());
            linear_vec(ndh.data(), proj_dh_w.data(), proj_dh_b.data(), d_model, bottleneck, feat.data() + bottleneck);
        }

        int32_t off = 2 * bottleneck;
        if (gdn_dim > 0) {
            const float * gsrc = gdn_feat;
            if (!gsrc) {
                gzero.assign((size_t) gdn_dim, 0.0f);
                gsrc = gzero.data();
            }
            layernorm_vec(gsrc, norm_gdn_w.data(), norm_gdn_b.data(), gdn_dim, feat.data() + off);
            off += gdn_dim;
        }
        layernorm_vec(sc_feat, norm_sc_w.data(), norm_sc_b.data(), scalar_dim, feat.data() + off);

        x.resize((size_t) hidden);
        linear_vec(feat.data(), fc1_w.data(), fc1_b.data(), in_dim, hidden, x.data());
        for (int32_t i = 0; i < hidden; ++i) {
            x[(size_t) i] = fast_silu(x[(size_t) i]);
        }

        if (has_gru) {
            if ((int32_t) gru_h.size() != hidden) {
                gru_h.assign((size_t) hidden, 0.0f);
            }
            const int32_t H = hidden;
            gi.resize((size_t) (3 * H));
            gh.resize((size_t) (3 * H));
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
    if (ok && d_model >= 2048) {
        e.proj_h_w16.resize(e.proj_h_w.size());
        for (size_t i = 0; i < e.proj_h_w.size(); ++i) {
            e.proj_h_w16[i] = ggml_fp32_to_fp16(e.proj_h_w[i]);
        }
        e.proj_dh_w16.resize(e.proj_dh_w.size());
        for (size_t i = 0; i < e.proj_dh_w.size(); ++i) {
            e.proj_dh_w16[i] = ggml_fp32_to_fp16(e.proj_dh_w[i]);
        }
    }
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

bool kv_opt_i32(const gguf_context * g, const char * key, int32_t & out) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return false;
    const enum gguf_type t = gguf_get_kv_type(g, id);
    if (t == GGUF_TYPE_INT32)  { out = gguf_get_val_i32(g, id); return true; }
    if (t == GGUF_TYPE_UINT32) { out = (int32_t) gguf_get_val_u32(g, id); return true; }
    if (t == GGUF_TYPE_INT64)  { out = (int32_t) gguf_get_val_i64(g, id); return true; }
    return false;
}

bool kv_opt_f32(const gguf_context * g, const char * key, float & out) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return false;
    const enum gguf_type t = gguf_get_kv_type(g, id);
    if (t == GGUF_TYPE_FLOAT32) { out = gguf_get_val_f32(g, id); return true; }
    if (t == GGUF_TYPE_FLOAT64) { out = (float) gguf_get_val_f64(g, id); return true; }
    return false;
}

bool kv_opt_bool(const gguf_context * g, const char * key, bool & out) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_BOOL) return false;
    out = gguf_get_val_bool(g, id);
    return true;
}

bool kv_opt_str(const gguf_context * g, const char * key, std::string & out) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_STRING) return false;
    const char * s = gguf_get_val_str(g, id);
    if (!s) return false;
    out = s;
    return true;
}

bool parse_default_effort(const std::string & s, llama_pantheon_effort & out) {
    if (s == "off" || s == "none" || s == "0") { out = LLAMA_PANTHEON_EFFORT_OFF;    return true; }
    if (s == "low")                            { out = LLAMA_PANTHEON_EFFORT_LOW;    return true; }
    if (s == "medium")                         { out = LLAMA_PANTHEON_EFFORT_MEDIUM; return true; }
    if (s == "high")                           { out = LLAMA_PANTHEON_EFFORT_HIGH;   return true; }
    return false;
}

bool parse_default_rw_temp_mode(const std::string & s, llama_pantheon_rw_temp_mode & out) {
    if (s == "off" || s == "none") { out = LLAMA_PANTHEON_RW_TEMP_OFF;      return true; }
    if (s == "window")             { out = LLAMA_PANTHEON_RW_TEMP_WINDOW;   return true; }
    if (s == "step")               { out = LLAMA_PANTHEON_RW_TEMP_STEP;     return true; }
    if (s == "burst")              { out = LLAMA_PANTHEON_RW_TEMP_BURST;    return true; }
    if (s == "pantheon")           { out = LLAMA_PANTHEON_RW_TEMP_PANTHEON; return true; }
    return false;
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
    std::vector<std::string> thanatos_phrases; // optional GGUF `pantheon.thanatos.phrases`
    llama_pantheon_defaults  defaults;         // optional GGUF `pantheon.default.*`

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
const std::vector<std::string> & llama_pantheon::thanatos_phrases()   const { return pimpl->thanatos_phrases; }
const llama_pantheon_defaults  & llama_pantheon::defaults()           const { return pimpl->defaults; }

void llama_pantheon::apply_defaults(llama_pantheon_gen_config & cfg) const {
    const auto & d = pimpl->defaults;
    if (d.has_effort)                   { cfg.effort                   = d.effort; }
    if (d.has_temp)                     { cfg.temp                     = d.temp; }
    if (d.has_rw_temp_mode)             { cfg.rw_temp_mode             = d.rw_temp_mode; }
    if (d.has_rw_temp_val)              { cfg.rw_temp_val              = d.rw_temp_val; }
    if (d.has_rw_temp_window)           { cfg.rw_temp_window           = d.rw_temp_window; }
    if (d.has_rw_temp_min_rw)           { cfg.rw_temp_min_rw           = d.rw_temp_min_rw; }
    if (d.has_rw_temp_burst_frac)       { cfg.rw_temp_burst_frac       = d.rw_temp_burst_frac; }
    if (d.has_rw_temp_cooloff_mult)     { cfg.rw_temp_cooloff_mult     = d.rw_temp_cooloff_mult; }
    if (d.has_rw_temp_step_offset)      { cfg.rw_temp_step_offset      = d.rw_temp_step_offset; }
    if (d.has_norw_think_temp)          { cfg.norw_think_temp          = d.norw_think_temp; }
    if (d.has_rw_temp_cool_after_think) { cfg.rw_temp_cool_after_think = d.rw_temp_cool_after_think; }
    if (d.has_code_struct_boundaries)   { cfg.code_struct_boundaries   = d.code_struct_boundaries; }
    if (d.has_code_splice)              { cfg.code_splice              = d.code_splice; }
    if (d.has_code_splice_only)         { cfg.code_splice_only         = d.code_splice_only; }
    if (d.has_code_strict_guard)        { cfg.code_strict_guard        = d.code_strict_guard; }
    if (d.has_code_max_rewinds)         { cfg.code_max_rewinds         = d.code_max_rewinds; }
    if (d.has_code_rewind_alpha)        { cfg.code_rewind_alpha        = d.code_rewind_alpha; }
    if (d.has_thanatos)                 { cfg.doom_catch               = d.thanatos; }
    if (d.has_thanatos_kmer_len)        { cfg.doom_kmer_len            = d.thanatos_kmer_len; }
    if (d.has_thanatos_window)          { cfg.doom_window              = d.thanatos_window; }
    if (d.has_thanatos_kmer_repeats)    { cfg.doom_kmer_repeats        = d.thanatos_kmer_repeats; }
    if (d.has_thanatos_min_span)        { cfg.doom_min_span            = d.thanatos_min_span; }
    if (d.has_thanatos_sat_ratio)       { cfg.doom_sat_ratio           = d.thanatos_sat_ratio; }
    if (d.has_thanatos_max_escapes)     { cfg.doom_max_escapes         = d.thanatos_max_escapes; }
    if (d.has_thanatos_temp)            { cfg.doom_temp                = d.thanatos_temp; }
    if (d.has_thanatos_temp_tokens)     { cfg.doom_temp_tokens         = d.thanatos_temp_tokens; }
    if (d.has_thanatos_min_think_after_escape) { cfg.doom_min_think_after_escape = d.thanatos_min_think_after_escape; }
    if (d.has_thanatos_rollback_step)   { cfg.doom_rollback_step       = d.thanatos_rollback_step; }
}

const std::vector<std::string> & llama_pantheon::default_thanatos_phrases() {
    static const std::vector<std::string> kDefault = {
        "\nWait — I'm going in circles. Let me drop this line of thought and approach the problem from a fresh angle:\n",
        "\nHold on, that angle looped too. Let me discard that attempt, re-read the problem carefully, and try a different method:\n",
        "\nLet me step back one last time, keep only what I have actually verified, and carefully finish the derivation:\n",
    };
    return kDefault;
}

std::vector<std::string> llama_pantheon::resolve_thanatos_phrases(
        const llama_pantheon * pantheon,
        const std::vector<std::string> & cli_phrases,
        const std::string & legacy_phrase,
        const std::vector<std::string> & slot_overrides) {
    // Priority: 1. CLI full bank (--thanatos-phrase) or legacy --doom-phrase
    //           2. Sidecar GGUF metadata (`pantheon.thanatos.phrases`)
    //           3. Built-in 3-stage escalating defaults
    // Followed by any non-empty per-slot CLI overrides (--thanatos-phrase-1/2/3).
    std::vector<std::string> phrases;
    if (!cli_phrases.empty()) {
        phrases = cli_phrases;
    } else if (!legacy_phrase.empty()) {
        phrases.push_back(legacy_phrase);
    } else if (pantheon != nullptr && !pantheon->thanatos_phrases().empty()) {
        phrases = pantheon->thanatos_phrases();
    } else {
        phrases = default_thanatos_phrases();
    }
    for (size_t i = 0; i < slot_overrides.size(); ++i) {
        if (!slot_overrides[i].empty()) {
            if (i >= phrases.size()) {
                const auto & defs = default_thanatos_phrases();
                while (phrases.size() <= i) {
                    phrases.push_back(defs[std::min(phrases.size(), defs.size() - 1)]);
                }
            }
            phrases[i] = slot_overrides[i];
        }
    }
    return phrases;
}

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

    const int64_t thp_id = gguf_find_key(gctx.get(), "pantheon.thanatos.phrases");
    if (thp_id >= 0) {
        const size_t n_thp = gguf_get_arr_n(gctx.get(), thp_id);
        m.thanatos_phrases.reserve(n_thp);
        for (size_t i = 0; i < n_thp; ++i) {
            const char * s = gguf_get_arr_str(gctx.get(), thp_id, i);
            if (s != nullptr && s[0] != '\0') {
                m.thanatos_phrases.emplace_back(s);
            }
        }
    }

    // Optional GGUF-baked inference defaults (`pantheon.default.*`)
    {
        auto & d = m.defaults;
        std::string tmp_s;
        if (kv_opt_str(gctx.get(), "pantheon.default.effort", tmp_s)) {
            d.has_effort = parse_default_effort(tmp_s, d.effort);
        }
        d.has_temp = kv_opt_f32(gctx.get(), "pantheon.default.temp", d.temp);
        if (kv_opt_str(gctx.get(), "pantheon.default.rw_temp_mode", tmp_s)) {
            d.has_rw_temp_mode = parse_default_rw_temp_mode(tmp_s, d.rw_temp_mode);
        }
        d.has_rw_temp_val              = kv_opt_f32 (gctx.get(), "pantheon.default.rw_temp_val",              d.rw_temp_val);
        d.has_rw_temp_window           = kv_opt_i32 (gctx.get(), "pantheon.default.rw_temp_window",           d.rw_temp_window);
        d.has_rw_temp_min_rw           = kv_opt_i32 (gctx.get(), "pantheon.default.rw_temp_min_rw",           d.rw_temp_min_rw);
        d.has_rw_temp_burst_frac       = kv_opt_f32 (gctx.get(), "pantheon.default.rw_temp_burst_frac",       d.rw_temp_burst_frac);
        d.has_rw_temp_cooloff_mult     = kv_opt_f32 (gctx.get(), "pantheon.default.rw_temp_cooloff_mult",     d.rw_temp_cooloff_mult);
        d.has_rw_temp_step_offset      = kv_opt_i32 (gctx.get(), "pantheon.default.rw_temp_step_offset",      d.rw_temp_step_offset);
        d.has_norw_think_temp          = kv_opt_f32 (gctx.get(), "pantheon.default.norw_think_temp",          d.norw_think_temp);
        d.has_rw_temp_cool_after_think = kv_opt_bool(gctx.get(), "pantheon.default.rw_temp_cool_after_think", d.rw_temp_cool_after_think);
        d.has_code_struct_boundaries   = kv_opt_bool(gctx.get(), "pantheon.default.code_struct_boundaries",   d.code_struct_boundaries);
        d.has_code_splice              = kv_opt_bool(gctx.get(), "pantheon.default.code_splice",              d.code_splice);
        d.has_code_splice_only         = kv_opt_bool(gctx.get(), "pantheon.default.code_splice_only",         d.code_splice_only);
        d.has_code_strict_guard        = kv_opt_bool(gctx.get(), "pantheon.default.code_strict_guard",        d.code_strict_guard);
        d.has_code_max_rewinds         = kv_opt_i32 (gctx.get(), "pantheon.default.code_max_rewinds",         d.code_max_rewinds);
        d.has_code_rewind_alpha        = kv_opt_f32 (gctx.get(), "pantheon.default.code_rewind_alpha",        d.code_rewind_alpha);
        d.has_thanatos                 = kv_opt_bool(gctx.get(), "pantheon.default.thanatos",                 d.thanatos);
        d.has_thanatos_kmer_len        = kv_opt_i32 (gctx.get(), "pantheon.default.thanatos.kmer_len",        d.thanatos_kmer_len);
        d.has_thanatos_window          = kv_opt_i32 (gctx.get(), "pantheon.default.thanatos.window",          d.thanatos_window);
        d.has_thanatos_kmer_repeats    = kv_opt_i32 (gctx.get(), "pantheon.default.thanatos.kmer_repeats",    d.thanatos_kmer_repeats);
        d.has_thanatos_min_span        = kv_opt_i32 (gctx.get(), "pantheon.default.thanatos.min_span",        d.thanatos_min_span);
        d.has_thanatos_sat_ratio       = kv_opt_f32 (gctx.get(), "pantheon.default.thanatos.sat_ratio",       d.thanatos_sat_ratio);
        d.has_thanatos_max_escapes     = kv_opt_i32 (gctx.get(), "pantheon.default.thanatos.max_escapes",     d.thanatos_max_escapes);
        d.has_thanatos_temp            = kv_opt_f32 (gctx.get(), "pantheon.default.thanatos.temp",            d.thanatos_temp);
        d.has_thanatos_temp_tokens     = kv_opt_i32 (gctx.get(), "pantheon.default.thanatos.temp_tokens",     d.thanatos_temp_tokens);
        d.has_thanatos_min_think_after_escape = kv_opt_i32(gctx.get(), "pantheon.default.thanatos.min_think_after_escape", d.thanatos_min_think_after_escape);
        d.has_thanatos_rollback_step   = kv_opt_i32 (gctx.get(), "pantheon.default.thanatos.rollback_step",   d.thanatos_rollback_step);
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

    LLAMA_LOG_INFO("%s: loaded '%s' (d=%d, gdn_dim=%d, experts=%zu, depth=%d, delphi=%d, gdn_gates=%zu, thanatos_phrases=%zu, baked_defaults=%d, pre_thr=%.4f, onset_thr=%.4f)\n",
        __func__, path.c_str(), m.d_model, m.gdn_dim, m.experts.size(),
        (int) m.has_trained_depth, (int) m.has_delphi, m.gdn_alphas.size(),
        m.thanatos_phrases.size(), (int) m.defaults.has_any(), m.default_pre_thr, m.default_onset_thr);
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
    const bool run_onset  = pimpl->has_onset;
    const bool run_delphi = pimpl->has_delphi && si.delphi_enabled && in_think;

    // Flatten all independent experts (strict_pre Olympus+top-k, onset Olympus+top-k, Delphi)
    // and evaluate them in parallel across CPU threads via OpenMP.
    struct exp_job {
        const expert_weights * w = nullptr;
        std::vector<float>   * h = nullptr;
        float                  pl = 0.0f;
        std::vector<float>     dl;
    };
    std::vector<exp_job> jobs;
    jobs.reserve(8);

    int pre_oly_idx = -1;
    std::vector<std::pair<int, float>> pre_exp_idx;
    if (pimpl->strict_pre.has_olympus) {
        pre_oly_idx = (int) jobs.size();
        jobs.push_back({ &pimpl->strict_pre.olympus, &si.pre_oly_h, 0.0f, {} });
    }
    for (size_t i = 0; i < pimpl->strict_pre.experts.size(); ++i) {
        const float wi = i < si.route_w_pre.size() ? si.route_w_pre[i] : 0.0f;
        if (wi != 0.0f) {
            pre_exp_idx.push_back({ (int) jobs.size(), wi });
            jobs.push_back({ &pimpl->strict_pre.experts[i], &si.pre_exp_h[i], 0.0f, {} });
        }
    }

    int onset_oly_idx = -1;
    std::vector<std::pair<int, float>> onset_exp_idx;
    if (run_onset) {
        if (pimpl->onset.has_olympus) {
            onset_oly_idx = (int) jobs.size();
            jobs.push_back({ &pimpl->onset.olympus, &si.onset_oly_h, 0.0f, {} });
        }
        for (size_t i = 0; i < pimpl->onset.experts.size(); ++i) {
            const float wi = i < si.route_w_onset.size() ? si.route_w_onset[i] : 0.0f;
            if (wi != 0.0f) {
                onset_exp_idx.push_back({ (int) jobs.size(), wi });
                jobs.push_back({ &pimpl->onset.experts[i], &si.onset_exp_h[i], 0.0f, {} });
            }
        }
    }

    int delphi_idx = -1;
    if (run_delphi) {
        delphi_idx = (int) jobs.size();
        jobs.push_back({ &pimpl->delphi, &si.delphi_h, 0.0f, {} });
    }

    const int n_jobs = (int) jobs.size();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(std::min(n_jobs, 4)) if(n_jobs >= 2)
#endif
    for (int j = 0; j < n_jobs; ++j) {
        jobs[(size_t) j].w->step(h_t, h_t0, gdn_feat, sc_arr, *jobs[(size_t) j].h, jobs[(size_t) j].pl, jobs[(size_t) j].dl);
    }

    // 1. Reduce strict_pre MoE
    {
        float pull_acc = 0.0f;
        std::vector<float> dl((size_t) pimpl->max_depth, 0.0f);
        for (const auto & kv : pre_exp_idx) {
            const auto & jb = jobs[(size_t) kv.first];
            pull_acc += kv.second * jb.pl;
            for (int32_t d = 0; d < pimpl->max_depth; ++d) {
                dl[(size_t) d] += kv.second * jb.dl[(size_t) d];
            }
        }
        if (pre_oly_idx >= 0) {
            const auto & jb = jobs[(size_t) pre_oly_idx];
            pull_acc = jb.pl + pimpl->strict_pre.residual_scale * pull_acc;
            for (int32_t d = 0; d < pimpl->max_depth; ++d) {
                dl[(size_t) d] = jb.dl[(size_t) d] + pimpl->strict_pre.residual_scale * dl[(size_t) d];
            }
        }
        out.pre_prob = fast_sigmoid(pull_acc);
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
    }

    // 2. Reduce onset MoE
    if (run_onset) {
        float pull_acc = 0.0f;
        for (const auto & kv : onset_exp_idx) {
            pull_acc += kv.second * jobs[(size_t) kv.first].pl;
        }
        if (onset_oly_idx >= 0) {
            pull_acc = jobs[(size_t) onset_oly_idx].pl + pimpl->onset.residual_scale * pull_acc;
        }
        out.onset_prob = fast_sigmoid(pull_acc);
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

    // 3. Delphi convergence oracle
    if (delphi_idx >= 0) {
        out.delphi_prob = fast_sigmoid(jobs[(size_t) delphi_idx].pl);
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

llama_pantheon::doomloop_match llama_pantheon::detect_tail_doomloop(
        const std::vector<llama_token> & gen_ids,
        int32_t floor_idx,
        int32_t kmer_len,
        int32_t window,
        int32_t min_kmer_repeats,
        int32_t min_span,
        float   sat_ratio) {
    doomloop_match res;
    const int32_t n = (int32_t) gen_ids.size();
    const int32_t start_floor = std::clamp(floor_idx, 0, n);
    const int32_t avail = n - start_floor;
    const int32_t k = std::max<int32_t>(4, kmer_len);
    const int32_t req_span = std::max<int32_t>(min_span, 2 * k);
    if (avail < req_span) {
        return res;
    }

    // 1. Exact periodic tail cycle check (P in [4, min(512, avail / 3)]).
    const int32_t max_p = std::min<int32_t>(512, avail / 3);
    for (int32_t p = 4; p <= max_p; ++p) {
        int32_t match_len = 0;
        while ((n - 1 - match_len - p) >= start_floor &&
               gen_ids[(size_t) (n - 1 - match_len)] == gen_ids[(size_t) (n - 1 - match_len - p)]) {
            match_len += 1;
        }
        const int32_t total_len = match_len + p;
        const int32_t copies = total_len / p;
        if (copies >= 3 && copies * p >= req_span) {
            res.detected       = true;
            res.period         = p;
            res.repeats        = copies;
            res.loop_start_idx = n - copies * p;
            res.unique_ratio   = (float) p / (float) (copies * p);
            res.reason         = "periodic";
            return res;
        }
    }

    // 2. k-mer repeat & tail saturation check over trailing window.
    const int32_t win_start = std::max(start_floor, n - std::max(window, k * 4));
    const int32_t n_kmers   = (n - win_start) - k + 1;
    if (n_kmers < min_kmer_repeats) {
        return res;
    }

    auto hash_kmer = [&](int32_t pos) -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        for (int32_t j = 0; j < k; ++j) {
            uint64_t v = (uint64_t) (uint32_t) gen_ids[(size_t) (pos + j)];
            h ^= v;
            h *= 1099511628211ULL;
        }
        return h;
    };
    auto eq_kmer = [&](int32_t a, int32_t b) -> bool {
        for (int32_t j = 0; j < k; ++j) {
            if (gen_ids[(size_t) (a + j)] != gen_ids[(size_t) (b + j)]) {
                return false;
            }
        }
        return true;
    };

    struct kmer_stat {
        int32_t rep_pos   = 0;
        int32_t first_pos = 0;
        int32_t last_pos  = 0;
        int32_t count     = 0;
    };
    std::unordered_map<uint64_t, std::vector<kmer_stat>> table;
    table.reserve((size_t) n_kmers);

    const int32_t tail_proximity = std::clamp(window / 4, 128, 512);
    int32_t best_count     = 0;
    int32_t best_first_pos = -1;

    for (int32_t pos = win_start; pos <= n - k; ++pos) {
        const uint64_t h = hash_kmer(pos);
        auto & bucket = table[h];
        kmer_stat * found = nullptr;
        for (auto & st : bucket) {
            if (eq_kmer(st.rep_pos, pos)) {
                found = &st;
                break;
            }
        }
        if (found) {
            found->count += 1;
            found->last_pos = pos;
        } else {
            bucket.push_back({ pos, pos, pos, 1 });
            found = &bucket.back();
        }
        if (found->count >= min_kmer_repeats &&
            (found->last_pos + k - found->first_pos) >= req_span &&
            (n - (found->last_pos + k)) <= tail_proximity) {
            if (found->count > best_count || (found->count == best_count && (best_first_pos < 0 || found->first_pos < best_first_pos))) {
                best_count     = found->count;
                best_first_pos = found->first_pos;
            }
        }
    }

    if (best_count >= min_kmer_repeats && best_first_pos >= 0) {
        res.detected       = true;
        res.period         = 0;
        res.repeats        = best_count;
        res.loop_start_idx = best_first_pos;
        res.reason         = "kmer_repeat";
        return res;
    }

    // 2b. Tail unique k-mer saturation (checks 256-tok and 512-tok trailing windows for drifting/mutating loops).
    if (sat_ratio > 0.0f && sat_ratio < 1.0f) {
        const int32_t sat_windows[2] = { 256, 512 };
        for (int32_t target_w : sat_windows) {
            const int32_t sat_win = std::min<int32_t>(avail, target_w);
            if (sat_win < 160 || (target_w == 512 && avail < 384)) {
                continue;
            }
            const int32_t sat_start   = n - sat_win;
            const int32_t total_sat   = sat_win - k + 1;
            int32_t       unique_sat  = 0;
            int32_t       earliest_rp = -1;
            std::unordered_map<uint64_t, std::vector<int32_t>> sat_tbl;
            sat_tbl.reserve((size_t) total_sat);
            for (int32_t pos = sat_start; pos <= n - k; ++pos) {
                const uint64_t h = hash_kmer(pos);
                auto & bucket = sat_tbl[h];
                int32_t prev_pos = -1;
                for (int32_t p0 : bucket) {
                    if (eq_kmer(p0, pos)) {
                        prev_pos = p0;
                        break;
                    }
                }
                if (prev_pos >= 0) {
                    if (earliest_rp < 0 || prev_pos < earliest_rp) {
                        earliest_rp = prev_pos;
                    }
                } else {
                    bucket.push_back(pos);
                    unique_sat += 1;
                }
            }
            const float u_ratio = (float) unique_sat / (float) std::max<int32_t>(1, total_sat);
            if (u_ratio < res.unique_ratio) {
                res.unique_ratio = u_ratio;
            }
            if (u_ratio < sat_ratio && earliest_rp >= 0) {
                res.detected       = true;
                res.period         = 0;
                res.repeats        = total_sat - unique_sat;
                res.loop_start_idx = earliest_rp;
                res.reason         = "kmer_saturation";
                return res;
            }
        }
    }

    return res;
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

// Fast batched on-GPU recurrent GDN state feature extractor:
// Packs all linear layers into contiguous [8192, 1, nL * n_blocks] tensors via one batched
// GPU->GPU ggml_backend_tensor_copy_n and computes s_sq, dot0, dotp via 3 fused ggml_mul_mat
// dot-product kernels (ZERO 48 MiB intermediate VRAM buffers, 9 GPU ops total).
struct recr_feat_gpu {
    ggml_backend_t                   backend     = nullptr;
    llama_memory_recurrent *         mr          = nullptr;
    std::vector<int32_t>             layer_ids;
    int64_t                          n_embd_s    = 0;
    int64_t                          block_k     = 8192;
    int64_t                          n_blocks    = 0;
    int32_t                          built_cell  = -1;
    bool                             has_prev    = false;
    const llama_recr_snap *          last_t0     = nullptr;
    int32_t                          last_t0_uid = -1;
    std::vector<double>              t0_sq;
    std::vector<double>              t0_norms;
    std::vector<double>              prev_sq;

    ggml_context_ptr                 state_ctx;
    ggml_backend_buffer_ptr          state_buf;
    ggml_tensor *                    dev_cur_all  = nullptr; // [block_k, 1, nL * n_blocks]
    ggml_tensor *                    dev_t0_all   = nullptr; // [block_k, 1, nL * n_blocks]
    ggml_tensor *                    dev_prev_all = nullptr; // [block_k, 1, nL * n_blocks]
    std::vector<ggml_tensor *>       dev_cur_v;              // [nL] 1D views into dev_cur_all
    std::vector<ggml_tensor *>       dev_t0_v;               // [nL] 1D views into dev_t0_all

    ggml_context_ptr                 cell_vctx;
    std::vector<const ggml_tensor *> live_s_src;             // [nL] cell views into mr->s_l

    ggml_context_ptr                 graph_ctx;
    ggml_backend_buffer_ptr          graph_buf;
    ggml_cgraph *                    gf          = nullptr;
    ggml_tensor *                    out_scalars = nullptr;  // [3, nL]
    ggml_cgraph *                    gf_t0       = nullptr;
    ggml_tensor *                    out_t0_sq   = nullptr;  // [1, nL]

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
        n_embd_s = ctx->get_model().hparams.n_embd_s();
        if (n_embd_s >= 8192 && (n_embd_s % 8192) == 0) {
            block_k = 8192;
        } else if (n_embd_s >= 1024 && (n_embd_s % 512) == 0) {
            block_k = 512;
        } else {
            return false;
        }
        n_blocks = n_embd_s / block_k;

        ggml_tensor * s0 = mr->s_l[(size_t) layer_ids[0]];
        if (!s0 || !s0->buffer || s0->type != GGML_TYPE_F32 || ggml_backend_buffer_is_host(s0->buffer)) {
            return false;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(s0->buffer));
        if (!dev) {
            return false;
        }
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

        const size_t nL = layer_ids.size();
        ggml_init_params sp = {
            /*mem_size=*/   (2 * nL + 16) * ggml_tensor_overhead(),
            /*mem_buffer=*/ nullptr,
            /*no_alloc=*/   true,
        };
        state_ctx.reset(ggml_init(sp));
        if (!state_ctx) {
            return false;
        }
        dev_cur_all  = ggml_new_tensor_3d(state_ctx.get(), GGML_TYPE_F32, block_k, 1, (int64_t) nL * n_blocks);
        dev_t0_all   = ggml_new_tensor_3d(state_ctx.get(), GGML_TYPE_F32, block_k, 1, (int64_t) nL * n_blocks);
        dev_prev_all = ggml_new_tensor_3d(state_ctx.get(), GGML_TYPE_F32, block_k, 1, (int64_t) nL * n_blocks);
        state_buf.reset(ggml_backend_alloc_ctx_tensors(state_ctx.get(), backend));
        if (!state_buf) {
            return false;
        }
        ggml_backend_buffer_clear(state_buf.get(), 0);

        dev_cur_v.resize(nL);
        dev_t0_v.resize(nL);
        t0_sq.assign(nL, 0.0);
        t0_norms.assign(nL, 1e-6);
        prev_sq.assign(nL, 0.0);
        const size_t layer_bytes = (size_t) n_embd_s * sizeof(float);
        for (size_t i = 0; i < nL; ++i) {
            dev_cur_v[i] = ggml_view_1d(state_ctx.get(), dev_cur_all, n_embd_s, i * layer_bytes);
            dev_t0_v[i]  = ggml_view_1d(state_ctx.get(), dev_t0_all,  n_embd_s, i * layer_bytes);
        }

        // Build zero-intermediate batched dot-product graphs once
        const size_t max_nodes = 64;
        ggml_init_params gp = {
            /*mem_size=*/   max_nodes * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(max_nodes, false) + 65536,
            /*mem_buffer=*/ nullptr,
            /*no_alloc=*/   true,
        };
        graph_ctx.reset(ggml_init(gp));
        if (!graph_ctx) {
            return false;
        }
        ggml_context * g = graph_ctx.get();
        auto dot_per_layer = [&](ggml_tensor * a, ggml_tensor * b) -> ggml_tensor * {
            // [block_k, 1, nL*n_blocks] x [block_k, 1, nL*n_blocks] -> [1, 1, nL*n_blocks] -> [n_blocks, nL] -> [1, nL]
            ggml_tensor * mm = ggml_mul_mat(g, a, b);
            ggml_tensor * r2 = ggml_reshape_2d(g, mm, n_blocks, (int64_t) nL);
            return ggml_sum_rows(g, r2);
        };

        // Main per-token feature graph: 3 fused mul_mat dot products + 3 tiny sum_rows + 2 concats + 1 cpy (9 ops!)
        gf = ggml_new_graph_custom(g, max_nodes, false);
        ggml_tensor * s_sq = dot_per_layer(dev_cur_all, dev_cur_all);
        ggml_tensor * dot0 = dot_per_layer(dev_cur_all, dev_t0_all);
        ggml_tensor * dotp = dot_per_layer(dev_cur_all, dev_prev_all);
        out_scalars        = ggml_concat(g, ggml_concat(g, s_sq, dot0, 0), dotp, 0); // [3, nL] -> linear i*3 + {0,1,2}
        ggml_set_output(out_scalars);
        ggml_build_forward_expand(gf, out_scalars);
        ggml_build_forward_expand(gf, ggml_cpy(g, dev_cur_all, dev_prev_all));

        // Rare boundary t0 norm graph (2 ops total, runs only when boundary changes)
        gf_t0     = ggml_new_graph_custom(g, 32, false);
        out_t0_sq = dot_per_layer(dev_t0_all, dev_t0_all);
        ggml_set_output(out_t0_sq);
        ggml_build_forward_expand(gf_t0, out_t0_sq);

        graph_buf.reset(ggml_backend_alloc_ctx_tensors(g, backend));
        if (!graph_buf) {
            return false;
        }
        return true;
    }

    bool bind_cell(int32_t cell) {
        const size_t nL = layer_ids.size();
        ggml_init_params vp = {
            /*mem_size=*/   (nL + 8) * ggml_tensor_overhead(),
            /*mem_buffer=*/ nullptr,
            /*no_alloc=*/   true,
        };
        cell_vctx.reset(ggml_init(vp));
        if (!cell_vctx) {
            return false;
        }
        live_s_src.resize(nL);
        for (size_t i = 0; i < nL; ++i) {
            ggml_tensor * s_full = mr->s_l[(size_t) layer_ids[i]];
            live_s_src[i] = ggml_view_1d(cell_vctx.get(), s_full, n_embd_s, (size_t) cell * s_full->nb[1]);
        }
        built_cell = cell;
        return true;
    }

    void reset_prev() {
        has_prev = false;
    }

    int32_t compute(llama_context * ctx, llama_seq_id seq_id, const llama_recr_snap * snap_t0, int32_t t0_uid, float * out_feat, int32_t max_feat) {
        if (!backend || !mr) {
            return 0;
        }
        ctx->synchronize();
        const int32_t cell = find_seq_cell(mr, seq_id);
        if (cell < 0) {
            return 0;
        }
        if (cell != built_cell) {
            if (!bind_cell(cell)) {
                return 0;
            }
        }
        const size_t nL = layer_ids.size();

        // 1. Copy all live recurrent matrices -> contiguous dev_cur_all in ONE batched GPU->GPU call
        ggml_backend_tensor_copy_n(live_s_src.data(), dev_cur_v.data(), nL);

        // 2. Update dev_t0_all & t0_sq ONLY when boundary checkpoint changes
        if (snap_t0 != last_t0 || t0_uid != last_t0_uid) {
            last_t0 = snap_t0;
            last_t0_uid = t0_uid;
            if (snap_t0 && snap_t0->layers.size() == nL) {
                if (snap_t0->on_gpu && snap_t0->dev_s.size() == nL) {
                    std::vector<const ggml_tensor *> s_srcs(nL);
                    for (size_t i = 0; i < nL; ++i) {
                        s_srcs[i] = snap_t0->dev_s[i];
                    }
                    ggml_backend_tensor_copy_n(s_srcs.data(), dev_t0_v.data(), nL);
                } else {
                    for (size_t i = 0; i < nL; ++i) {
                        const auto & v = snap_t0->layers[i].s_f32;
                        if ((int64_t) v.size() == n_embd_s) {
                            ggml_backend_tensor_set(dev_t0_v[i], v.data(), 0, v.size() * sizeof(float));
                        }
                    }
                }
                if (ggml_backend_graph_compute(backend, gf_t0) == GGML_STATUS_SUCCESS) {
                    std::vector<float> tmp(nL, 0.0f);
                    ggml_backend_tensor_get(out_t0_sq, tmp.data(), 0, nL * sizeof(float));
                    for (size_t i = 0; i < nL; ++i) {
                        t0_sq[i]    = std::max(0.0, (double) tmp[i]);
                        t0_norms[i] = std::max(1e-6, std::sqrt(t0_sq[i]));
                    }
                }
            }
        }

        // 3. Execute 9-op zero-intermediate dot-product graph + copy dev_cur_all -> dev_prev_all
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            return 0;
        }
        std::vector<float> sc(nL * 3, 0.0f);
        ggml_backend_tensor_get(out_scalars, sc.data(), 0, sc.size() * sizeof(float));

        const bool have_t0 = (snap_t0 != nullptr && snap_t0->layers.size() == nL);
        int32_t written = 0;
        for (size_t i = 0; i < nL && written + 4 <= max_feat; ++i) {
            const double s_sq  = std::max(0.0, (double) sc[i * 3 + 0]);
            const double dot0  = (double) sc[i * 3 + 1];
            const double dotp  = (double) sc[i * 3 + 2];

            const double s_norm  = std::max(1e-6, std::sqrt(s_sq));
            const float log_norm = (float) std::log1p(s_norm);
            float drift = 0.0f;
            float rot   = 0.0f;
            if (have_t0) {
                const double d0_sq   = std::max(0.0, s_sq + t0_sq[i] - 2.0 * dot0);
                const double s0_norm = t0_norms[i];
                drift = (float) (std::sqrt(d0_sq) / s0_norm);
                const double cos_v = std::clamp(dot0 / (s_norm * s0_norm), -1.0, 1.0);
                rot = (float) (1.0 - cos_v);
            }
            const double dp_sq = has_prev ? std::max(0.0, s_sq + prev_sq[i] - 2.0 * dotp) : 0.0;
            const float shock  = has_prev ? (float) (std::sqrt(dp_sq) / s_norm) : 0.0f;
            prev_sq[i] = s_sq;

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
    std::vector<std::vector<llama_token>> doom_phrase_bank;
    if (cfg.doom_catch) {
        const auto resolved_phrases = llama_pantheon::resolve_thanatos_phrases(
            pantheon, cfg.thanatos_phrases, cfg.doom_phrase, cfg.thanatos_phrase_slots);
        doom_phrase_bank.reserve(resolved_phrases.size());
        for (const auto & p : resolved_phrases) {
            doom_phrase_bank.push_back(encode_simple(vocab, p));
        }
    }
    const bool need_checkpoints = use_pantheon || cfg.doom_catch;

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

    if (need_checkpoints && prompt_len >= 2) {
        if (decode_chunk(ctx, prompt_tokens.data(), prompt_len - 1, 0, false) != 0) {
            llama_sampler_free(smpl);
            res.finish_reason = "decode_error";
            return res;
        }
        snap_before_last.reset(recr_snap_capture_gpu(ctx, 0));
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
        if (need_checkpoints) {
            snap_before_last.reset(recr_snap_capture_gpu(ctx, 0));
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
    } else if (cfg.doom_catch) {
        boundary_cp cp0;
        cp0.unit_id     = next_unit_id++;
        cp0.gen_idx     = 0;
        cp0.abs_seq_len = abs_len_0;
        cp0.reentry_tok = prompt_tokens.back();
        cp0.kind        = CP_PROMPT;
        cp0.snap        = std::move(snap_before_last);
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
    int32_t                              doom_floor_idx            = 0;
    int32_t                              doom_temp_remaining       = 0;
    int32_t                              doom_think_lock_remaining = 0;
    int32_t                              answer_start_idx          = -1;
    int32_t                              last_doom_pre_gen_idx     = -1;
    int32_t                              last_doom_post_gen_idx    = -1;
    const bool                           dyn_temp_enabled =
        (use_pantheon && (cfg.rw_temp_mode != LLAMA_PANTHEON_RW_TEMP_OFF || cfg.delphi_veto_temp_bump > 0.0f)) ||
        (cfg.doom_catch && cfg.doom_temp > cfg.temp);
    llama_pantheon_step_scalars          cur_sc;
    if (use_pantheon) {
        compute_logit_scalars(llama_get_logits_ith(ctx, -1), n_vocab, cur_sc);
    }

    res.finish_reason = "length";

    const bool pan_prof = (std::getenv("LLAMA_LOOP_PROFILE") != nullptr && std::atoi(std::getenv("LLAMA_LOOP_PROFILE")) != 0);
    int64_t pt_decode = 0, pt_logit = 0, pt_gdn = 0, pt_step = 0, pt_snap = 0, pt_samp = 0;
    auto pnow = [&]() -> int64_t { return pan_prof ? ggml_time_us() : 0; };

    std::vector<recr_snap_guard> free_gpu_snaps;
    int32_t eff_max_cp = use_gpu_feat ? std::min(cfg.max_checkpoints, 8) : cfg.max_checkpoints;
    if (cfg.doom_catch) {
        eff_max_cp = std::max<int32_t>(eff_max_cp, 16);
    }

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
            if (doom_temp_remaining > 0) {
                if (in_think) {
                    want_temp = std::max(want_temp, cfg.doom_temp);
                    doom_temp_remaining -= 1;
                } else {
                    doom_temp_remaining = 0;
                }
            }
            if ((cfg.rw_temp_cool_after_think || cfg.rw_temp_mode == LLAMA_PANTHEON_RW_TEMP_PANTHEON || cfg.doom_catch) && !in_think) {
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

        const int64_t ts0 = pnow();
        // Suppress premature </think> right after a Thanatos escape so small models actually rethink instead of bailing on token #1.
        if (cfg.doom_catch && in_think && doom_think_lock_remaining > 0 && think_end_id != LLAMA_TOKEN_NULL) {
            float * lg_mut = llama_get_logits_ith(ctx, -1);
            if (lg_mut != nullptr && think_end_id >= 0 && think_end_id < n_vocab) {
                lg_mut[think_end_id] = -1e30f;
            }
            doom_think_lock_remaining -= 1;
        }
        const bool direct_greedy = (active_temp <= 0.0f && cfg.presence_penalty <= 0.0f);
        llama_token nxt = LLAMA_TOKEN_NULL;
        if (direct_greedy) {
            const float * lg = llama_get_logits_ith(ctx, -1);
            int32_t best_i = 0;
            float   best_v = lg[0];
            for (int32_t i = 1; i < n_vocab; ++i) {
                if (lg[i] > best_v) {
                    best_v = lg[i];
                    best_i = i;
                }
            }
            nxt = (llama_token) best_i;
        } else {
            nxt = llama_sampler_sample(smpl, ctx, -1);
        }
        if (pan_prof) pt_samp += pnow() - ts0;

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

        if (!direct_greedy) {
            llama_sampler_accept(smpl, nxt);
        }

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

        bool is_think_close_tok = false;
        if (think_end_id != LLAMA_TOKEN_NULL && nxt == think_end_id) {
            is_think_close_tok = true;
            in_think = false;
            crystal_active = false;
            close_think_armed = false;
            doom_think_lock_remaining = 0;
            answer_start_idx = (int32_t) gen_ids.size();
            res.closed_think = true;
            res.close_delphi_prob = last_delphi_prob;
            if (cfg.on_think_changed) {
                cfg.on_think_changed(false);
            }
        }
        if (cfg.on_piece && !is_think_close_tok) {
            if (!cfg.on_piece(piece, in_think, nullptr)) {
                res.finish_reason = "cancelled";
                break;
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

        const char * b_reason = (need_checkpoints && in_think) ? llama_pantheon::classify_boundary(prev_tail, piece) : nullptr;
        cp_kind push_kind = CP_PROSE_UNIT;
        bool suppress_cp = false;
        if (use_code_struct && use_pantheon && in_think && b_reason != nullptr) {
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
        if (need_checkpoints && in_think && b_reason != nullptr && !suppress_cp && !crystal_active &&
            stack_can_push((int32_t) gen_ids.size(), push_kind)) {
            const int64_t tsn = pnow();
            llama_recr_snap * reuse_s = nullptr;
            if (!free_gpu_snaps.empty()) {
                reuse_s = free_gpu_snaps.back().ptr;
                free_gpu_snaps.back().ptr = nullptr;
                free_gpu_snaps.pop_back();
            }
            snap_before_nxt.reset((use_gpu_feat || !use_pantheon) ? recr_snap_capture_gpu(ctx, 0, reuse_s) : llama_recr_snap_capture(ctx, 0));
            if (pan_prof) pt_snap += pnow() - tsn;
        }

        const int64_t td0 = pnow();
        if (decode_one(ctx, nxt, cur_pos) != 0) {
            res.finish_reason = "decode_error";
            break;
        }
        if (pan_prof) {
            ctx->synchronize();
            pt_decode += pnow() - td0;
        }
        cur_pos += 1;
        res.total_fwd_steps += 1;
        if ((int32_t) cur_pos > res.peak_kv) {
            res.peak_kv = (int32_t) cur_pos;
        }

        if (cfg.on_step_telemetry_full) {
            int32_t passes = 1;
            bool    skipped = false;
            float   hp = 0.0f;
            float   sn = 0.0f;
            cfg.on_step_telemetry_full(passes, skipped, hp, sn);
            res.sum_passes += passes;
            if (skipped) {
                res.n_t1_skips += 1;
            }
            cur_sc.halt_prob = hp;
            cur_sc.step_norm = sn;
        } else if (cfg.on_step_telemetry) {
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

        // Post-</think> answer-side Thanatos kill-switch: stop cleanly if the final answer itself enters a hard tail loop
        if (cfg.doom_catch && !in_think) {
            const int32_t ans_floor = (answer_start_idx >= 0) ? answer_start_idx : 0;
            const int32_t ans_len   = (int32_t) gen_ids.size() - ans_floor;
            if (ans_len >= 64 && (ans_len % 4 == 0)) {
                const auto adm = llama_pantheon::detect_tail_doomloop(
                    gen_ids, ans_floor,
                    cfg.doom_kmer_len,
                    std::min<int32_t>(cfg.doom_window, 1024),
                    std::max<int32_t>(cfg.doom_kmer_repeats, 5),
                    std::max<int32_t>(cfg.doom_min_span, 64),
                    std::min<float>(cfg.doom_sat_ratio, 0.35f));
                if (adm.detected) {
                    const int32_t cut_to = std::clamp(adm.loop_start_idx, ans_floor, (int32_t) gen_ids.size());
                    gen_ids.resize((size_t) cut_to);
                    gen_pieces.resize((size_t) cut_to);
                    res.stopped_by_thanatos_answer = true;
                    res.finish_reason = "stop";
                    res.rewind_kinds.push_back(std::string("thanatos_ans_stop:") + adm.reason);
                    if (cfg.on_piece) {
                        cfg.on_piece("", false, "thanatos_ans_stop");
                    }
                    break;
                }
            }
        }

        if (!need_checkpoints || !in_think) {
            continue;
        }

        const float * h_t = nullptr;
        if (use_pantheon) {
            const int64_t tl0 = pnow();
            h_t = llama_get_embeddings_layer_inp(ctx, (uint32_t) (pantheon->monitor_layer() + 1));
            compute_logit_scalars(llama_get_logits_ith(ctx, -1), n_vocab, cur_sc);
            if (pan_prof) pt_logit += pnow() - tl0;
        }

        if (snap_before_nxt.ptr != nullptr && !crystal_active) {
            boundary_cp cp;
            cp.unit_id       = next_unit_id++;
            cp.gen_idx       = (int32_t) gen_ids.size();
            cp.abs_seq_len   = cur_pos - 1;
            cp.reentry_tok   = nxt;
            cp.rewind_count  = pos_rewind_counts[cp.gen_idx];
            cp.kind          = push_kind;
            cp.snap          = std::move(snap_before_nxt);
            if (use_pantheon && h_t != nullptr) {
                cp.hidden_anchor.assign(h_t, h_t + n_embd);
            }
            stack.push_back(std::move(cp));
            if ((int32_t) stack.size() > eff_max_cp) {
                size_t evict_idx = 1; // preserve cp0 prompt boundary
                if (last_doom_pre_gen_idx >= 0 && last_doom_post_gen_idx >= 0 &&
                    ((int32_t) gen_ids.size() - last_doom_post_gen_idx) <= 512 &&
                    stack.size() > 2 && stack[1].gen_idx == last_doom_pre_gen_idx) {
                    evict_idx = 2; // protect recent pre-escape checkpoint against premature eviction
                }
                if (stack[evict_idx].snap.ptr && stack[evict_idx].snap.ptr->on_gpu) {
                    free_gpu_snaps.push_back(std::move(stack[evict_idx].snap));
                }
                stack.erase(stack.begin() + (ptrdiff_t) evict_idx);
            }
        }

        // Tail k-mer doomloop catcher (runs both with Pantheon and standalone, strictly inside <think>)
        if (cfg.doom_catch && in_think && !stack.empty() &&
            ((int32_t) gen_ids.size() - doom_floor_idx) >= std::max(cfg.doom_min_span, 2 * cfg.doom_kmer_len) &&
            (((int32_t) gen_ids.size() - doom_floor_idx) % 4 == 0)) {
            const auto dm = llama_pantheon::detect_tail_doomloop(
                gen_ids, doom_floor_idx,
                cfg.doom_kmer_len, cfg.doom_window,
                cfg.doom_kmer_repeats, cfg.doom_min_span, cfg.doom_sat_ratio);
            if (dm.detected) {
                // Pick latest clean checkpoint at or before the loop onset; fall back to oldest non-prompt checkpoint
                // so a long trace isn't unnecessarily wiped to token 0 if checkpoints inside the loop evicted earlier ones.
                boundary_cp * target = nullptr;
                for (int32_t i = (int32_t) stack.size() - 1; i >= 0; --i) {
                    if (stack[(size_t) i].gen_idx <= dm.loop_start_idx) {
                        target = &stack[(size_t) i];
                        break;
                    }
                }
                if (target == nullptr) {
                    target = (stack.size() > 1) ? &stack[1] : &stack[0];
                }
                // Avoid stacking escape banners in KV: if the model re-looped within 512 tokens of the
                // previous escape injection, roll back cleanly to the checkpoint BEFORE that prior banner.
                int32_t target_stack_idx = -1;
                for (int32_t i = 0; i < (int32_t) stack.size(); ++i) {
                    if (&stack[(size_t) i] == target) {
                        target_stack_idx = i;
                        break;
                    }
                }
                if (last_doom_pre_gen_idx >= 0 && last_doom_post_gen_idx >= 0 &&
                    (dm.loop_start_idx - last_doom_post_gen_idx) <= 512) {
                    for (int32_t i = (int32_t) stack.size() - 1; i >= 0; --i) {
                        if (stack[(size_t) i].gen_idx == last_doom_pre_gen_idx) {
                            target = &stack[(size_t) i];
                            target_stack_idx = i;
                            break;
                        }
                    }
                }
                // Optional progressive deeper rollback on strikes 2+ (preserves cp0 unless stack has only cp0).
                if (cfg.doom_rollback_step > 0 && res.n_doom_escapes > 0 && target_stack_idx > 1) {
                    const int32_t back = cfg.doom_rollback_step * res.n_doom_escapes;
                    const int32_t deeper_idx = std::max<int32_t>(1, target_stack_idx - back);
                    target = &stack[(size_t) deeper_idx];
                }

                // Hard truncate: KV cache truncated to target->abs_seq_len and GDN/conv hard-restored (alpha=0.0, zero carryover).
                const bool ok_rw = llama_recr_rewind_blend(
                    ctx, 0, target->abs_seq_len,
                    target->snap.ptr, nullptr,
                    nullptr, 0, 0.0f, false);
                if (ok_rw) {
                    const int32_t     t_gen_idx = target->gen_idx;
                    const llama_pos   t_abs_len = target->abs_seq_len;
                    const llama_token re_tok    = target->reentry_tok;

                    while (!stack.empty() && stack.back().gen_idx > t_gen_idx) {
                        if (stack.back().snap.ptr && stack.back().snap.ptr->on_gpu) {
                            free_gpu_snaps.push_back(std::move(stack.back().snap));
                        }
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
                    crystal_active    = false;
                    crystal_confirmed = false;
                    close_think_armed = false;
                    last_delphi_prob  = -1.0f;
                    prev_recr_state.reset();
                    gpu_feat.reset_prev();
                    if (use_pantheon) {
                        pantheon->on_rewind(sess);
                    }

                    if (decode_one(ctx, re_tok, t_abs_len) != 0) {
                        res.finish_reason = "decode_error";
                        break;
                    }
                    cur_pos = t_abs_len + 1;
                    res.total_fwd_steps += 1;
                    if ((int32_t) cur_pos > res.peak_kv) {
                        res.peak_kv = (int32_t) cur_pos;
                    }

                    bool decode_err = false;
                    auto inject_toks = [&](const std::vector<llama_token> & toks) {
                        for (llama_token itok : toks) {
                            if (res.total_fwd_steps >= cfg.max_new || (int32_t) gen_ids.size() >= cfg.max_new) {
                                break;
                            }
                            const std::string ip = tok_to_piece_str(vocab, itok);
                            gen_ids.push_back(itok);
                            gen_pieces.push_back(ip);
                            if (use_code_struct && in_think) {
                                code_trk.feed_piece(ip);
                            }
                            llama_sampler_accept(smpl, itok);
                            if (decode_one(ctx, itok, cur_pos) != 0) {
                                res.finish_reason = "decode_error";
                                decode_err = true;
                                break;
                            }
                            cur_pos += 1;
                            res.total_fwd_steps += 1;
                            if ((int32_t) cur_pos > res.peak_kv) {
                                res.peak_kv = (int32_t) cur_pos;
                            }
                            if (cfg.on_step_telemetry_full) {
                                int32_t passes = 1; bool skipped = false; float hp = 0.0f, sn = 0.0f;
                                cfg.on_step_telemetry_full(passes, skipped, hp, sn);
                                res.sum_passes += passes;
                                if (skipped) res.n_t1_skips += 1;
                            } else if (cfg.on_step_telemetry) {
                                int32_t passes = 1; bool skipped = false;
                                cfg.on_step_telemetry(passes, skipped);
                                res.sum_passes += passes;
                                if (skipped) res.n_t1_skips += 1;
                            } else {
                                res.sum_passes += 1;
                            }
                        }
                    };

                    if (res.n_doom_escapes < cfg.doom_max_escapes) {
                        // Escape 1..max_escapes: inject distinct escalating steering phrase + high-temp burst.
                        // Keep n_doom_escapes decoupled from res.n_rewinds so --rw-temp-mode step / Pantheon
                        // rewind budgets are not polluted by doomloop escapes.
                        const int32_t esc_idx = res.n_doom_escapes;
                        res.n_doom_escapes += 1;
                        res.rewind_kinds.push_back(std::string("doom_escape:") + dm.reason);
                        last_doom_pre_gen_idx = t_gen_idx;
                        if (!doom_phrase_bank.empty()) {
                            const size_t p_idx = std::min<size_t>((size_t) esc_idx, doom_phrase_bank.size() - 1);
                            inject_toks(doom_phrase_bank[p_idx]);
                        }
                        if (decode_err) {
                            break;
                        }
                        if (cfg.on_piece && !cfg.on_piece("", true, "thanatos_escape")) {
                            res.finish_reason = "cancelled";
                            break;
                        }
                        doom_floor_idx            = (int32_t) gen_ids.size();
                        last_doom_post_gen_idx    = doom_floor_idx;
                        doom_temp_remaining       = cfg.doom_temp_tokens;
                        doom_think_lock_remaining = std::max<int32_t>(0, cfg.doom_min_think_after_escape);
                        cooldown                  = cfg.cooldown_tokens;
                        if (use_pantheon) {
                            compute_logit_scalars(llama_get_logits_ith(ctx, -1), n_vocab, cur_sc);
                        }
                        continue;
                    } else if (think_end_id != LLAMA_TOKEN_NULL) {
                        // Final strike (e.g. 4th detection): close </think>\n\n cleanly so model emits its answer
                        in_think                  = false;
                        res.closed_think          = true;
                        res.closed_by_doomloop    = true;
                        doom_temp_remaining       = 0;
                        doom_think_lock_remaining = 0;
                        last_doom_pre_gen_idx     = -1;
                        last_doom_post_gen_idx    = -1;
                        res.rewind_kinds.push_back(std::string("doom_close:") + dm.reason);
                        if (cfg.on_think_changed) {
                            cfg.on_think_changed(false);
                        }
                        std::vector<llama_token> close_inj;
                        close_inj.push_back(think_end_id);
                        close_inj.insert(close_inj.end(), nl2_toks.begin(), nl2_toks.end());
                        inject_toks(close_inj);
                        answer_start_idx = (int32_t) gen_ids.size();
                        if (decode_err) {
                            break;
                        }
                        if (cfg.on_piece && !cfg.on_piece("", false, "thanatos_close")) {
                            res.finish_reason = "cancelled";
                            break;
                        }
                        continue;
                    }
                }
            }
        }

        if (!use_pantheon) {
            continue;
        }

        const boundary_cp & latest_cp = stack.back();
        cur_sc.tokens_since_t0 = (int32_t) gen_ids.size() - latest_cp.gen_idx;

        const float * gdn_ptr = nullptr;
        if (!gdn_feat.empty()) {
            const int64_t tg0 = pnow();
            if (use_gpu_feat) {
                gpu_feat.compute(ctx, 0, latest_cp.snap.ptr, latest_cp.unit_id, gdn_feat.data(), (int32_t) gdn_feat.size());
            } else {
                llama_recr_snap * ps = prev_recr_state.ptr;
                llama_recr_state_features(ctx, 0, latest_cp.snap.ptr, &ps, gdn_feat.data(), (int32_t) gdn_feat.size());
                if (ps != prev_recr_state.ptr) {
                    prev_recr_state.ptr = ps;
                }
            }
            if (pan_prof) pt_gdn += pnow() - tg0;
            gdn_ptr = gdn_feat.data();
        }

        if (cooldown > 0) {
            cooldown -= 1;
        }

        const int64_t tp0 = pnow();
        const auto ev = pantheon->step(sess, h_t, latest_cp.hidden_anchor.data(), gdn_ptr, cur_sc, in_think);
        if (pan_prof) pt_step += pnow() - tp0;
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
                        if (doom_floor_idx > t_gen_idx) {
                            doom_floor_idx = t_gen_idx;
                        }
                        if (last_doom_pre_gen_idx > t_gen_idx) {
                            last_doom_pre_gen_idx  = -1;
                            last_doom_post_gen_idx = -1;
                        }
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
                        if (cfg.on_piece && !cfg.on_piece("", true, "code_splice")) {
                            res.finish_reason = "cancelled";
                            break;
                        }
                    }
                    break;
                }
            }
            if (spliced) {
                if (res.finish_reason == "decode_error" || res.finish_reason == "cancelled") {
                    break;
                }
                continue;
            }
            code_blocks.push_back(std::move(blk));
        }

        // 3a. Delphi continuous thinking-effort early closure
        if (pantheon->has_delphi() && in_think && !crystal_active && doom_think_lock_remaining == 0 &&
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
                answer_start_idx = (int32_t) gen_ids.size();
                if (cfg.on_piece && !cfg.on_piece("", false, "delphi_close")) {
                    res.finish_reason = "cancelled";
                    break;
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
                        if (doom_floor_idx > t_gen_idx) {
                            doom_floor_idx = t_gen_idx;
                        }
                        if (last_doom_pre_gen_idx > t_gen_idx) {
                            last_doom_pre_gen_idx  = -1;
                            last_doom_post_gen_idx = -1;
                        }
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
                        if (cfg.on_piece && !cfg.on_piece("", true, "rewind")) {
                            res.finish_reason = "cancelled";
                            break;
                        }
                    }
                }
            }
            if (res.finish_reason == "cancelled") {
                break;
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
    if (pan_prof && res.total_fwd_steps > 0) {
        const double nf = (double) res.total_fwd_steps;
        std::fprintf(stderr,
            "LLAMA_PANTHEON_PROFILE (fwd=%d, total=%.2fms/tok): "
            "decode=%.3fms gdn_feat=%.3fms pan_step=%.3fms logit_sc=%.3fms cp_snap=%.3fms sample=%.3fms\n",
            res.total_fwd_steps, res.elapsed_ms / nf,
            pt_decode / (1000.0 * nf),
            pt_gdn    / (1000.0 * nf),
            pt_step   / (1000.0 * nf),
            pt_logit  / (1000.0 * nf),
            pt_snap   / (1000.0 * nf),
            pt_samp   / (1000.0 * nf));
    }
    return res;
}
