#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-predictor.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <chrono>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__) && TARGET_OS_IOS
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

// hot spare mode: what the record op of a layer counts for the update after the ubatch
struct llama_moe_cache_rec {
    std::vector<uint32_t> count;   // [n_expert] selections
    std::vector<float>    half_lives; // with a predictor: the half-lives (tokens) of its decayed count maps
    std::vector<float>    decayed; // [half-lives][n_expert] the selections weighted by 0.5^(age/half-life), the newest token has age 0
    int64_t               n_tokens = 0; // max tokens recorded for this layer in the current ubatch
    bool                  save_ids = false; // for small speculative verify batches: buffer raw picks until accepted count is known
    int32_t               n_used   = 0;
    std::vector<int32_t>  ids;          // concatenated [n_used * pass_tokens[p]] per pass
    std::vector<int64_t>  pass_tokens;  // tokens recorded in each pass of this ubatch
};

// counts the selected experts ids [n_used, n_tokens] (contiguous) of a ubatch into a layer's record
static void llama_moe_cache_count(llama_moe_cache_rec & rec, const int32_t * ids, int64_t n_used, int64_t n_tokens) {
    rec.n_tokens = std::max(rec.n_tokens, n_tokens);
    if (rec.save_ids && n_used > 0 && n_tokens > 0) {
        rec.n_used = (int32_t) n_used;
        rec.pass_tokens.push_back(n_tokens);
        rec.ids.insert(rec.ids.end(), ids, ids + n_used*n_tokens);
    }
    auto & count = rec.count;
    const size_t n_hl = rec.save_ids ? 0 : rec.half_lives.size();
    float w[8];
    GGML_ASSERT(n_hl <= 8);
    for (int64_t i1 = 0; i1 < n_tokens; ++i1) {
        for (size_t k = 0; k < n_hl; ++k) {
            w[k] = powf(0.5f, (float) (n_tokens - 1 - i1)/rec.half_lives[k]);
        }
        for (int64_t i0 = 0; i0 < n_used; ++i0) {
            const int32_t id = ids[i1*n_used + i0];
            if (id >= 0 && id < (int32_t) count.size()) {
                count[id]++;
                for (size_t k = 0; k < n_hl; ++k) {
                    rec.decayed[k*count.size() + id] += w[k];
                }
            }
        }
    }
}

static std::vector<float> llama_moe_parse_horizon_weights(const std::vector<int32_t> & horizons, const char * env) {
    const size_t nhz = horizons.size();
    std::vector<float> w(nhz, nhz > 0 ? 1.0f/(float) nhz : 0.0f);
    if (nhz <= 1 || env == nullptr || *env == '\0') {
        return w;
    }
    const std::string s(env);
    if (s == "mix" || s == "avg") {
        return w;
    }
    if (s == "first" || s == "short") {
        w.assign(nhz, 0.0f);
        w[0] = 1.0f;
        return w;
    }
    if (s == "last" || s == "long") {
        w.assign(nhz, 0.0f);
        w[nhz - 1] = 1.0f;
        return w;
    }
    if (s.find(',') != std::string::npos) {
        std::vector<float> parsed;
        size_t pos = 0;
        float sum = 0.0f;
        while (pos <= s.size()) {
            const size_t comma = s.find(',', pos);
            const std::string tok = comma == std::string::npos ? s.substr(pos) : s.substr(pos, comma - pos);
            const float v = std::max(0.0f, (float) atof(tok.c_str()));
            parsed.push_back(v);
            sum += v;
            if (comma == std::string::npos) {
                break;
            }
            pos = comma + 1;
        }
        if (parsed.size() == nhz && sum > 0.0f) {
            for (float & v : parsed) {
                v /= sum;
            }
            return parsed;
        }
        LLAMA_LOG_WARN("%s: ignoring invalid LLAMA_MOE_PREDICTOR_HORIZON='%s' (expected %zu non-negative weights)\n", __func__, env, nhz);
        return w;
    }
    char * end = nullptr;
    const long h_val = strtol(s.c_str(), &end, 10);
    if (end != s.c_str() && *end == '\0') {
        for (size_t i = 0; i < nhz; ++i) {
            if (horizons[i] == (int32_t) h_val) {
                w.assign(nhz, 0.0f);
                w[i] = 1.0f;
                return w;
            }
        }
    }
    LLAMA_LOG_WARN("%s: ignoring unknown LLAMA_MOE_PREDICTOR_HORIZON='%s' (using equal mix)\n", __func__, env);
    return w;
}

// hot spare mode: copies the selected experts ids [n_expert_used, n_tokens] and counts them, userdata is the llama_moe_cache_rec of the layer
static void llama_moe_cache_record(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    // every thread of the CPU backend runs the op, one does the work
    if (ith != 0) {
        return;
    }
    auto & rec = *(llama_moe_cache_rec *) userdata;
    int32_t * out = (int32_t *) dst->data;
    for (int64_t i1 = 0; i1 < a->ne[1]; ++i1) {
        for (int64_t i0 = 0; i0 < a->ne[0]; ++i0) {
            out[i1*a->ne[0] + i0] = *(const int32_t *) ((const char *) a->data + i0*a->nb[0] + i1*a->nb[1]);
        }
    }
    llama_moe_cache_count(rec, out, a->ne[0], a->ne[1]);
}

// hot spare mode with a predictor: its count maps that decay, and their half-lives (see llama_moe_predictor::map_kind)
static const llama_moe_predictor::map_kind LLAMA_MOE_PRED_DECAYED[] = {
    llama_moe_predictor::MAP_LIVE64, llama_moe_predictor::MAP_CTX512, llama_moe_predictor::MAP_ANSWER32, llama_moe_predictor::MAP_ANSWER8,
};
static const float LLAMA_MOE_PRED_HALF_LIFE[] = { 64.0f, 512.0f, 32.0f, 8.0f };

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

// the largest number of experts (dim 2) a bank of each tensor in ref can hold on dev, at most limit: a bank is one tensor,
// and a backend may refuse large ones (Vulkan without 64-bit indexing: maxStorageBufferRange, 4 GiB on RADV)
static int64_t llama_moe_cache_max_bank_experts(ggml_backend_dev_t dev, const std::vector<ggml_tensor *> & ref, int64_t limit) {
    ggml_init_params params = {
        /*.mem_size   =*/ 4*ref.size()*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    // the banks are read by MUL_MAT_ID: that op is probed, with a bank of n experts as its weights (the backends do not
    // size check a tensor that is not computed)
    std::vector<ggml_tensor *> banks;
    std::vector<ggml_tensor *> probes;
    for (const ggml_tensor * t : ref) {
        ggml_tensor * as  = ggml_new_tensor_3d(ctx.get(), t->type, t->ne[0], t->ne[1], 1);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, t->ne[0], 1, 1);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, 1);
        banks.push_back(as);
        probes.push_back(ggml_mul_mat_id(ctx.get(), as, b, ids));
    }
    auto fits = [&](int64_t n) {
        for (size_t i = 0; i < probes.size(); ++i) {
            banks[i]->ne[2] = n;
            if (!ggml_backend_dev_supports_op(dev, probes[i])) {
                return false;
            }
        }
        return true;
    };
    if (fits(limit)) {
        return limit;
    }
    if (!fits(1)) {
        return 0;
    }
    int64_t lo = 1;
    int64_t hi = limit;
    while (hi - lo > 1) {
        const int64_t mid = lo + (hi - lo)/2;
        (fits(mid) ? lo : hi) = mid;
    }
    return lo;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// copies with non-temporal stores: the destination lines are not read before they are written, and the copy does not push
// the data of the CPU experts out of the caches; for the staging memory, which only the uploads read
static void llama_moe_cache_copy_nt(uint8_t * dst, const uint8_t * src, size_t n) {
#if defined(__SSE2__) || defined(_M_X64)
    const size_t head = std::min(n, (size_t) ((16 - ((uintptr_t) dst & 15)) & 15));
    memcpy(dst, src, head);
    dst += head; src += head; n -= head;
    __m128i * d = (__m128i *) dst;
    const __m128i * s = (const __m128i *) src;
    for (; n >= 64; n -= 64, d += 4, s += 4) {
        const __m128i a = _mm_loadu_si128(s + 0);
        const __m128i b = _mm_loadu_si128(s + 1);
        const __m128i c = _mm_loadu_si128(s + 2);
        const __m128i e = _mm_loadu_si128(s + 3);
        _mm_stream_si128(d + 0, a);
        _mm_stream_si128(d + 1, b);
        _mm_stream_si128(d + 2, c);
        _mm_stream_si128(d + 3, e);
    }
    for (; n >= 16; n -= 16, ++d, ++s) {
        _mm_stream_si128(d, _mm_loadu_si128(s));
    }
    memcpy(d, s, n);
    // the stores are visible to the uploads that read them after this
    _mm_sfence();
#else
    memcpy(dst, src, n);
#endif
}

// the experts are copied to the staging memory with non-temporal stores, LLAMA_MOE_CACHE_COPY_NT=0 uses memcpy
// (perseus: 29.5 GB/s instead of 20 with 4 threads, restores 190 ms shorter, the same generation speed)
static bool llama_moe_cache_copy_nt_enabled() {
    static const bool nt = [] {
        const char * env = getenv("LLAMA_MOE_CACHE_COPY_NT");
        return env == nullptr || atoi(env) != 0;
    }();
    return nt;
}

// LLAMA_MOE_CACHE_REFILL_BG=1: the full rebalances run in the background over the next ubatches, as fast as the staging
// memory frees up, instead of stalling the generation until all their uploads are done
static bool llama_moe_cache_refill_bg_enabled() {
    static const bool bg = [] {
        const char * env = getenv("LLAMA_MOE_CACHE_REFILL_BG");
        return env != nullptr && atoi(env) != 0;
    }();
    return bg;
}

static void llama_moe_cache_copy(uint8_t * dst, const uint8_t * src, size_t n) {
    if (llama_moe_cache_copy_nt_enabled()) {
        llama_moe_cache_copy_nt(dst, src, n);
    } else {
        memcpy(dst, src, n);
    }
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__) && TARGET_OS_IOS
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    const size_t pages = (size_t) vm.free_count + vm.speculative_count + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || (defined(__APPLE__) && TARGET_OS_IOS)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__) && TARGET_OS_IOS
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__) && TARGET_OS_IOS
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32) || (defined(__APPLE__) && TARGET_OS_IOS)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        const size_t rem      = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            ptrs.insert(ptr);
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

struct llama_moe_cache::impl {
    // hot spare mode: copies the experts to the staging memory on a thread of its own,
    // their background uploads are submitted once the copies are done
    struct copy_worker {
        struct job {
            uint8_t       * dst;
            const uint8_t * src;
            size_t          n;
        };

        std::mutex mutex;
        std::condition_variable cv;
        std::vector<job> queue;
        size_t head = 0; // the next job of the queue to take
        int    busy = 0; // jobs being copied
        bool   stop = false;
        std::atomic<int64_t>  t_us  { 0 }; // copying, summed over the threads
        std::atomic<uint64_t> bytes { 0 };
        std::vector<std::thread> threads;

        // the threads start in the body, after the members they use are built
        explicit copy_worker(int n_threads) {
            for (int i = 0; i < std::max(n_threads, 1); ++i) {
                threads.emplace_back([this] { run(); });
            }
        }

        ~copy_worker() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop = true;
            }
            cv.notify_all();
            for (std::thread & t : threads) {
                t.join();
            }
        }

        // each thread takes one job at a time, so the copies of a batch are spread over the threads
        void run() {
            std::unique_lock<std::mutex> lock(mutex);
            for (;;) {
                cv.wait(lock, [this] { return stop || head < queue.size(); });
                if (head >= queue.size()) {
                    return;
                }
                const job j = queue[head++];
                if (head == queue.size()) {
                    queue.clear();
                    head = 0;
                }
                busy++;
                lock.unlock();
                const int64_t t_start_us = ggml_time_us();
                llama_moe_cache_copy(j.dst, j.src, j.n);
                t_us  += ggml_time_us() - t_start_us;
                bytes += j.n;
                lock.lock();
                if (--busy == 0 && head >= queue.size()) {
                    cv.notify_all();
                }
            }
        }

        void post(std::vector<job> & jobs) {
            if (jobs.empty()) {
                return;
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                queue.insert(queue.end(), jobs.begin(), jobs.end());
            }
            jobs.clear();
            cv.notify_all();
        }

        void wait() {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [this] { return head >= queue.size() && busy == 0; });
        }
    };

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // hot spare mode: host memory of the uploads, pinned if possible so that they are asynchronous
        // the shadows of the device maps come first, then the staging memory of the experts
        ggml_backend_buffer_ptr pinned;
        std::vector<uint8_t> unpinned;
        uint8_t * staging      = nullptr;
        size_t    staging_size = 0;
        ggml_backend_buffer_ptr jit_pinned; // --moe-cache-jit: the staging memory of one layer's uploads, pinned
        uint8_t * jit_staging = nullptr;
        size_t    staging_used = 0;
        bool      pending      = false; // uploads were queued since the last synchronization

        // background uploads, if the backend has them (see ggml_backend_upload_bg_t)
        // the staging memory is used in two halves, a half is reused once its uploads are done
        ggml_backend_upload_bg_t        upload_bg        = nullptr;
        ggml_backend_upload_bg_submit_t upload_bg_submit = nullptr;
        ggml_backend_upload_bg_done_t   upload_bg_done   = nullptr;
        ggml_backend_upload_bg_gate_t   upload_bg_gate   = nullptr; // optional: uploads submitted before their copies (text starts)
        ggml_backend_upload_bg_open_t   upload_bg_open   = nullptr;
        ggml_backend_upload_bg_wait_t   upload_bg_wait   = nullptr;
        ggml_backend_upload_bg_require_t upload_bg_require = nullptr; // optional: --moe-cache-jit's uploads only the cache branch waits for
        uint64_t jit_ticket = 0; // the last background uploads of --moe-cache-jit
        int      half        = 0;
        uint64_t half_ticket[2] = { 0, 0 };
        bool     bg_recorded = false;    // background uploads were recorded since the last submission
        std::vector<copy_worker::job> jobs; // the copies of the recorded uploads, for the copy worker
        bool     submit_waiting = false; // the recorded uploads are submitted at the next update, after their copies
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        int32_t max_slots = INT32_MAX;    // the largest bank the device takes, less the extra slot
        moe_cache_lru lru;

        // hot spare mode
        std::vector<int32_t> key_of_slot; // [n_slots] il*n_expert + expert, -1 if empty
        std::vector<uint8_t> slot_pending; // [n_slots] the expert of the slot is being uploaded
        int32_t n_resident = 0;
        int32_t n_jit = 0; // --moe-cache-jit: slots after n_slots where a layer of a large ubatch uploads its experts just before it runs
        int32_t n_share = 0; // LLAMA_MOE_CACHE_JIT_SHARE: of those, the slots that hold resident experts while no batch uses the jit
        std::vector<int32_t> lent;    // LLAMA_MOE_CACHE_JIT_SHARE: the slots lent to the jit for the running batch, see prepare_batch
        std::vector<uint8_t> is_lent; // [n_slots + n_share]
        int32_t n_refill = 0;         // lent slots given back empty: filling them is not one of the answer's capped swaps

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2] then the hits and the misses
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses of the device at the last download
        } dev;
    };

    // hot spare mode: an expert being uploaded in the background, it becomes resident when its ticket is done
    struct pending_upload {
        int32_t  ig;
        int32_t  key;
        int32_t  slot;
        uint64_t ticket; // 0 until its batch is submitted
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks

        // hot spare mode, see llama_moe_cache_hot_spare_maps
        ggml_tensor * miss_map = nullptr;
        ggml_tensor * slot_dev = nullptr;
        ggml_tensor * hit_dev  = nullptr;
        std::vector<int32_t> slot_of; // [n_expert] slot of each expert, -1 if not resident
        int32_t * slot_host = nullptr; // shadows of the device maps
        int32_t * hit_host  = nullptr;
        bool dirty = false;           // the shadows changed since they were uploaded

        std::vector<float>    score;  // [n_expert] decayed number of selections
        std::vector<float>    score_gen; // [n_expert] the same for the tokens generated since the last prompt, until the refill
        llama_moe_cache_rec   rec;    // selections since the last update, see llama_moe_cache_record
        std::vector<float>    pmap[llama_moe_predictor::MAP_PRIOR]; // with a predictor: its count maps, [n_expert] each
        std::vector<float>    pred;   // with a predictor: the expected selections in its horizon, ranks the experts
        std::vector<uint8_t>  uploading; // [n_expert] the expert is being uploaded in the background

        // --moe-cache-jit: the maps of large ubatches in host memory, the resident maps plus the experts uploaded for the layer
        // the device maps are host weights, so the copy callback fills them when the layer's cache branch starts
        ggml_tensor * jit_miss = nullptr;
        ggml_tensor * jit_slot = nullptr;
        ggml_tensor * jit_hit  = nullptr;
        int64_t jit_ubatch = -1; // the ubatch whose run of the layer filled the jit maps
        int32_t jit_copies = 0;  // copies of the jit maps in that run
        bool    jit_toggle = false; // the old pairing of the copies, a toggle, for the check
        int32_t * jit_dev_maps = nullptr; // pinned copies of jit_slot and jit_hit that their device copies are written from
    };

    // --moe-cache-jit statistics
    struct jit_stats {
        size_t  layers   = 0; // layer runs that looked for experts to upload
        size_t  uploaded = 0; // experts uploaded
        size_t  capped   = 0; // experts left to the CPU because the slots were full
        size_t  moved    = 0; // selections the uploaded experts took from the CPU
        size_t  bytes    = 0;
        int64_t t_us      = 0; // in the copy callback
        int64_t t_sync_us = 0; // of t_us, waiting for the selected experts
        int64_t t_copy_us = 0; // of t_us, copying the experts to the staging memory
        size_t  checked   = 0; // LLAMA_MOE_CACHE_JIT_CHECK: experts read back
        size_t  bad_data  = 0; //   whose slot differs from the host expert
        size_t  bad_maps  = 0; //   map entries that run an expert in neither or both branches, or point past the slots
        size_t  copies[4] = {}; // layer runs by their copies of the jit maps: 0 (unused), 1, 2, 3 or more
        size_t  toggle_off = 0; // copies the old toggle paired wrongly
        size_t  bg = 0;        // layer runs whose uploads ran in the background
    };

    // hot spare mode statistics
    struct spare_stats {
        size_t tokens = 0;
        size_t hits   = 0;
        size_t misses = 0;
        size_t swaps  = 0;
        size_t bytes  = 0;
        int64_t t_us  = 0;
        int64_t t_copy_us = 0; // of t_us, copying the experts to the staging memory
        int64_t t_sync_us = 0; // of t_us, waiting for the devices to finish the ubatch
        int64_t t_wait_us = 0; // of t_us, waiting for the copy worker
        int64_t t_wait_half_us = 0; // of t_wait_us, in a refresh whose uploads filled a half of the staging memory
        int64_t t_wait_next_us = 0; // of t_wait_us, at the next update, for the copies of the previous one
        int64_t t_dma_us  = 0; // of t_us, waiting for the uploads of a half before reusing it
        int64_t t_full_us = 0; // of t_us, full rebalances (after a prompt, the refill)
        int64_t t_alloc_us = 0; // of t_us, restores: waiting for the device memory, allocating and clearing the banks
        size_t  full_bg_tokens = 0; // tokens over which the full rebalances ran in the background
        size_t  n_full    = 0;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;
    int64_t hot_batch = max_batch; // ubatches of up to this many tokens run on the hot spare, more with resize (set_hot_spare_batch)

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    int32_t n_expert_used;
    llama_moe_cache_mode mode;
    float  half_life;
    float  margin;
    size_t budget;
    spare_stats spare_small; // ubatches that run on the hot spare
    spare_stats spare_large;
    spare_stats * spare_cur = nullptr; // the stats of the running update
    spare_stats spare_restore; // the restores of the cache after large batches (t_us: their time)
    std::unique_ptr<copy_worker> worker; // LLAMA_MOE_CACHE_ASYNC=0 copies on the generation thread
    bool rebalance = false;  // large ubatches were processed since the last refresh
    bool warm      = false;  // the resident experts were loaded from a file
    int64_t refill_tokens = 0; // generated tokens after which the cache is rebalanced from their scores, 0 = never
    int64_t refill_left   = 0; // generated tokens until that rebalance, 0 = none pending
    bool    full_bg       = false; // a full rebalance is running in the background (LLAMA_MOE_CACHE_REFILL_BG)

    // hot spare mode with a predictor (--moe-cache-predictor): it ranks the experts by their expected selections, at
    // each answer's start (from the input of the prompt's last token) and every few generated tokens
    std::unique_ptr<llama_moe_predictor> predictor;
    std::vector<int32_t> hidden_layers;             // the layers whose input it reads
    std::vector<std::vector<float>> hidden;         // [hidden layers][n_embd] at the newest token, see set_hidden
    std::vector<std::vector<float>> hidden_batch;   // [hidden layers][n_rows * n_embd] for small ubatches (<= 32 tokens)
    std::vector<std::vector<float>> hidden_prompt;  // the same at the last prompt ubatch
    std::vector<std::vector<float>> hidden_accepted;// [hidden layers][n_embd] at the last accepted speculative token
    bool    have_prompt_hidden   = false;
    bool    have_accepted_hidden = false;
    bool    pred_valid    = false;  // l.pred holds a prediction
    bool    pred_start    = false;  // an answer started with a prediction: the next refresh installs it in full
    bool    pred_restored = false;  // restore_impl() already predicted and uploaded for the upcoming answer start
    bool    in_answer     = false;  // the last ubatch was generation
    bool    defer_ubatch  = false;  // current ubatch is a multi-token speculative verify batch buffered until accepted count is known
    bool    conv_started_this_ubatch = false; // before_ubatch() already called start_conversation() for this ubatch
    int64_t t_answer      = 0;      // accepted tokens of the current answer
    int64_t next_pred     = 0;      // t_answer of the next prediction
    int64_t last_pos_end  = 0;      // highest committed position + 1 in the current conversation
    int64_t last_prompt_end = 0;    // highest committed prompt position + 1 in the current conversation
    size_t  n_conv        = 0;      // number of conversations started (start_conversation calls)
    size_t  n_pred        = 0;
    int64_t t_pred_us     = 0;
    std::vector<float> horizon_weights; // [n_horizons] normalized weights from LLAMA_MOE_PREDICTOR_HORIZON
    struct pending_gen_state {
        bool    active   = false;
        int64_t pos0     = -1;
        int64_t n_tokens = 0;
        struct layer_picks {
            int32_t              n_used = 0;
            std::vector<int32_t> ids;
            std::vector<int64_t> pass_tokens;
        };
        std::vector<layer_picks>        layers;
        std::vector<std::vector<float>> hidden; // [hidden_layers.size()][n_tokens * n_embd]
    };
    pending_gen_state pending_gen;
    std::vector<std::vector<float>> pred_in;        // contiguous count maps for the predictor
    std::vector<std::vector<float>> pred_out;

    // hot spare mode with a start predictor (--moe-cache-predictor-start): before a turn's prompt runs, it predicts
    // from the counts and the turn's text (the mean of the model's token embeddings) and its experts upload while the
    // prompt computes (the text start); the answer's start then tops up from the main predictor, capped
    std::unique_ptr<llama_moe_predictor> predictor_start;
    const ggml_tensor * tok_embd = nullptr;
    int32_t n_embd = 0;
    size_t  start_swaps = 1600;  // LLAMA_MOE_PREDICTOR_START_SWAPS: experts the text start uploads at most
    size_t  topup_swaps = 1000;  // LLAMA_MOE_PREDICTOR_TOPUP: swaps of the answer's start after a text start
    size_t  answer_cap  = 0;     // --moe-cache-predictor-answer-cap: swaps of the answer's start without one (0: all)
    bool    turn_seen   = false; // the turn's first prompt ubatch came (the text start ran or was skipped)
    bool    text_started = false; // the text start ran for this turn
    float   answer_gain = 0.0f;  // --moe-cache-predictor-answer-gain: the answer's start only makes the swaps that bring
                                 // at least this many more of the predicted selections (0: every swap over the margin)
    bool    answer_log  = false; // LLAMA_MOE_PREDICTOR_ANSWER_LOG: a line for each answer's start, its swaps by gain
    float   full_gain   = 0.0f;  // the least gain of the running full rebalance's swaps
    bool    full_start  = false; // the running full rebalance is an answer's start
    bool    full_log    = false; // and its swaps have not been counted yet
    size_t  n_start     = 0;     // answers' starts, the swaps the prediction asked for at them and the ones they made
    size_t  n_start_all = 0;
    size_t  n_start_made = 0;
    size_t  full_left   = SIZE_MAX; // swaps left to the running full rebalance
    size_t  full_cap    = SIZE_MAX; // the swaps of the next full rebalance (the answer's start after a text start)
    std::thread installer;       // fills the staging memory of a text start while the prompt computes
    size_t  n_text = 0, text_swaps = 0;
    int64_t t_text_us = 0;
    std::string save_path;   // the resident experts are written there at exit

    // hot spare mode with resize: the device memory of the cache is released while large batches run
    bool resize   = false;
    bool released = false;
    std::string hot_pending; // the hot file, loaded at the first restore
    size_t n_restores    = 0;
    size_t restore_bytes = 0;
    std::vector<pending_upload> pending_uploads;
    std::vector<ggml_backend_t> layer_backends; // [n_layer] backend of the device of each layer

    // hot spare mode with --moe-cache-jit: large ubatches do not swap, so each layer uploads the non-resident experts that
    // many of its tokens select into slots of its own, when its cache branch starts (the copy callback of its maps)
    int32_t  jit_min   = 0;  // tokens an expert needs, 0 = off
    int32_t  jit_slots = 0;  // LLAMA_MOE_CACHE_JIT_SLOTS: slots of each group, the most a layer uploads
    bool     jit_sync  = false; // LLAMA_MOE_CACHE_JIT_SYNC=1: wait for a layer's uploads before its cache branch, to test their ordering
    bool     jit_check = false; // LLAMA_MOE_CACHE_JIT_CHECK=1: read the uploads back and check the maps
    bool     jit_resident = false; // LLAMA_MOE_CACHE_JIT_MODE=resident: move resident experts to the jit slots instead, a test of the slots
    bool     jit_share = false; // LLAMA_MOE_CACHE_JIT_SHARE=1: the jit slots are resident slots too, see prepare_batch
    int32_t  jit_tokens_per_slot = 0; // LLAMA_MOE_CACHE_JIT_TOKENS_PER_SLOT=N: a layer uploads at most one expert per N tokens
                                      // of the ubatch (at least 64), 0 = all its slots
    bool     jit_lent  = false; // slots are lent to the jit, for the running batch
    size_t   n_lends   = 0;
    size_t   lent_slots = 0;    // slots lent, over all lends and groups
    int64_t  t_lend_us = 0;
    int64_t  n_ubatch = 0;  // ubatches computed (before_ubatch), the jit fills the maps once per ubatch and layer
    llama_pos prompt_end = 0; // the running prompt's end (set_prompt_end), 0: unknown
    int64_t  n_start_skipped = 0; // start predictions skipped because the prompt's next batches release the cache
    jit_stats jit_st;
    static inline const bool offload_check = getenv("LLAMA_OFFLOAD_FAST_CHECK") && atoi(getenv("LLAMA_OFFLOAD_FAST_CHECK")) != 0;
    struct offload_part {
        ggml_tensor * dst;
        const uint8_t * src;
        size_t offset, n;
    };
    std::vector<offload_part> offload_parts;
    size_t n_direct_uploads = 0; // the cache's expert uploads straight from pinned host experts
    struct offload_stats {
        size_t  checked = 0, bad = 0;
        size_t  bytes = 0, uploads = 0, finishes = 0;
        size_t  direct = 0; // uploads straight from pinned host experts (no staging copy)
        size_t  verify_checked = 0, verify_bad = 0; // LLAMA_MOE_CACHE_VERIFY, see verify_resident
        int64_t t_wait_us = 0; // waiting for a half's uploads before reusing it
        int64_t t_copy_us = 0; // the copies to the staging memory at the end of a tensor
    } offload_st;
    std::unique_ptr<copy_worker> jit_worker; // copies to the staging memory while the host waits
    std::unordered_map<const ggml_tensor *, int32_t> jit_of; // device maps of large ubatches -> layer
    std::vector<int32_t> jit_count;
    std::vector<int32_t> jit_pick;
    std::vector<copy_worker::job> jit_jobs;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    // hot spare mode: the layer whose resident experts a layer uses, itself unless it runs the expert tensors of an earlier
    // layer (the later passes of a looped model): the passes then share one resident set, its slots and its scores
    std::vector<int32_t> alias;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, const llama_moe_cache_params & params) :
            n_expert_used(model.hparams.n_expert_used_max()), mode(params.mode),
            half_life(params.half_life), margin(params.margin), budget(params.budget), layers(model.layers.size()),
            cpu_share(params.mode == LLAMA_MOE_CACHE_MODE_LRU ? std::clamp(params.cpu_share, 0.0f, 1.0f) : 0.0f) {
        if (mode == LLAMA_MOE_CACHE_MODE_HOT_SPARE && params.jit > 0) {
            // the slots count with no_alloc too, for the memory breakdown
            jit_min   = params.jit;
            jit_slots = getenv("LLAMA_MOE_CACHE_JIT_SLOTS") ? std::max(1, atoi(getenv("LLAMA_MOE_CACHE_JIT_SLOTS"))) : 64;
            jit_sync  = getenv("LLAMA_MOE_CACHE_JIT_SYNC") && atoi(getenv("LLAMA_MOE_CACHE_JIT_SYNC")) != 0;
            jit_check = getenv("LLAMA_MOE_CACHE_JIT_CHECK") && atoi(getenv("LLAMA_MOE_CACHE_JIT_CHECK")) != 0;
            jit_resident = getenv("LLAMA_MOE_CACHE_JIT_MODE") && std::string(getenv("LLAMA_MOE_CACHE_JIT_MODE")) == "resident";
            jit_share = getenv("LLAMA_MOE_CACHE_JIT_SHARE") && atoi(getenv("LLAMA_MOE_CACHE_JIT_SHARE")) != 0 && !jit_resident;
            jit_tokens_per_slot = getenv("LLAMA_MOE_CACHE_JIT_TOKENS_PER_SLOT") ? std::max(0, atoi(getenv("LLAMA_MOE_CACHE_JIT_TOKENS_PER_SLOT"))) : 0;
        } else if (params.jit > 0) {
            LLAMA_LOG_WARN("%s: --moe-cache-jit needs --moe-cache-mode hot-spare, ignored\n", __func__);
        }
        if (mode == LLAMA_MOE_CACHE_MODE_HOT_SPARE && !no_alloc) {
            save_path = params.save;
            resize    = params.resize;
        } else if (params.resize && mode != LLAMA_MOE_CACHE_MODE_HOT_SPARE) {
            LLAMA_LOG_WARN("%s: --moe-cache-resize needs --moe-cache-mode hot-spare, ignored\n", __func__);
        }
        if (params.cpu_share > 0.0f && mode != LLAMA_MOE_CACHE_MODE_LRU) {
            LLAMA_LOG_WARN("%s: --moe-cache-cpu-share needs --moe-cache-mode lru, ignored\n", __func__);
        }
        if (!params.predictor_start.empty() && params.predictor.empty()) {
            LLAMA_LOG_WARN("%s: --moe-cache-predictor-start needs --moe-cache-predictor, ignored\n", __func__);
        }
        if (!params.predictor.empty()) {
            if (mode != LLAMA_MOE_CACHE_MODE_HOT_SPARE) {
                LLAMA_LOG_WARN("%s: --moe-cache-predictor needs --moe-cache-mode hot-spare, ignored\n", __func__);
            } else if (!no_alloc) {
                predictor = llama_moe_predictor::load(params.predictor, params.predictor_device, (int32_t) model.hparams.n_layer(),
                                                      (int32_t) model.hparams.n_expert, (int32_t) model.hparams.n_embd);
                if (!predictor) {
                    throw std::runtime_error("failed to load the MoE predictor " + params.predictor);
                }
                hidden_layers = predictor->hidden_layers();
                hidden.assign(hidden_layers.size(), std::vector<float>(model.hparams.n_embd, 0.0f));
                hidden_batch.resize(hidden_layers.size());
                hidden_prompt = hidden;
                hidden_accepted = hidden;
                const char * env_hz = getenv("LLAMA_MOE_PREDICTOR_HORIZON");
                horizon_weights = llama_moe_parse_horizon_weights(predictor->horizons(), env_hz);
                if (env_hz != nullptr && *env_hz != '\0' && predictor->horizons().size() > 1) {
                    std::string ws;
                    for (size_t i = 0; i < horizon_weights.size(); ++i) {
                        ws += format("%s%d:%.3g", i ? ", " : "", predictor->horizons()[i], (double) horizon_weights[i]);
                    }
                    LLAMA_LOG_INFO("%s: MoE predictor horizon weights: %s\n", __func__, ws.c_str());
                }
                if (params.answer_cap >= 0) {
                    answer_cap = (size_t) params.answer_cap;
                } else if (const char * env = getenv("LLAMA_MOE_PREDICTOR_ANSWER_CAP")) {
                    answer_cap = (size_t) std::max(0, atoi(env));
                }
                if (params.answer_gain >= 0.0f) {
                    answer_gain = params.answer_gain;
                } else if (const char * env = getenv("LLAMA_MOE_PREDICTOR_ANSWER_GAIN")) {
                    answer_gain = std::max(0.0f, (float) atof(env));
                }
                answer_log = getenv("LLAMA_MOE_PREDICTOR_ANSWER_LOG") != nullptr;
                if (!params.predictor_start.empty()) {
                    predictor_start = llama_moe_predictor::load(params.predictor_start, params.predictor_device, (int32_t) model.hparams.n_layer(),
                                                                (int32_t) model.hparams.n_expert, (int32_t) model.hparams.n_embd);
                    if (!predictor_start || !predictor_start->is_start() || !predictor_start->hidden_layers().empty()) {
                        throw std::runtime_error("failed to load the MoE start predictor " + params.predictor_start +
                                                 " (it needs role start and reads no layer input)");
                    }
                    tok_embd = model.tok_embd;
                    n_embd   = (int32_t) model.hparams.n_embd;
                    if (const char * env = getenv("LLAMA_MOE_PREDICTOR_START_SWAPS")) { start_swaps = (size_t) std::max(0, atoi(env)); }
                    if (const char * env = getenv("LLAMA_MOE_PREDICTOR_TOPUP"))       { topup_swaps = (size_t) std::max(0, atoi(env)); }
                }
            }
        }
        // a predictor leaves the refill little to do: it added at most a point of hits and cost 0.7-0.9 tok/s
        refill_tokens = params.refill >= 0 ? params.refill : (predictor ? 0 : 128);
        refill_left   = refill_tokens; // also for a first prompt too short to count as one
        const size_t size = params.size;
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        layer_backends.assign(model.layers.size(), nullptr);
        for (size_t il = 0; il < model.layers.size(); ++il) {
            for (ggml_backend_t b : backends) {
                if (ggml_backend_get_device(b) == model.dev_layer(il)) {
                    layer_backends[il] = b;
                    break;
                }
            }
        }

        // hot spare mode with a cache device caches all host-resident layers on it, otherwise each layer on its own device
        int32_t spare_id = -1;
        if (mode == LLAMA_MOE_CACHE_MODE_HOT_SPARE && !params.device.empty()) {
            for (size_t id = 0; id < devices.size() && spare_id < 0; ++id) {
                const char * name = ggml_backend_dev_name(ggml_backend_get_device(devices[id].backend));
                if (params.device == name) {
                    spare_id = (int32_t) id;
                }
            }
            if (spare_id < 0) {
                throw std::runtime_error("MoE cache device " + params.device + " is not a GPU of the context, see -dev");
            }
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        alias.resize(model.layers.size());
        std::iota(alias.begin(), alias.end(), 0);
        size_t n_alias = 0;
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            // a layer that runs the experts of an earlier cached layer: in hot spare mode it uses that layer's resident set
            // (the maps do not change during a ubatch), in lru mode it keeps its own (its lookups upload during the graph)
            if (mode == LLAMA_MOE_CACHE_MODE_HOT_SPARE) {
                const auto it_same = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
                    return std::any_of(g.layers.begin(), g.layers.end(), [&](int32_t ip) { return llama_moe_cache_layer_experts(model.layers[ip]) == experts; });
                });
                if (it_same != groups.end()) {
                    for (int32_t ip : it_same->layers) {
                        if (llama_moe_cache_layer_experts(model.layers[ip]) == experts) {
                            alias[il] = ip;
                        }
                    }
                    n_alias++;
                    continue;
                }
            }
            int32_t id = spare_id;
            if (id < 0) {
                const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
                if (it_dev == devices.end()) {
                    continue;
                }
                id = (int32_t) (it_dev - devices.begin());
            }
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }
        if (n_alias > 0) {
            LLAMA_LOG_INFO("%s: %zu layers run the experts of earlier layers (a looped model), they share their resident experts\n", __func__, n_alias);
            // a predictor ranks the experts of the layers it names, which for a looped model are the physical layers that
            // keep the resident sets (its training pools the passes, tools/moe-predictor/prep.py); a file made for the slots
            // would rank a pass's experts on a layer the cache doesn't keep
            auto own = [&](const std::unique_ptr<llama_moe_predictor> & p) {
                return !p || std::all_of(p->layers().begin(), p->layers().end(), [&](int32_t il) {
                    return il >= 0 && il < (int32_t) alias.size() && alias[il] == il; });
            };
            if (!own(predictor) || !own(predictor_start)) {
                LLAMA_LOG_WARN("%s: the predictor names layers that share another layer's experts (made for the passes of a "
                    "looped model, not its physical layers), ignored\n", __func__);
                predictor.reset();
                predictor_start.reset();
                hidden_layers.clear();
                hidden.clear();
                hidden_batch.clear();
                hidden_prompt.clear();
                hidden_accepted.clear();
                horizon_weights.clear();
            }
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + n_zero + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory,
        // or each device has the size given for it
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (!params.sizes.empty()) {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                const size_t i = it - model.devices.begin();
                d.split = i < params.sizes.size() ? (double) params.sizes[i] : 0.0;
            } else if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (!params.sizes.empty()) {
            if (params.sizes.size() > model.devices.size()) {
                LLAMA_LOG_WARN("%s: %zu MoE cache sizes for %zu devices, the extra sizes are ignored\n", __func__, params.sizes.size(), model.devices.size());
            }
            split_sum = (double) size; // the sum of the sizes, so each device gets its own
        } else if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // a group whose budget needs banks larger than its device takes is split by layers, each part keeping the share of
        // the budget of its experts; the experts of a layer can then only use the slots of its part
        {
            std::vector<group> fitted;
            for (group & g : groups) {
                const device & d = devices[g.id];
                const int32_t n_expert = g.ref[0]->ne[2];
                const size_t  budget   = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
                size_t slot_bytes = 0;
                for (const ggml_tensor * t : g.ref) {
                    slot_bytes += t->nb[2];
                }
                const int64_t wanted = std::min<int64_t>(budget/std::max<size_t>(slot_bytes, 1), (int64_t) g.layers.size()*n_expert);
                const int64_t max_slots = llama_moe_cache_max_bank_experts(ggml_backend_get_device(d.backend), g.ref, wanted + 1) - 1;
                if (max_slots >= wanted || max_slots < 1) {
                    g.max_slots = (int32_t) std::max<int64_t>(max_slots, 0);
                    fitted.push_back(std::move(g));
                    continue;
                }
                const size_t n_parts = std::min(g.layers.size(), (size_t) ((wanted + max_slots - 1)/max_slots));
                LLAMA_LOG_INFO("%s: %s: banks of %lld experts are larger than the device takes (%lld), the %zu layers are split into %zu groups\n",
                    __func__, ggml_backend_dev_name(ggml_backend_get_device(d.backend)), (long long) wanted, (long long) max_slots, g.layers.size(), n_parts);
                for (size_t ip = 0; ip < n_parts; ++ip) {
                    group part;
                    part.id        = g.id;
                    part.max_slots = (int32_t) max_slots;
                    for (size_t i = ip*g.layers.size()/n_parts; i < (ip + 1)*g.layers.size()/n_parts; ++i) {
                        const int32_t il = g.layers[i];
                        auto experts = llama_moe_cache_layer_experts(model.layers[il]);
                        if (part.layers.empty()) {
                            part.ref = experts;
                        }
                        part.layers.push_back(il);
                        for (const ggml_tensor * t : experts) {
                            part.host_bytes += ggml_nbytes(t);
                        }
                    }
                    fitted.push_back(std::move(part));
                }
            }
            groups = std::move(fitted);
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); mode == LLAMA_MOE_CACHE_MODE_LRU && path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // small ubatches look up and fill the cache within the graph (see build_lookup), but not with a CPU share (the CPU needs the misses)
        // or Hadamard-folded experts, and the trace needs the selected experts on the host
        // LLAMA_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
        const char * env_in_graph = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        const bool in_graph = n_zero == 0 && trace == nullptr && model.hdmd.rot.empty() && (env_in_graph == nullptr || atoi(env_in_graph) != 0);

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            // the slots of --moe-cache-jit come out of the budget; a group whose budget holds few slots (one layer of larger
            // experts in a group of its own) gives it at most half of them, so that its experts stay cached
            g.n_jit = jit_min > 0 ? std::min<int32_t>(jit_slots, n_expert) : 0;
            if (g.n_jit > 0) {
                int32_t fit = 0;
                while (fit < 2*g.n_jit && fit < g.max_slots && alloc_size(g, fit + 2) <= budget) {
                    fit++;
                }
                g.n_jit = std::min(g.n_jit, fit/2);
            }
            const int32_t max_slots = std::min<int32_t>(g.layers.size()*n_expert, g.max_slots - g.n_jit);
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + g.n_jit + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots >= (int32_t) g.layers.size()*n_expert) {
                g.n_jit = 0; // every expert is resident
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            if (mode == LLAMA_MOE_CACHE_MODE_HOT_SPARE) {
                g.n_share = jit_share ? g.n_jit : 0;
                g.key_of_slot.assign(g.n_slots + g.n_share, -1);
                g.slot_pending.assign(g.n_slots + g.n_share, 0);
                if (g.n_share > 0) {
                    g.is_lent.assign(g.n_slots + g.n_share, 0);
                }
                n_tensors[g.id] += 2*g.layers.size();
            } else {
                g.lru.init(model.layers.size(), n_expert, g.n_slots);
            }
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());
            n_tensors_host  += g.layers.size()*(g.n_jit > 0 ? 4 : n_zero > 0 ? 3 : 1); // slot maps, the jit maps or the CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + g.n_jit + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + g.n_jit + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                if (mode == LLAMA_MOE_CACHE_MODE_HOT_SPARE) {
                    l.miss_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    l.slot_dev = ggml_new_tensor_2d(ctx,            GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    l.hit_dev  = ggml_new_tensor_2d(ctx,            GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.miss_map, "moe_cache.miss_map-%d", il);
                    ggml_format_name(l.slot_dev, "moe_cache.slot_map-%d", il);
                    ggml_format_name(l.hit_dev,  "moe_cache.hit_map-%d",  il);
                    l.slot_of.assign(g.ref[0]->ne[2], -1);
                    l.score.assign(g.ref[0]->ne[2], 0.0f);
                    l.score_gen.assign(g.ref[0]->ne[2], 0.0f);
                    l.rec.count.assign(g.ref[0]->ne[2], 0);
                    if (predictor) {
                        l.rec.half_lives.assign(std::begin(LLAMA_MOE_PRED_HALF_LIFE), std::end(LLAMA_MOE_PRED_HALF_LIFE));
                        l.rec.decayed.assign(l.rec.half_lives.size()*g.ref[0]->ne[2], 0.0f);
                        for (auto & m : l.pmap) {
                            m.assign(g.ref[0]->ne[2], 0.0f);
                        }
                        l.pred.assign(g.ref[0]->ne[2], 0.0f);
                    }
                    l.uploading.assign(g.ref[0]->ne[2], 0);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.miss_map), alignment_host);
                    if (g.n_jit > 0) {
                        l.jit_miss = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                        l.jit_slot = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                        l.jit_hit  = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                        ggml_format_name(l.jit_miss, "moe_cache.jit_miss_map-%d", il);
                        ggml_format_name(l.jit_slot, "moe_cache.jit_slot_map-%d", il);
                        ggml_format_name(l.jit_hit,  "moe_cache.jit_hit_map-%d",  il);
                        jit_of[l.jit_slot] = il;
                        jit_of[l.jit_hit]  = il;
                        buf_host_size += 3*GGML_PAD(ggml_nbytes(l.miss_map), alignment_host);
                    }
                    devices[g.id].buf_size += 2*GGML_PAD(ggml_nbytes(l.slot_dev), ggml_backend_buft_get_alignment(devices[g.id].buft));
                } else {
                    l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                    layer_of[l.slot_map] = { il, false };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                    if (n_zero > 0) {
                        l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                        ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                        layer_of[l.slot_map_cpu] = { il, true };
                        buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                        l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                        ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                        buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                    }
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots + g.n_jit);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            if (mode == LLAMA_MOE_CACHE_MODE_HOT_SPARE) {
                init_hot_spare(params.hot);
            } else {
                for (group & g : groups) {
                    for (int32_t il : g.layers) {
                        if (layers[il].slot_map != nullptr) {
                            int32_t * slots = (int32_t *) layers[il].slot_map->data;
                            std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                            g.lru.slot_map[il] = slots;
                        }
                    }
                }
            }
        }

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (mode != LLAMA_MOE_CACHE_MODE_LRU || !in_graph || g.n_slots == 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                continue;
            }
            const int64_t n_expert = g.ref[0]->ne[2];
            const int64_t n_layer  = layers.size();
            const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
            ggml_context * ctx = (g.dev.ctx = init_ctx(6)).get();
            g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
            g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
            g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
            g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
            g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
            g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
            for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                    { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
                ggml_format_name(t, "moe_cache.%zu.%s", ig, name);
            }
            if (!supports_in_graph(g)) {
                g.dev = {};
                continue;
            }
            device & d = devices[g.id];
            g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
            g.dev.ok  = true;
            if (no_alloc) {
                d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
            } else {
                ggml_backend_buffer_clear(g.dev.buf.get(), 0);
                d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
                const std::vector<float> tables = moe_cache_lru::device_tables();
                ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
            }
            ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph\n", __func__, g.layers.size(), (int) max_in_graph);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts%s\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0,
                mode == LLAMA_MOE_CACHE_MODE_HOT_SPARE ? ", hot spare mode" : format(", %.0f%% of the misses on the CPU", 100.0*cpu_share).c_str());
            for (const group & g : groups) {
                if (g.id != (int32_t) id) {
                    continue;
                }
                if (mode == LLAMA_MOE_CACHE_MODE_HOT_SPARE) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%), %d resident%s\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]), g.n_resident,
                        g.n_jit > 0 ? format(", %d more for --moe-cache-jit%s", g.n_jit, g.n_share > 0 ? ", resident while it is idle" : "").c_str() : "");
                } else {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }

        if (!no_alloc) {
            const auto mappings = model.get_mappings();

            // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (const group & g : groups) {
                if (g.n_slots == 0) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
                }
            }
            const size_t mem_before = llama_moe_cache_mem_available();
            size_t newly_pinned = 0;
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings);
            }

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t)) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                bool direct_io = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[alias[il]].ig].id].backend;
    }

    ggml_backend_t layer_backend(int32_t il) const {
        return layer_backends[il];
    }

    // hot spare mode: allocate the upload memory of each device, then upload the resident experts listed in the hot file, most used first
    void init_hot_spare(const std::string & path) {
        for (size_t id = 0; id < devices.size(); ++id) {
            device & d = devices[id];
            if (!d.buf) {
                continue;
            }
            size_t maps_size = 0;
            size_t expert_size_max = 0;
            for (const group & g : groups) {
                if (g.id != (int32_t) id || g.n_slots == 0) {
                    continue;
                }
                maps_size += g.layers.size()*2*GGML_PAD(g.ref[0]->ne[2]*sizeof(int32_t), 64);
                for (const ggml_tensor * t : g.ref) {
                    expert_size_max = std::max(expert_size_max, (size_t) t->nb[2]);
                }
            }
            // a half holds about 8 tokens of the budget, so the refresh of a decode step (the budget times its tokens)
            // rarely fills one and waits for its copies; LLAMA_MOE_CACHE_STAGING_MIB sets the whole size
            // a full rebalance in the background stages at most a half per ubatch: 512 MiB is ~37 ms of PCIe 3.0 x16
            d.staging_size = 2*std::max({ 8*budget, 4*expert_size_max, (size_t) 64*1024*1024,
                llama_moe_cache_refill_bg_enabled() || predictor ? (size_t) 512*1024*1024 : 0 });
            if (const char * env = getenv("LLAMA_MOE_CACHE_STAGING_MIB")) {
                d.staging_size = std::max((size_t) 2*4*expert_size_max, (size_t) (atof(env)*1024*1024));
            }
            LLAMA_LOG_INFO("%s: %s: %.0f MiB of staging memory for the expert uploads\n", __func__, ggml_backend_name(d.backend),
                d.staging_size/1024.0/1024.0);

            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            auto dev_pinned_buffer_type = (ggml_backend_dev_pinned_buffer_type_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_pinned_buffer_type");
            d.upload_bg        = (ggml_backend_upload_bg_t)        ggml_backend_reg_get_proc_address(reg, "ggml_backend_upload_bg");
            d.upload_bg_submit = (ggml_backend_upload_bg_submit_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_upload_bg_submit");
            d.upload_bg_done   = (ggml_backend_upload_bg_done_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_upload_bg_done");
            d.upload_bg_gate   = (ggml_backend_upload_bg_gate_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_upload_bg_gate");
            d.upload_bg_open   = (ggml_backend_upload_bg_open_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_upload_bg_open");
            d.upload_bg_wait   = (ggml_backend_upload_bg_wait_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_upload_bg_wait");
            d.upload_bg_require = (ggml_backend_upload_bg_require_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_upload_bg_require");
            // LLAMA_MOE_CACHE_BG=0 keeps the uploads on the compute queue, to compare
            const char * env_bg = getenv("LLAMA_MOE_CACHE_BG");
            if (!d.upload_bg || !d.upload_bg_submit || !d.upload_bg_done || (env_bg != nullptr && atoi(env_bg) == 0)) {
                d.upload_bg = nullptr;
            }

            ggml_backend_buffer_type_t buft_pinned = dev_pinned_buffer_type ? dev_pinned_buffer_type(dev) : ggml_backend_dev_host_buffer_type(dev);
            uint8_t * base = nullptr;
            if (buft_pinned != nullptr) {
                d.pinned.reset(ggml_backend_buft_alloc_buffer(buft_pinned, maps_size + d.staging_size));
            }
            if (d.pinned) {
                base = (uint8_t *) ggml_backend_buffer_get_base(d.pinned.get());
            } else {
                LLAMA_LOG_WARN("%s: no pinned memory for %s, the MoE cache uploads are synchronous\n", __func__, ggml_backend_name(d.backend));
                d.unpinned.resize(maps_size + d.staging_size);
                base = d.unpinned.data();
            }
            for (const group & g : groups) {
                if (g.id != (int32_t) id || g.n_slots == 0) {
                    continue;
                }
                for (int32_t il : g.layers) {
                    layer & l = layers[il];
                    const size_t n = GGML_PAD(l.slot_of.size()*sizeof(int32_t), 64);
                    l.slot_host = (int32_t *) base;
                    l.hit_host  = (int32_t *) (base + n);
                    base += 2*n;
                }
            }
            d.staging = base;

            LLAMA_LOG_INFO("%s: %10s hot spare uploads: %s, %s\n", __func__, ggml_backend_name(d.backend),
                d.pinned ? ggml_backend_buft_name(ggml_backend_buffer_get_type(d.pinned.get())) : "unpinned memory",
                d.upload_bg ? "in the background" : "on the compute queue");

            // --moe-cache-jit: staging memory for the uploads of one layer, they are done before the next layer's
            // selected experts can be read; a write from memory that is not pinned would synchronize the device
            size_t jit_size = 0;
            for (const group & g : groups) {
                if (g.id != (int32_t) id || g.n_jit == 0) {
                    continue;
                }
                size_t slot_bytes = 0;
                for (const ggml_tensor * t : g.ref) {
                    slot_bytes += t->nb[2];
                }
                jit_size = std::max(jit_size, (size_t) g.n_jit*slot_bytes);
            }
            // after it, each layer's device maps: written from pinned memory they are copied in order on the compute queue,
            // after the uploads, so the CPU branch starts without waiting for them (LLAMA_MOE_CACHE_JIT_PINNED_MAPS=0: from
            // the host maps, which synchronizes the device)
            static const bool jit_pinned_maps = !getenv("LLAMA_MOE_CACHE_JIT_PINNED_MAPS") || atoi(getenv("LLAMA_MOE_CACHE_JIT_PINNED_MAPS")) != 0;
            const size_t jit_staging_size = GGML_PAD(jit_size, 64);
            if (jit_size > 0 && jit_pinned_maps) {
                for (const layer & l : layers) {
                    if (l.jit_slot != nullptr && groups[l.ig].id == (int32_t) id && groups[l.ig].n_jit > 0) {
                        jit_size = GGML_PAD(jit_size, 64) + 2*GGML_PAD(ggml_nbytes(l.jit_slot), 64);
                    }
                }
            }
            if (jit_size > 0) {
                if (buft_pinned != nullptr) {
                    d.jit_pinned.reset(ggml_backend_buft_alloc_buffer(buft_pinned, jit_size));
                }
                if (d.jit_pinned) {
                    d.jit_staging = (uint8_t *) ggml_backend_buffer_get_base(d.jit_pinned.get());
                    if (jit_pinned_maps) {
                        uint8_t * p = d.jit_staging + jit_staging_size;
                        for (layer & l : layers) {
                            if (l.jit_slot != nullptr && groups[l.ig].id == (int32_t) id && groups[l.ig].n_jit > 0) {
                                l.jit_dev_maps = (int32_t *) p;
                                p += 2*GGML_PAD(ggml_nbytes(l.jit_slot), 64);
                            }
                        }
                    }
                    LLAMA_LOG_INFO("%s: %10s large batches upload the experts that %d of their tokens select (--moe-cache-jit), "
                        "%d slots, %.0f MiB of staging memory\n", __func__, ggml_backend_name(d.backend), jit_min, jit_slots, jit_size/1024.0/1024.0);
                } else {
                    LLAMA_LOG_WARN("%s: no pinned memory for %s, --moe-cache-jit is off\n", __func__, ggml_backend_name(d.backend));
                    for (group & g : groups) {
                        if (g.id == (int32_t) id) {
                            g.n_jit   = 0;
                            g.n_share = 0;
                        }
                    }
                }
            }
        }
        if (std::any_of(groups.begin(), groups.end(), [](const group & g) { return g.n_jit > 0; })) {
            const char * env = getenv("LLAMA_MOE_CACHE_JIT_THREADS");
            jit_worker = std::make_unique<copy_worker>(env != nullptr ? std::max(1, atoi(env)) : 4);
        }

        for (layer & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            for (size_t e = 0; e < l.slot_of.size(); ++e) {
                set_resident(l, (int32_t) e, -1);
            }
        }

        // with resize, the device memory is released before the first batch, the hot file is loaded when it is restored
        if (resize) {
            hot_pending = path;
        } else if (!path.empty()) {
            load_hot(path);
        }

        flush_maps();
        for (device & d : devices) {
            if (d.pending) {
                ggml_backend_synchronize(d.backend);
                d.pending = false;
            }
            d.staging_used = 0;
        }
    }

    // hot spare mode: upload the resident experts listed in the hot file, most used first, into the free slots
    void load_hot(const std::string & path) {
        std::ifstream f(path);
        if (!f) {
            throw std::runtime_error("failed to open the MoE cache hot file " + path);
        }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::istringstream ss(line);
            int32_t il;
            int32_t e;
            if (!(ss >> il >> e)) {
                throw std::runtime_error("invalid line in the MoE cache hot file " + path + ": " + line);
            }
            if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
                continue;
            }
            layer & l = layers[il];
            group & g = groups[l.ig];
            if (e < 0 || e >= (int32_t) l.slot_of.size() || l.slot_of[e] >= 0 || g.n_resident >= res_slots(g)) {
                continue;
            }
            int32_t s = g.n_resident;
            while (s < res_slots(g) && (g.key_of_slot[s] >= 0 || lent_slot(g, s))) {
                s++;
            }
            if (s >= res_slots(g)) {
                continue;
            }
            g.n_resident++;
            g.key_of_slot[s] = il*(int32_t) l.slot_of.size() + e;
            set_resident(l, e, s);
            upload_expert(g, l, e, s, false);
            warm = true;
        }
    }

    // hot spare mode: the slots of group g that hold resident experts, the shared jit slots too; a lent slot holds none
    int32_t res_slots(const group & g) const {
        return g.n_slots + g.n_share;
    }

    static bool lent_slot(const group & g, int32_t s) {
        return !g.is_lent.empty() && g.is_lent[s];
    }

    // hot spare mode: make expert e of layer l resident at slot s, or not resident if s < 0
    // the CPU branch sees the change at the next ubatch, the device maps when the shadows are flushed
    void set_resident(layer & l, int32_t e, int32_t s) {
        ((int32_t *) l.miss_map->data)[e] = s < 0 ? e : -1;
        l.slot_host[e] = s;
        l.hit_host[e]  = s < 0 ? -1 : e;
        l.slot_of[e]   = s;
        l.dirty = true;
    }

    // hot spare mode: copy expert e of layer l to the staging memory and queue its upload to slot s
    // in the background if the device has background uploads and bg is set: then it returns true and the expert becomes resident when its batch is done
    // otherwise on the compute queue: the device runs it in order, so the next ubatch reads the whole expert
    bool upload_expert(const group & g, const layer & l, int32_t e, int32_t s, bool bg) {
        device & d = devices[g.id];
        bg = bg && d.upload_bg != nullptr;
        const size_t half_size = d.staging_size/2;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const size_t expert_size = l.experts[ip]->nb[2];
            if (bg) {
                // an expert in the device's pinned host memory (-ot _exps=CPU --load-mode none puts them in its host
                // buffer type) uploads from where it is: no staging copy, no half to wait for
                const uint8_t * pinned = (const uint8_t *) l.experts[ip]->data + e*expert_size;
                if (d.upload_bg(d.backend, g.banks[ip], pinned, s*expert_size, expert_size)) {
                    d.bg_recorded = true;
                    n_direct_uploads++;
                    continue;
                }
                // a full half is submitted, the other half is reused once its uploads are done
                if (d.staging_used + expert_size > half_size) {
                    const int64_t t0_us = ggml_time_us();
                    submit_bg(d);
                    const int64_t t1_us = ggml_time_us();
                    d.half ^= 1;
                    d.upload_bg_done(d.backend, d.half_ticket[d.half], true);
                    d.staging_used = 0;
                    if (spare_cur != nullptr) {
                        spare_cur->t_wait_half_us += t1_us - t0_us;
                        spare_cur->t_dma_us       += ggml_time_us() - t1_us;
                    }
                }
                uint8_t * src = d.staging + d.half*half_size + d.staging_used;
                const uint8_t * expert = (const uint8_t *) l.experts[ip]->data + e*expert_size;
                // the upload is recorded now and reads the staging memory when it runs, after its submission
                if (d.upload_bg(d.backend, g.banks[ip], src, s*expert_size, expert_size)) {
                    if (get_worker() != nullptr) {
                        d.jobs.push_back({ src, expert, expert_size });
                    } else {
                        copy_to_staging(src, expert, expert_size);
                    }
                    d.staging_used += GGML_PAD(expert_size, 64);
                    d.bg_recorded = true;
                    continue;
                }
                // the backend cannot upload this one in the background, so none of this device
                d.upload_bg = nullptr;
                bg = false;
                GGML_ASSERT(ip == 0 && "background upload failed after the first tensor of an expert");
                if (worker) {
                    worker->post(d.jobs);
                    worker->wait();
                }
                ggml_backend_synchronize(d.backend);
                d.staging_used = 0;
            }
            if (d.staging_used + expert_size > d.staging_size) {
                ggml_backend_synchronize(d.backend);
                d.staging_used = 0;
            }
            uint8_t * src = d.staging + d.staging_used;
            copy_to_staging(src, (const uint8_t *) l.experts[ip]->data + e*expert_size, expert_size);
            ggml_backend_tensor_set_async(d.backend, g.banks[ip], src, s*expert_size, expert_size);
            d.staging_used += GGML_PAD(expert_size, 64);
            d.pending = true;
        }
        return bg;
    }

    void copy_to_staging(uint8_t * dst, const uint8_t * src, size_t size) {
        const int64_t t_start_us = ggml_time_us();
        llama_moe_cache_copy(dst, src, size);
        if (spare_cur != nullptr) {
            spare_cur->t_copy_us += ggml_time_us() - t_start_us;
        }
    }

    copy_worker * get_worker() {
        static const bool async = [] {
            const char * env = getenv("LLAMA_MOE_CACHE_ASYNC");
            return env == nullptr || atoi(env) != 0;
        }();
        // LLAMA_MOE_CACHE_COPY_THREADS=N spreads the copies to the staging memory over N threads
        // (one thread copies at ~9 GB/s on perseus; 4 reach its RAM's ~20 GB/s, more are no faster)
        static const int n_threads = [] {
            const char * env = getenv("LLAMA_MOE_CACHE_COPY_THREADS");
            return env != nullptr ? std::max(1, atoi(env)) : 4;
        }();
        if (async && !worker) {
            worker = std::make_unique<copy_worker>(n_threads);
        }
        return worker.get();
    }

    // hot spare mode: submit the recorded background uploads of device d and give their ticket to the uploads that wait for one
    // with the copy worker and defer, the copies run in the background and the uploads are submitted by finish_submits
    void submit_bg(device & d, bool defer = false) {
        if (!d.bg_recorded) {
            return;
        }
        if (worker) {
            worker->post(d.jobs);
            if (defer) {
                d.submit_waiting = true;
                return;
            }
            const int64_t t_start_us = ggml_time_us();
            worker->wait();
            if (spare_cur != nullptr) {
                spare_cur->t_wait_us += ggml_time_us() - t_start_us;
            }
        }
        d.submit_waiting = false;
        const uint64_t ticket = d.upload_bg_submit(d.backend);
        d.half_ticket[d.half] = ticket;
        d.bg_recorded = false;
        for (pending_upload & pu : pending_uploads) {
            if (pu.ticket == 0 && &devices[groups[pu.ig].id] == &d) {
                pu.ticket = ticket;
            }
        }
    }

    // hot spare mode: submit the uploads whose copies were left to the copy worker
    void finish_submits() {
        const int64_t t_start_us = ggml_time_us();
        for (device & d : devices) {
            if (d.submit_waiting) {
                submit_bg(d);
            }
        }
        if (spare_cur != nullptr) {
            spare_cur->t_wait_next_us += ggml_time_us() - t_start_us;
        }
    }

    // hot spare mode: the experts whose background uploads are done become resident
    void activate_uploads() {
        size_t n_keep = 0;
        for (size_t i = 0; i < pending_uploads.size(); ++i) {
            const pending_upload pu = pending_uploads[i];
            group & g = groups[pu.ig];
            device & d = devices[g.id];
            if (pu.ticket == 0 || !d.upload_bg_done(d.backend, pu.ticket, false)) {
                pending_uploads[n_keep++] = pu;
                continue;
            }
            const int32_t n_expert = g.ref[0]->ne[2];
            layer & l = layers[pu.key / n_expert];
            l.uploading[pu.key % n_expert] = 0;
            g.slot_pending[pu.slot] = 0;
            set_resident(l, pu.key % n_expert, pu.slot);
        }
        pending_uploads.resize(n_keep);
    }

    // hot spare mode: queue the uploads of the changed device maps, after the experts they point to
    void flush_maps() {
        for (layer & l : layers) {
            if (l.ig < 0 || !l.dirty) {
                continue;
            }
            device & d = devices[groups[l.ig].id];
            ggml_backend_tensor_set_async(d.backend, l.slot_dev, l.slot_host, 0, ggml_nbytes(l.slot_dev));
            ggml_backend_tensor_set_async(d.backend, l.hit_dev,  l.hit_host,  0, ggml_nbytes(l.hit_dev));
            l.dirty = false;
            d.pending = true;
        }
    }

    ggml_tensor * record(ggml_context * ctx, int32_t il, ggml_tensor * ids) {
        if (mode != LLAMA_MOE_CACHE_MODE_HOT_SPARE || il < 0 || il >= (int32_t) layers.size()) {
            return nullptr;
        }
        il = alias[il]; // the passes of a looped layer add their selections up
        if (layers[il].miss_map == nullptr) {
            return nullptr;
        }
        return ggml_map_custom1(ctx, ids, llama_moe_cache_record, 1, &layers[il].rec);
    }

    bool records(int32_t il) const {
        return mode == LLAMA_MOE_CACHE_MODE_HOT_SPARE && il >= 0 && il < (int32_t) layers.size() && layers[alias[il]].miss_map != nullptr;
    }

    void record_host(int32_t il, const int32_t * ids, int64_t n_used, int64_t n_tokens) {
        if (!records(il)) {
            return;
        }
        llama_moe_cache_count(layers[alias[il]].rec, ids, n_used, n_tokens);
    }

    void update(int64_t n_tokens, int64_t pos0, int gen) {
        if (mode != LLAMA_MOE_CACHE_MODE_HOT_SPARE || n_tokens <= 0) {
            return;
        }
        if (gen < 0) {
            gen = n_tokens <= 4;
        }
        join_installer();
        const int64_t t_start_us = ggml_time_us();

        // the compute of this ubatch is done, so the slots of the victims can be overwritten
        // the uploads on the compute queue are done too, so their staging memory can be reused
        for (device & d : devices) {
            if (!d.buf) {
                continue;
            }
            ggml_backend_synchronize(d.backend);
            if (d.pending) {
                d.pending = false;
                if (d.upload_bg == nullptr) {
                    d.staging_used = 0;
                }
            }
        }
        const int64_t t_sync_us = ggml_time_us() - t_start_us;

        // the selections of this ubatch ran on the hot spare if they were resident, for small ubatches
        const bool small = n_tokens <= max_batch;
        spare_stats & st = small ? spare_small : spare_large;
        st.tokens += n_tokens;
        st.t_sync_us += t_sync_us;
        spare_cur = &st;

        // the copies of the uploads of the previous update are done in the background by now
        finish_submits();

        if (predictor) {
            update_predictor(n_tokens, pos0, classify_gen(n_tokens, pos0, gen));
        }

        const float decay = half_life > 0.0f ? powf(0.5f, (float) n_tokens/half_life) : 1.0f;
        for (layer & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            for (size_t e = 0; e < l.rec.count.size(); ++e) {
                const uint32_t c = l.rec.count[e];
                if (c > 0) {
                    (l.slot_of[e] >= 0 ? st.hits : st.misses) += c;
                    l.rec.count[e] = 0;
                }
                l.score[e] = l.score[e]*decay + c;
                if (small && refill_left > 0) {
                    l.score_gen[e] = l.score_gen[e]*decay + c;
                }
            }
        }

        if (released) {
            // no device memory: the scores are kept, the cache is refreshed when it is restored
            if (half_life > 0.0f && !small) {
                rebalance = true;
                start_refill();
            }
            st.t_us += ggml_time_us() - t_start_us;
            spare_cur = nullptr;
            return;
        }

        activate_uploads();

        if (half_life > 0.0f) {
            if (!small) {
                // large ubatches (the prompt) only update the scores, the first small ubatch after them rebalances the cache without a budget
                // then the generated tokens are counted apart, for one more rebalance from them alone
                rebalance = true;
                start_refill();
            } else {
                // a resident set from --moe-cache-hot predicts the generation better than the prompt, so it only changes within the budget
                bool full = rebalance && !warm;
                if (refill_left > 0 && (refill_left -= std::min<int64_t>(refill_left, n_tokens)) == 0) {
                    // the first generated tokens predict the rest of the generation better than the prompt (a predictor
                    // ranks the experts itself)
                    for (layer & l : layers) {
                        if (l.ig >= 0 && !predictor) {
                            l.score = l.score_gen;
                        }
                    }
                    full = true;
                }
                // an answer started with a prediction: its experts replace the others, the ones that gain enough with
                // --moe-cache-predictor-answer-gain (one count of swaps is too few where the topic changed and too
                // many in the next turn of the same work, whose short answer ends before they pay)
                const bool answer_start = pred_start;
                full = full || pred_start;
                pred_start = false;
                rebalance = false;
                if (full && (llama_moe_cache_refill_bg_enabled() || predictor)) {
                    full_bg   = true;
                    full_left = full_cap;
                    full_cap  = SIZE_MAX;
                    full_gain  = answer_start ? answer_gain : 0.0f;
                    full_start = answer_start;
                    full_log   = answer_start;
                    st.n_full++;
                }
                if (full_bg) {
                    // each ubatch stages what fits without waiting, the experts become resident as their uploads land
                    const int64_t t0_us = ggml_time_us();
                    full_bg = !refresh_impl(SIZE_MAX, st, true);
                    st.t_full_us += ggml_time_us() - t0_us;
                    st.full_bg_tokens += n_tokens;
                } else {
                    refresh(full ? SIZE_MAX : budget*n_tokens, st);
                }
            }
        }

        flush_maps();

        st.t_us += ggml_time_us() - t_start_us;
        spare_cur = nullptr;
    }

    // hot spare mode: replace the weakest resident experts by stronger ones, empty slots first
    // the budget counts the uploads into occupied slots, the empty ones are filled for free
    void refresh(size_t budget_bytes, spare_stats & st) {
        const int64_t t_start_us = ggml_time_us();
        refresh_impl(budget_bytes, st);
        if (budget_bytes == SIZE_MAX) {
            st.t_full_us += ggml_time_us() - t_start_us;
            st.n_full++;
        }
    }

    struct swap {
        float   gain;
        int32_t ig;
        int32_t key; // il*n_expert + expert of the new expert
        int32_t slot;
    };

    // hot spare mode: the swaps that bring the best experts in for the weakest residents, best gain first; the budget
    // limits how many each group plans beyond its empty slots
    std::vector<swap> plan_swaps(size_t budget_bytes) {
        std::vector<swap> swaps;
        std::vector<std::pair<float, int32_t>> best;  // score, key of the experts that are not resident
        std::vector<std::pair<float, int32_t>> worst; // score, slot of the resident experts, -1 for the empty slots

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            const int32_t n_expert = g.ref[0]->ne[2];
            size_t expert_size = 0;
            for (const ggml_tensor * t : g.ref) {
                expert_size += t->nb[2];
            }

            best.clear();
            worst.clear();
            int32_t n_empty = 0;
            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                const std::vector<float> & rank = pred_valid ? l.pred : l.score;
                for (int32_t e = 0; e < n_expert; ++e) {
                    if (l.slot_of[e] < 0 && !l.uploading[e] && rank[e] > 0.0f) {
                        best.emplace_back(rank[e], il*n_expert + e);
                    }
                }
            }
            for (int32_t s = 0; s < res_slots(g); ++s) {
                if (g.slot_pending[s] || lent_slot(g, s)) {
                    continue;
                }
                const int32_t key = g.key_of_slot[s];
                if (key < 0) {
                    n_empty++;
                    worst.emplace_back(-1.0f, s);
                } else {
                    const layer & lk = layers[key / n_expert];
                    worst.emplace_back((pred_valid ? lk.pred : lk.score)[key % n_expert], s);
                }
            }

            const size_t n = std::min({ best.size(), worst.size(), budget_bytes == SIZE_MAX ? worst.size() : (size_t) n_empty + budget_bytes/expert_size });
            if (n == 0) {
                continue;
            }
            std::partial_sort(best.begin(),  best.begin()  + n, best.end(),  [](const auto & a, const auto & b) { return a.first > b.first; });
            std::partial_sort(worst.begin(), worst.begin() + n, worst.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
            for (size_t i = 0; i < n; ++i) {
                const bool empty = worst[i].first < 0.0f;
                if (!empty && best[i].first <= worst[i].first + margin) {
                    break;
                }
                swaps.push_back({ empty ? INFINITY : best[i].first - worst[i].first, (int32_t) ig, best[i].second, worst[i].second });
            }
        }

        std::sort(swaps.begin(), swaps.end(), [](const swap & a, const swap & b) { return a.gain > b.gain; });
        return swaps;
    }

    // no_wait: stage only the swaps that need no waiting for copies or uploads, false if some were left for later
    // (or a full rebalance used its swaps, full_left)
    bool refresh_impl(size_t budget_bytes, spare_stats & st, bool no_wait = false) {
        const std::vector<swap> swaps = plan_swaps(budget_bytes);
        size_t spent = 0;
        bool complete = true;
        if (no_wait && full_log) {
            // the swaps the prediction asks for at this answer's start, by how many selections each brings
            full_log = false;
            static const float steps[] = { 1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f, 64.0f };
            size_t n_empty = 0, n_ge[std::size(steps)] = {};
            for (const swap & sw : swaps) {
                if (std::isinf(sw.gain)) {
                    n_empty++;
                    continue;
                }
                for (size_t i = 0; i < std::size(steps); ++i) {
                    n_ge[i] += sw.gain >= steps[i];
                }
            }
            n_start++;
            n_start_all += swaps.size() - n_empty;
            if (answer_log) {
                std::string by;
                for (size_t i = 0; i < std::size(steps); ++i) {
                    by += format(" %g: %zu,", steps[i], n_ge[i]);
                }
                LLAMA_LOG_INFO("%s: answer start: %zu swaps over the margin, %zu more into empty slots; by gain of at least%s at most %s swaps, least gain %g\n",
                        __func__, swaps.size() - n_empty, n_empty, by.c_str(), full_left == SIZE_MAX ? "all" : std::to_string(full_left).c_str(), (double) full_gain);
            }
        }
        for (const swap & sw : swaps) {
            if (no_wait && (full_left == 0 || sw.gain < full_gain)) {
                break; // (the swaps come best gain first)
            }
            group & g = groups[sw.ig];
            const int32_t n_expert = g.ref[0]->ne[2];
            size_t expert_size = 0;
            for (const ggml_tensor * t : g.ref) {
                expert_size += t->nb[2];
            }
            if (no_wait && !stage_now(devices[g.id], g)) {
                complete = false;
                continue;
            }
            const int32_t old_key = g.key_of_slot[sw.slot];
            if (old_key >= 0) {
                if (budget_bytes != SIZE_MAX && spent + expert_size > budget_bytes) {
                    continue;
                }
                spent += expert_size;
                set_resident(layers[old_key / n_expert], old_key % n_expert, -1);
            } else {
                g.n_resident++;
            }
            layer & l = layers[sw.key / n_expert];
            const int32_t e = sw.key % n_expert;
            g.key_of_slot[sw.slot] = sw.key;
            if (upload_expert(g, l, e, sw.slot, true)) {
                l.uploading[e] = 1;
                g.slot_pending[sw.slot] = 1;
                pending_uploads.push_back({ (int32_t) sw.ig, sw.key, sw.slot, 0 });
            } else {
                set_resident(l, e, sw.slot);
            }
            st.swaps++;
            st.bytes += expert_size;
            n_start_made += no_wait && full_start && old_key >= 0;
            // the slots lent to the jit come back empty after a batch that used it: filling them is not one of the answer's
            // capped swaps, which the cache had without them
            bool refill = false;
            if (old_key < 0 && g.n_refill > 0) {
                g.n_refill--;
                refill = true;
            }
            if (no_wait && full_left != SIZE_MAX && !refill) {
                full_left--;
            }
        }

        for (device & d : devices) {
            if (d.upload_bg != nullptr) {
                submit_bg(d, true);
            }
        }
        return complete;
    }

    // hot spare mode with a start predictor, before a ubatch is computed: a turn's first prompt ubatch, while the cache
    // is in device memory, predicts from the counts and the turn's text, and the predicted experts upload while the
    // prompt computes: the copies are submitted now behind gates the installer thread opens as it fills each chunk
    // of the staging memory (each chunk waits for the uploads that last read its half)
    void before_ubatch(const llama_token * tokens, int64_t n_tokens, int64_t pos0, int gen, bool contiguous = true) {
        n_ubatch++;
        if (mode != LLAMA_MOE_CACHE_MODE_HOT_SPARE || !predictor || n_tokens <= 0) {
            return;
        }
        const bool is_gen = classify_gen(n_tokens, pos0, gen);
        conv_started_this_ubatch = false;
        if (is_new_conversation(pos0, is_gen)) {
            start_conversation();
            conv_started_this_ubatch = true;
        } else if (pending_gen.active) {
            commit_pending_gen(pos0);
        }
        // for a small contiguous generation/verify batch (> 1 token), buffer per-token expert picks until the next
        // ubatch's pos0 reveals how many draft tokens were accepted
        defer_ubatch = is_gen && contiguous && n_tokens > 1 && n_tokens <= max_batch && pos0 >= 0;
        for (layer & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            l.rec.n_tokens = 0;
            l.rec.save_ids = defer_ubatch;
            l.rec.n_used   = 0;
            l.rec.ids.clear();
            l.rec.pass_tokens.clear();
        }
        if (is_gen || turn_seen) {
            return;
        }
        if (in_answer) {
            end_answer();
        }
        turn_seen = true;
        if (!predictor_start || released || tokens == nullptr || start_swaps == 0 || tok_embd == nullptr || (n_tokens <= 1 && prompt_end == 0)) {
            return;
        }
        // with resize, a prompt whose later batches are large releases the cache before its answer, and the restore
        // uploads the answer's predicted experts then: the start's swaps would only be undone
        static const bool start_always = getenv("LLAMA_MOE_PREDICTOR_START_ALWAYS") && atoi(getenv("LLAMA_MOE_PREDICTOR_START_ALWAYS")) != 0;
        if (resize && !start_always && pos0 >= 0 && prompt_end > 0 && prompt_end - (pos0 + n_tokens) > hot_batch) {
            n_start_skipped++;
            return;
        }
        const int64_t t_start_us = ggml_time_us();
        join_installer();
        finish_submits();

        // the turn's text: the mean of its tokens' embeddings (the ubatch is the turn, or its first part)
        std::vector<float> te(n_embd, 0.0f), row(n_embd);
        std::vector<uint8_t> raw(tok_embd->nb[1]);
        const auto * traits = ggml_get_type_traits(tok_embd->type);
        const bool host = tok_embd->buffer != nullptr && ggml_backend_buffer_is_host(tok_embd->buffer);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const size_t off = (size_t) tokens[i]*tok_embd->nb[1];
            const void * src = (const uint8_t *) tok_embd->data + off;
            if (!host) {
                ggml_backend_tensor_get(tok_embd, raw.data(), off, raw.size());
                src = raw.data();
            }
            if (tok_embd->type == GGML_TYPE_F32) {
                std::copy((const float *) src, (const float *) src + n_embd, row.begin());
            } else if (traits->to_float) {
                traits->to_float(src, row.data(), n_embd);
            } else {
                return;
            }
            for (int32_t k = 0; k < n_embd; ++k) {
                te[k] += row[k]/n_tokens;
            }
        }
        if (!predict_with(*predictor_start, 0, {}, te.data())) {
            return;
        }

        // the swaps, best gain first, each device in chunks of a staging half
        std::vector<swap> swaps = plan_swaps(SIZE_MAX);
        if (swaps.size() > start_swaps) {
            swaps.resize(start_swaps);
        }
        struct chunk { uint64_t wait = 0, gate = 0, ticket = 0; std::vector<copy_worker::job> jobs; };
        std::vector<std::pair<device *, std::vector<chunk>>> work;
        size_t n_done = 0;
        for (size_t id = 0; id < devices.size(); ++id) {
            device & d = devices[id];
            if (!d.buf || d.upload_bg == nullptr || d.upload_bg_gate == nullptr || d.upload_bg_open == nullptr || d.upload_bg_wait == nullptr) {
                continue;
            }
            const size_t half_size = d.staging_size/2;
            std::vector<chunk> chunks;
            int h = d.half ^ 1;
            size_t used = 0;
            std::vector<size_t> first_upload(1, pending_uploads.size());
            auto close = [&]() {
                chunk & c = chunks.back();
                c.wait   = chunks.size() > 2 ? chunks[chunks.size() - 3].ticket : d.half_ticket[h];
                c.gate   = d.upload_bg_gate(d.backend);
                c.ticket = d.upload_bg_submit(d.backend);
                for (size_t i = first_upload.back(); i < pending_uploads.size(); ++i) {
                    pending_uploads[i].ticket = c.ticket;
                }
                d.half_ticket[h] = c.ticket;
            };
            for (const swap & sw : swaps) {
                group & g = groups[sw.ig];
                if (g.id != (int32_t) id) {
                    continue;
                }
                const int32_t n_expert = g.ref[0]->ne[2];
                layer & l = layers[sw.key / n_expert];
                const int32_t e = sw.key % n_expert;
                size_t need = 0;
                for (const ggml_tensor * t : l.experts) {
                    need += GGML_PAD(t->nb[2], 64);
                }
                if (need > half_size) {
                    break;
                }
                if (chunks.empty() || used + need > half_size) {
                    if (!chunks.empty()) {
                        close();
                        h ^= 1;
                    }
                    chunks.emplace_back();
                    first_upload.push_back(pending_uploads.size());
                    used = 0;
                }
                const int32_t old_key = g.key_of_slot[sw.slot];
                if (old_key >= 0) {
                    set_resident(layers[old_key / n_expert], old_key % n_expert, -1);
                } else {
                    g.n_resident++;
                }
                g.key_of_slot[sw.slot] = sw.key;
                bool ok = true;
                for (size_t ip = 0; ip < l.experts.size() && ok; ++ip) {
                    const size_t sz = l.experts[ip]->nb[2];
                    uint8_t * dst = d.staging + h*half_size + used;
                    ok = d.upload_bg(d.backend, g.banks[ip], dst, sw.slot*sz, sz);
                    chunks.back().jobs.push_back({ dst, (const uint8_t *) l.experts[ip]->data + e*sz, sz });
                    used += GGML_PAD(sz, 64);
                }
                GGML_ASSERT(ok && "background upload failed in a text start");
                l.uploading[e] = 1;
                g.slot_pending[sw.slot] = 1;
                pending_uploads.push_back({ (int32_t) sw.ig, sw.key, sw.slot, 0 });
                n_done++;
            }
            if (!chunks.empty()) {
                close();
                d.half = h;
                d.staging_used = used;
                d.bg_recorded = false;
                d.submit_waiting = false;
                work.emplace_back(&d, std::move(chunks));
            }
        }
        flush_maps(); // the evicted experts leave before the prompt computes
        text_started = n_done > 0;
        n_text += text_started;
        text_swaps += n_done;
        t_text_us += ggml_time_us() - t_start_us;
        if (work.empty()) {
            return;
        }
        copy_worker * w = get_worker();
        installer = std::thread([w, work = std::move(work)]() mutable {
            for (auto & [d, chunks] : work) {
                for (chunk & c : chunks) {
                    d->upload_bg_wait(d->backend, c.wait);  // the last uploads that read this half are done
                    if (w) {
                        w->post(c.jobs);
                        w->wait();
                    } else {
                        for (const auto & j : c.jobs) {
                            llama_moe_cache_copy(j.dst, j.src, j.n);
                        }
                    }
                    d->upload_bg_open(d->backend, c.gate);
                }
            }
        });
    }

    void join_installer() {
        if (installer.joinable()) {
            installer.join();
        }
    }

    // hot spare mode: whether an expert of group g can be staged now without waiting for copies or uploads; moves on to the
    // other half of the staging memory if the current one is full, its copies were submitted and the other's uploads are done
    bool stage_now(device & d, const group & g) {
        if (d.upload_bg == nullptr) {
            return true;
        }
        size_t need = 0;
        for (const ggml_tensor * t : g.ref) {
            need += GGML_PAD(t->nb[2], 64);
        }
        const size_t half_size = d.staging_size/2;
        if (d.staging_used + need <= half_size) {
            return true;
        }
        if (d.bg_recorded || need > half_size || !d.upload_bg_done(d.backend, d.half_ticket[d.half ^ 1], false)) {
            return false;
        }
        d.half ^= 1;
        d.staging_used = 0;
        return true;
    }

    // the driver may make freed device memory available some time after the buffer is released (amdgpu releases
    // buffers that the GPU used in a deferred way): a buffer allocated before that may be placed in host memory
    //
    // LLAMA_MOE_FREE_TRACE=1 logs each change of the free memory while it waits. LLAMA_MOE_FREE_SETTLE_MS=N (default off):
    // the wait after a release (settle) also ends once the free memory has stayed the same for N ms (the driver has
    // returned what it will). On a 2 GB RX 460 the budget shows ~87% of a released 640 MiB cache, never the 90% asked, so
    // every release waited the full 2 s; with 20 ms each released prompt is ~2 s faster and nothing more lands in GTT. On
    // the R9700 with a 20900 MiB cache (Flash-Next Q6) the free memory pauses before the cache is back: with 20 ms a
    // released 16k prompt took 184 s against 64, or the card was lost, so it is opt-in (u/claude/p_settle_q6)
    static void wait_for_free_memory(ggml_backend_t backend, size_t target, const char * what, bool settle = false) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        const int64_t t_start_us = ggml_time_us();
        static const bool    trace     = getenv("LLAMA_MOE_FREE_TRACE") && atoi(getenv("LLAMA_MOE_FREE_TRACE")) != 0;
        static const int64_t settle_us = getenv("LLAMA_MOE_FREE_SETTLE_MS") ? 1000*atoll(getenv("LLAMA_MOE_FREE_SETTLE_MS")) : -1;
        size_t  last = 0;
        int64_t t_last_change_us = t_start_us;
        for (int it = 0; ; ++it) {
            size_t free  = 0;
            size_t total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            const int64_t t_now_us = ggml_time_us();
            if (it == 0 || free != last) {
                if (trace) {
                    LLAMA_LOG_INFO("%s: %s: %.2f MiB free at %.1f ms (target %.2f MiB)\n", __func__, what,
                        free/1024.0/1024.0, (t_now_us - t_start_us)/1000.0, target/1024.0/1024.0);
                }
                last = free;
                t_last_change_us = t_now_us;
            }
            if (free >= target || total == 0) {
                return;
            }
            if (settle && settle_us >= 0 && t_now_us - t_last_change_us >= settle_us) {
                if (trace) {
                    LLAMA_LOG_INFO("%s: %s: settled at %.2f MiB after %.1f ms\n", __func__, what, free/1024.0/1024.0,
                        (t_now_us - t_start_us)/1000.0);
                }
                return;
            }
            if (ggml_time_us() - t_start_us > 2000000) {
                LLAMA_LOG_WARN("%s: %s: %.2f MiB free on %s after 2 s, waited for %.2f MiB\n", __func__, what,
                    free/1024.0/1024.0, ggml_backend_name(backend), target/1024.0/1024.0);
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

    // hot spare mode with resize: free the device memory of the cache, the scores and the resident set are kept
    void release() {
        join_installer();
        if (!resize || released) {
            return;
        }
        // the uploads in flight write to the banks; so do the ones recorded and not submitted yet, with their copies to
        // the staging memory: they go now, before verify_resident and before the banks are freed (left recorded, the
        // next submission ran them into whatever took the banks' memory, with staging the next uploads had filled -
        // the compute buffer of a released prompt, whose first submission is LLAMA_OFFLOAD_FAST's: fn-drift-ctx)
        finish_submits();
        for (device & d : devices) {
            if (d.bg_recorded) {
                submit_bg(d);
            }
        }
        verify_resident("before a release");
        for (device & d : devices) {
            if (!d.buf) {
                continue;
            }
            if (d.upload_bg != nullptr) {
                d.upload_bg_done(d.backend, std::max(d.half_ticket[0], d.half_ticket[1]), true);
            }
            ggml_backend_synchronize(d.backend);
        }
        // an upload that did not finish keeps its expert in the resident set (key_of_slot), it is uploaded again
        for (const pending_upload & pu : pending_uploads) {
            group & g = groups[pu.ig];
            const int32_t n_expert = g.ref[0]->ne[2];
            layers[pu.key / n_expert].uploading[pu.key % n_expert] = 0;
            g.slot_pending[pu.slot] = 0;
        }
        pending_uploads.clear();
        for (layer & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            for (size_t e = 0; e < l.slot_of.size(); ++e) {
                if (l.slot_of[e] >= 0) {
                    set_resident(l, (int32_t) e, -1);
                }
            }
        }
        for (device & d : devices) {
            if (!d.buf) {
                continue;
            }
            size_t free  = 0;
            size_t total = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &free, &total);
            if (getenv("LLAMA_MOE_FREE_TRACE")) {
                LLAMA_LOG_INFO("%s: the cache's buffer %.2f MiB, %.2f MiB free before it is freed\n", __func__,
                    d.buf_size/1024.0/1024.0, free/1024.0/1024.0);
            }
            d.buf.reset();
            for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                t->buffer = nullptr;
                t->data   = nullptr;
            }
            d.staging_used = 0;
            d.half         = 0;
            d.pending      = false;
            wait_for_free_memory(d.backend, free + d.buf_size/10*9, "releasing the MoE cache", true);
        }
        released = true;
    }

    // LLAMA_MOE_CACHE_JIT_SHARE: before a batch whose ubatches can use the jit (more than max_batch tokens that stay on
    // the hot spare), each group lends it the slots of its weakest residents (empty slots first, none being uploaded), as
    // many as a layer of those ubatches uploads at most; their experts leave the resident set. They come back empty
    // before the next batch that doesn't use the jit, for the refreshes to fill. With the cache released only the resident
    // set changes
    void prepare_batch(int64_t n_tokens) {
        const bool lend = n_tokens > max_batch && hot_batch > max_batch;
        if (!jit_share || lend == jit_lent) {
            return;
        }
        jit_lent = lend;
        if (!lend) {
            for (group & g : groups) {
                for (int32_t s : g.lent) {
                    g.is_lent[s] = 0;
                }
                g.n_refill += (int32_t) g.lent.size();
                g.lent.clear();
            }
            return;
        }
        const int64_t t_start_us = ggml_time_us();
        join_installer();
        finish_submits();
        const int64_t n_ub = std::min<int64_t>(n_tokens, hot_batch);
        std::vector<std::pair<float, int32_t>> weak;
        for (group & g : groups) {
            if (g.n_share == 0) {
                continue;
            }
            const int32_t n_expert = g.ref[0]->ne[2];
            const int32_t n_lend = jit_tokens_per_slot > 0 ? std::min<int32_t>(g.n_share, std::max<int64_t>(64, n_ub/jit_tokens_per_slot)) : g.n_share;
            weak.clear();
            for (int32_t s = 0; s < res_slots(g); ++s) {
                if (g.slot_pending[s] || g.is_lent[s]) {
                    continue;
                }
                const int32_t key = g.key_of_slot[s];
                const layer & lk = layers[std::max(key, 0) / n_expert];
                weak.emplace_back(key < 0 ? -1.0f : (pred_valid ? lk.pred : lk.score)[key % n_expert], s);
            }
            const size_t n = std::min<size_t>(n_lend, weak.size());
            std::partial_sort(weak.begin(), weak.begin() + n, weak.end(), [](const auto & x, const auto & y) { return x.first < y.first; });
            for (size_t i = 0; i < n; ++i) {
                const int32_t s = weak[i].second;
                const int32_t key = g.key_of_slot[s];
                if (key >= 0) {
                    if (!released) {
                        set_resident(layers[key / n_expert], key % n_expert, -1);
                    }
                    g.key_of_slot[s] = -1;
                    g.n_resident--;
                }
                g.is_lent[s] = 1;
                g.lent.push_back(s);
                lent_slots++;
            }
            // in slot order, so the uploads of neighbouring slots are recorded in order
            std::sort(g.lent.begin(), g.lent.end());
        }
        if (!released) {
            flush_maps();
        }
        n_lends++;
        t_lend_us += ggml_time_us() - t_start_us;
    }

    // hot spare mode with resize: allocate the device memory again and upload the resident experts:
    // the hot file the first time, the resident set if it came from a hot file, otherwise the next refresh fills
    // the empty slots from the scores, like the rebalance after a prompt
    void restore() {
        if (!resize || !released) {
            return;
        }
        const int64_t t_start_us = ggml_time_us();
        spare_cur = &spare_restore;
        restore_impl();
        spare_restore.t_us += ggml_time_us() - t_start_us;
        spare_cur = nullptr;
    }

    void restore_impl() {
        const int64_t t_alloc_start_us = ggml_time_us();
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            wait_for_free_memory(d.backend, d.buf_size + 64*1024*1024, "restoring the MoE cache");
            d.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), d.buft));
            if (!d.buf) {
                throw std::runtime_error("failed to allocate the MoE cache buffers");
            }
            ggml_backend_buffer_clear(d.buf.get(), 0);
            ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        spare_restore.t_alloc_us += ggml_time_us() - t_alloc_start_us;
        released = false;
        n_restores++;
        for (layer & l : layers) {
            if (l.ig >= 0) {
                l.dirty = true; // the device maps are new
            }
        }

        // with a predictor, the experts it predicts for the answer after this prompt (all of them are uploaded anyway)
        const bool predicted = hot_pending.empty() && predictor && have_prompt_hidden && predict(0, hidden_prompt);
        if (predicted) {
            set_predicted_experts();
            pred_restored = true;
            rebalance     = false;
        }

        if (!hot_pending.empty()) {
            const std::string path = hot_pending;
            hot_pending.clear();
            load_hot(path);
        } else if (warm || predicted) {
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group & g = groups[ig];
                const int32_t n_expert = g.n_slots > 0 ? (int32_t) g.ref[0]->ne[2] : 0;
                for (int32_t s = 0; s < res_slots(g); ++s) {
                    const int32_t key = g.key_of_slot[s];
                    if (key < 0) {
                        continue;
                    }
                    layer & l = layers[key / n_expert];
                    const int32_t e = key % n_expert;
                    if (upload_expert(g, l, e, s, true)) {
                        l.uploading[e] = 1;
                        g.slot_pending[s] = 1;
                        pending_uploads.push_back({ (int32_t) ig, key, s, 0 });
                    } else {
                        set_resident(l, e, s);
                    }
                    for (const ggml_tensor * t : g.ref) {
                        restore_bytes += t->nb[2];
                    }
                }
            }
            for (device & d : devices) {
                if (d.upload_bg != nullptr) {
                    submit_bg(d, true);
                }
            }
        } else {
            for (group & g : groups) {
                std::fill(g.key_of_slot.begin(), g.key_of_slot.end(), -1);
                g.n_resident = 0;
            }
        }

        flush_maps();
        const int64_t t_sync_start_us = ggml_time_us();
        for (device & d : devices) {
            if (d.pending) {
                ggml_backend_synchronize(d.backend);
                d.pending = false;
                if (d.upload_bg == nullptr) {
                    d.staging_used = 0;
                }
            }
        }
        spare_restore.t_sync_us += ggml_time_us() - t_sync_start_us;
    }

    bool classify_gen(int64_t n_tokens, int64_t pos0, int gen) const {
        bool is_gen = gen < 0 ? (n_tokens <= 4) : (gen != 0);
        if (is_gen && pos0 >= 0) {
            // a 1-token prompt ubatch (e.g. a 1-token prompt or n_prompt % n_ubatch == 1) outputs all its tokens;
            // prompt_end (from llama_set_prompt_end) and pos0 == 0 disambiguate it from generation
            if (prompt_end > 0 && pos0 + n_tokens <= prompt_end) {
                is_gen = false;
            } else if (pos0 == 0 && !in_answer) {
                is_gen = false;
            }
        }
        return is_gen;
    }

    bool is_new_conversation(int64_t pos0, bool is_gen) const {
        if (pos0 < 0) {
            return false;
        }
        if (pos0 == 0) {
            return true;
        }
        if (!is_gen) {
            // KV prefix caching starts a new conversation at pos0 > 0 (after a shared system prompt), rewinding before
            // the previous turn's prompt end; SWA context checkpoints on Turn 2 rewind to near last_prompt_end with
            // prompt_end > last_pos_end, so preserve conversation state across those replays
            if (last_prompt_end > 0 && pos0 + 8 < last_prompt_end) {
                return true;
            }
            if (last_pos_end > 0 && pos0 + 16 < last_pos_end && (prompt_end <= 0 || prompt_end <= last_pos_end)) {
                return true;
            }
        }
        return false;
    }

    // commit only the accepted prefix [0, n_keep) of a buffered speculative verify batch into the predictor maps
    void commit_pending_gen(int64_t next_pos0) {
        if (!pending_gen.active) {
            return;
        }
        const int64_t n_keep = next_pos0 >= 0
            ? std::clamp<int64_t>(next_pos0 - pending_gen.pos0, 0, pending_gen.n_tokens)
            : pending_gen.n_tokens;
        if (n_keep > 0) {
            using P = llama_moe_predictor;
            float dec[std::size(LLAMA_MOE_PRED_HALF_LIFE)];
            for (size_t k = 0; k < std::size(LLAMA_MOE_PRED_HALF_LIFE); ++k) {
                dec[k] = powf(0.5f, (float) n_keep/LLAMA_MOE_PRED_HALF_LIFE[k]);
            }
            std::vector<float> tok_w(std::size(LLAMA_MOE_PRED_HALF_LIFE)*(size_t) n_keep);
            for (size_t k = 0; k < std::size(LLAMA_MOE_PRED_HALF_LIFE); ++k) {
                for (int64_t i1 = 0; i1 < n_keep; ++i1) {
                    tok_w[k*(size_t) n_keep + (size_t) i1] = powf(0.5f, (float) (n_keep - 1 - i1)/LLAMA_MOE_PRED_HALF_LIFE[k]);
                }
            }
            for (size_t il = 0; il < layers.size(); ++il) {
                layer & l = layers[il];
                if (l.ig < 0 || il >= pending_gen.layers.size()) {
                    continue;
                }
                const auto & lp = pending_gen.layers[il];
                if (lp.pass_tokens.empty() || lp.n_used <= 0) {
                    continue;
                }
                const size_t n_expert = l.rec.count.size();
                for (size_t k = 0; k < std::size(LLAMA_MOE_PRED_DECAYED); ++k) {
                    const P::map_kind m = LLAMA_MOE_PRED_DECAYED[k];
                    for (size_t e = 0; e < n_expert; ++e) {
                        l.pmap[m][e] *= dec[k];
                    }
                }
                size_t off = 0;
                for (int64_t pt : lp.pass_tokens) {
                    const int64_t n_use = std::min(n_keep, pt);
                    for (int64_t i1 = 0; i1 < n_use; ++i1) {
                        for (int32_t i0 = 0; i0 < lp.n_used; ++i0) {
                            const int32_t id = lp.ids[off + (size_t) i1*(size_t) lp.n_used + (size_t) i0];
                            if (id >= 0 && id < (int32_t) n_expert) {
                                l.pmap[P::MAP_ANSWER][id] += 1.0f;
                                for (size_t k = 0; k < std::size(LLAMA_MOE_PRED_DECAYED); ++k) {
                                    const P::map_kind m = LLAMA_MOE_PRED_DECAYED[k];
                                    l.pmap[m][id] += tok_w[k*(size_t) n_keep + (size_t) i1];
                                }
                            }
                        }
                    }
                    off += (size_t) pt*(size_t) lp.n_used;
                }
            }
            if (pending_gen.hidden.size() == hidden_layers.size()) {
                hidden_accepted.resize(hidden_layers.size());
                bool all_ok = true;
                for (size_t i = 0; i < hidden_layers.size(); ++i) {
                    const size_t dim = hidden[i].size();
                    const size_t row_off = (size_t) (n_keep - 1)*dim;
                    if (dim > 0 && row_off + dim <= pending_gen.hidden[i].size()) {
                        hidden_accepted[i].assign(pending_gen.hidden[i].begin() + row_off,
                                                  pending_gen.hidden[i].begin() + row_off + dim);
                    } else {
                        all_ok = false;
                    }
                }
                have_accepted_hidden = all_ok;
            }
            t_answer += n_keep;
            last_pos_end = std::max(last_pos_end, pending_gen.pos0 + n_keep);
        }
        pending_gen.active = false;
    }

    // hot spare mode with a predictor: its count maps after a ubatch, the answers' starts and ends, its predictions
    void update_predictor(int64_t n_tokens, int64_t pos0, bool gen) {
        using P = llama_moe_predictor;
        if (!conv_started_this_ubatch && is_new_conversation(pos0, gen)) {
            start_conversation();
        }
        conv_started_this_ubatch = false;
        if (pending_gen.active) {
            commit_pending_gen(pos0);
        }
        if (gen && !in_answer) {
            // an answer starts: predict from the context's maps and the input of the prompt's last token; after a
            // text start, only the best of the prediction's swaps are made (and without one, with
            // --moe-cache-predictor-answer-cap)
            in_answer  = true;
            t_answer   = 0;
            next_pred  = predictor->every();
            prompt_end = 0;
            if (pred_restored) {
                // restore_impl() already ran predict(0, hidden_prompt) and installed the predicted set
                pred_restored = false;
                n_start++;
            } else if (have_prompt_hidden && predict(0, hidden_prompt)) {
                pred_start = true;
                full_cap   = text_started ? topup_swaps : answer_cap > 0 ? answer_cap : SIZE_MAX;
            }
            turn_seen    = false;
            text_started = false;
        } else if (!gen && in_answer) {
            end_answer();
        }

        const bool defer = defer_ubatch && gen;
        defer_ubatch = false;
        if (defer) {
            // buffer this multi-token speculative verify batch until the next ubatch's pos0 reveals n_keep
            pending_gen.active   = true;
            pending_gen.pos0     = pos0;
            pending_gen.n_tokens = n_tokens;
            pending_gen.layers.resize(layers.size());
            for (size_t il = 0; il < layers.size(); ++il) {
                layer & l = layers[il];
                if (l.ig < 0) {
                    continue;
                }
                auto & lp = pending_gen.layers[il];
                lp.n_used = l.rec.n_used;
                lp.ids.swap(l.rec.ids);
                lp.pass_tokens.swap(l.rec.pass_tokens);
                l.rec.ids.clear();
                l.rec.pass_tokens.clear();
                l.rec.n_used   = 0;
                l.rec.n_tokens = 0;
                l.rec.save_ids = false;
                std::fill(l.rec.decayed.begin(), l.rec.decayed.end(), 0.0f);
            }
            pending_gen.hidden = hidden_batch;
            if (t_answer >= next_pred && have_accepted_hidden) {
                predict(t_answer, hidden_accepted);
                while (next_pred <= t_answer) {
                    next_pred += predictor->every();
                }
            }
            return;
        }

        // the maps of the answer only count and decay over its tokens; each layer decays by the tokens it actually
        // recorded (so layers pruned on intermediate prompt ubatches are not decayed without observations)
        float dec_all[std::size(LLAMA_MOE_PRED_HALF_LIFE)];
        for (size_t k = 0; k < std::size(LLAMA_MOE_PRED_HALF_LIFE); ++k) {
            dec_all[k] = powf(0.5f, (float) n_tokens/LLAMA_MOE_PRED_HALF_LIFE[k]);
        }
        for (layer & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            const int64_t l_tok = l.rec.n_tokens;
            l.rec.n_tokens = 0;
            l.rec.save_ids = false;
            l.rec.ids.clear();
            l.rec.pass_tokens.clear();
            const size_t n_expert = l.rec.count.size();
            if (l_tok > 0) {
                float dec_l[std::size(LLAMA_MOE_PRED_HALF_LIFE)];
                const float * dec = dec_all;
                if (l_tok != n_tokens) {
                    for (size_t k = 0; k < std::size(LLAMA_MOE_PRED_HALF_LIFE); ++k) {
                        dec_l[k] = powf(0.5f, (float) l_tok/LLAMA_MOE_PRED_HALF_LIFE[k]);
                    }
                    dec = dec_l;
                }
                for (size_t k = 0; k < std::size(LLAMA_MOE_PRED_DECAYED); ++k) {
                    const P::map_kind m = LLAMA_MOE_PRED_DECAYED[k];
                    if (gen || m == P::MAP_LIVE64 || m == P::MAP_CTX512) {
                        for (size_t e = 0; e < n_expert; ++e) {
                            l.pmap[m][e] = l.pmap[m][e]*dec[k] + l.rec.decayed[k*n_expert + e];
                        }
                    }
                }
            }
            std::fill(l.rec.decayed.begin(), l.rec.decayed.end(), 0.0f);
            for (size_t e = 0; e < n_expert; ++e) {
                const float c = (float) l.rec.count[e];
                if (gen) {
                    l.pmap[P::MAP_ANSWER][e] += c;
                } else {
                    l.pmap[P::MAP_TURN][e]    += c;
                    l.pmap[P::MAP_CONTEXT][e] += c;
                }
            }
        }

        if (pos0 >= 0) {
            last_pos_end = std::max(last_pos_end, pos0 + n_tokens);
        }
        if (!gen) {
            hidden_prompt = hidden;
            have_prompt_hidden = true;
            pred_restored = false;
            if (pos0 >= 0) {
                last_prompt_end = std::max(last_prompt_end, pos0 + n_tokens);
            }
        } else {
            t_answer += n_tokens;
            if (t_answer >= next_pred) {
                predict(t_answer, hidden);
                while (next_pred <= t_answer) {
                    next_pred += predictor->every();
                }
            }
        }
    }

    // hot spare mode with a predictor: a new conversation, the counts start again
    void start_conversation() {
        for (layer & l : layers) {
            for (auto & m : l.pmap) {
                std::fill(m.begin(), m.end(), 0.0f);
            }
        }
        in_answer = false;
        have_prompt_hidden = false;
        have_accepted_hidden = false;
        pred_restored = false;
        pending_gen.active = false;
        turn_seen = false;
        text_started = false;
        last_pos_end = 0;
        last_prompt_end = 0;
        n_conv++;
    }

    // hot spare mode with a predictor: the answer ended, it is now the previous answer and part of the context, and a
    // new turn starts
    void end_answer() {
        using P = llama_moe_predictor;
        for (layer & l : layers) {
            if (l.ig < 0) {
                continue;
            }
            l.pmap[P::MAP_PREV_ANSWER] = l.pmap[P::MAP_ANSWER];
            for (size_t e = 0; e < l.pred.size(); ++e) {
                l.pmap[P::MAP_CONTEXT][e] += l.pmap[P::MAP_ANSWER][e];
            }
            for (P::map_kind k : { P::MAP_TURN, P::MAP_ANSWER, P::MAP_ANSWER32, P::MAP_ANSWER8 }) {
                std::fill(l.pmap[k].begin(), l.pmap[k].end(), 0.0f);
            }
        }
        in_answer = false;
    }

    // hot spare mode with a predictor: rank the experts by their expected selections over its first horizon (weighted
    // across horizons according to LLAMA_MOE_PREDICTOR_HORIZON, equal average by default), true if it ran
    bool predict(int64_t t, const std::vector<std::vector<float>> & hid) {
        return predict_with(*predictor, t, hid, nullptr);
    }

    bool predict_with(llama_moe_predictor & pr, int64_t t, const std::vector<std::vector<float>> & hid, const float * turn_embd) {
        const int64_t t_start_us = ggml_time_us();
        const auto & maps = pr.maps();
        const auto & pl   = pr.layers(); // the model's layer of each of the predictor's
        const size_t n_layer = pl.size();
        if (pl.empty() || (size_t) pl.back() >= layers.size()) {
            LLAMA_LOG_WARN("%s: the MoE predictor's layers aren't the model's\n", __func__);
            return false;
        }
        size_t n_expert = 0;
        for (const layer & l : layers) {
            n_expert = std::max(n_expert, l.rec.count.size());
        }
        pred_in.resize(maps.size());
        std::vector<const float *> mp(maps.size(), nullptr), hp;
        for (size_t f = 0; f < maps.size(); ++f) {
            if (maps[f] == llama_moe_predictor::MAP_PRIOR) {
                continue;
            }
            pred_in[f].assign(n_layer*n_expert, 0.0f);
            for (size_t ip = 0; ip < n_layer; ++ip) {
                const layer & l = layers[pl[ip]];
                if (l.ig >= 0) {
                    std::copy(l.pmap[maps[f]].begin(), l.pmap[maps[f]].end(), pred_in[f].begin() + ip*n_expert);
                }
            }
            mp[f] = pred_in[f].data();
        }
        for (const auto & h : hid) {
            hp.push_back(h.data());
        }
        if (!pr.predict(mp, hp, t, pred_out, turn_embd)) {
            LLAMA_LOG_WARN("%s: the MoE predictor failed\n", __func__);
            return false;
        }
        const bool use_hw = &pr == predictor.get() && horizon_weights.size() == pred_out.size();
        const float scale = (float) n_expert_used*pr.horizons()[0];
        const float eq_w  = 1.0f/(float) pred_out.size();
        for (size_t ip = 0; ip < n_layer; ++ip) {
            layer & l = layers[pl[ip]];
            if (l.ig < 0) {
                continue;
            }
            // the predictor's distribution is per physical layer; a looped layer's passes all select from it, so it
            // expects that many times the selections: the experts of all layers rank in one pool, as the scores
            // (which add up the passes) do without a predictor
            const float runs = (float) std::max<ptrdiff_t>(1, std::count(alias.begin(), alias.end(), pl[ip]));
            for (size_t e = 0; e < l.pred.size(); ++e) {
                float sum = 0.0f;
                for (size_t h = 0; h < pred_out.size(); ++h) {
                    const float w = use_hw ? horizon_weights[h] : eq_w;
                    if (w != 0.0f) {
                        sum += w*pred_out[h][ip*n_expert + e];
                    }
                }
                l.pred[e] = runs*scale*sum;
            }
        }
        pred_valid = true;
        n_pred++;
        t_pred_us += ggml_time_us() - t_start_us;
        double h2 = 0.0;
        for (const auto & h : hid) {
            for (float x : h) {
                h2 += (double) x*x;
            }
        }
        LLAMA_LOG_DEBUG("%s: t = %lld, |hidden| = %.2f, %.2f ms\n", __func__, (long long) t, sqrt(h2), (ggml_time_us() - t_start_us)/1000.0);
        return true;
    }

    // hot spare mode with a predictor, after a release: the resident set becomes the experts with the most expected
    // selections, the ones already in it keep their slots
    void set_predicted_experts() {
        for (group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            const int32_t n_expert = g.ref[0]->ne[2];
            std::vector<std::pair<float, int32_t>> all;
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < n_expert; ++e) {
                    all.emplace_back(layers[il].pred[e], il*n_expert + e);
                }
            }
            const int32_t n_res = res_slots(g);
            const size_t n = std::min<size_t>(n_res - g.lent.size(), all.size());
            std::nth_element(all.begin(), all.begin() + n, all.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            std::unordered_map<int32_t, bool> want; // key -> already in a slot
            for (size_t i = 0; i < n; ++i) {
                want[all[i].second] = false;
            }
            for (int32_t s = 0; s < n_res; ++s) {
                int32_t & key = g.key_of_slot[s];
                auto it = key >= 0 ? want.find(key) : want.end();
                if (it != want.end()) {
                    it->second = true;
                } else {
                    key = -1;
                }
            }
            auto it = want.begin();
            g.n_resident = 0;
            for (int32_t s = 0; s < n_res; ++s) {
                int32_t & key = g.key_of_slot[s];
                while (key < 0 && !lent_slot(g, s) && it != want.end()) {
                    if (!it->second) {
                        key = it->first;
                    }
                    ++it;
                }
                g.n_resident += key >= 0;
            }
        }
    }

    // hot spare mode: count the next generated tokens apart, for one rebalance from their scores
    void start_refill() {
        refill_left = refill_tokens;
        full_bg     = false;
        for (layer & l : layers) {
            if (l.ig >= 0) {
                std::fill(l.score_gen.begin(), l.score_gen.end(), 0.0f);
            }
        }
    }

    bool get_hot_spare_maps(int32_t il, int64_t n_tokens, llama_moe_cache_hot_spare_maps & maps) const {
        if (mode != LLAMA_MOE_CACHE_MODE_HOT_SPARE || il < 0 || il >= (int32_t) layers.size() || layers[alias[il]].miss_map == nullptr) {
            return false;
        }
        // large batches use most experts of a layer, they keep running all host experts with the scheduler's offload
        // with resize, the cache has no device memory while large batches run
        if (n_tokens == 0 || n_tokens > hot_batch || released) {
            return false;
        }
        const layer & l = layers[alias[il]];
        maps = { l.miss_map, l.slot_dev, l.hit_dev };
        if (n_tokens > max_batch && l.jit_slot != nullptr && groups[l.ig].n_jit > 0) {
            // the jit maps are filled when the layer's run copies them, and the scheduler copies a host map once per graph:
            // the later passes of a looped layer take the scheduler's offload, as large batches do without the jit
            if (alias[il] != il) {
                return false;
            }
            maps = { l.jit_miss, l.jit_slot, l.jit_hit };
        }
        return true;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        // the background uploads read the staging memory until they are done
        join_installer();
        finish_submits();
        for (device & d : devices) {
            if (d.upload_bg != nullptr) {
                d.upload_bg_done(d.backend, std::max(d.half_ticket[0], d.half_ticket[1]), true);
            }
        }
        for (group & g : groups) {
            download(g);
        }
        log_stats();
        verify_resident("at exit");
        if (trace != nullptr) {
            fclose(trace);
        }
        if (!save_path.empty()) {
            save_hot_spare(save_path);
        }
    }

    // LLAMA_MOE_CACHE_VERIFY=1: read every resident slot back and compare it with the host expert (a diagnostic: slow,
    // and only once every upload is done), at exit and before each release
    void verify_resident(const char * when) {
        static const bool on = getenv("LLAMA_MOE_CACHE_VERIFY") && atoi(getenv("LLAMA_MOE_CACHE_VERIFY")) != 0;
        if (!on || mode != LLAMA_MOE_CACHE_MODE_HOT_SPARE || released) {
            return;
        }
        for (device & d : devices) {
            if (d.upload_bg != nullptr) {
                d.upload_bg_done(d.backend, std::max(d.half_ticket[0], d.half_ticket[1]), true);
            }
            if (d.backend != nullptr) {
                ggml_backend_synchronize(d.backend);
            }
        }
        size_t n_checked = 0, n_bad = 0, n_pending = 0;
        std::vector<uint8_t> back;
        for (group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
            for (int32_t sl = 0; sl < res_slots(g); ++sl) {
                const int32_t key = g.key_of_slot[sl];
                if (key < 0 || lent_slot(g, sl)) {
                    continue;
                }
                layer & l = layers[key / n_expert];
                const int32_t e = key % n_expert;
                if (g.slot_pending[sl] || l.slot_of[e] != sl) {
                    n_pending++;
                    continue;
                }
                bool bad = false;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const size_t sz = l.experts[ip]->nb[2];
                    back.resize(sz);
                    ggml_backend_tensor_get(g.banks[ip], back.data(), (size_t) sl*sz, sz);
                    bad = bad || memcmp(back.data(), (const uint8_t *) l.experts[ip]->data + (size_t) e*sz, sz) != 0;
                }
                n_checked++;
                if (bad && n_bad++ < 8) {
                    LLAMA_LOG_WARN("%s: layer %d expert %d in slot %d differs from the host expert\n", __func__, key / n_expert, e, sl);
                }
            }
        }
        offload_st.verify_checked += n_checked;
        offload_st.verify_bad     += n_bad;
        // straight to stderr: at exit the log's worker thread may not print it
        fprintf(stderr, "llama_moe_cache: LLAMA_MOE_CACHE_VERIFY %s: %zu resident experts read back, %zu differ (%zu still uploading)\n",
            when, n_checked, n_bad, n_pending);
        fflush(stderr);
    }

    // hot spare mode: write the resident experts, then the other experts with a score, best first, in the format of --moe-cache-hot
    void save_hot_spare(const std::string & path) const {
        std::vector<std::tuple<bool, float, int32_t, int32_t>> experts; // resident, score, il, expert
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.ig < 0) {
                continue;
            }
            for (size_t e = 0; e < l.slot_of.size(); ++e) {
                if (l.slot_of[e] >= 0 || l.score[e] > 0.0f) {
                    experts.emplace_back(l.slot_of[e] >= 0, l.score[e], (int32_t) il, (int32_t) e);
                }
            }
        }
        std::sort(experts.begin(), experts.end(), [](const auto & a, const auto & b) {
            return std::get<0>(a) != std::get<0>(b) ? std::get<0>(a) : std::get<1>(a) > std::get<1>(b);
        });
        std::ofstream f(path);
        if (!f) {
            LLAMA_LOG_WARN("%s: failed to write the MoE cache hot file %s\n", __func__, path.c_str());
            return;
        }
        f << "# MoE cache hot spare: resident experts, then the other experts with a score, best first, \"layer expert\" per line\n";
        for (const auto & [resident, score, il, e] : experts) {
            f << il << " " << e << "\n";
        }
        LLAMA_LOG_INFO("%s: wrote %zu experts to %s\n", __func__, experts.size(), path.c_str());
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids) const {
        ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), 4, 1, 1, args, 7, nullptr, 1, const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
        ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
    // the result is assign, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const {
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, &cached, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        return res;
    }

    // true if the device of group g computes the lookup and reads the host experts of all its layers
    bool supports_in_graph(const group & g) const {
        size_t n_tensors = 4;
        for (int32_t il : g.layers) {
            n_tensors += layers[il].experts.size();
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }
        ggml_backend_t backend = devices[g.id].backend;

        // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft_host == nullptr) {
            return false;
        }

        ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
        ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
        if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
            return false;
        }
        for (int32_t il : g.layers) {
            for (ggml_tensor * w : layers[il].experts) {
                if (ggml_backend_buffer_get_type(w->buffer) != buft_host ||
                        !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, bindings.at(w).cached, assign))) {
                    return false;
                }
            }
        }
        return true;
    }

    // copy the state of the cache of group g from the host to the device, if the host changed it
    void upload(group & g) {
        if (g.dev.host_newer) {
            ggml_backend_synchronize(devices[g.id].backend);

            const moe_cache_lru & lru = g.lru;

            std::vector<int32_t> map(ggml_nelements(g.dev.map), -1);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t s = lru.slot_map[il][e];
                    map[lru.make_key(il, e)] = s < g.n_slots ? s : -1;
                }
            }

            // in the order of the lru tensor, its log is empty
            std::vector<int32_t> lists(ggml_nelements(g.dev.lru), 0);
            int32_t * p = lists.data();
            p = std::copy(lru.key_of.begin(),  lru.key_of.end(),  p);
            p = std::copy(lru.prev.begin(),    lru.prev.end(),    p);
            p = std::copy(lru.next.begin(),    lru.next.end(),    p);
            p = std::copy(lru.list_of.begin(), lru.list_of.end(), p);
            p = std::copy(std::begin(lru.head), std::end(lru.head), p);
            p = std::copy(std::begin(lru.tail), std::end(lru.tail), p);
            *p = lru.n_filled;

            ggml_backend_tensor_set(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
            ggml_backend_tensor_set(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
            ggml_backend_tensor_set(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
            ggml_backend_tensor_set(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
            ggml_backend_tensor_set(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));

            g.dev.host_newer = false;
        }
        g.dev.dev_newer = true;
    }

    // copy the state of the cache of group g from the device to the host, if the device changed it
    void download(group & g) {
        if (!g.dev.dev_newer) {
            return;
        }
        ggml_backend_synchronize(devices[g.id].backend);

        moe_cache_lru & lru = g.lru;

        std::vector<int32_t> map(ggml_nelements(g.dev.map));
        std::vector<int32_t> lists(ggml_nelements(g.dev.lru));
        int64_t counts[2];
        ggml_backend_tensor_get(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
        ggml_backend_tensor_get(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
        ggml_backend_tensor_get(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
        ggml_backend_tensor_get(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
        ggml_backend_tensor_get(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
        ggml_backend_tensor_get(g.dev.clock,    counts,              lru.clock.size()*sizeof(int64_t), sizeof(counts));

        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = map[lru.make_key(il, e)];
                lru.slot_map[il][e] = s >= 0 ? s : lru.empty;
            }
        }
        const int32_t * p = lists.data();
        for (std::vector<int32_t> * v : { &lru.key_of, &lru.prev, &lru.next }) {
            std::copy(p, p + g.n_slots, v->begin());
            p += g.n_slots;
        }
        for (int32_t i = 0; i < g.n_slots; ++i) {
            lru.list_of[i] = (int8_t) *p++;
        }
        for (int32_t * v : { lru.head, lru.tail }) {
            std::copy(p, p + moe_cache_lru::n_class, v);
            p += moe_cache_lru::n_class;
        }
        lru.n_filled = *p;

        // the lookups within the graph are of small ubatches
        size_t expert_bytes = 0;
        for (const ggml_tensor * t : g.ref) {
            expert_bytes += t->nb[2];
        }
        stats_small.hits   += counts[0] - g.dev.counts[0];
        stats_small.misses += counts[1] - g.dev.counts[1];
        stats_small.bytes  += (counts[1] - g.dev.counts[1])*expert_bytes;
        g.dev.counts[0] = counts[0];
        g.dev.counts[1] = counts[1];
        g.dev.dev_newer = false;
    }

    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph) {}

        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            if (in_graph) {
                cache->upload(cache->groups[ig]);
            } else {
                cache->download(cache->groups[ig]);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= grp.n_slots;
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (mode == LLAMA_MOE_CACHE_MODE_HOT_SPARE || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (mode == LLAMA_MOE_CACHE_MODE_HOT_SPARE || it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }
        // a graph that looks up this group on the device: the host does not know the cache
        if (g.dev.dev_newer) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    // the get_rows of graph that reads dst, the copy of a map, and the selected experts it looks up, which an earlier split computed
    static const ggml_tensor * map_lookup_ids(const ggml_tensor * dst, ggml_cgraph * graph, int32_t il) {
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the scheduler starts a new split at the lookup because it reads a host weight, but only if the split already has inputs
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));
        return sel;
    }

    // --moe-cache-jit: the copy of a device map of a large ubatch, when the layer's cache branch starts
    // the first of its two maps reads the selected experts, uploads the non-resident ones that at least jit_min tokens
    // select to the slots after n_slots, and fills the maps: the CPU branch skips those experts, the cache branch runs them
    void jit_copy(ggml_backend_t backend, int32_t il, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        layer & l = layers[il];
        group & g = groups[l.ig];
        device & d = devices[g.id];
        GGML_ASSERT(backend == d.backend);

        // each run of the layer copies both maps, the first one of the run fills them (the layers share the slots, so a layer
        // never reuses its uploads); a run starts with a new ubatch, or after two copies if a ubatch computes another graph
        const bool plan = l.jit_ubatch != n_ubatch || l.jit_copies >= 2;
        if (plan) {
            if (l.jit_ubatch >= 0) {
                jit_st.copies[std::min(l.jit_copies, 3)]++;
            }
            l.jit_ubatch = n_ubatch;
            l.jit_copies = 0;
        }
        l.jit_copies++;
        // the old rule, a toggle per copy, for the check
        l.jit_toggle = !l.jit_toggle;
        jit_st.toggle_off += l.jit_toggle != plan;
        if (plan) {
            const int64_t t_start_us = ggml_time_us();
            const int32_t n_expert = (int32_t) l.slot_of.size();

            // the wait also covers the previous layer's uploads and cache branch, so its slots and staging memory are free
            // (its cache branch waited for its background uploads); the check frees the backend's finished batches
            const ggml_tensor * sel = map_lookup_ids(dst, graph, il);
            ids.resize(ggml_nelements(sel));
            ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
            ggml_backend_synchronize(backend);
            if (d.jit_ticket > 0) {
                d.upload_bg_done(backend, d.jit_ticket, false);
            }
            const int64_t t_sync_us = ggml_time_us();

            const int32_t * miss = (const int32_t *) l.miss_map->data;
            jit_count.assign(n_expert, 0);
            for (int32_t e : ids) {
                if (e >= 0 && e < n_expert && (jit_resident ? miss[e] < 0 : miss[e] >= 0)) {
                    jit_count[e]++;
                }
            }
            jit_pick.clear();
            for (int32_t e = 0; e < n_expert; ++e) {
                if (jit_count[e] >= jit_min) {
                    jit_pick.push_back(e);
                }
            }
            // a small ubatch saves less CPU time per upload than a large one, so it may upload fewer (fn-split: 128 slots
            // made prompts of 700-2300 tokens faster than 64, and prompts of 150-350 tokens slower)
            int32_t cap = g.n_jit;
            if (jit_tokens_per_slot > 0) {
                const int32_t n_tok = (int32_t) (ids.size()/std::max<int32_t>(1, n_expert_used));
                cap = std::min(g.n_jit, std::max(64, n_tok/jit_tokens_per_slot));
            }
            if (jit_share) {
                // the slots lent for this batch (none: the batch wasn't prepared, so no slot is free)
                cap = std::min<int32_t>(cap, (int32_t) g.lent.size());
            }
            if ((int32_t) jit_pick.size() > cap) {
                // the slots go to the experts with the most tokens
                std::nth_element(jit_pick.begin(), jit_pick.begin() + cap, jit_pick.end(),
                    [&](int32_t a, int32_t b) { return jit_count[a] != jit_count[b] ? jit_count[a] > jit_count[b] : a < b; });
                jit_st.capped += jit_pick.size() - cap;
                jit_pick.resize(cap);
            }
            // in expert order, so a bank gets one upload
            std::sort(jit_pick.begin(), jit_pick.end());

            const size_t n_map = l.slot_of.size()*sizeof(int32_t);
            memcpy(l.jit_miss->data, l.miss_map->data, n_map);
            memcpy(l.jit_slot->data, l.slot_host, n_map);
            memcpy(l.jit_hit->data,  l.hit_host,  n_map);
            int32_t * jmiss = (int32_t *) l.jit_miss->data;
            int32_t * jslot = (int32_t *) l.jit_slot->data;
            int32_t * jhit  = (int32_t *) l.jit_hit->data;

            const int64_t t_copy_start_us = ggml_time_us();
            if (!jit_pick.empty()) {
                const size_t n = jit_pick.size();
                uint8_t * staging = d.jit_staging;
                jit_jobs.clear();
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t expert_size = w->nb[2];
                    for (size_t j = 0; j < n; ++j) {
                        jit_jobs.push_back({ staging + j*expert_size, (const uint8_t *) w->data + jit_pick[j]*expert_size, expert_size });
                    }
                    staging += n*expert_size;
                }
                jit_worker->post(jit_jobs);
                jit_worker->wait();

                // in the background if the backend can make only the next graph, the cache branch, wait for them: the
                // reads of the CPU branch's inputs before it do not, so the CPU experts start while they run
                // (LLAMA_MOE_CACHE_JIT_BG=0: on the transfer queue of the compute, which every synchronization waits for)
                static const bool jit_bg_env = !getenv("LLAMA_MOE_CACHE_JIT_BG") || atoi(getenv("LLAMA_MOE_CACHE_JIT_BG")) != 0;
                bool bg = jit_bg_env && d.upload_bg != nullptr && d.upload_bg_require != nullptr;
                // deferred hot-spare uploads share ctx->bg_ctx; wait for their copy_worker staging copies and submit
                // them before JIT records and submits on the same background command buffer
                if (bg && d.bg_recorded) {
                    submit_bg(d);
                }
                staging = d.jit_staging;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const size_t expert_size = l.experts[ip]->nb[2];
                    if (jit_share) {
                        // one upload per lent slot, wherever it is
                        for (size_t j = 0; j < n; ++j) {
                            const size_t off = (size_t) g.lent[j]*expert_size;
                            if (bg && !d.upload_bg(backend, g.banks[ip], staging + j*expert_size, off, expert_size)) {
                                GGML_ASSERT(ip == 0 && j == 0 && "background upload failed after the first jit expert");
                                bg = false;
                            }
                            if (!bg) {
                                ggml_backend_tensor_set_async(backend, g.banks[ip], staging + j*expert_size, off, expert_size);
                            }
                        }
                    } else {
                        if (bg && !d.upload_bg(backend, g.banks[ip], staging, (size_t) g.n_slots*expert_size, n*expert_size)) {
                            GGML_ASSERT(ip == 0 && "background upload failed after the first tensor of the jit experts");
                            bg = false;
                        }
                        if (!bg) {
                            ggml_backend_tensor_set_async(backend, g.banks[ip], staging, (size_t) g.n_slots*expert_size, n*expert_size);
                        }
                    }
                    staging += n*expert_size;
                    jit_st.bytes += n*expert_size;
                }
                if (bg) {
                    d.jit_ticket = d.upload_bg_submit(backend);
                    d.upload_bg_require(backend, d.jit_ticket);
                    jit_st.bg++;
                }
                if (jit_sync || jit_check) {
                    ggml_backend_synchronize(backend);
                    if (bg) {
                        d.upload_bg_done(backend, d.jit_ticket, true);
                    }
                }
                for (size_t j = 0; j < n; ++j) {
                    const int32_t e = jit_pick[j];
                    jmiss[e] = -1;
                    jslot[e] = jit_share ? g.lent[j] : g.n_slots + (int32_t) j;
                    jhit[e]  = e;
                    jit_st.moved += jit_count[e];
                }
                jit_st.uploaded += n;

                if (jit_check) {
                    std::vector<uint8_t> back;
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        const ggml_tensor * w = l.experts[ip];
                        const size_t expert_size = w->nb[2];
                        back.resize(n*expert_size);
                        if (jit_share) {
                            for (size_t j = 0; j < n; ++j) {
                                ggml_backend_tensor_get(g.banks[ip], back.data() + j*expert_size, (size_t) g.lent[j]*expert_size, expert_size);
                            }
                        } else {
                            ggml_backend_tensor_get(g.banks[ip], back.data(), (size_t) g.n_slots*expert_size, n*expert_size);
                        }
                        for (size_t j = 0; j < n; ++j) {
                            jit_st.checked++;
                            if (memcmp(back.data() + j*expert_size, (const uint8_t *) w->data + jit_pick[j]*expert_size, expert_size) != 0) {
                                if (jit_st.bad_data++ < 8) {
                                    LLAMA_LOG_WARN("%s: layer %d, expert %d, %s: slot %d differs from the host expert\n",
                                        __func__, il, jit_pick[j], ggml_get_name(w), jit_share ? g.lent[j] : g.n_slots + (int32_t) j);
                                }
                            }
                        }
                    }
                }
            }

            if (jit_check) {
                for (int32_t e = 0; e < n_expert; ++e) {
                    const bool cpu = jmiss[e] >= 0;
                    const bool dev = jhit[e] >= 0;
                    const bool ok = cpu != dev && (jmiss[e] < 0 || jmiss[e] == e) && (!dev || (jhit[e] == e && jslot[e] >= 0 && jslot[e] < g.n_slots + g.n_jit)) &&
                        (dev || jslot[e] < 0);
                    if (!ok && jit_st.bad_maps++ < 8) {
                        LLAMA_LOG_WARN("%s: layer %d, expert %d: miss %d, slot %d, hit %d (resident slot %d)\n",
                            __func__, il, e, jmiss[e], jslot[e], jhit[e], l.slot_of[e]);
                    }
                }
            }
            jit_st.layers++;
            const int64_t t_end_us = ggml_time_us();
            jit_st.t_us      += t_end_us - t_start_us;
            jit_st.t_sync_us += t_sync_us - t_start_us;
            jit_st.t_copy_us += t_end_us - t_copy_start_us;
        }

        // the pinned copy is read when the device runs the write, it changes at the layer's next run, a ubatch later
        const void * data = src->data;
        if (l.jit_dev_maps != nullptr) {
            int32_t * p = (int32_t *) ((uint8_t *) l.jit_dev_maps + (src == l.jit_slot ? 0 : GGML_PAD(ggml_nbytes(l.jit_slot), 64)));
            memcpy(p, src->data, ggml_nbytes(src));
            data = p;
        }
        ggml_backend_tensor_set_async(backend, dst, data, 0, ggml_nbytes(src));
    }

    // LLAMA_OFFLOAD_FAST: the device of backend if it can take the scheduler's expert copies through its staging memory
    device * offload_device(ggml_backend_t backend) {
        static const bool enabled = getenv("LLAMA_OFFLOAD_FAST") && atoi(getenv("LLAMA_OFFLOAD_FAST")) != 0;
        if (!enabled || mode != LLAMA_MOE_CACHE_MODE_HOT_SPARE) {
            return nullptr;
        }
        for (device & d : devices) {
            if (d.backend == backend && d.pinned && d.upload_bg != nullptr && d.upload_bg_require != nullptr && d.staging_size > 0) {
                return &d;
            }
        }
        return nullptr;
    }

    // the scheduler's copy of host experts (a large batch, the layer's experts run from that copy): through the staging
    // halves like the cache's own background uploads, so the copies to pinned memory run on the copy threads while the
    // other half uploads, instead of the backend's synchronous copy from memory that isn't pinned
    bool offload_copy(ggml_backend_t backend, ggml_tensor * dst, const uint8_t * src, size_t offset, size_t size, bool drain) {
        device * dp = offload_device(backend);
        if (dp == nullptr) {
            return false;
        }
        device & d = *dp;
        if (offload_st.uploads == 0 && getenv("LLAMA_MOE_CACHE_VERIFY")) {
            fprintf(stderr, "llama_moe_cache: LLAMA_OFFLOAD_FAST: the first offload copy, %s, %zu bytes at %zu\n", ggml_get_name(dst), size, offset);
            fflush(stderr);
        }
        join_installer();
        // flush any deferred hot-spare copies on this device before offload_fast uses d.staging / ctx->bg_ctx
        if (d.submit_waiting) {
            submit_bg(d);
        }
        // the uploads run on the transfer queue and wait for nothing the backend computes, while dst is the scheduler's
        // copy in the compute buffer, whose memory the graph's earlier tensors (the previous splits, still running) may
        // share: drain the backend first, as the backend's own copy from memory that isn't pinned does (without this
        // the copies overwrote tensors in use, and a greedy answer after a released prompt changed: fn-drift-ctx)
        if (drain) {
            ggml_backend_synchronize(backend);
        }
        // experts in the device's pinned host memory (-ot ...=Vulkan_Host) upload from where they are: no staging
        if (d.upload_bg && d.upload_bg(backend, dst, src, offset, size)) {
            d.bg_recorded = true;
            if (offload_check) {
                offload_parts.push_back({ dst, src, offset, size });
            }
            offload_st.bytes += size;
            offload_st.uploads++;
            offload_st.direct++;
            return true;
        }
        const size_t half_size = d.staging_size/2;
        static const size_t job_size = 16*1024*1024; // the copy threads take the copies in pieces of this size
        bool first = true;
        while (size > 0) {
            const size_t n = std::min(size, half_size);
            if (d.staging_used + n > half_size) {
                // a full half is submitted, the other half is reused once its uploads are done
                const int64_t t0_us = ggml_time_us();
                submit_bg(d);
                d.half ^= 1;
                d.upload_bg_done(d.backend, d.half_ticket[d.half], true);
                d.staging_used = 0;
                offload_st.t_wait_us += ggml_time_us() - t0_us;
            }
            uint8_t * stg = d.staging + d.half*half_size + d.staging_used;
            if (!d.upload_bg(backend, dst, stg, offset, n)) {
                GGML_ASSERT(first && "background upload failed after the first part of an offload copy");
                return false;
            }
            first = false;
            // the worker starts with the cache's first upload, which a released first prompt comes before: without it
            // the jobs were never run, and the uploads read staging memory nothing had written
            if (get_worker() != nullptr) {
                for (size_t k = 0; k < n; k += job_size) {
                    d.jobs.push_back({ stg + k, src + k, std::min(job_size, n - k) });
                }
            } else {
                copy_to_staging(stg, src, n);
            }
            d.staging_used += GGML_PAD(n, 64);
            d.bg_recorded = true;
            if (offload_check) {
                offload_parts.push_back({ dst, src, offset, n });
            }
            offload_st.bytes += n;
            offload_st.uploads++;
            src += n; offset += n; size -= n;
        }
        return true;
    }

    void offload_finish(ggml_backend_t backend) {
        device * dp = offload_device(backend);
        if (dp == nullptr || !dp->bg_recorded) {
            return;
        }
        device & d = *dp;
        const int64_t t0_us = ggml_time_us();
        submit_bg(d);
        offload_st.t_copy_us += ggml_time_us() - t0_us;
        d.upload_bg_require(backend, d.half_ticket[d.half]);
        offload_st.finishes++;
        if (offload_check) {
            // LLAMA_OFFLOAD_FAST_CHECK=1: wait for the uploads and read every part back
            d.upload_bg_done(d.backend, d.half_ticket[d.half], true);
            std::vector<uint8_t> back;
            for (const offload_part & p : offload_parts) {
                back.resize(p.n);
                ggml_backend_tensor_get(p.dst, back.data(), p.offset, p.n);
                offload_st.checked++;
                if (memcmp(back.data(), p.src, p.n) != 0 && offload_st.bad++ < 8) {
                    LLAMA_LOG_WARN("%s: %s: %zu bytes at %zu differ from the host experts\n", __func__, ggml_get_name(p.dst), p.n, p.offset);
                }
            }
            offload_parts.clear();
        }
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        if (const auto it_jit = jit_of.find(src); it_jit != jit_of.end()) {
            jit_copy(backend, it_jit->second, src, dst, graph);
            return true;
        }
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool use_reader    = reader && !pins.has(w);
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                if (use_reader) {
                    uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                } else {
                    ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                }
                bytes += n*expert_size;
                i += n;
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    void log_stats() const {
        if (offload_st.uploads > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: LLAMA_OFFLOAD_FAST: %.2f GiB of host experts in %zu uploads for %zu tensors; %.2f s waiting for a half's "
                "uploads, %.2f s copying at the end of a tensor\n", offload_st.bytes/1073741824.0, offload_st.uploads, offload_st.finishes,
                offload_st.t_wait_us/1e6, offload_st.t_copy_us/1e6);
            if (n_direct_uploads > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: %zu expert uploads of the cache straight from pinned host experts\n", n_direct_uploads);
            }
            if (offload_st.direct > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: LLAMA_OFFLOAD_FAST: %zu of the uploads straight from pinned host experts\n", offload_st.direct);
            }
            if (offload_check) {
                LLAMA_LOG_INFO("llama_moe_cache: LLAMA_OFFLOAD_FAST_CHECK: %zu parts read back, %zu differ\n", offload_st.checked, offload_st.bad);
            }
        }
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);

        // large ubatches run on the hot spare only with --moe-cache-resize (they do not swap), else only their swaps count
        auto log_spare = [](const char * name, const spare_stats & st, bool hits) {
            if (st.tokens == 0) {
                return;
            }
            const size_t n = st.hits + st.misses;
            LLAMA_LOG_INFO("llama_moe_cache: hot spare, %s: %zu tokens,%s %zu swaps, uploaded = %.2f MiB (%.2f MiB/token), update = %.3f ms/token (sync %.3f, copy %.3f, waiting for the copy worker %.3f)\n",
                name, st.tokens, hits ? format(" hit rate = %.2f%%,", n > 0 ? 100.0*st.hits/n : 0.0).c_str() : "",
                st.swaps, st.bytes/1024.0/1024.0, st.bytes/1024.0/1024.0/st.tokens, st.t_us/1000.0/st.tokens,
                st.t_sync_us/1000.0/st.tokens, st.t_copy_us/1000.0/st.tokens, st.t_wait_us/1000.0/st.tokens);
            LLAMA_LOG_INFO("llama_moe_cache: hot spare, %s: per token, waiting for the copies %.3f ms in a refresh that filled a staging half "
                "and %.3f at the next update, for a half's uploads %.3f; %zu full rebalances, %.1f ms each%s\n",
                name, st.t_wait_half_us/1000.0/st.tokens, st.t_wait_next_us/1000.0/st.tokens, st.t_dma_us/1000.0/st.tokens,
                st.n_full, st.n_full > 0 ? st.t_full_us/1000.0/st.n_full : 0.0,
                st.full_bg_tokens > 0 ? format(" (in the background, over %.1f tokens each)", (double) st.full_bg_tokens/st.n_full).c_str() : "");
        };
        log_spare("ubatch <= 32", spare_small, true);
        log_spare("ubatch  > 32", spare_large, resize);
        if (jit_st.layers > 0) {
            // the uploaded experts count as misses above
            LLAMA_LOG_INFO("llama_moe_cache: hot spare, ubatch  > 32: --moe-cache-jit %d uploaded %zu experts in %zu layer runs (%.1f a run, %zu over the slots), "
                "%.2f%% of the selections of the misses, %.2f MiB; %.3f ms a run (waiting for the selected experts %.3f, staging copies and uploads %.3f)\n",
                jit_min, jit_st.uploaded, jit_st.layers, (double) jit_st.uploaded/jit_st.layers, jit_st.capped,
                spare_large.misses > 0 ? 100.0*jit_st.moved/spare_large.misses : 0.0, jit_st.bytes/1024.0/1024.0,
                jit_st.t_us/1000.0/jit_st.layers, jit_st.t_sync_us/1000.0/jit_st.layers, jit_st.t_copy_us/1000.0/jit_st.layers);
            if (jit_check) {
                LLAMA_LOG_INFO("llama_moe_cache: hot spare, ubatch  > 32: --moe-cache-jit check%s: %zu uploads read back, %zu differ; %zu bad map entries\n",
                    jit_resident ? " (resident experts moved)" : "", jit_st.checked, jit_st.bad_data, jit_st.bad_maps);
            }
            LLAMA_LOG_INFO("llama_moe_cache: hot spare, ubatch  > 32: --moe-cache-jit layer runs by their map copies: 1: %zu, 2: %zu, 3+: %zu; "
                "the old toggle paired %zu copies wrongly; %zu runs uploaded in the background%s\n", jit_st.copies[1], jit_st.copies[2], jit_st.copies[3],
                jit_st.toggle_off, jit_st.bg, std::any_of(layers.begin(), layers.end(), [](const layer & l) { return l.jit_dev_maps != nullptr; }) ? ", maps from pinned memory" : "");
            if (jit_share) {
                LLAMA_LOG_INFO("llama_moe_cache: hot spare, ubatch  > 32: --moe-cache-jit slots shared with the resident set: lent %zu times, "
                    "%.3f ms each, %.1f slots a group each\n", n_lends, n_lends > 0 ? t_lend_us/1000.0/n_lends : 0.0,
                    n_lends > 0 ? (double) lent_slots/n_lends/std::max<size_t>(1, std::count_if(groups.begin(), groups.end(), [](const group & g) { return g.n_share > 0; })) : 0.0);
            }
        }
        if (resize) {
            LLAMA_LOG_INFO("llama_moe_cache: hot spare, resize: released for large batches %zu times, %.2f MiB uploaded again, "
                "%.1f ms per restore (waiting for the copies %.1f, for a half's uploads %.1f, allocating the banks %.1f, "
                "synchronizing %.1f, the rest %.1f)\n",
                n_restores, restore_bytes/1024.0/1024.0, n_restores > 0 ? spare_restore.t_us/1000.0/n_restores : 0.0,
                n_restores > 0 ? spare_restore.t_wait_us/1000.0/n_restores : 0.0, n_restores > 0 ? spare_restore.t_dma_us/1000.0/n_restores : 0.0,
                n_restores > 0 ? spare_restore.t_alloc_us/1000.0/n_restores : 0.0, n_restores > 0 ? spare_restore.t_sync_us/1000.0/n_restores : 0.0,
                n_restores > 0 ? (spare_restore.t_us - spare_restore.t_wait_us - spare_restore.t_dma_us - spare_restore.t_alloc_us
                    - spare_restore.t_sync_us)/1000.0/n_restores : 0.0);
        }
        if (predictor) {
            if (n_start_skipped > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: hot spare, predictor: %lld prompt starts skipped (their later batches release the cache)\n", (long long) n_start_skipped);
            }
            LLAMA_LOG_INFO("llama_moe_cache: hot spare, predictor: %zu predictions, %.2f ms each%s\n",
                n_pred, n_pred > 0 ? t_pred_us/1000.0/n_pred : 0.0,
                answer_cap > 0 ? format(" (an answer's start without a text start: at most %zu swaps)", answer_cap).c_str() : "");
            if (n_start > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: hot spare, predictor: %zu answers' starts, %.0f swaps asked for and %.0f made at each%s\n",
                    n_start, (double) n_start_all/n_start, (double) n_start_made/n_start,
                    answer_gain > 0.0f ? format(" (the ones that bring at least %g more selections)", (double) answer_gain).c_str() : "");
            }
        }
        if (predictor_start) {
            LLAMA_LOG_INFO("llama_moe_cache: hot spare, text starts: %zu, %.0f swaps each, %.2f ms each on the generation thread "
                "(the top-up after one: at most %zu swaps)\n", n_text, n_text > 0 ? (double) text_swaps/n_text : 0.0,
                n_text > 0 ? t_text_us/1000.0/n_text : 0.0, topup_swaps);
        }
        if (worker) {
            const uint64_t bytes = worker->bytes;
            const int64_t  t_us  = worker->t_us;
            LLAMA_LOG_INFO("llama_moe_cache: hot spare, copy worker: %zu threads%s, %.2f GiB copied in %.1f s of thread time, %.2f GB/s per thread\n",
                worker->threads.size(), llama_moe_cache_copy_nt_enabled() ? " (non-temporal stores)" : "", bytes/1024.0/1024.0/1024.0, t_us/1e6, t_us > 0 ? bytes/1e3/t_us : 0.0);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, const llama_moe_cache_params & params) :
    pimpl(new impl(model, no_alloc, backends, bufts, params)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

ggml_backend_t llama_moe_cache::layer_backend(int32_t il) const {
    return pimpl->layer_backend(il);
}

bool llama_moe_cache::get_hot_spare_maps(int32_t il, int64_t n_tokens, llama_moe_cache_hot_spare_maps & maps) const {
    return pimpl->get_hot_spare_maps(il, n_tokens, maps);
}

ggml_tensor * llama_moe_cache::record(ggml_context * ctx, int32_t il, ggml_tensor * ids) const {
    return pimpl->record(ctx, il, ids);
}

bool llama_moe_cache::records(int32_t il) const {
    return pimpl->records(il);
}

void llama_moe_cache::record_host(int32_t il, const int32_t * ids, int64_t n_used, int64_t n_tokens) {
    pimpl->record_host(il, ids, n_used, n_tokens);
}

int64_t llama_moe_cache::max_hot_spare_batch() {
    return impl::max_batch;
}

// the largest hot spare ubatch of a context with resize, for the contexts without the cache that share its device memory
static std::atomic<int64_t> g_resize_batch{0};

void llama_moe_cache::set_hot_spare_batch(int64_t n) {
    pimpl->hot_batch = std::max(n, impl::max_batch);
    if (pimpl->resize) {
        g_resize_batch = pimpl->hot_batch;
    }
}

int64_t llama_moe_cache::resize_batch() {
    return g_resize_batch;
}

void llama_moe_cache::set_resize_batch(int64_t n) {
    g_resize_batch = n;
}

void llama_moe_cache::limit_resize_batch(int64_t n) {
    int64_t cur = g_resize_batch;
    while (n < cur && !g_resize_batch.compare_exchange_weak(cur, n)) {
    }
}

bool llama_moe_cache::resizes() const {
    return pimpl->resize;
}

void llama_moe_cache::release() {
    pimpl->release();
}

void llama_moe_cache::restore() {
    pimpl->restore();
}

void llama_moe_cache::prepare_batch(int64_t n_tokens) {
    pimpl->prepare_batch(n_tokens);
}

void llama_moe_cache::update(int64_t n_tokens, int64_t pos0, int gen) {
    pimpl->update(n_tokens, pos0, gen);
}

void llama_moe_cache::set_prompt_end(llama_pos end) {
    pimpl->prompt_end = end;
}

void llama_moe_cache::before_ubatch(const llama_token * tokens, int64_t n_tokens, int64_t pos0, int gen, bool contiguous) {
    pimpl->before_ubatch(tokens, n_tokens, pos0, gen, contiguous);
}

const std::vector<int32_t> & llama_moe_cache::predictor_layers() const {
    return pimpl->hidden_layers;
}

void llama_moe_cache::set_hidden(int32_t il, const float * data, size_t n) {
    for (size_t i = 0; i < pimpl->hidden_layers.size(); ++i) {
        if (pimpl->hidden_layers[i] == il) {
            auto & h = pimpl->hidden[i];
            const size_t dim = h.size();
            if (dim > 0 && n >= dim && n % dim == 0) {
                pimpl->hidden_batch[i].assign(data, data + n);
                std::copy(data + (n - dim), data + n, h.begin());
            } else {
                pimpl->hidden_batch[i].clear();
                std::copy(data, data + std::min(n, dim), h.begin());
            }
        }
    }
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        g.res->add_input(std::make_unique<impl::input>(pimpl.get(), ig, in_graph));
    }

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id(ctx0, experts, b, selected_experts))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (in_graph) {
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        ggml_tensor * assign = pimpl->build_assign(ctx0, pimpl->groups[ig], il, ids);
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return {};
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
        g.cb(assign, "ffn_moe_slots", il);

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        ggml_tensor * filled = assign;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w), filled);
            ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        ggml_build_forward_expand(g.gf, filled);

        ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection,
        // and a LoRA adds its delta for all the selected experts
        const bool two_pass = !layer.biases && g.loras->empty();

        llama_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        if (two_pass) {
            res.slots_miss = plane(filled, 3);
        }

        return res;
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.slots_miss != nullptr) {
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::offload_copy(ggml_backend_t backend, ggml_tensor * dst, const void * src, size_t offset, size_t size, bool drain) {
    return pimpl->offload_copy(backend, dst, (const uint8_t *) src, offset, size, drain);
}

void llama_moe_cache::offload_finish(ggml_backend_t backend) {
    pimpl->offload_finish(backend);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader || pimpl->pins.has(w)) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}

llama_moe_cache_counters llama_moe_cache::counters() const {
    const impl & p = *pimpl;
    llama_moe_cache_counters res;
    res.mode          = p.mode;
    res.n_expert_used = p.n_expert_used;
    res.hot_batch     = p.hot_batch;
    for (const auto & g : p.groups) {
        llama_moe_cache_counters::group cg;
        cg.device     = g.id;
        cg.type       = g.ref.back()->type;
        cg.layers     = g.layers;
        cg.n_expert   = (int32_t) g.ref[0]->ne[2];
        cg.n_slots    = g.n_slots;
        cg.n_resident = g.n_resident;
        cg.n_jit      = g.n_jit;
        cg.n_share    = g.n_share;
        for (size_t sl = 0; sl < g.key_of_slot.size(); ++sl) {
            if (g.key_of_slot[sl] >= 0) {
                cg.residents.push_back(g.key_of_slot[sl]);
                if (g.slot_pending[sl]) {
                    cg.uploading.push_back(g.key_of_slot[sl]);
                }
            }
        }
        res.groups.push_back(std::move(cg));
    }
    const auto spare = [](const impl::spare_stats & st) {
        llama_moe_cache_counters::batches b;
        b.tokens = st.tokens;
        b.hits   = st.hits;
        b.misses = st.misses;
        b.swaps  = st.swaps;
        b.bytes  = st.bytes;
        return b;
    };
    const auto lru = [](const impl::stats & st) {
        llama_moe_cache_counters::lookups l;
        l.hits   = st.hits;
        l.misses = st.misses;
        l.cpu    = st.cpu;
        l.bytes  = st.bytes;
        return l;
    };
    res.spare_small   = spare(p.spare_small);
    res.spare_large   = spare(p.spare_large);
    res.lru_small     = lru(p.stats_small);
    res.lru_large     = lru(p.stats_large);
    res.jit.layers    = p.jit_st.layers;
    res.jit.uploaded  = p.jit_st.uploaded;
    res.jit.capped    = p.jit_st.capped;
    res.jit.moved     = p.jit_st.moved;
    res.jit.checked   = p.jit_st.checked;
    res.jit.bad_data  = p.jit_st.bad_data;
    res.jit.bad_maps  = p.jit_st.bad_maps;
    res.has_predictor = p.predictor != nullptr;
    res.has_start     = p.predictor_start != nullptr;
    res.n_pred        = p.n_pred;
    res.pred_sum.assign(p.layers.size(), 0.0f);
    for (size_t il = 0; il < p.layers.size() && p.pred_valid; ++il) {
        for (float x : p.layers[il].pred) {
            res.pred_sum[il] += x;
        }
    }
    res.pred_t_answer = p.t_answer;
    res.n_conv        = p.n_conv;
    res.n_start       = p.n_start;
    res.n_start_all   = p.n_start_all;
    res.n_start_made  = p.n_start_made;
    res.n_text        = p.n_text;
    res.text_swaps    = p.text_swaps;
    res.n_lends         = p.n_lends;
    res.verify_checked  = p.offload_st.verify_checked;
    res.verify_bad      = p.offload_st.verify_bad;
    res.offload_uploads = p.offload_st.uploads;
    res.offload_checked = p.offload_st.checked;
    res.offload_bad     = p.offload_st.bad;
    res.released      = p.released;
    res.n_restores    = p.n_restores;
    res.restore_bytes = p.restore_bytes;
    return res;
}

void llama_moe_cache::verify() {
    pimpl->verify_resident("on request");
}
