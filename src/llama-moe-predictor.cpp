#include "llama-moe-predictor.h"

#include "llama-impl.h"

#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>

// the predictor file, versions 1 and 2 (see tools/moe-predictor/export_predictor.py):
//   moe_predictor.{version, n_layer, n_expert, n_expert_used, n_embd, every}: u32; .norm_eps, .map_eps: f32
//   moe_predictor.{hidden_layers, buckets, horizons}: i32 arrays; .hidden_slots, .maps: string arrays
//   .layers: i32 array, optional: the model's layer of each of the n_layer layers, ascending, for a model whose every
//   layer isn't a MoE layer (GLM-5.3: layers 3-44 of 45); without it n_layer is the model's and they are all its layers
//   .hidden_slots: "last" (the newest token's input of each hidden layer) and/or "turn_embd_mean" (the mean of the
//   model's token embeddings over the turn's tokens, times .turn_embd_scale, f32, default 1), in the input's order
//   .role: "main" (default) or "start" (it predicts before the turn's prompt is processed)
//
// version 1:
//   tensors (f32, ggml order): prior [n_expert, n_layer]; norm.weight, norm.bias [D]; mlp.0.weight [D + n_buckets, F],
//   mlp.0.bias [F]; mlp.2.weight [F, R], mlp.2.bias [R]; per horizon H: head.H.w [n_buckets, n_maps, n_layer],
//   head.H.bias [n_expert, n_layer], head.H.v [R, n_expert*n_layer]; D = n_embd per hidden layer for "last", plus n_embd
//   for "turn_embd_mean"
//   per head: logits[l, e] = bias[l, e] + sum_f w[b, f, l] * logp_f[l, e] + v[l*n_expert + e] . z with
//   z = mlp.2(gelu_erf(mlp.0([layernorm(hidden), onehot(b)]))), b the bucket nearest to t, logp_f = log(p_f + map_eps)
//   where p_f is map f made a distribution per layer (uniform if the layer has no counts); prediction = softmax over e
//
// version 2 adds optional count-map features and input-conditioned dynamic map gating (100% compatible with v1 files):
//   .basis: string array of count-map bases ("logp", and optionally "sqrtp" -> n_chan = n_maps * n_basis)
//   .map_stats: u32 (1: append [log1p(mean_mass/K)/8, mean_mass > 0, norm_entropy] per map -> 3*n_maps floats to MLP input)
//   .overlap_pairs: i32 array of flat (a, b) map index pairs (append Bhattacharyya overlap sum_e sqrt(p_a * p_b) per pair)
//   .route_maps: i32 array of map indices projected by route.weight [n_layer*n_expert, R_c] on unit-sphere
//                sqrt(p_raw)/sqrt(n_layer) (0 for empty maps) and concatenated onto the MLP input
//   .dyn_gate: u32 (1: per horizon head.H.dw.weight [R, n_chan*n_layer], head.H.dw.bias [n_chan*n_layer] added to w[b])

static const char * const MAP_NAMES[llama_moe_predictor::MAP_COUNT] = {
    "live64", "ctx512", "context", "turn", "prev_answer", "answer", "answer32", "answer8", "prior",
};

const char * llama_moe_predictor::map_name(map_kind k) {
    return k >= 0 && k < MAP_COUNT ? MAP_NAMES[k] : "?";
}

struct llama_moe_predictor::impl {
    uint32_t version = 1;
    int32_t n_layer  = 0; // the predictor's own layers
    std::vector<int32_t> layers; // the model's layer of each
    int32_t n_expert = 0;
    int32_t n_expert_used = 1;
    int32_t n_embd   = 0;
    int32_t every    = 16;
    float   norm_eps = 1e-5f;
    float   map_eps  = 1e-4f;
    float   turn_scale = 1.0f;
    bool    use_last = false;
    bool    use_turn = false;
    bool    turn_first = false; // the turn embedding comes before the hidden rows in the input
    bool    start    = false;
    bool    use_sqrtp    = false; // v2: dual basis [logp, sqrtp]
    bool    use_stats    = false; // v2: [mass, nonempty, entropy] per map
    bool    use_dyn_gate = false; // v2: per-horizon dynamic map weight delta dw(z)
    int32_t n_chan       = 0;     // n_maps * (use_sqrtp ? 2 : 1)
    int32_t route_dim    = 0;     // v2: R_c of route.weight, 0 if route_maps empty
    std::vector<int32_t>  hidden_layers;
    std::vector<map_kind> maps;
    std::vector<int32_t>  buckets;
    std::vector<int32_t>  horizons;
    std::vector<int32_t>  overlap_pairs; // v2: flat [a0, b0, a1, b1, ...]
    std::vector<int32_t>  route_maps;    // v2: indices into maps
    std::vector<float>    prior; // [n_layer*n_expert]

    ggml_backend_ptr        backend;
    ggml_context_ptr        ctx_w;   // weights
    ggml_backend_buffer_ptr buf_w;
    ggml_context_ptr        ctx_g;   // graph
    ggml_gallocr_t          galloc = nullptr;
    ggml_cgraph *           gf     = nullptr;
    ggml_tensor *           in_hid   = nullptr; // [D]
    ggml_tensor *           in_b     = nullptr; // [n_buckets] one-hot
    ggml_tensor *           in_basis = nullptr; // [n_chan, n_expert, n_layer]
    ggml_tensor *           in_stats = nullptr; // [d_stats] (v2, optional)
    ggml_tensor *           in_route = nullptr; // [n_layer*n_expert, n_route_maps] (v2, optional)
    std::vector<ggml_tensor *> out;             // per horizon [n_expert, n_layer]
    std::vector<float>      basis;              // host copy of in_basis
    std::vector<float>      stats;              // host copy of in_stats
    std::vector<float>      route_in;           // host copy of in_route
    std::vector<float>      sqrtp_tmp;          // host scratch [n_maps * n_layer * n_expert] if overlap_pairs without use_sqrtp

    ~impl() {
        if (galloc) {
            ggml_gallocr_free(galloc);
        }
    }
};

llama_moe_predictor::llama_moe_predictor() : pimpl(new impl()) {}
llama_moe_predictor::~llama_moe_predictor() = default;

const std::vector<int32_t> & llama_moe_predictor::layers() const { return pimpl->layers; }
const std::vector<int32_t> & llama_moe_predictor::hidden_layers() const { return pimpl->hidden_layers; }
const std::vector<llama_moe_predictor::map_kind> & llama_moe_predictor::maps() const { return pimpl->maps; }
const std::vector<int32_t> & llama_moe_predictor::horizons() const { return pimpl->horizons; }
int32_t llama_moe_predictor::every() const { return pimpl->every; }
bool llama_moe_predictor::reads_turn_embd() const { return pimpl->use_turn; }
bool llama_moe_predictor::is_start() const { return pimpl->start; }

std::unique_ptr<llama_moe_predictor> llama_moe_predictor::load(const std::string & path, const std::string & device,
                                                               int32_t n_layer, int32_t n_expert, int32_t n_embd) {
    const char * fn = path.c_str();
    ggml_context * ctx_meta = nullptr;
    gguf_context_ptr gctx(gguf_init_from_file(fn, { /*no_alloc =*/ true, /*ctx =*/ &ctx_meta }));
    if (!gctx) {
        LLAMA_LOG_ERROR("%s: cannot read the predictor file %s\n", __func__, fn);
        return nullptr;
    }
    ggml_context_ptr ctx_meta_ptr(ctx_meta);
    const gguf_context * g = gctx.get();

    auto fail = [&](const std::string & why) -> std::unique_ptr<llama_moe_predictor> {
        LLAMA_LOG_ERROR("%s: %s: %s\n", __func__, fn, why.c_str());
        return nullptr;
    };
    auto key = [&](const char * name) { return gguf_find_key(g, (std::string("moe_predictor.") + name).c_str()); };
    auto u32 = [&](const char * name, uint32_t & v) {
        const int64_t k = key(name);
        if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_UINT32) {
            return false;
        }
        v = gguf_get_val_u32(g, k);
        return true;
    };
    auto i32s = [&](const char * name, std::vector<int32_t> & v) {
        const int64_t k = key(name);
        if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, k) != GGUF_TYPE_INT32) {
            return false;
        }
        const int32_t * d = (const int32_t *) gguf_get_arr_data(g, k);
        v.assign(d, d + gguf_get_arr_n(g, k));
        return true;
    };
    auto strs = [&](const char * name, std::vector<std::string> & v) {
        const int64_t k = key(name);
        if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, k) != GGUF_TYPE_STRING) {
            return false;
        }
        v.clear();
        for (size_t i = 0; i < gguf_get_arr_n(g, k); ++i) {
            v.emplace_back(gguf_get_arr_str(g, k, i));
        }
        return true;
    };

    const int64_t k_arch = gguf_find_key(g, "general.architecture");
    if (k_arch < 0 || std::string(gguf_get_val_str(g, k_arch)) != "moe-predictor") {
        return fail("not a predictor file (general.architecture is not moe-predictor)");
    }
    uint32_t version = 0, f_layer = 0, f_expert = 0, f_expert_used = 1, f_embd = 0, every = 16;
    if (!u32("version", version) || (version != 1 && version != 2)) {
        return fail("unsupported predictor file version " + std::to_string(version) + ", this build reads versions 1 and 2");
    }
    if (!u32("n_layer", f_layer) || !u32("n_expert", f_expert) || !u32("n_embd", f_embd)) {
        return fail("missing n_layer, n_expert or n_embd");
    }
    u32("n_expert_used", f_expert_used);
    if (f_expert_used == 0) {
        return fail("n_expert_used must be positive");
    }
    // the model's layer of each of the file's: its own list, or every layer of the model in order
    std::vector<int32_t> f_layers;
    bool fits = f_layer > 0 && (int32_t) f_expert == n_expert && (int32_t) f_embd == n_embd;
    if (i32s("layers", f_layers)) {
        fits = fits && f_layers.size() == f_layer && f_layers.front() >= 0 && (n_layer <= 0 || f_layers.back() < n_layer) &&
               std::adjacent_find(f_layers.begin(), f_layers.end(), std::greater_equal<int32_t>()) == f_layers.end();
    } else {
        fits = fits && (n_layer <= 0 || (int32_t) f_layer == n_layer);
        f_layers.resize(f_layer);
        std::iota(f_layers.begin(), f_layers.end(), 0);
    }
    if (!fits) {
        return fail("made for " + std::to_string(f_layer) + " layers" +
                    (key("layers") >= 0 && !f_layers.empty() ? " (the model's " + std::to_string(f_layers.front()) + " to " + std::to_string(f_layers.back()) + ")" : "") +
                    " of " + std::to_string(f_expert) + " experts and " + std::to_string(f_embd) + " embeddings, the model has " +
                    std::to_string(n_layer) + ", " + std::to_string(n_expert) + " and " + std::to_string(n_embd));
    }
    u32("every", every);

    std::unique_ptr<llama_moe_predictor> p(new llama_moe_predictor());
    impl & m = *p->pimpl;
    m.version = version;
    m.n_layer = (int32_t) f_layer; m.layers = f_layers; m.n_expert = n_expert;
    m.n_expert_used = (int32_t) f_expert_used; m.n_embd = n_embd;
    m.every = std::max<int32_t>(1, (int32_t) every);
    if (const int64_t k = key("norm_eps"); k >= 0) { m.norm_eps = gguf_get_val_f32(g, k); }
    if (const int64_t k = key("map_eps");  k >= 0) { m.map_eps  = gguf_get_val_f32(g, k); }
    if (const int64_t k = key("turn_embd_scale"); k >= 0) { m.turn_scale = gguf_get_val_f32(g, k); }
    if (const int64_t k = key("role"); k >= 0) {
        const std::string role = gguf_get_val_str(g, k);
        if (role != "main" && role != "start") {
            return fail("unknown role " + role);
        }
        m.start = role == "start";
    }

    std::vector<std::string> slots, maps;
    if (!i32s("buckets", m.buckets) || !i32s("horizons", m.horizons) || !strs("hidden_slots", slots) || !strs("maps", maps)) {
        return fail("missing buckets, horizons, hidden_slots or maps");
    }
    i32s("hidden_layers", m.hidden_layers);   // an empty array is written as none
    for (const std::string & sl : slots) {
        if (sl == "last" && !m.use_last) {
            m.use_last = true;
        } else if (sl == "turn_embd_mean" && !m.use_turn) {
            m.use_turn = true;
            m.turn_first = !m.use_last;
        } else {
            return fail("reads a hidden slot this build doesn't provide: " + sl + " (it provides last and turn_embd_mean)");
        }
    }
    if (m.use_last == m.hidden_layers.empty()) {
        return fail("the slot \"last\" and the hidden layers go together");
    }
    for (int32_t il : m.hidden_layers) {
        if (il < 0 || (n_layer > 0 && il >= n_layer)) {
            return fail("hidden layer " + std::to_string(il) + " out of range");
        }
    }
    for (const std::string & name : maps) {
        const char * const * it = std::find_if(std::begin(MAP_NAMES), std::end(MAP_NAMES), [&](const char * x) { return name == x; });
        if (it == std::end(MAP_NAMES)) {
            return fail("unknown count map " + name);
        }
        m.maps.push_back((map_kind) (it - std::begin(MAP_NAMES)));
    }
    if (m.buckets.empty() || m.horizons.empty() || !std::is_sorted(m.buckets.begin(), m.buckets.end())) {
        return fail("no buckets or horizons, or unsorted buckets");
    }

    const int64_t NF = m.maps.size();
    if (version == 2) {
        std::vector<std::string> basis_names;
        if (strs("basis", basis_names)) {
            if (basis_names.size() == 1 && basis_names[0] == "logp") {
                m.use_sqrtp = false;
            } else if (basis_names.size() == 2 && basis_names[0] == "logp" && basis_names[1] == "sqrtp") {
                m.use_sqrtp = true;
            } else {
                return fail("unsupported basis list (expected [\"logp\"] or [\"logp\", \"sqrtp\"])");
            }
        }
        uint32_t v_stats = 0, v_dg = 0;
        if (u32("map_stats", v_stats)) {
            m.use_stats = v_stats != 0;
        }
        if (u32("dyn_gate", v_dg)) {
            m.use_dyn_gate = v_dg != 0;
        }
        i32s("overlap_pairs", m.overlap_pairs);
        if (m.overlap_pairs.size() % 2 != 0) {
            return fail("overlap_pairs must have an even number of map indices");
        }
        for (int32_t idx : m.overlap_pairs) {
            if (idx < 0 || idx >= (int32_t) NF) {
                return fail("overlap_pairs map index out of range");
            }
        }
        i32s("route_maps", m.route_maps);
        for (int32_t idx : m.route_maps) {
            if (idx < 0 || idx >= (int32_t) NF) {
                return fail("route_maps map index out of range");
            }
        }
    }
    m.n_chan = (int32_t) (NF * (m.use_sqrtp ? 2 : 1));

    // the tensors, with the shapes the version 1 / 2 contract gives them
    const int64_t D  = (int64_t) m.hidden_layers.size()*n_embd + (m.use_turn ? n_embd : 0);
    const int64_t NB = m.buckets.size();
    const int64_t NC = m.n_chan;
    const int64_t NE = n_expert, NL = m.n_layer;
    const int64_t D_stats = (m.use_stats ? 3*NF : 0) + (int64_t) m.overlap_pairs.size()/2;
    const int64_t NR = m.route_maps.size();
    int64_t R_c = 0;
    if (NR > 0) {
        const ggml_tensor * t_route = ggml_get_tensor(ctx_meta, "route.weight");
        if (!t_route || t_route->type != GGML_TYPE_F32 || ggml_n_dims(t_route) > 2 || t_route->ne[0] != NL*NE || t_route->ne[1] <= 0) {
            return fail("missing or invalid route.weight");
        }
        R_c = t_route->ne[1];
        m.route_dim = (int32_t) R_c;
    }
    const int64_t D_route = NR * R_c;

    ggml_tensor * t_mlp0 = ggml_get_tensor(ctx_meta, "mlp.0.weight");
    ggml_tensor * t_mlp2 = ggml_get_tensor(ctx_meta, "mlp.2.weight");
    if (!t_mlp0 || !t_mlp2) {
        return fail("missing mlp.0.weight or mlp.2.weight");
    }
    const int64_t F = t_mlp0->ne[1], R = t_mlp2->ne[1];
    struct want { std::string name; std::vector<int64_t> ne; };
    std::vector<want> wants = {
        { "prior", { NE, NL } }, { "norm.weight", { D } }, { "norm.bias", { D } },
        { "mlp.0.weight", { D + NB + D_stats + D_route, F } }, { "mlp.0.bias", { F } },
        { "mlp.2.weight", { F, R } }, { "mlp.2.bias", { R } },
    };
    if (NR > 0) {
        wants.push_back({ "route.weight", { NL*NE, R_c } });
    }
    for (int32_t H : m.horizons) {
        const std::string h = "head." + std::to_string(H) + ".";
        wants.push_back({ h + "w", { NB, NC, NL } });
        if (m.use_dyn_gate) {
            wants.push_back({ h + "dw.weight", { R, NC*NL } });
            wants.push_back({ h + "dw.bias", { NC*NL } });
        }
        wants.push_back({ h + "bias", { NE, NL } });
        wants.push_back({ h + "v", { R, NE*NL } });
    }
    for (const want & w : wants) {
        const ggml_tensor * t = ggml_get_tensor(ctx_meta, w.name.c_str());
        if (!t || t->type != GGML_TYPE_F32 || ggml_n_dims(t) > (int) w.ne.size()) {
            return fail("missing or not f32: " + w.name);
        }
        for (size_t i = 0; i < w.ne.size(); ++i) {
            if (t->ne[i] != w.ne[i]) {
                return fail("tensor " + w.name + " has the wrong shape");
            }
        }
    }

    // the backend: the named device, the CPU by default
    ggml_backend_dev_t dev = device.empty() ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) : ggml_backend_dev_by_name(device.c_str());
    if (!dev) {
        return fail("no device " + (device.empty() ? std::string("CPU") : device));
    }
    m.backend.reset(ggml_backend_dev_init(dev, nullptr));
    if (!m.backend) {
        return fail("cannot start a backend on " + std::string(ggml_backend_dev_name(dev)));
    }
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        // the generation thread waits for it, and the model's threads are idle then
        const char * env = getenv("LLAMA_MOE_PREDICTOR_THREADS");
        const int n_threads = env ? std::max(1, atoi(env)) : 4;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (auto fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads")) {
            fn(m.backend.get(), n_threads);
        }
    }

    // the weights, read into a buffer of the backend
    {
        ggml_init_params ip = { ggml_tensor_overhead()*(wants.size() + 1), nullptr, true };
        m.ctx_w.reset(ggml_init(ip));
        for (const want & w : wants) {
            ggml_tensor * src = ggml_get_tensor(ctx_meta, w.name.c_str());
            ggml_tensor * dst = ggml_dup_tensor(m.ctx_w.get(), src);
            ggml_set_name(dst, w.name.c_str());
        }
        m.buf_w.reset(ggml_backend_alloc_ctx_tensors(m.ctx_w.get(), m.backend.get()));
        if (!m.buf_w) {
            return fail("cannot allocate the weights");
        }
        FILE * f = fopen(fn, "rb");
        if (!f) {
            return fail("cannot open");
        }
        std::vector<uint8_t> data;
        bool ok = true;
        for (const want & w : wants) {
            ggml_tensor * t = ggml_get_tensor(m.ctx_w.get(), w.name.c_str());
            const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, gguf_find_tensor(g, w.name.c_str()));
            data.resize(ggml_nbytes(t));
            ok = ok && fseek(f, (long) off, SEEK_SET) == 0 && fread(data.data(), 1, data.size(), f) == data.size();
            if (ok) {
                ggml_backend_tensor_set(t, data.data(), 0, data.size());
            }
            if (ok && w.name == "prior") {
                m.prior.assign((const float *) data.data(), (const float *) data.data() + NL*NE);
            }
        }
        fclose(f);
        if (!ok) {
            return fail("cannot read the tensor data");
        }
    }

    // the graph, built once: the bucket is an input (one-hot), so it doesn't change
    {
        const size_t n_nodes = 96 + 24*m.horizons.size();
        ggml_init_params ip = { ggml_tensor_overhead()*n_nodes + ggml_graph_overhead_custom(n_nodes, false), nullptr, true };
        m.ctx_g.reset(ggml_init(ip));
        ggml_context * ctx = m.ctx_g.get();
        auto W = [&](const std::string & name) { return ggml_get_tensor(m.ctx_w.get(), name.c_str()); };

        m.in_hid   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        m.in_b     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NB);
        m.in_basis = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NC, NE, NL);
        for (ggml_tensor * t : { m.in_hid, m.in_b, m.in_basis }) {
            ggml_set_input(t);
        }
        if (D_stats > 0) {
            m.in_stats = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D_stats);
            ggml_set_input(m.in_stats);
        }
        if (NR > 0) {
            m.in_route = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NL*NE, NR);
            ggml_set_input(m.in_route);
        }

        ggml_tensor * h = ggml_norm(ctx, m.in_hid, m.norm_eps);
        h = ggml_add(ctx, ggml_mul(ctx, h, W("norm.weight")), W("norm.bias"));
        ggml_tensor * x = ggml_concat(ctx, h, m.in_b, 0);
        if (m.in_stats) {
            x = ggml_concat(ctx, x, m.in_stats, 0);
        }
        if (m.in_route) {
            ggml_tensor * r = ggml_mul_mat(ctx, W("route.weight"), m.in_route); // [R_c, NR]
            r = ggml_reshape_1d(ctx, r, D_route);
            x = ggml_concat(ctx, x, r, 0);
        }
        ggml_tensor * y = ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul_mat(ctx, W("mlp.0.weight"), x), W("mlp.0.bias")));
        ggml_tensor * z = ggml_add(ctx, ggml_mul_mat(ctx, W("mlp.2.weight"), y), W("mlp.2.bias"));

        m.gf = ggml_new_graph_custom(ctx, n_nodes, false);
        for (int32_t H : m.horizons) {
            const std::string hn = "head." + std::to_string(H) + ".";
            // the weights of the bucket: [n_buckets, n_chan*n_layer] times the one-hot
            ggml_tensor * wb = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, W(hn + "w"), NB, NC*NL), m.in_b);
            if (m.use_dyn_gate) {
                ggml_tensor * dw = ggml_add(ctx, ggml_mul_mat(ctx, W(hn + "dw.weight"), z), W(hn + "dw.bias"));
                wb = ggml_add(ctx, wb, dw);
            }
            wb = ggml_reshape_3d(ctx, wb, NC, 1, NL);
            ggml_tensor * counts = ggml_sum_rows(ctx, ggml_mul(ctx, m.in_basis, wb));         // [1, n_expert, n_layer]
            counts = ggml_reshape_2d(ctx, counts, NE, NL);
            ggml_tensor * hv = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, W(hn + "v"), z), NE, NL);
            ggml_tensor * logits = ggml_add(ctx, ggml_add(ctx, counts, hv), W(hn + "bias"));
            ggml_tensor * prob = ggml_soft_max(ctx, logits);
            ggml_set_output(prob);
            ggml_build_forward_expand(m.gf, prob);
            m.out.push_back(prob);
        }
        m.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend.get()));
        if (!ggml_gallocr_alloc_graph(m.galloc, m.gf)) {
            return fail("cannot allocate the graph");
        }
        m.basis.resize(NC*NE*NL);
        if (D_stats > 0) {
            m.stats.resize(D_stats);
            if (!m.overlap_pairs.empty()) {
                m.sqrtp_tmp.resize(NF*NL*NE);
            }
        }
        if (NR > 0) {
            m.route_in.resize(NR*NL*NE);
        }
    }

    std::string names;
    for (map_kind k : m.maps) {
        names += std::string(names.empty() ? "" : " ") + map_name(k);
    }
    LLAMA_LOG_INFO("%s: %s: v%u %s predictor for layers %d to %d, %zu horizons every %d tokens from the inputs of %zu layers%s and %zu count maps (%s)%s, on %s\n",
        __func__, fn, m.version, m.start ? "start" : "main", m.layers.front(), m.layers.back(), m.horizons.size(), m.every, m.hidden_layers.size(),
        m.use_turn ? ", the turn's mean token embedding" : "", m.maps.size(), names.c_str(),
        m.version >= 2 ? (m.route_dim > 0 ? " + v2 gate/stats/route" : " + v2 gate/stats") : "",
        ggml_backend_dev_name(dev));
    return p;
}

bool llama_moe_predictor::predict(const std::vector<const float *> & maps, const std::vector<const float *> & hidden, int64_t t,
                                  std::vector<std::vector<float>> & out, const float * turn_embd) {
    impl & m = *pimpl;
    const int64_t NF = m.maps.size(), NC = m.n_chan, NE = m.n_expert, NL = m.n_layer;
    const int64_t NR = m.route_maps.size();
    GGML_ASSERT(maps.size() == m.maps.size() && hidden.size() == m.hidden_layers.size());
    GGML_ASSERT(!m.use_turn || turn_embd != nullptr);

    const bool need_stats = m.in_stats != nullptr;
    const bool need_ov = !m.overlap_pairs.empty();
    const bool need_sqrtp = m.use_sqrtp || need_ov;
    const float inv_sqrt_nl = 1.0f / sqrtf((float) NL);
    const double inv_log_ne = 1.0 / log((double) NE);
    const float inv_ne = 1.0f / (float) NE;
    const float log_eps = logf(m.map_eps);
    const float log_unif = logf(inv_ne + m.map_eps);
    const float sqrt_unif = sqrtf(inv_ne);
    const double ent_unif = log((double) NE);
    std::vector<float> mean_mass(need_stats ? NF : 0, 0.0f);

    // each map as a distribution per layer, its basis channels in [n_chan, n_expert, n_layer] order
    for (int64_t f = 0; f < NF; ++f) {
        const float * src = m.maps[f] == MAP_PRIOR ? m.prior.data() : maps[f];
        float * sq_dst = need_ov ? (m.sqrtp_tmp.data() + f*(NL*NE)) : nullptr;
        int64_t rm_first = -1;
        bool rm_multi = false;
        for (int64_t rm = 0; rm < NR; ++rm) {
            if (m.route_maps[rm] == (int32_t) f) {
                if (rm_first < 0) { rm_first = rm; } else { rm_multi = true; }
            }
        }
        double sum_f = 0.0;
        double ent_f = 0.0;
        for (int64_t l = 0; l < NL; ++l) {
            const float * row = src + l*NE;
            double sum = 0.0;
            for (int64_t e = 0; e < NE; ++e) {
                sum += row[e];
            }
            const int64_t row_off = l*NE;
            float * b_ptr = m.basis.data() + row_off*NC + f;
            float * s_ptr = m.use_sqrtp ? (b_ptr + NF) : nullptr;
            float * sq_row = sq_dst ? (sq_dst + row_off) : nullptr;
            float * r_row = rm_first >= 0 ? (m.route_in.data() + rm_first*(NL*NE) + row_off) : nullptr;

            if (sum <= 0.0) {
                // empty map/layer: uniform distribution, zero transcendental calls
                for (int64_t e = 0; e < NE; ++e) {
                    b_ptr[e*NC] = log_unif;
                }
                if (s_ptr) {
                    for (int64_t e = 0; e < NE; ++e) { s_ptr[e*NC] = sqrt_unif; }
                }
                if (sq_row) {
                    std::fill(sq_row, sq_row + NE, sqrt_unif);
                }
                if (m.use_stats) {
                    ent_f += ent_unif;
                }
                if (r_row) {
                    std::memset(r_row, 0, (size_t) NE*sizeof(float));
                }
            } else {
                const double inv_sum = 1.0 / std::max(sum, 1e-9);
                sum_f += sum;
                for (int64_t e = 0; e < NE; ++e) {
                    const float v = row[e];
                    if (v <= 0.0f) {
                        b_ptr[e*NC] = log_eps;
                        if (s_ptr)  { s_ptr[e*NC] = 0.0f; }
                        if (sq_row) { sq_row[e]   = 0.0f; }
                        if (r_row)  { r_row[e]    = 0.0f; }
                    } else {
                        const float p = (float) (v * inv_sum);
                        b_ptr[e*NC] = logf(p + m.map_eps);
                        if (need_sqrtp || r_row) {
                            const float sp = sqrtf(p);
                            if (s_ptr)  { s_ptr[e*NC] = sp; }
                            if (sq_row) { sq_row[e]   = sp; }
                            if (r_row)  { r_row[e]    = sp * inv_sqrt_nl; }
                        }
                        if (m.use_stats) {
                            ent_f -= (double) p * (double) logf(std::max(p, 1e-9f));
                        }
                    }
                }
            }
            if (rm_multi) {
                for (int64_t rm = rm_first + 1; rm < NR; ++rm) {
                    if (m.route_maps[rm] == (int32_t) f) {
                        std::memcpy(m.route_in.data() + rm*(NL*NE) + row_off, r_row, (size_t) NE*sizeof(float));
                    }
                }
            }
        }
        if (need_stats) {
            mean_mass[f] = (float) ((sum_f / (double) NL) / (double) m.n_expert_used);
            if (m.use_stats) {
                m.stats[f]        = log1pf(mean_mass[f]) / 8.0f;
                m.stats[NF + f]   = mean_mass[f] > 0.0f ? 1.0f : 0.0f;
                m.stats[2*NF + f] = (float) ((ent_f / (double) NL) * inv_log_ne);
            }
        }
    }
    if (need_ov) {
        const size_t off_ov = m.use_stats ? (size_t) (3*NF) : 0;
        const size_t n_pairs = m.overlap_pairs.size() / 2;
        for (size_t k = 0; k < n_pairs; ++k) {
            const int64_t fa = m.overlap_pairs[2*k];
            const int64_t fb = m.overlap_pairs[2*k + 1];
            if (mean_mass[fa] > 0.0f && mean_mass[fb] > 0.0f) {
                const float * sa = m.sqrtp_tmp.data() + fa*(NL*NE);
                const float * sb = m.sqrtp_tmp.data() + fb*(NL*NE);
                double bc = 0.0;
                for (int64_t idx = 0; idx < NL*NE; ++idx) {
                    bc += (double) sa[idx] * (double) sb[idx];
                }
                m.stats[off_ov + k] = (float) (bc / (double) NL);
            } else {
                m.stats[off_ov + k] = 0.0f;
            }
        }
    }

    ggml_backend_tensor_set(m.in_basis, m.basis.data(), 0, m.basis.size()*sizeof(float));
    if (m.in_stats) {
        ggml_backend_tensor_set(m.in_stats, m.stats.data(), 0, m.stats.size()*sizeof(float));
    }
    if (m.in_route) {
        ggml_backend_tensor_set(m.in_route, m.route_in.data(), 0, m.route_in.size()*sizeof(float));
    }
    const size_t off_hid = m.turn_first ? 1 : 0;
    for (size_t i = 0; i < hidden.size(); ++i) {
        ggml_backend_tensor_set(m.in_hid, hidden[i], (i + off_hid)*m.n_embd*sizeof(float), m.n_embd*sizeof(float));
    }
    if (m.use_turn) {
        std::vector<float> te(turn_embd, turn_embd + m.n_embd);
        for (float & x : te) {
            x *= m.turn_scale;
        }
        const size_t at = m.turn_first ? 0 : hidden.size();
        ggml_backend_tensor_set(m.in_hid, te.data(), at*m.n_embd*sizeof(float), m.n_embd*sizeof(float));
    }
    // the nearest bucket, the lower one on a tie
    size_t b = 0;
    for (size_t i = 1; i < m.buckets.size(); ++i) {
        if (std::llabs(m.buckets[i] - t) < std::llabs(m.buckets[b] - t)) {
            b = i;
        }
    }
    std::vector<float> onehot(m.buckets.size(), 0.0f);
    onehot[b] = 1.0f;
    ggml_backend_tensor_set(m.in_b, onehot.data(), 0, onehot.size()*sizeof(float));

    if (ggml_backend_graph_compute(m.backend.get(), m.gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    out.resize(m.out.size());
    for (size_t i = 0; i < m.out.size(); ++i) {
        out[i].resize(NE*NL);
        ggml_backend_tensor_get(m.out[i], out[i].data(), 0, out[i].size()*sizeof(float));
    }
    return true;
}
