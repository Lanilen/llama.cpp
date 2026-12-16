#include "llama-loop.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) {
            mx = d;
        }
    }
    return mx;
}

static void read_exact(std::ifstream & in, void * dst, size_t nbytes) {
    in.read(reinterpret_cast<char *>(dst), (std::streamsize) nbytes);
    CHECK(in.good());
}

static void test_loopcd_unit() {
    const int32_t d = 16;
    std::vector<float> m_last(d), m_ref(d), out(d);
    for (int32_t i = 0; i < d; ++i) {
        m_last[i] = std::sin((float) (i + 1) * 0.37f);
        m_ref[i]  = std::cos((float) (i + 1) * 0.21f);
    }
    // omega == 0 -> exact copy
    llama_loop::eval_loopcd(m_last.data(), m_ref.data(), d, 0.0f, out.data());
    CHECK(max_abs_diff(out, m_last) == 0.0f);

    // omega > 0 -> RMS matches m_last
    llama_loop::eval_loopcd(m_last.data(), m_ref.data(), d, 0.25f, out.data());
    double sq_last = 0.0, sq_out = 0.0;
    for (int32_t i = 0; i < d; ++i) {
        sq_last += (double) m_last[i] * (double) m_last[i];
        sq_out  += (double) out[i]    * (double) out[i];
    }
    const double rms_last = std::sqrt(sq_last / d + 1e-6);
    const double rms_out  = std::sqrt(sq_out  / d + 1e-6);
    CHECK(std::fabs(rms_last - rms_out) < 1e-5);
    std::printf("[ok] loopcd unit checks passed (rms diff = %.3e)\n", std::fabs(rms_last - rms_out));
}

// Verify GGML graph builders (build_workspace_entry & build_mixer) on a live CPU backend
static void test_ggml_graph_builders(
        const llama_loop & loop,
        const std::vector<float> & m_prev,
        const std::vector<float> & anchor,
        const std::vector<float> & x_in,
        const std::vector<float> & ref_entry_p0,
        const std::vector<float> & ref_mixer0_p0) {
    const int32_t d = loop.d_model();

    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);
    CHECK(const_cast<llama_loop &>(loop).attach_model(nullptr, cpu));

    ggml_init_params gp = {
        /*mem_size=*/   16 * 1024 * 1024,
        /*mem_buffer=*/ nullptr,
        /*no_alloc=*/   true,
    };
    ggml_context * ctx = ggml_init(gp);
    CHECK(ctx != nullptr);

    ggml_tensor * t_mprev  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 1);
    ggml_tensor * t_anchor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 1);
    ggml_tensor * t_x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 1);

    ggml_tensor * t_entry = loop.build_workspace_entry(ctx, t_mprev, t_anchor, /*pi=*/0, /*ri=*/0);
    ggml_tensor * t_mix0  = loop.build_mixer(ctx, /*k=*/0, t_x, t_mprev, /*pi=*/0, /*ri=*/0);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_entry);
    ggml_build_forward_expand(gf, t_mix0);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    CHECK(buf != nullptr);

    ggml_backend_tensor_set(t_mprev,  m_prev.data(), 0, m_prev.size() * sizeof(float));
    ggml_backend_tensor_set(t_anchor, anchor.data(), 0, anchor.size() * sizeof(float));
    ggml_backend_tensor_set(t_x,      x_in.data(),   0, x_in.size()   * sizeof(float));

    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> got_entry(d), got_mix0(d);
    ggml_backend_tensor_get(t_entry, got_entry.data(), 0, d * sizeof(float));
    ggml_backend_tensor_get(t_mix0,  got_mix0.data(),  0, d * sizeof(float));

    const float diff_entry = max_abs_diff(got_entry, ref_entry_p0);
    const float diff_mix0  = max_abs_diff(got_mix0,  ref_mixer0_p0);
    std::printf("[ok] ggml graph builders parity: entry_p0=%.3e, mixer0_p0=%.3e\n", diff_entry, diff_mix0);
    CHECK(diff_entry < 1e-4f);
    CHECK(diff_mix0  < 1e-4f);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

static void test_pytorch_parity(const std::string & gguf_path, const std::string & ref_path) {
    auto loop = llama_loop::load(gguf_path);
    CHECK(loop != nullptr);

    std::printf(
        "[info] loaded recurrent-loop GGUF: d=%d core=[%d,%d) t_max=%d slots=%d "
        "entry_r=%d mixer_r=%d lora_r=%d coda_r=%d coda_L=%d skip=%d halt=%d shared_gdn=%d loras=%zu\n",
        loop->d_model(), loop->core_start(), loop->core_end(), loop->t_max(), loop->slots(),
        loop->entry_rank(), loop->mixer_rank(), loop->lora_rank(), loop->coda_lora_rank(),
        loop->coda_lora_layers(), (int) loop->has_skip_gate(), (int) loop->has_halt_head(),
        (int) loop->shared_gdn(), loop->n_lora_entries());

    std::ifstream in(ref_path, std::ios::binary);
    CHECK(in.good());

    char magic[8] = {};
    read_exact(in, magic, 8);
    CHECK(std::memcmp(magic, "LOOPREF1", 8) == 0);

    int32_t d = 0, core_start = 0, core_end = 0, slots = 0;
    read_exact(in, &d,          sizeof(int32_t));
    read_exact(in, &core_start, sizeof(int32_t));
    read_exact(in, &core_end,   sizeof(int32_t));
    read_exact(in, &slots,      sizeof(int32_t));

    CHECK(d          == loop->d_model());
    CHECK(core_start == loop->core_start());
    CHECK(core_end   == loop->core_end());
    CHECK(slots      == loop->slots());

    std::vector<float> anchor(d), m0(d), m_prev(d), x_in(d);
    read_exact(in, anchor.data(), d * sizeof(float));
    read_exact(in, m0.data(),     d * sizeof(float));
    read_exact(in, m_prev.data(), d * sizeof(float));
    read_exact(in, x_in.data(),   d * sizeof(float));

    // 1. SkipGateHead
    float ref_skip = 0.0f;
    read_exact(in, &ref_skip, sizeof(float));
    const float got_skip = loop->eval_skip_gate(m0.data(), anchor.data());
    const float skip_diff = std::fabs(got_skip - ref_skip);
    std::printf("[ok] SkipGateHead parity: got=%.7f ref=%.7f diff=%.3e\n", got_skip, ref_skip, skip_diff);
    CHECK(skip_diff < 1e-4f);

    // 2. HaltingHead across slots
    float max_halt_p_diff = 0.0f, max_halt_sn_diff = 0.0f;
    for (int32_t pi = 0; pi < slots; ++pi) {
        float ref_p = 0.0f, ref_sn = 0.0f;
        read_exact(in, &ref_p,  sizeof(float));
        read_exact(in, &ref_sn, sizeof(float));
        const auto got = loop->eval_halt_head(m_prev.data(), m0.data(), pi);
        max_halt_p_diff  = std::max(max_halt_p_diff,  std::fabs(got.prob      - ref_p));
        max_halt_sn_diff = std::max(max_halt_sn_diff, std::fabs(got.step_norm - ref_sn));
    }
    std::printf("[ok] HaltingHead parity (%d slots): prob_diff=%.3e step_norm_diff=%.3e\n",
                slots, max_halt_p_diff, max_halt_sn_diff);
    CHECK(max_halt_p_diff  < 1e-4f);
    CHECK(max_halt_sn_diff < 1e-4f);

    // 3. WorkspaceEntry across slots
    std::vector<float> ref_entry_p0(d);
    float max_entry_diff = 0.0f;
    for (int32_t pi = 0; pi < slots; ++pi) {
        std::vector<float> ref_e(d), got_e(d);
        read_exact(in, ref_e.data(), d * sizeof(float));
        loop->eval_workspace_entry(m_prev.data(), anchor.data(), pi, /*ri=*/0, got_e.data());
        max_entry_diff = std::max(max_entry_diff, max_abs_diff(got_e, ref_e));
        if (pi == 0) {
            ref_entry_p0 = ref_e;
        }
    }
    std::printf("[ok] WorkspaceEntry parity (%d slots): max_diff=%.3e\n", slots, max_entry_diff);
    CHECK(max_entry_diff < 1e-4f);

    // 4. All Mixers across all slots
    const int32_t core_len = core_end - core_start;
    std::vector<float> ref_mixer0_p0(d);
    float max_mixer_diff = 0.0f;
    for (int32_t k = 0; k < core_len; ++k) {
        for (int32_t pi = 0; pi < slots; ++pi) {
            std::vector<float> ref_m(d), got_m(d);
            read_exact(in, ref_m.data(), d * sizeof(float));
            loop->eval_mixer(k, x_in.data(), m_prev.data(), pi, /*ri=*/0, got_m.data());
            max_mixer_diff = std::max(max_mixer_diff, max_abs_diff(got_m, ref_m));
            if (k == 0 && pi == 0) {
                ref_mixer0_p0 = ref_m;
            }
        }
    }
    std::printf("[ok] Mixers parity (%d layers x %d slots): max_diff=%.3e\n", core_len, slots, max_mixer_diff);
    CHECK(max_mixer_diff < 1e-4f);

    // 5. LoopCD parity
    float omega = 0.0f;
    read_exact(in, &omega, sizeof(float));
    std::vector<float> ref_cd(d), got_cd(d);
    read_exact(in, ref_cd.data(), d * sizeof(float));
    llama_loop::eval_loopcd(m_prev.data(), m0.data(), d, omega, got_cd.data());
    const float cd_diff = max_abs_diff(got_cd, ref_cd);
    std::printf("[ok] LoopCD parity (omega=%.2f): max_diff=%.3e\n", omega, cd_diff);
    CHECK(cd_diff < 1e-4f);

    // 6. PassLoRA & CodaLoRA probes
    int32_t n_probes = 0;
    read_exact(in, &n_probes, sizeof(int32_t));
    float max_lora_diff = 0.0f;
    for (int32_t p = 0; p < n_probes; ++p) {
        int32_t il = 0, pi = -1, is_coda = 0, name_len = 0, in_dim = 0, out_dim = 0;
        read_exact(in, &il,       sizeof(int32_t));
        read_exact(in, &pi,       sizeof(int32_t));
        read_exact(in, &is_coda,  sizeof(int32_t));
        read_exact(in, &name_len, sizeof(int32_t));
        std::string proj((size_t) name_len, '\0');
        read_exact(in, proj.data(), (size_t) name_len);
        read_exact(in, &in_dim,   sizeof(int32_t));
        read_exact(in, &out_dim,  sizeof(int32_t));

        std::vector<float> x_probe(in_dim), ref_delta(out_dim), got_delta;
        read_exact(in, x_probe.data(),   (size_t) in_dim  * sizeof(float));
        read_exact(in, ref_delta.data(), (size_t) out_dim * sizeof(float));

        const bool ok = loop->eval_lora_delta(il, proj, x_probe.data(), pi, /*ri=*/0, is_coda != 0, got_delta);
        CHECK(ok);
        const float diff = max_abs_diff(got_delta, ref_delta);
        if (diff > max_lora_diff) {
            max_lora_diff = diff;
        }
    }
    std::printf("[ok] PassLoRA/CodaLoRA parity (%d probes): max_diff=%.3e\n", n_probes, max_lora_diff);
    CHECK(max_lora_diff < 1e-4f);

    // 7. Live GGML graph builder check (WorkspaceEntry + Mixer[0])
    test_ggml_graph_builders(*loop, m_prev, anchor, x_in, ref_entry_p0, ref_mixer0_p0);
}

int main(int argc, char ** argv) {
    test_loopcd_unit();

    std::string gguf_path;
    std::string ref_path;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--gguf") == 0) {
            gguf_path = argv[++i];
        } else if (std::strcmp(argv[i], "--ref") == 0) {
            ref_path = argv[++i];
        }
    }

    if (!gguf_path.empty() && !ref_path.empty()) {
        test_pytorch_parity(gguf_path, ref_path);
    } else if (!gguf_path.empty()) {
        auto loop = llama_loop::load(gguf_path);
        CHECK(loop != nullptr);
        CHECK(loop->default_passes() >= 1 && loop->default_passes() <= loop->t_max());
        CHECK(loop->default_halt_thr() >= 0.0f && loop->default_halt_thr() <= 1.0f);
        CHECK(loop->default_skip_thr_think() >= 0.0f && loop->default_skip_thr_think() <= 1.0f);
        CHECK(loop->default_skip_thr_answer() >= 0.0f && loop->default_skip_thr_answer() <= 1.0f);
        CHECK(loop->default_omega() >= 0.0f);
        std::printf(
            "[ok] loaded GGUF '%s' (d=%d, t_max=%d, defaults: passes=%d halt=%.3f skip_think=%.3f skip_ans=%.3f omega=%.3f)\n",
            gguf_path.c_str(), loop->d_model(), loop->t_max(),
            loop->default_passes(), loop->default_halt_thr(),
            loop->default_skip_thr_think(), loop->default_skip_thr_answer(), loop->default_omega());
    }

    std::printf("test-recurrent-loop: ALL PASSED\n");
    return 0;
}
