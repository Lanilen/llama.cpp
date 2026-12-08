#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <unordered_set>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    // drops the reserved and cached graphs, so the next ubatch builds and reserves them again (MoD's dictionary)
    void graph_invalidate();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_inject_skip_swa(bool value);
    void set_dspark_forced(int32_t n);
    void set_prompt_end(llama_pos end);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // Recurrent-depth loop sidecar
    bool    loop_load(const std::string & path);
    void    loop_set_config(const llama_loop_config & cfg);
    void    loop_set_in_think(bool in_think);
    int32_t loop_last_passes()    const { return loop_last_passes_val; }
    bool    loop_last_skipped()   const { return loop_last_skipped_val; }
    float   loop_last_halt_prob() const { return loop_last_halt_prob_val; }
    float   loop_last_step_norm() const { return loop_last_step_norm_val; }

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    llm_graph_result * process_ubatch_loop_phase(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                              bool   apply_mctx,
                     const float *   anchor_in,
                     const float *   m_prev_in,
                       ggml_status & ret);

    llm_graph_result * process_ubatch_loop(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                            size_t   token_offset,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

    const llama_moe_cache * get_moe_cache() const { return moe_cache.get(); }
    llama_moe_cache * get_moe_cache() { return moe_cache.get(); }
    void get_graph_cache_counters(int64_t & n_made, int64_t & n_graphs_reused) const { n_made = n_graph_slots_made; n_graphs_reused = n_reused; }

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler can serve any graph of up to max_nodes nodes
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload
                && max_nodes  <= other.max_nodes;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;

    // --moe-cache-resize: the compute buffers are reserved for large batches (prompts) with the MoE cache released,
    // or for the small batches of generation with the cache in device memory
    int64_t resize_small_max = 0;    // batches of up to this many tokens use the small reserve, 0 = no resize
    bool    moe_resize_large = true; // the current reserve is for large batches
    int64_t moe_resize_batch = 0;    // --moe-cache-batch: the largest batch tried for the small reserve, 0 = n_ubatch
    bool    moe_resize_fitted = false;
    int64_t moe_resize_gen   = 0;    // tokens of small batches since the cache came back, before moe_resize_fit
    bool    moe_scratch_grown = false; // a batch larger than the hot spare's ran with the small reserve
    bool    moe_resize_wait = false;   // the context without the cache has yet to pick the batch of the small reserves
    bool    moe_resize_follower = false; // a context without the cache that follows the one with it

    // reserve the compute buffers for small batches again
    void resize_to_small();

    // free the scratch the backends keep between graphs, which the largest batch so far sized (the Vulkan backend's
    // preallocated buffers: a GB after a deep prompt at -ub 8192); the scheduler's buffers do not count it, so with it
    // the cache does not fit any more and the driver moves memory to the host
    void release_scratch();

    // the small reserve for the largest batch, from n_max down by halves to n_min, whose compute buffers fit in the free
    // memory of the GPUs; returns that batch size. plan: only measures each batch for the context without the cache that
    // shares the memory, which then picks the batch that fits both, and keeps the reserve of n_min until then
    int64_t moe_resize_fit(int64_t n_max, int64_t n_min, bool plan = false);

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<float> moe_hidden_buf; // the newest token's input of a layer the MoE predictor reads
    std::vector<int32_t> moe_picks_buf; // LLAMA_OFFLOAD_PREFETCH: a layer's selections read back after the compute

    // LLAMA_WINDOW_TIMING: host time of the batches that output all their tokens, by step and length, printed when the context is freed
    // LLAMA_WINDOW_TIMING=2: the other batches too (a prompt's), as one more kind with their tokens
    struct decode_timing {
        enum step { SETUP, BUILD, GRAPH, INPUTS, BEFORE, COMPUTE, HIDDEN, UPDATE, EXTRACT, N_STEPS };   // GRAPH: the scheduler's allocation
        static constexpr int N_KINDS = 5; // 1, 2, 3, 4 tokens, longer; then the batches that do not output all their tokens

        bool    enabled = false;
        bool    prompts = false;
        bool    built   = false;
        int64_t t_last  = 0;
        int64_t t_cur[N_STEPS] = {};
        int64_t t_sum[N_KINDS + 1][N_STEPS] = {};
        int64_t n[N_KINDS + 1]       = {};
        int64_t n_built[N_KINDS + 1] = {};
        int64_t n_prompt_tokens      = 0;

        void begin();
        void lap(step s);
        void end(int64_t n_tokens, int64_t n_outputs);
        void print(bool with_moe_cache) const;
    } dt;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        // each sequence's chain as its samplers' kinds (iface): a new chain of the same kinds builds the same graph
        // shape, so set_sampler keeps the scheduler and rebuilds only the graphs (the server makes a chain a request)
        std::map<llama_seq_id, std::vector<const llama_sampler_i *>> kinds;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // LLAMA_GRAPH_CACHE=N: a scheduler and graph of its own for each of up to N small batch lengths (of up to
    // LLAMA_GRAPH_CACHE_TOKENS tokens, 16), so that a verify batch of another length than the last one reuses its graph
    // instead of rebuilding and reallocating it (3 + 11 ms on a 1920X, and the compute after a reallocation up to 12 ms
    // slower); the main scheduler keeps everything else. The slots go with every re-reserve.
    struct graph_slot {
        ggml_backend_sched_ptr sched;
        llm_graph_result_ptr   res;
        uint32_t n_tokens    = 0;
        bool     has_outputs = false;
        bool     active      = false;   // res holds a graph allocated in sched
        int64_t  last_used   = 0;
    };
    std::vector<graph_slot> graph_slots;
    int                     graph_cache_n          = 0;
    uint32_t                graph_cache_max_tokens = 16;
    int64_t                 graph_cache_clock      = 0;
    int64_t                 n_graph_slots_made     = 0;
    ggml_backend_sched_t    sched_cur = nullptr;   // the scheduler of the ubatch being or last processed: a slot's, else the main one

    ggml_backend_sched_t   sched_active() const { return sched_cur ? sched_cur : sched.get(); }
    ggml_backend_sched_ptr make_sched(size_t max_nodes, bool parallel);
    graph_slot *           graph_slot_for(const llama_ubatch & ubatch);
    void                   graph_slots_clear();
    void                   sched_drop();   // the main scheduler and the slots
    void                   graph_results_drop();   // no cached graph is reused: the next batch builds its graph again

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // LLAMA_OFFLOAD_PREFETCH=1: a released batch's host experts go whole into a ring of device slots of their own
    // (outside the compute buffer, so no drain), the op reads them there; see sched_copy_experts
    struct offload_prefetch_info {
        bool init = false;
        bool on   = false;
        size_t slot_size = 0;
        std::vector<ggml_backend_buffer_t> bufs;
        std::vector<ggml_tensor *>         slots;
        std::vector<ggml_backend_event_t>  events;
        ggml_context * ctx = nullptr;
        int64_t n = 0;           // the copies so far
        int64_t j = 0;           // the copies since the slots were made (the ring's position)
        int64_t n_fallback = 0;  // tensors it left to the other paths
        int64_t t_wait_us = 0;   // waiting for a slot's last op
        int64_t t_copy_us = 0;   // in the copies
        const ggml_cgraph * cur_graph = nullptr; // the split whose inputs are being copied
        bool   main_used = false;
        size_t tail_used = 0;
        void free_all() {
            for (auto * e : events) { ggml_backend_event_free(e); }
            for (auto * b : bufs)   { ggml_backend_buffer_free(b); }
            if (ctx) { ggml_free(ctx); }
            events.clear(); bufs.clear(); slots.clear(); ctx = nullptr;
        }
    };
    offload_prefetch_info offload_prefetch;
    bool prefetch_copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // the expert tensors of inkling2_loop that several layers run (its loop), see sched_copy_experts
    std::unordered_set<const ggml_tensor *> shared_exps;
    bool shared_exps_init = false;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_out, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused

    // the MoE cache uses the backends and the scheduler (its background uploads, at exit), so it is declared last: the
    // members go in reverse order, and when the constructor throws (a compute buffer that does not fit) the destructor's
    // body, which resets it first, does not run; declared before the backends it was destroyed after them (a crash)
    llama_moe_cache_ptr moe_cache;

    // Recurrent-depth loop sidecar (declared after `backends` so device buffers are freed before backends)
    llama_loop_config           loop_cfg;
    llama_loop_exec_state       loop_state_cur;
    bool                        loop_in_think           = false;
    int32_t                     loop_last_passes_val    = 1;
    bool                        loop_last_skipped_val   = false;
    float                       loop_last_halt_prob_val = 0.0f;
    float                       loop_last_step_norm_val = 0.0f;
    std::unique_ptr<llama_loop> loop_adapter;

    struct loop_prof_stats {
        bool    enabled      = false;
        int64_t n_tok        = 0;
        int64_t n_core_p     = 0;
        int64_t snap_us      = 0;
        int64_t p0_us        = 0;
        int64_t p0_read_us   = 0;
        int64_t skip_us      = 0;
        int64_t restore_us   = 0;
        int64_t core_p_us    = 0;
        int64_t core_read_us = 0;
        int64_t halt_us      = 0;
        int64_t coda_us      = 0;
    };
    loop_prof_stats loop_prof;

    // Persistent on-GPU snapshot buffers for shared_gdn single-committed-state core passes
    // (eliminates per-token 12 MiB host mmap + PCIe bounce on 9B models)
    struct loop_recr_snap_state {
        ggml_context_ptr                 ctx;
        ggml_backend_buffer_ptr          buf;
        std::vector<const ggml_tensor *> live_src;
        std::vector<ggml_tensor *>       live_dst;
        std::vector<const ggml_tensor *> snap_src;
        std::vector<ggml_tensor *>       snap_dst;
        const void *                     bound_mr   = nullptr;
        int32_t                          core_start = -1;
        int32_t                          core_end   = -1;
        void clear() {
            live_src.clear();
            live_dst.clear();
            snap_src.clear();
            snap_dst.clear();
            buf.reset();
            ctx.reset();
            bound_mr   = nullptr;
            core_start = -1;
            core_end   = -1;
        }
    };
    loop_recr_snap_state loop_recr_snap;

    // Per-phase cached schedulers & graphs for single-token recurrent-loop decode (eliminates
    // 4-5x/token build_graph + sched_alloc_graph rebuilds)
    struct loop_phase_slot {
        llama_loop_phase       phase       = LLAMA_LOOP_PHASE_FULL;
        int32_t                pi          = -1;
        int32_t                ri          = 0;
        bool                   coda_on     = false;
        uint32_t               n_tokens    = 0;
        bool                   has_outputs = false;
        bool                   active      = false;
        ggml_backend_sched_ptr sched;
        llm_graph_result_ptr   res;
    };
    std::vector<loop_phase_slot> loop_phase_slots;

    // Persistent host scratch buffers for process_ubatch_loop
    std::vector<float> loop_buf_anchor;
    std::vector<float> loop_buf_m0;
    std::vector<float> loop_buf_m_final;
    std::vector<float> loop_buf_m_prev;
    std::vector<float> loop_buf_m_before;
    std::vector<float> loop_buf_m_p;
};
