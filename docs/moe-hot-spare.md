# MoE hot spare cache (experimental)

> **Part of the [Polaris Anniversary Fork](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md), tuned for one
> home lab:** the 1920X + R9700 and the 1920X + RX480x2, running Qwen3.8-Flash-Next with its experts in system memory,
> and a 14600KF + RTX 4070 Ti for development and tests, all with the Vulkan backend. Some changes work around the
> RX 480's Vulkan driver and could make other GPUs slower where they collide with features that modern GPUs use.
> [Changes that apply without any option](#changes-that-apply-without-any-option) lists what runs for everyone and how
> to switch it off.

When the experts of a MoE model stay in host memory (`--cpu-moe`, `--n-cpu-moe`), the CPU computes every selected
expert of every token while the GPUs wait. The hot spare cache keeps a copy of the most used experts in the free VRAM
of the GPUs: each layer runs its resident experts on its GPU while the CPU computes the others, and the two results are
added. A missing expert costs nothing extra: it runs on the CPU as before.

```bash
llama-server -m model.gguf -ngl 99 --cpu-moe \
    --moe-cache-mode hot-spare --moe-cache-mib 8000 --moe-cache-resize
```

With several GPUs a list gives each its size (`--moe-cache-mib 5150,3050`), and Flash-Next keeps the experts of all its
layers on the CPU with `-ncmoe 49`. This guide has the mechanism, the options and variables, how to size the cache and
the tests. The full commands of the lab's two machines are in
[Setups](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#setups), and what each part is worth there is in
[the ladder](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#the-ladder), where this guide's "On the ladder"
numbers come from.

## Contents

- [How it works](#how-it-works)
  - [The problem](#the-problem)
  - [The hot spare](#the-hot-spare)
  - [Choosing the resident experts](#choosing-the-resident-experts)
  - [A learned predictor](#a-learned-predictor---moe-cache-predictor) (`moe-predictor`)
  - [The two branches at the same time](#the-two-branches-at-the-same-time)
  - [Work beside the MoE](#work-beside-the-moe) (`moe-predictor`)
  - [Looped models](#looped-models)
  - [Reads from the GPUs](#reads-from-the-gpus)
  - [The CPU's experts](#the-cpus-experts) (`moe-tuning`)
  - [Vulkan submits](#vulkan-submits-ggml_vk_flops_per_submit)
  - [Polling the GPU](#polling-the-gpu-ggml_vk_spin_wait) (`moe-tuning`)
  - [A graph per batch length](#a-graph-per-batch-length-llama_graph_cache) (`moe-tuning`)
  - [The compute queue on RADV](#the-compute-queue-on-radv)
  - [Fused adds on GPUs without fp16](#fused-adds-on-gpus-without-fp16)
  - [The mat-vec store](#the-mat-vec-store) (`moe-tuning`)
  - [Inkling 2's small ops](#inkling-2s-small-ops) (`moe-tuning`)
  - [Changes that apply without any option](#changes-that-apply-without-any-option)
  - [Changes without an option on `moe-tuning`](#changes-without-an-option-on-moe-tuning) (`moe-tuning`)
- [Prompts](#prompts---moe-cache-resize)
  - [Releasing and restoring the cache](#releasing-and-restoring-the-cache)
  - [Which batches keep the cache](#which-batches-keep-the-cache---moe-cache-batch)
  - [The fit with a draft context](#the-fit-with-a-draft-context) (`moe-predictor`)
  - [Medium prompts](#medium-prompts---moe-cache-jit) (`moe-predictor`)
  - [Shared jit slots](#shared-jit-slots-llama_moe_cache_jit_share) (`moe-tuning`)
  - [Splitting a prompt](#splitting-a-prompt-llama_moe_resize_split) (`moe-tuning`)
  - [The CPU's sum in kept batches](#the-cpus-sum-in-kept-batches-llama_moe_host_sum) (`moe-tuning`)
  - [The fit's steps and the draft's share](#the-fits-steps-and-the-drafts-share-llama_moe_resize_draft) (`moe-tuning`)
  - [Released prompts](#released-prompts-the-fast-expert-copies) (`moe-tuning`)
- [Speculative decoding with MTP](#speculative-decoding-with-mtp)
  - [The draft's catch-up](#the-drafts-catch-up) (`moe-tuning`)
- [Sizing the cache](#sizing-the-cache)
  - [Sizing with `--moe-cache-resize`](#sizing-with---moe-cache-resize)
  - [How many hits to expect](#how-many-hits-to-expect)
- [Tests](#tests)
  - [Tests on `moe-predictor`](#tests-on-moe-predictor) (`moe-predictor`)
  - [Tests on `moe-tuning`](#tests-on-moe-tuning) (`moe-tuning`)
- [Reference](#reference)
  - [Options](#options)
  - [Options on `moe-predictor`](#options-on-moe-predictor) (`moe-predictor`)
  - [Environment variables](#environment-variables)
  - [Environment variables on `moe-predictor`](#environment-variables-on-moe-predictor) (`moe-predictor`)
  - [Environment variables on `moe-tuning`](#environment-variables-on-moe-tuning) (`moe-tuning`)
  - [Tuning a machine](#tuning-a-machine) (`moe-predictor`)
  - [Tuning stages on `moe-tuning`](#tuning-stages-on-moe-tuning) (`moe-tuning`)
- [Measured](#measured)

## How it works

### The problem

With the experts in host memory, every MoE layer of a generated token goes: attention and router on the GPU, the
layer's input copied to the CPU, the selected experts computed on the CPU from system memory, the result copied back,
and the next layer on the GPU. The GPUs wait while the CPU works.

Upstream's MoE cache (`--moe-cache-mode lru`, the default mode, [docs/moe-cache.md](moe-cache.md)) keeps experts in
VRAM. A selected expert that is missing is uploaded before the layer runs on the GPU, or, for a share of the misses
(`--moe-cache-cpu-share`), computed on the CPU. An upload takes the link's time for the expert's size, and the layer
waits for it. The hot spare is another mode of the same cache, in which no miss waits for an upload. How the two
compare at the same memory is in
[The fork and upstream](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#the-fork-and-upstream).

### The hot spare

In hot spare mode each MoE layer of a small batch (up to 32 tokens) has two branches in the graph:

- the **cache branch** runs on the layer's own GPU, over banks of slots that hold the resident experts: a matrix
  multiplication by slot id, where the selected experts that are not resident get id `-1` and are skipped;
- the **CPU branch** runs the other selected experts from host memory, with the resident ones skipped the same way.

Each selected expert runs in exactly one branch and is zero in the other, so adding the two outputs gives every
expert's output, which is then weighted and summed as usual. Small per-layer maps (one in host memory for the CPU
branch, two on the GPU) say which branch owns each expert.

The result matches running all the experts on the CPU up to floating-point rounding: the GPU computes the resident
experts with its own kernels, which round differently from the CPU's, and the weighting and the sum can run on another
device, in another order. Results can differ in the last bits, and greedy generations can drift apart over long
outputs.

By default each layer's experts are cached on the GPU of that layer, so that its activations never travel between GPUs;
`--moe-cache-mib N1,N2` gives each GPU its own size, and `--moe-cache-device` puts the cache of all layers on one
device. Larger batches (prompts) use most experts of a layer; how they run is in
[Prompts](#prompts---moe-cache-resize).

**On the ladder** (rung 3, the hot spare with `--moe-cache-resize`, against the same build without a cache): a verify
step 24% shorter on the 1920X + RX480x2, and 44% (Q4) and 42% (Q6) shorter on the 1920X + R9700.

### Choosing the resident experts

A small CPU operation counts each layer's selections. Between ubatches the cache:

- updates a decayed score per expert (`--moe-cache-half-life`);
- replaces the weakest resident experts by stronger ones when the difference is larger than `--moe-cache-margin`, up
  to `--moe-cache-budget` MiB of uploads per token (empty slots are filled without counting);
- after a prompt, rebalances once without a budget, unless it started from a hot file;
- after the first `--moe-cache-refill` generated tokens, rebalances once more from those tokens alone (the refill).

A full rebalance moves up to the whole cache in one step, and generation waits for its copies.
`LLAMA_MOE_CACHE_REFILL_BG=1` runs it in the background over the next ubatches instead, and `--moe-cache-refill 0`
turns the refill off.

A saved set from one kind of work (code, chat, a language) is a good start for the same kind of work: run once with
`--moe-cache-save code.hot`, then start later runs with `--moe-cache-hot code.hot`.

Uploads do not stop generation. The generation thread records them into a background batch on the GPU's transfer
queue, from pinned staging memory of that GPU, and worker threads copy the experts into the staging memory. The batch
is submitted at the next update, and its experts count as resident once it is done, a ubatch or two later. An evicted
expert leaves at once.

### A learned predictor: `--moe-cache-predictor`

*Branch `moe-predictor`.*

The decayed scores look back. A predictor file looks ahead: a small learned model that ranks each layer's experts by
how often the router will select them over the next tokens, from the input of a few layers at the newest token and
counts of the selections so far. With one:

- **at each answer's start** it predicts from the prompt's last token, and its experts replace the others in a
  background rebalance; after a release (`--moe-cache-resize`) the restore uploads the predicted set;
- **every 16 generated tokens** (the file says) it predicts again, and the budgeted refresh ranks by that prediction
  instead of the scores;
- **the refill is off** unless set (`--moe-cache-refill N`);
- **`--moe-cache-predictor-answer-gain G`** limits the answer's start to the swaps that bring at least G more of the
  predicted selections: many where the topic changed, few in the next turn of the same work. Both of the lab's setups
  use 8;
- **`--moe-cache-predictor-answer-cap N`** is a fixed limit instead: the N best swaps, the rest left to the budget;
- **`--moe-cache-predictor-start FILE`**, a second file, predicts from a turn's text before its prompt runs, so its
  experts upload while a short prompt computes.

The predictor, its options and variables, its training, the file format and its results are in
[docs/moe-predictor.md](moe-predictor.md).

### The two branches at the same time

On its own, the scheduler would run the cache branch together with the layer's attention, and the CPU's input copy
would wait for both. The cache branch is marked as a split of its own (`ggml_backend_sched_set_tensor_overlap`).
Upstream's input prefetch (`ggml_backend_sched_prefetch_inputs`) then reads the CPU split's inputs before the cache
branch is launched, and the CPU computes its experts while the GPU computes the resident ones. `GGML_SCHED_OVERLAP=0`
turns the boundary off.

The ops of the cache branch are placed on the cache device so that the activations stay there, but only those the
device runs: Vulkan, for one, runs a `SCALE` only on a contiguous input, and Inkling 2's activation scales a strided
view of the fused gate and up output. Such an op is left to the scheduler, which runs it on a backend that has it.

### Work beside the MoE

*Branch `moe-predictor`.*

The cache branch is short (about 80 µs a layer for a 3-token verify of Flash-Next on the 1920X + R9700, against about
500 µs of CPU experts), so the GPU mostly waits for the CPU. A model can give `build_moe_ffn` tensors that read the
MoE's input but not its output (`moe_side`, set just before the call). With the hot spare they join the cache branch,
so the GPU computes them in that wait and not after the CPU's experts.

- Flash-Next (`qwen4exp`) gives its shared expert, with its sigmoid gate, and the inject product of the FFN's
  hyper-connection. Without this, Qwen3-Next style models compute the shared expert after the MoE, in the split that
  waits for the CPU.
- The tensors join only when their weights are on the cache's device. Otherwise, and without the hot spare, they are
  computed where they are first used.
- The kernels and their inputs are the same, so the logits are too. `LLAMA_MOE_SIDE=0` turns it off, to compare.

Measured on the 1920X + R9700 against `LLAMA_MOE_SIDE=0` (`llama-server`, an MTP draft with 2 drafts, temperature 0,
four runs each): a pass of the model takes 3.2 ms less with both quants, 61.8 → 58.6 ms on UD-Q4_K_XL and 75.9 → 72.7
ms on UD-Q6_K_XL, and answers come 4.6% and 3.5% faster. In a single-token verify, the CPU's wait for the GPU goes from
11.9 to 8.7 ms (Q4).

### Looped models

A looped model runs some layers more than once a token. Inkling 2 Mini (`inkling2_loop`) runs its layers 6 to 17 three
times; the later passes are cache slots 24 to 47, each with its own attention and state, that reuse the core's
weights. The hot spare finds such slots by their expert tensors and gives them the resident set of the layer they
reuse:

- One set of slots, maps and scores per physical layer: an expert resident for one pass serves the others, takes one
  slot, and the selections of every pass count for it.
- `--moe-cache-jit` uploads for the first pass only. The scheduler copies a map to the device once per graph, so a
  later pass would read the first pass's uploads after the next layer reused their slots. The later passes of a batch
  the jit serves take the scheduler's offload instead, as large batches do without the jit.
- `--moe-cache-mode lru` keeps a layer per pass, as before: its lookups upload during the graph.
- A predictor must name the physical layers ([docs/moe-predictor.md](moe-predictor.md)); one made for the slots is
  ignored, with a warning.

The scheduler's offload of host experts for a large batch copies the experts the batch selects, and copies each weight
to a device once per graph, at its first use. An expert tensor that several layers run is copied whole, so its later
passes find every expert they select. Upstream copies every expert tensor of `inkling2_loop` whole
([#32807](https://github.com/ggml-org/llama.cpp/pull/32807)); the fork keeps that to the tensors the loop shares, so the layers
that run once copy only their selected experts, through `LLAMA_OFFLOAD_FAST`'s staging memory when it is on.

**Prompts, with the experts in host memory.** Those whole copies live until the last pass that runs them, so a looped
layer's experts stay copied through all three: a prompt's ubatch of 512 asks for a compute buffer of about 8.5 GB
(Inkling 2 Mini, a 4-bit quant, `-c 2048`). RADV lets such a buffer spill into system memory; NVIDIA's driver
refuses it, with or without resize. `--no-op-offload` leaves a large batch's experts where they are, and the buffer is
then 0.65 GB at `-c 16384` (1.9 GB before the fused chains' inner nodes lost their memory, [below](#inkling-2s-small-ops)). The hot spare then runs prompts itself, given `--moe-cache-resize`, a large
`--moe-cache-batch` and `-b` equal to `-ub`: resize decides on the whole batch the server hands over, so with the
default `-b 2048` a long prompt would release the cache and leave its experts all to the CPU. `--moe-cache-mode lru`
needs small ubatches instead (`-ub 16`). The setups are in
[docs/inkling2-mini.md](https://github.com/Lanilen/llama.cpp/blob/polaris/docs/inkling2-mini.md).

### Reads from the GPUs

Every split that runs on the CPU first reads its inputs from the GPUs. The prefetch reads the ones an earlier split
computed. It can't read the ones the split just before computed (an MTP head with its experts on the CPU reads the
layer's output that way), and a synchronous read of those would go through Vulkan's transfer queue and wait behind the
expert uploads queued there. The scheduler queues such reads as asynchronous reads on the GPU's compute queue and waits
once per GPU (`GGML_SCHED_ASYNC_READS=0` restores the synchronous reads). On Vulkan, an asynchronous read into memory
that is not pinned for that GPU gets its own part of a staging ring, and its copy runs when the GPU or the event is
synchronized; the prefetch's reads go through it too.

### The CPU's experts

*Branch `moe-tuning`.*

With the cache, the CPU's experts are the largest part of a pass that the GPU waits for. They read weights that aren't
in the CPU's caches: on the 1920X (73.5 GB/s of RAM at 12 threads), with the settings below, they read at 45–50 GB/s,
against 96–150 GB/s for the same kernels on weights already in the CPU's caches. A pass hands each MUL_MAT_ID only 2–5
missed experts, so how that work starts, is cut and ends counts as much as the kernels:

- **`GOMP_SPINCOUNT=30000000`** (GCC's OpenMP, not this fork's setting). libgomp, which ggml-cpu uses on Linux, spins
  about 1 ms before a thread sleeps: about the gap between two layers' CPU work, so the threads wake ~30 µs late every
  layer. This keeps them spinning ~32 ms, then they sleep. libgomp reads it at start, so it goes in the server's
  environment. ggml-cpu sets `KMP_BLOCKTIME`, but that only affects LLVM's and Intel's OpenMP, and
  `OMP_WAIT_POLICY=active` does as well but never sleeps.
- **`GGML_CPU_MMID_FLAT=C`.** By default each thread of MUL_MAT_ID reads a slice of each expert in turn (~54 rows of
  one 0.9 MiB expert, then the next). With this, the rows of all active experts are lined up and handed out in
  chunks of C rows, taken dynamically, for up to 8 tokens per expert. The logits don't change.
- **`GGML_CPU_MMID_GLU=1`** (with `GGML_CPU_MMID_FLAT`, batches of up to 8 tokens) makes one op of three: the CPU
  computes each chunk's gate and up rows together and writes silu(gate)·up, instead of two MUL_MAT_IDs and a GLU. The
  result is the same up to the GLU's rounding.
- **`GGML_CPU_MMID_FFN=1`** (with `GGML_CPU_MMID_FLAT`) adds down to the same op, with no barrier between the two
  halves. The real dependency is per expert: the thread that finishes an expert's last gate/up chunk converts its GLU
  rows for down's dot product and marks it ready, and a thread out of gate/up chunks takes down chunks of ready experts
  instead of waiting for the slowest thread. The result is the same as with the GLU fusion alone.
- **`GGML_CPU_OP_STATS=1`** prints, per batch size at exit, each CPU op's wall time, its threads' work and the time
  before they start, and MUL_MAT_ID's experts and GB/s by weight type. Graphs without a MUL_MAT_ID (an output head
  kept on the CPU) get a group of their own, and MUL_MAT counts its weights' bytes too.
  `GGML_CPU_OP_STATS_SKIP=N` leaves out the first N graphs (their first touches of the weights).

Both setups use all four settings, with chunks of 128 rows. Measured one at a time on the 1920X + R9700, in Flash-Next
verify batches of 1 / 3 / 8 tokens: the gate/up fusion against the chunks alone, −2.8 / −3.5 / −5.9% on Q4 and −1.5 /
−4.0 / −1.6% on Q6; with down in the same op, against the gate/up fusion, −2.1 / −5.2 / −4.6% on Q4 and −3.3 / −1.3 /
−1.4% on Q6, the CPU's work a layer 8–11% shorter on Q4 and 3–7% on Q6.

The chunks don't suit every CPU. On the 14600KF + RTX 4070 Ti (6 performance and 8 efficiency cores, 10 threads),
Qwen3-Coder-30B-A3B entirely on the CPU wrote the same text at 6.36 tok/s with 128 against 7.07 without (one run each).
The tuning script's `omp-spin` and `cpu-chunks` stages search the first two settings and keep the chunks off where they
lose ([Tuning stages on `moe-tuning`](#tuning-stages-on-moe-tuning)). What was tried for this op and not kept is in
[FORK.md](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#tried-and-not-kept).

**On the ladder** (rung 7, the four settings together): a verify step 13.8% shorter on the 1920X + RX480x2, where the
CPU computes a third of the selected experts, and 8.0% (Q4) and 8.7% (Q6) shorter on the 1920X + R9700, where it
computes a fifth (Q4) and a quarter (Q6).

### Vulkan submits: `GGML_VK_FLOPS_PER_SUBMIT`

The Vulkan backend submits a graph's work in pieces so that the GPU starts while the rest is recorded. Upstream's rule:
a graph under 1 GFLOP is submitted once, and a larger one is cut at 1/40 of the previous graph's flops, at least every
100 MFLOP. This fork also submits once any graph within one submit's node limit (100 nodes,
`GGML_VK_MAX_NODES_PER_SUBMIT`).

With the experts on the CPU a pass is many splits, each a small graph. A layer graph of ~1 GFLOP (a 3-token verify of
Flash-Next) recorded as one submit keeps the GPU idle while it is recorded, and the CPU side of the layer then waits
for the GPU. `GGML_VK_FLOPS_PER_SUBMIT=N` is a fixed size for every graph, the small ones included (0 = no cut by
flops). The size that suits depends on the GPU: 100000000 on the R9700, 25000000 on the RX 480s.

Measured on the 1920X + R9700 with 100M against upstream's rule: Flash-Next Q4 verify batches of 1 / 3 / 8 tokens take
37.1 / 54.4 / 93.6 ms against 36.7 / 55.3 / 96.6 (Q6 at 3 / 8 tokens: 72.9 / 125.4 against 74.6 / 130.3). In the server,
where the draft head's graphs come between the verify decodes, the verify decode takes 46.9 ms a pass against 50.5, and
the CPU side of a layer waits for the GPU 7 ms a verify graph instead of 14.

### Polling the GPU: `GGML_VK_SPIN_WAIT`

*Branch `moe-tuning`.*

With asynchronous reads and the overlap, the host blocks on the GPU once a layer, for the main split's end and the CPU
split's reads. A blocking wait returns through an interrupt and the scheduler. `GGML_VK_SPIN_WAIT=N` polls the
semaphore for up to N µs before blocking; it is off by default. On the 1920X + R9700 with N = 2000 and the fused expert
FFN, Flash-Next Q4 verify batches of 1 / 3 / 8 tokens are 1.7 / 1.1 / 2.6% faster: about 10 µs a layer, the wake-up of
that one wait.

### A graph per batch length: `LLAMA_GRAPH_CACHE`

*Branch `moe-tuning`.*

A ubatch of another length than the last one can't reuse the previous graph: the context rebuilds it and the scheduler
reallocates it, 14–21 ms on the 1920X. Speculative decoding verifies batches of varying length whenever the draft count
varies. `LLAMA_GRAPH_CACHE=N` keeps up to N schedulers, each with the graph of one small batch length (up to
`LLAMA_GRAPH_CACHE_TOKENS` tokens, 16) and its own compute buffers (about 50 MiB of device memory each on the R9700),
the least recently used one replaced. The main scheduler takes everything else, and all of them go when the context
reserves again. It is off by default.

On the 1920X + R9700 with Flash-Next Q4, verify batches alternating 1, 2, 3 and 4 tokens take 50.0 / 54.3 / 66.7 / 70.4
ms without it and 34.1 / 40.0 / 45.5 / 52.7 with it, the same as in uniform blocks. The logits of 1-token batches are
identical; 3-token batches differ within placement noise.

**On the ladder** (rung 8: the submit size, `GGML_VK_SPIN_WAIT=2000` and `LLAMA_GRAPH_CACHE=8` together): a verify step
5.0% shorter on the 1920X + RX480x2; on the 1920X + R9700 it moves by −7.3% (Q4) and −5.9% (Q6).

### The compute queue on RADV

Nothing of the fork's: two variables of upstream's backend and of Mesa's driver that belong together on an AMD card.

RADV offers two queue families that compute: the graphics family, with one queue, and a compute family, with four.
Upstream's backend computes on the compute family and transfers on a family that only transfers. RADV offers none of
those by default, so the transfers fall back to the graphics family. `GGML_VK_ALLOW_GRAPHICS_QUEUE=1` makes the backend
compute on the graphics family, and the two swap: compute submits are faster there, but the transfers then run on the
compute family. `RADV_PERFTEST=transfer_queue` makes the driver offer a transfer family (on the R9700 with Mesa 25.2,
not on the RX 480s); the backend takes it, and the switch then moves the compute queue alone.

Background uploads of 16–128 MiB on the 1920X with `llama-upload-bench`:

| transfers on | R9700 | RX 480 |
| --- | --- | --- |
| the graphics family (the default) | 13.3–14.1 GB/s | 5.6–5.7 GB/s |
| the compute family (the switch alone) | 6.4–6.8 | 5.6–5.7 |
| RADV's transfer family, with or without the switch | 13.1–14.0 | not offered |

So the rule depends on the card:

- **On the R9700, set both or neither.** With the switch alone the cache's uploads run at half speed: on the 1920X +
  R9700 with Flash-Next, a cache restore takes 3.3 s instead of 2.3, and the prompts of a set of requests take 18% (Q4)
  and 21% (Q6) longer. The transfer family alone changes nothing beyond the spread between passes. With both, the
  cache's swaps during generation don't run on the slow family either.
- **On an RX 480, the switch alone.** Its uploads are as fast on either family, so the switch costs the cache nothing.
  It also pays for a model whole on one RX 480
  ([Setups](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#setups)).

`RADV_PERFTEST` marks features the driver doesn't turn on by default.

**On the ladder** (rung 9, the switch on the RX 480s and both variables on the R9700): a verify step 2.3% shorter on the
1920X + RX480x2; on the 1920X + R9700 it moves by −4.5% (Q4) and −3.6% (Q6).

### Fused adds on GPUs without fp16

Vulkan fuses chains of f32 adds (the sum of the experts' outputs, adds before an RMS norm) into one dispatch. Upstream
requires `shaderRoundingModeRTEFloat16` for it, which GPUs without fp16 arithmetic (GCN cards such as the RX 480) lack.
The f32 variants use no rounding mode, so this fork enables them there. With them on, a profile of an RX 480 shows
`MULTI_ADD` about once per layer and token.

On the RX 480 (RADV: `maxPushConstantsSize` 256, no fp16 rounding modes, subgroup arithmetic and shuffle) the fused
adds are the only fusion its hardware turns off. The other unfused patterns with Qwen3.8-Flash-Next do not depend on
the GPU: the norm+mul+rope fusion handles normal and neox RoPE only (the model uses interleaved multi-section RoPE),
the fused QSA top-k is skipped by design for small k (64–128 here), and the matmul+add patterns do not occur in this
model's graph.

On these cards the fused adds alone gain little: the GPU's time is in the dense matrix-vector products, not in the
number of dispatches. Other GPUs may differ: compare a run with `GGML_VK_DISABLE_FUSION=1` or
`GGML_VK_DISABLE_MULTI_ADD=1` against one without.

### The mat-vec store

*Branch `moe-tuning`.*

A mat-vec MUL_MAT followed by a SCALE and a SiLU or sigmoid runs as one dispatch, the scale and the activation in the
mat-vec's store (`mm_post` in the shaders). Flash-Next has 97 of them a pass, the down projections of its
hyper-connections. The fused path gives the same logits as the unfused one. On the 1920X + R9700 it saves 194 dispatch
groups a pass: within noise at the usual settings, and 1.5–2.7% where the GPU's work is exposed (one submit per split).
`GGML_VK_DISABLE_MM_POST=1` turns it off. It fuses only where the plain mat-vec runs: up to 8 columns, or 4 with
coopmat2 (NVIDIA), past which the matmul runs. Until 2026-11-25 the check took 8 on coopmat2 as well, so 5 to 8 columns
lost the scale and the activation there.

### Inkling 2's small ops

*Branch `moe-tuning`.*

Inkling 2 Mini's layers are full of small ops: a depth mix over the earlier blocks before attention and before the
experts, row clips of q, k and the relative-position query, short convolutions on k, v and the outputs, and in the
looped layers controllers between passes. A generated token ran about 7,000 dispatches, and two of its ops left the
GPU. Twenty changes, the last seven for prompt batches:

| change | what it does | switch |
| --- | --- | --- |
| SCALE through the strides | Inkling's SITU activation scales the gate and up halves of the merged gate_up, which are views. Vulkan's SCALE took only contiguous tensors, so the scheduler ran those scales on the CPU, 96 a token, and split a decode into 194 graphs. SCALE now reads and writes through the strides, as the other unary ops do. Upstream made the same change on its own ([#32735](https://github.com/ggml-org/llama.cpp/pull/32735)), and its version is the one in the fork now | none |
| the depth mix's blocks normalized once | in the graph: each block is normalized once and kept, not at every mix that reads it (120 mixes a token) | none |
| MUL_MAT → tanh or sigmoid | the loop controllers' gain and forget and the attention gate, in the mat-vec's store ([above](#the-mat-vec-store)) | `GGML_VK_DISABLE_MM_POST=1` |
| the row clip | MUL, SQR, SUM_ROWS, SQRT, SCALE, FILL, DIV, CLAMP and MUL, a row clipped to an L2 norm after an optional per-channel scale, in one shader (`clip_rows.comp`) | `GGML_VK_DISABLE_CLIP_ROWS=1` |
| the convolution's residual and scale | SSM_CONV, RESHAPE, ADD and SCALE, as a mode of the conv shader | `GGML_VK_DISABLE_CONV_RES=1` |
| the router in TOPK_MOE | sigmoid, bias, top-k and the weights normalized by their sum in upstream's TOPK_MOE shader, 8 dispatches to 2: Inkling adds an epsilon to the sum (`expert_weights_norm_eps`, a SCALE where the pattern has a CLAMP), which the shader now takes; and MUL_MAT → sigmoid leaves a router's sigmoid to TOPK_MOE (GLM-5.3-Flash's router too) | none |
| the depth mix of one token | RMS_NORM, CONCAT, TRANSPOSE + CONT, MUL_MAT, SOFT_MAX and MUL_MAT in one shader (`depth_mix.comp`, a workgroup a token: the current state's norm, every state's scores against each query, the softmax, the mix); for one token the graph also drops the query's REPEAT | `GGML_VK_DISABLE_DEPTH_MIX=1` |
| copies and fills a token does not need | in the graph: no CONT of a view that is already one contiguous row (the loop's messages, the mixed Q, K and V inputs), a SWA layer's one mixed input copied once and not three times, the zero sinks filled once a graph, the relative-bias table padded once for each weight (the passes of a looped layer share it), and each attention mask cast to F32 once a graph in batches of up to 16 tokens. After [fast-inkling-mac](https://github.com/newideas99/Fast-Inkling-Mac-Uncensored)'s graph trims (its `patches/0002`) | none |
| the loop controllers' blend | `cur - forget*cur + gain*message`, MUL, SUB, MUL and ADD, in one elementwise shader (`ctrl_blend.comp`), each step rounded as the separate ops round it. The graph puts the operands first so that the four follow one another, and the Vulkan graph's reordering keeps them together. After [fast-inkling-mac](https://github.com/newideas99/Fast-Inkling-Mac-Uncensored)'s INKLING_CTRL | `GGML_VK_DISABLE_CTRL_BLEND=1` |
| the loop controllers' input | the norm of `[cur; message]`, CONCAT along dim 1 and RMS_NORM, as a mode of the norm's own shader that reads each row from its source (`rms_norm.comp`, `RMS_NORM_CONCAT_FUSION`): the same block sizes and reduction, so the pair rounds as before, to the bit. After fast-inkling-mac's CTRL_IN | `GGML_VK_DISABLE_CONCAT_RMS_NORM=1` |
| the short convolution from its two inputs | the window `[past; cur]` read in place from its two sources instead of a CONCAT, the recurrent state written by the conv instead of a CPY, the conv, and for the full-attention layers' k and v the input-dependent taps lag by lag (in the graph: one transposed copy of the window and a view for every lag, in place of a copy for every lag), the residual and the scale, all in one shader (`conv_split.comp`). One token's only: there the result may take `cur`'s memory, each thread reading its own token. The graph puts the taps and `cur` first and the whole run in one place, and the Vulkan graph's reordering keeps it together. Each step rounds as the separate ops do. After fast-inkling-mac's INKLING_CONV | `GGML_VK_DISABLE_CONV_SPLIT=1` (the plain conv then takes the conv's residual and scale above) |
| the experts' SITU activation | `beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)`, the SCALE, TANH, SCALE, SIGMOID, MUL, SCALE, TANH, SCALE and MUL over the two halves of the merged gate_up, in one elementwise shader (`situ.comp`), each step written as its own shader writes it. The graph puts the two halves' views first, and the Vulkan graph's reordering keeps the nine together. After fast-inkling-mac's INKLING_SITU | `GGML_VK_DISABLE_SITU=1` |
| the attention's biased mask | the relative-position bias of each distance bin and head less the sink logit, gathered by every cell's bin and added to the mask in F16 for flash attention: the SUB, PERMUTE + CONT, GET_ROWS, PERMUTE + CONT, ADD and the cast in one shader (`bias_mask.comp`) that writes the F16 mask, each step rounded as the separate ops round it. For any number of tokens: the Vulkan graph's reordering first moves the nodes that land inside the run to just before it (the mask's own cast to F32, a view, and with a drafter the conv state's slot order), then keeps the run together | `GGML_VK_DISABLE_BIAS_MASK=1` |
| the depth mix of a batch | the same chain for a ubatch of several tokens, where the graph repeats the query for each token: the REPEAT is part of the chain (`depth_mix_rep_pattern`) and the shader reads the one query for all of them. A prompt batch ran the mix as six ops, a tiny matmul a token among them | `GGML_VK_DISABLE_DEPTH_MIX_BATCH=1` |
| the experts' scale in the SITU pass | a file with scaled expert weights (NVFP4: UD-Q4_K_XL) multiplies the merged gate_up by the scale of each selected expert, a pass over the whole of it before the activation. `situ.comp` multiplies as it reads the matmul's output (SITU_SCALE: the MUL, the views of the halves and the nine above) | `GGML_VK_DISABLE_SITU_SCALE=1` |
| the experts' weighted sum | with such a file: the MUL by the experts' scales, the MUL by the routing weights and the ADDs of the eight slots' views in one pass (`moe_sum.comp`, MOE_SUM), each product and sum rounded as the separate ops round them and the slots added in their order. A sum that goes on into an ADD right after it is left to upstream's fused ADDs, which take that ADD along. Without the scales (a Q8_0 or K-quant file, every other MoE model here) the sum stays as it was unless `GGML_VK_MOE_SUM_UNSCALED=1` asks for it: it saves one pass there, not two, and with Flash-Next on the 1920X + RX480x2 it moved the cache's hit rate after a restore by a point, with the same logits, which is not explained | `GGML_VK_DISABLE_MOE_SUM=1` |
| fused chains keep their inputs | a fused chain reads its inputs while its last node's output is written, so the graph build cancels a fusion whose output shares memory with an input and runs the separate ops. The allocator frees an input after the node of the chain that reads it, so where it placed things decided which chains fused: at 2048 tokens a batch it cancelled the biased mask in many layers, and it decided which of the conv's two fusions a prompt's layers ran. The fork's chains now keep their inputs allocated to their last node, as upstream does for its TOPK_MOE | `GGML_VK_DISABLE_FUSION_ALLOC_DEPS=1` |
| no memory for a fused chain's inner nodes | the scheduler allocated every node of a chain although a fused shader writes only the last: the unfused plan of the biased mask holds two tensors of [n_kv, n_tokens, n_head] in F32 at once, most of a prompt batch's compute buffer. The graph's reordering now runs the whole fusion check for the biased mask, SITU and MOE_SUM, and marks the inner nodes of a chain that will fuse; they get a token allocation. A marked node that would run on its own stops the program with a message. Not in a build with assertions | `GGML_VK_DISABLE_FUSION_ELIDE=1` |
| flash attention's block scan on the one mask | flash attention first scans its mask for blocks that are all masked, for every head: with the per-head bias, the whole [n_kv, n_tokens, 24] mask read again in each layer. The bias is finite, so a block is masked for every head exactly where the one mask under the bias is: the scan reads that one mask and writes its result for all heads (`flash_attn_mask_opt.comp`; the attention shaders are unchanged) | `GGML_VK_DISABLE_FA_MASK_BASE=1` |
| the controllers' blend with its two TANH | the gain and the forget of a loop controller are the tanh of two matmuls. One token's were in the mat-vec's store; in a prompt batch each was a pass of its own, 192 a batch. The graph now puts the two TANH right before the blend and the blend right after them, and `ctrl_blend.comp` takes the tanh of what it reads, with the unary shader's formula: UNARY, UNARY, MUL, SUB, MUL and ADD in one dispatch for any number of tokens (CTRL_BLEND_TANH) | `GGML_VK_DISABLE_CTRL_BLEND_TANH=1` |

**Measured:**
- **Whole on the 1920X + R9700** (Q8_0, llama-bench), the first five: 43.6 tokens a second instead of 21.3, prompts of
  512 at 1437 instead of 380. The SCALE alone gives 37.2; the clip about 13% more, the convolutions 3.6%, the mat-vec
  store 2.5%. Upstream's ROCm build gives 31.2.
- **The last two,** with the hot spare (a 4-bit quant, its experts in host memory): 5,311 dispatches a generated token
  become 4,310 on the 14600KF + RTX 4070 Ti, and a token is 2.3% shorter on one RX 480 (Q8_0 77.6 → 75.9 ms, Q4_K_M
  66.6 → 65.0 ms, the same text).
- **The copies and fills,** on the 14600KF + RTX 4070 Ti with the hot spare (UD-Q4_K_XL): 4,541 dispatches a
  generated token become 4,225, and the GPU's time a token 23.24 ms → 22.55 ms. The answers' speed is within the
  runs' spread there, where the CPU's experts take most of a token.
- **The controllers' blend,** the same setup: 4,225 dispatches a generated token become 3,937 (96 blends a token, four
  dispatches each to one), the GPU's time a token about 0.9 ms less; with the input's norm, 3,841. Both shaders are
  the same to the bit as the separate Vulkan ops.
- **The short convolution from its inputs,** the same setup: 3,841 dispatches a generated token become 3,266 (192
  convolutions a token, their CONCATs and state stores, and the 16 tap chains of 15 dispatches), the GPU's time a
  token 21.55 ms → 20.61 ms.
- **The SITU activation,** the same setup: 3,266 dispatches a generated token become 2,882 (48 MoE visits, nine
  dispatches each to one).
- **The biased mask,** the same setup: 2,882 dispatches a generated token become 2,652 (46 of the 48 attention passes:
  the first of each mask kind casts the mask in between). A token of this setup began the day at 4,541.
- **Prompt batches, whole on the 1920X + R9700** (UD-Q4_K_XL, a 3.5k-token and a 3.3k-token prompt through
  `llama-server`, tokens a second; each row adds to the one above):

  | | `-ub 512` | `-ub 1024` | `-ub 2048` |
  | --- | --- | --- | --- |
  | before | 1,127–1,169 | 1,247–1,276 | 1,110–1,121 |
  | the depth mix of a batch | 1,354–1,394 | 1,516–1,550 | 1,292–1,305 |
  | fused chains keep their inputs, the mask's nodes moved out of its chain | 1,367–1,413 | 1,531–1,568 | 1,730–1,770 |
  | the experts' scale in the SITU pass, their weighted sum | 1,455–1,520 | | 1,853–1,892 |
  | flash attention's block scan on the one mask | 1,458–1,517 | | 1,917–1,971 |
  | the blend with its TANH, a faster reorder pass | 1,485–1,547 | | 1,962–2,017 |

  A ubatch of 4096 read them at 2,048 before the last row. The reorder pass is host time: the Vulkan graph's
  reordering matched its guarded chains again at every candidate node, 12 of the 20 ms the allocation of a prompt
  batch's graph took on the 1920X; it now keeps their spans (12 ms in all, 6 on the 14600KF). A prompt batch spent 15% of its GPU time in the depth mix's tiny matmuls, one
  a token; 2048 tokens a batch were slower than 1024 because the allocator's placement cancelled the biased mask's
  fusion in many layers, each then writing ~700 MB of per-head bias.
- **Memory:** with no memory for the chains' inner nodes, the compute buffer of a prompt batch at a 16k context is
  633 MiB at 512 tokens (1,863 before) and 3,916 MiB at 2048 (7,728) on the R9700, and 643 MiB (1,878) on the 14600KF
  + RTX 4070 Ti with the hot spare. With Inkling's drafter at 2048 tokens a batch the card had been short of memory:
  its prompts read at 1,750 tokens a second now, 1,120 before.
- **Rounding of the seven:** the depth mix of a batch sums in another order than the separate ops, and which of the
  conv's two fusions a prompt's layer runs changed with the kept inputs; in a batch those two differ in their last
  bits. Against the build before, a prompt's logits have a mean KL divergence of 0.0029 and the same perplexity
  (3.7549, 3.7526 before), the distance Inkling's logits have between any two backends. The other five give the same
  logits to the bit (the scale and the sum checked with UD-Q4_K_XL, the memory change and the scan with the Q8_0
  and a Q4_K_M too).
- **Flash-Next is unchanged by the seven:** its graphs have none of these chains but the expert sum, which stays as it
  was for experts without weight scales. The lab's canaries on the 1920X + R9700 and the 1920X + RX480x2 give the
  same logits, fit, hit rates and times as before.
- **Rounding:** the clip and the depth mix sum in another order than the separate ops. A 4-bit quant's perplexity is
  4.0683 against 4.0697 with the clip; with the depth mix, the KL divergence of one-token logits from the CPU's is
  0.0046 against 0.0049 unfused (0.0043 and 0.0045 without fp16, the RX 480's path).
- **Rounding that follows the graph's order:** in a one-token graph, upstream fuses an ADD into the RMS_NORM of its
  one row that follows it: the ADD writes partial sums that the norm reduces, in another order than upstream's norm
  alone. A fusion that takes such an ADD in (the blend before the attention's norm), a node shared or dropped (the
  copies and fills) or the graph's reordering decides which norms those are. An ulp at the first norm can flip an
  expert near the router's cut, and Inkling's logits then moved visibly (at 256 one-token positions a median of 0.4,
  about one top token of 256). The fork's one-row norm now sums in the partials' order
  ([docs/moe-testing.md](moe-testing.md#the-one-row-norms-order)): with it, the blend and the input's norm give the
  same logits as the separate ops, to the bit, and so does every change that only moves which ADD comes before a norm.
  What still moves the logits is a change to which ops fuse at all, the Vulkan graph's reordering for one (3 top
  tokens of 256 with it off). `GGML_VK_DISABLE_ADD_RMS_FUSION=1` turns the partials off, for comparisons with
  `GGML_VK_DISABLE_ORDERED_RMS_NORM=1` (upstream's norm).

### Changes that apply without any option

These change behaviour for every model and GPU, with or without the cache:

| Change | Applies to | Switch |
| --- | --- | --- |
| The scheduler queues the reads of split inputs into host memory and waits once per backend, where upstream's prefetch does not cover them ([Reads from the GPUs](#reads-from-the-gpus)) | every backend with asynchronous reads (Vulkan, CUDA, ...) | `GGML_SCHED_ASYNC_READS=0` |
| Vulkan: asynchronous reads into memory not pinned for the device use a staging ring and copy at synchronization | all Vulkan GPUs, including the logits reads | none |
| Vulkan: the matrix-vector MUL_MAT_ID shaders skip slots with id `-1` | all Vulkan GPUs, one check per workgroup | none |
| Vulkan: fused f32 adds don't need `shaderRoundingModeRTEFloat16` ([Fused adds](#fused-adds-on-gpus-without-fp16)) | Vulkan GPUs without that mode | `GGML_VK_DISABLE_MULTI_ADD=1` |
| Vulkan: a graph within one submit's node limit is submitted once ([Vulkan submits](#vulkan-submits-ggml_vk_flops_per_submit)) | all Vulkan GPUs | none; `GGML_VK_FLOPS_PER_SUBMIT=N` sets a size for every graph |
| draft-mtp: the two transfers of target rows a pass are queued on the compute queue ([Speculative decoding with MTP](#speculative-decoding-with-mtp)) | models with an MTP draft on a GPU | none; `LLAMA_MTP_DEV_ROWS=0` keeps the rows on the host |
| Upstream's whole copy of `inkling2_loop`'s host experts ([#32807](https://github.com/ggml-org/llama.cpp/pull/32807)) is kept to the expert tensors that several layers run; the layers that run once copy only the batch's selected experts ([Looped models](#looped-models)) | looped models (`inkling2_loop`) with experts in host memory | none |

**On the ladder** (rung 2, the whole fork's build with upstream's flags and no cache, which also has the
sparse-attention shaders and the RDNA4 kernels of other branches): a verify step 10.7% shorter than upstream's on the
1920X + RX480x2; on the 1920X + R9700 it moves by −6.4% (Q4) and −6.2% (Q6).

### Changes without an option on `moe-tuning`

*Branch `moe-tuning`.*

| Change | Applies to | Switch |
| --- | --- | --- |
| Vulkan: a mat-vec MUL_MAT followed by SCALE and SiLU or sigmoid runs as one dispatch ([The mat-vec store](#the-mat-vec-store)) | all Vulkan GPUs | `GGML_VK_DISABLE_MM_POST=1` |
| Vulkan: SCALE of a view runs on the GPU ([Inkling 2's small ops](#inkling-2s-small-ops)) | all Vulkan GPUs | none |
| Vulkan: MUL_MAT followed by tanh or sigmoid, the row clip, and SSM_CONV with its residual and scale run as one dispatch each ([Inkling 2's small ops](#inkling-2s-small-ops)) | all Vulkan GPUs | `GGML_VK_DISABLE_MM_POST=1`, `GGML_VK_DISABLE_CLIP_ROWS=1`, `GGML_VK_DISABLE_CONV_RES=1` |
| Vulkan: TOPK_MOE takes a sigmoid router whose weights' sum adds an epsilon, and a router's sigmoid goes to TOPK_MOE before MUL_MAT -> sigmoid ([Inkling 2's small ops](#inkling-2s-small-ops)) | Vulkan GPUs, sigmoid routers (Inkling 2, GLM-5.3-Flash) | none |
| Vulkan: Inkling 2's depth mix of one token runs as one dispatch ([Inkling 2's small ops](#inkling-2s-small-ops)) | all Vulkan GPUs | `GGML_VK_DISABLE_DEPTH_MIX=1` |
| Vulkan: Inkling 2's attention mask with its relative-position bias is built in one dispatch ([Inkling 2's small ops](#inkling-2s-small-ops)) | all Vulkan GPUs | `GGML_VK_DISABLE_BIAS_MASK=1` |
| Vulkan: Inkling 2's depth mix runs as one dispatch in a batch too; the experts' scale joins the SITU dispatch, and their scale, routing weights and sum are one dispatch ([Inkling 2's small ops](#inkling-2s-small-ops)) | all Vulkan GPUs; the last two: files with scaled expert weights (NVFP4) | `GGML_VK_DISABLE_DEPTH_MIX_BATCH=1`, `GGML_VK_DISABLE_SITU_SCALE=1`, `GGML_VK_DISABLE_MOE_SUM=1` |
| Vulkan: the fork's fused chains keep their inputs allocated to their last node, and the inner nodes of the biased mask, SITU and MOE_SUM chains get no memory ([Inkling 2's small ops](#inkling-2s-small-ops)) | all Vulkan GPUs, graphs with those chains | `GGML_VK_DISABLE_FUSION_ALLOC_DEPS=1`, `GGML_VK_DISABLE_FUSION_ELIDE=1` |
| Vulkan: flash attention with a mask that is one mask plus a per-head bias scans the one mask for masked blocks ([Inkling 2's small ops](#inkling-2s-small-ops)) | all Vulkan GPUs, masks built as cast(bias + cast(mask)) | `GGML_VK_DISABLE_FA_MASK_BASE=1` |
| Vulkan: the SITU activation of the experts (Inkling 2) runs as one dispatch ([Inkling 2's small ops](#inkling-2s-small-ops)) | all Vulkan GPUs, `LLM_FFN_SITU` | `GGML_VK_DISABLE_SITU=1` |
| Vulkan: Inkling 2's short convolution of one token, with its window and state store, runs as one dispatch ([Inkling 2's small ops](#inkling-2s-small-ops)) | all Vulkan GPUs | `GGML_VK_DISABLE_CONV_SPLIT=1` |
| Vulkan: a one-row f32 RMS_NORM sums in the order of upstream's ADD + RMS_NORM partials (`rms_norm_ordered.comp`), so its bits do not depend on whether an ADD right before it hands it partial sums ([Inkling 2's small ops](#inkling-2s-small-ops), [docs/moe-testing.md](moe-testing.md#the-one-row-norms-order)) | Vulkan GPUs with subgroup arithmetic, not Intel's (those with the partials path) | `GGML_VK_DISABLE_ORDERED_RMS_NORM=1` keeps upstream's plain norm |
| Vulkan: Inkling 2's loop controller blend runs as one dispatch, with the two TANH before it ([Inkling 2's small ops](#inkling-2s-small-ops)) | all Vulkan GPUs | `GGML_VK_DISABLE_CTRL_BLEND=1`, `GGML_VK_DISABLE_CTRL_BLEND_TANH=1` |
| Vulkan: a CONCAT along dim 1 of two single rows followed by RMS_NORM runs as one dispatch (Inkling 2's loop controller input, [Inkling 2's small ops](#inkling-2s-small-ops)) | all Vulkan GPUs | `GGML_VK_DISABLE_CONCAT_RMS_NORM=1` |
| Inkling 2: the depth mix's blocks are normalized once ([Inkling 2's small ops](#inkling-2s-small-ops)) | `inkling2`, `inkling2_loop` | none |
| Flash-Next's MTP draft: the rows without an output stop after the attention ([The draft's catch-up](#the-drafts-catch-up)) | `qwen4exp` draft heads | `LLAMA_MTP_FFN_ALL=1` |

## Prompts: `--moe-cache-resize`

A prompt batch of more than 32 tokens uses most experts of each layer. Without `--moe-cache-resize` it runs as without
the cache: the scheduler copies every expert the batch uses from host memory to the GPU, layer by layer, and the cache
stays as it is. Larger ubatches make that faster, because each ubatch copies the experts once, but their compute
buffers grow too. With `--moe-cache-resize` the cache and those buffers take turns, and a batch runs by its size:

| batch | the cache | its experts |
| --- | --- | --- |
| up to 32 tokens: generation, verify passes | kept | the resident ones on the GPU, the others on the CPU ([the hot spare](#the-hot-spare)) |
| up to the size whose compute buffers fit next to the cache: short prompts, tool outputs | kept | the same ([`--moe-cache-batch`](#which-batches-keep-the-cache---moe-cache-batch)) |
| larger | released while the batch runs | every used expert on the GPU, from copies of the host weights, in ubatches of `-ub` tokens |

It is meant for one sequence at a time (`-np 1`): with several, prompt chunks and generation mix and every mixed batch
switches. How to size the cache with it is in [Sizing with `--moe-cache-resize`](#sizing-with---moe-cache-resize).

**On the ladder** (rung 3 against rung 2: the hot spare with the resize, released prompts in ubatches of 4096 tokens on
the RX 480s and 16384 on the R9700): prompts 2.6× as fast on the 1920X + RX480x2, and 5.0× (Q4) and 5.5× (Q6) on the
1920X + R9700.

### Releasing and restoring the cache

- **A batch that releases the cache** waits for the cache's uploads, frees its GPU memory (keeping the scores and the
  resident set), waits until the driver reports that memory free, and reserves the compute buffers for `-ub` tokens.
  The wait ends when 90% of the cache shows as free, at 2 s at most. `LLAMA_MOE_FREE_SETTLE_MS=20` also ends it once
  the free memory has held for 20 ms, for small cards whose driver never shows that much: on a 2 GB RX 460 (RADV) the
  free memory a released 640 MiB cache leaves settles at about 87%, so every released prompt waited the full 2 s;
  with the rule each is about 2 s faster, and no more memory lands in system memory. It is off by default: on the
  R9700 with a 20900 MiB cache the free memory pauses before the cache is back, and with the rule a released
  16384-token prompt of Flash-Next Q6 took 184 s against 64, or the card was lost.
- **The next batch that keeps it** frees those buffers, allocates the cache again, uploads its experts in the
  background (the resident set if it came from `--moe-cache-hot`, otherwise the refresh fills the slots from the
  scores) and reserves compute buffers for the batches that keep the cache. Each switch back costs one upload of the
  cache: about 2 s for 20900 MiB on the 1920X + R9700.

**The backends' own memory.** Backends keep memory of their own between graphs, sized by the largest graph so far and
outside the scheduler's buffers: the Vulkan backend's scratch and staging buffers. Deep in a long context a large batch
grows them a lot (the sparse-attention top-k of Qwen3.8-Flash-Next takes about 2 bytes per KV cell per token: 950 MiB
at 59k cells and `-ub 8192`). With the cache back on top of them the GPU would be overcommitted, and the driver would
move memory to the host. So when large batches end, and at the next small batch after a medium one, the context gives
them back (`ggml_backend_release_scratch`, Vulkan only) before the cache comes back.

**Host weights stay on the host.** The CPU branch is pinned to the CPU and the small reserve does not offload host
weights, so a batch that keeps the cache never copies a layer's experts to the GPU. A context without the cache, such
as an MTP draft, follows the same option with its compute buffers only: it reserves for 31 tokens (ggml offloads an
operation on host weights to a GPU from 32 tokens, `GGML_OP_OFFLOAD_MIN_BATCH`), or for the main context's kept batches
once those are measured, and holds its large buffers only while each of its large batches runs. The draft can then read
prompts in large ubatches (`--spec-draft-n-ubatch`) without keeping their buffers during generation, and it is small
again before the cache of the main context comes back, whatever the order of the calls.

### Which batches keep the cache: `--moe-cache-batch`

`--moe-cache-batch N` (default 512, 0 = `-ub`) is the most it tries. After the cache comes back the first time and 64
tokens have been generated (until then the free memory that RADV reports can still drop by about a GB), the context
measures the compute buffers of a reserve for N tokens without allocating them. It reserves them if they fit in the
free GPU memory with 256 MiB to spare, and otherwise tries smaller sizes, by halves, down to 32. Batches up to the size
that fits keep the cache and run on the hot spare, so a medium prompt such as a tool output neither copies every expert
to the GPU nor uploads the cache again. The log says `MoE cache resize: batches of up to N tokens keep the cache`.

Such a batch doesn't swap experts: its resident set was picked for generation.

**With an MTP draft context** the two share what is left. The draft's small reserve follows the main context's batch
as far as its own buffers fit, and where it finds less room the main context follows it down. The draft's buffers for
a batch can be larger than the main context's.

**What the measure counts.** The measured size is the sum of the compute buffer's chunks. The Vulkan backend hands out
buffers of at most its suballocation block size (`GGML_VK_SUBALLOCATION_BLOCK_SIZE`, upstream's, 1 GiB by default), so
a graph with 400–512 MiB tensors (Qwen3.8-Flash-Next's expert outputs and sparse-attention masks at 4096 tokens) leaves
the tail of each chunk unused, and how much depends on where the allocator's best fit put the tensors before them.
With `GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296` the buffer is one chunk, up to the R9700's 4 GiB allocation limit:
on the 1920X + R9700, Flash-Next's 4096-token graph measures 1892 MiB instead of 2178, and its 8192-token graph 3590
instead of 4595.

The MTP draft's device rows ([Speculative decoding with MTP](#speculative-decoding-with-mtp), 640 MiB at `-b 16384`)
count against the same free memory, and `LLAMA_MTP_DEV_ROWS=0` keeps them on the host. A smaller cache
(`--moe-cache-mib`) is the other way to buy a fit back.

On the 14600KF + RTX 4070 Ti with Qwen3-Coder-30B-A3B UD-Q4_K_XL, a cache of 8000 MiB and `-ub 2048`,
`--moe-cache-batch 0` keeps the cache up to 1024 tokens. Follow-ups of 193, 349 and 749 tokens read at 458, 413 and 556
tok/s when they keep the cache, against 111, 186 and 356 when they release it, and the generation after them runs at
51–59 tok/s against 30–34 while the cache fills again.

### The fit with a draft context

*Branch `moe-predictor`.*

With an MTP draft context, one batch size is picked for both. The main context measures its buffers for each size
without reserving them and waits at 32 tokens; the draft picks the largest size whose buffers fit for both, with the
256 MiB to spare (draft + main + 256 MiB ≤ free), and the main context takes its share. If either then finds less
room, the other follows it down.

### Medium prompts: `--moe-cache-jit`

*Branch `moe-predictor`.*

A batch of more than 32 tokens that keeps the cache runs on the hot spare with a resident set that was picked for
generation. On the 1920X + R9700 with Flash-Next Q4_K_XL and a 20900 MiB cache, 57–70% of such a batch's selections
hit, and the CPU's experts are about 80% of its time. With `--moe-cache-jit N`, each layer of such a batch, just before
its cache branch runs:

- reads the experts its tokens selected (the router's output, which the CPU branch waits for anyway);
- picks the ones that aren't resident and that at least N of its tokens select, the most selected first, up to
  `LLAMA_MOE_CACHE_JIT_SLOTS` (64);
- copies them into pinned staging memory on worker threads and uploads them in the background, into slots that all the
  layers of a group share;
- points its maps at them: the CPU branch skips those experts and the cache branch runs them.

Only the cache branch waits for those uploads, on the GPU (`ggml_backend_upload_bg_require`), and the device maps are
written from pinned memory, so the CPU starts its experts without waiting. The output is the same up to rounding, as
for the resident experts.

It is off by default. The best N depends on the link and the CPU: an expert is worth uploading when its tokens cost
the CPU more than its copy and upload.

**The slots** come out of the cache: 64 per group of layers with the same expert layout. Flash-Next has four groups:
256 slots, 4–5% of the resident experts, which generation gives up. With `--moe-cache-jit 4` on the 1920X + R9700 (Q4)
that costs generation under a point of hits and 2–3% of its speed.

**Measured** on the 1920X + R9700 with these fixed slots: a prompt in batches of S tokens after 96 generated ones
(`llama-moe-logit-drift` with `LLAMA_DRIFT_PROMPT`), ms per batch:

| S | Q4_K_XL, off | `--moe-cache-jit 8` | Q6_K_XL, off | `--moe-cache-jit 8` |
| --- | --- | --- | --- | --- |
| 64 | 548 | 538 (−1.8%) | | |
| 128 | 977 | 849 (−13%) | 1304 | 1118 (−14%) |
| 256 | 1861 | 1412 (−24%) | | |
| 512 | 3520 | 2553 (−27%) | 4294 | 3172 (−26%) |
| 1024 | 6741 | 4817 (−29%) | | |
| 2048 | | | 15413 | 10766 (−30%) |

With `-v` the cache's statistics at exit add lines for the jit: experts uploaded per layer run, how many were left out
for want of slots, the share of the misses' selections they took from the CPU, and its time per layer run.

### Shared jit slots: `LLAMA_MOE_CACHE_JIT_SHARE`

*Branch `moe-tuning`.*

`LLAMA_MOE_CACHE_JIT_SHARE=1` makes the jit's slots resident slots too, and a batch that uses the jit borrows slots
only while it runs:

- Before such a batch (and before the cache is restored for it), each group lends the jit the slots of its weakest
  residents: empty slots first, none that an upload is writing to. The experts in them leave the resident set, and the
  jit uploads into those slots, wherever they are.
- When the next batch that doesn't use the jit comes, the slots come back empty, and the refreshes fill them. Those
  fills don't count against the limit of an answer's start, because the cache had them before.
- With sharing, more slots cost generation little, but a small batch gains nothing from them.
  `LLAMA_MOE_CACHE_JIT_TOKENS_PER_SLOT=N` caps a layer's uploads, and the slots lent, at one per N tokens of the
  ubatch, with a floor of 64.

Both setups share the slots:

```bash
LLAMA_MOE_CACHE_JIT_SHARE=1 LLAMA_MOE_CACHE_JIT_SLOTS=128 LLAMA_MOE_CACHE_JIT_TOKENS_PER_SLOT=8 \
llama-server ... --moe-cache-resize --moe-cache-jit 8
```

With these, the tuning script's `jit` stage picks `--moe-cache-jit 8` on the 1920X + R9700 and 16 on the 1920X +
RX480x2 ([Tuning stages on `moe-tuning`](#tuning-stages-on-moe-tuning)). 256 slots measured no better than 128 on the
1920X + R9700 (with the split below at 4096 tokens). With shared slots the `-v` statistics also say how often they were
lent.

**On the ladder** (rung 5, `--moe-cache-jit` with the shared slots) the jit reaches the prompt that keeps the cache at
that rung, the 949-token one: 22.1 → 10.8 s on the 1920X + RX480x2, and 11.5 → 4.2 s (Q4) and 12.8 → 5.3 s (Q6) on the
1920X + R9700.

### Splitting a prompt: `LLAMA_MOE_RESIZE_SPLIT`

*Branch `moe-tuning`.*

`LLAMA_MOE_RESIZE_SPLIT=N`: a batch of up to N tokens that is too large for the buffers that fit keeps the cache all
the same and runs in ubatches of the size that fits, instead of releasing it. Its experts then come from the cache, the
jit and the CPU, not from a copy of every expert, and there is no restore after it. The MTP draft's context follows the
same rule, so its buffers stay small too. It applies once batches larger than 32 tokens fit next to the cache
([`--moe-cache-batch`](#which-batches-keep-the-cache---moe-cache-batch)), and it is off by default.

Where the split should stop is where a released prompt becomes faster than a kept one, so it depends on how fast the
released prompt copies its experts. Both setups use 3072. On the 1920X + R9700 with Flash-Next, a 20900 MiB cache, the
[fast copies](#released-prompts-the-fast-expert-copies) and kept batches of 1024 tokens, kept 2.3k-token prompts read
at 249–251 tok/s against 204 released, and 3.6k-token prompts at 256 against 298 released; a run of prompts of
1.3k–3.6k tokens is 4% shorter on Q4 and 5% on Q6 with 3072 than with 4096.

**On the ladder** (rung 6, the split at 3072 with the fast copies) the 1921-token prompt keeps the cache: 29.0 → 20.5 s
on the 1920X + RX480x2, and 14.9 → 8.0 s (Q4) and 18.8 → 9.9 s (Q6) on the 1920X + R9700.

### The CPU's sum in kept batches: `LLAMA_MOE_HOST_SUM`

*Branch `moe-tuning`.*

The CPU branch hands the GPU its experts' outputs as one vector per expert slot and token (zero where the cache branch
has the expert), and the GPU adds the two branches and sums. At verify sizes that copy is hidden behind other work. In
a prompt batch that keeps the cache it is not: ~80 MiB a layer at 1024 tokens. Where the 3881 ms of such a batch go on
UD-Q4_K_XL (1920X + R9700, 20900 MiB cache, `--moe-cache-jit 8`, the scheduler's timing):

| | ms |
|---|---|
| the CPU's experts (the ~250 experts a layer that are neither resident nor uploaded by the jit, each read once from RAM) | 2004 |
| the GPU splits' input copies: the CPU branch's output | ~640 |
| the GPU splits' input copies: the jit's uploads (115 experts a layer) | ~555 |
| the GPU splits' input copies: the rest, with the waits for the GPU's own work | ~610 |
| recording | 57 |

`LLAMA_MOE_HOST_SUM=N`: in batches of N tokens and more the CPU weights and sums its own outputs in one op (each thread
a range of tokens) and sends one vector a token; the GPU sums its own and adds the two. It is the same sum in another
order. It is off by default, and both setups use 64: verify batches keep the vector per slot, where the op costs more
than the copy it removes.

Kept batches in `llama-moe-logit-drift` on the 1920X + R9700, two runs each: 1024 tokens 3925 → 3391 ms on Q4 (−13.6%)
and 4862 → 4683 on Q6 (−3.7%), 256 tokens −7.6% and −2.7%, with flips and KL against the reference at the level of the
path without it. A 1024-token batch touches every one of a layer's 512 experts, so its floor is reading them from RAM
once, and larger kept batches cost less per token: on Q4 5.34 ms a token at 256, 3.83 at 1024 and 3.48 at 4096; on Q6
7.12, 4.75 and 4.13.

### The fit's steps and the draft's share: `LLAMA_MOE_RESIZE_DRAFT`

*Branch `moe-tuning`.*

Two things make the kept batch as large as the memory beside the cache allows.

**The fit also tries the step halfway between two powers of two,** from 512 tokens up: 4096, 3072, 2048, 1536, 1024,
768, 512, then 256 and the halves down to 32. The fit is a threshold, and the same graph's buffer moves by
8–16 MiB with small changes in the allocator's packing: on the 1920X + R9700, UD-Q4_K_XL's 1024-token graph measures
474 MiB and allocates 466, and with [`LLAMA_MOE_HOST_SUM`](#the-cpus-sum-in-kept-batches-llama_moe_host_sum) it measures
466 and allocates 482. With the steps, a batch that misses by a few MiB loses a quarter of its size and not half.

**The draft takes kept prompts in smaller ubatches.** With an MTP draft the two contexts share the memory beside the
cache, and the draft's small reserve is sized for the same batch as the main context's: 428 MiB at 1024 tokens on
Flash-Next (the attention's tensors over its four hyper-connection streams), 170 at 512, 122 at 256. The draft's part
of a prompt, its catch-up, is one layer's attention and costs the same in small ubatches (63 ms for 2048 tokens on the
1920X + R9700). With `LLAMA_MOE_RESIZE_DRAFT=N`, a context without the cache takes the prompts that keep the cache in
ubatches of at most N tokens, limits the main context only if even that doesn't fit, and what its reserve leaves goes
to the main context's kept batch. It is off by default (the draft follows the main context's batch), and both setups
use 512.

On the 1920X + R9700 with N = 512 the main context keeps 1536 tokens on Q4 and 2048 on Q6, against 1024 without it;
256 measures the same.

**On the ladder** (rung 10, `LLAMA_MOE_HOST_SUM=64` with `LLAMA_MOE_RESIZE_DRAFT=512`): prompts of 1k to 3k tokens
arrive 6–13% sooner on the 1920X + RX480x2; on the 1920X + R9700 the 1921-token prompt goes from 7.6 to 6.4 s (Q4) and
from 9.4 to 7.3 s (Q6).

### Released prompts: the fast expert copies

*Branch `moe-tuning`.*

A batch that releases the cache runs its experts from copies the scheduler makes of the host weights, every used expert
of every layer: about 67 GiB per ubatch for Flash-Next Q4. The weights are mmapped, which isn't memory the GPU can read
directly, so the Vulkan backend's own copy takes each part on one thread into a staging buffer, uploads it, and waits
for the device before the next, with the GPU idle meanwhile: 5.8 GiB/s on the 1920X + R9700.

`LLAMA_OFFLOAD_FAST=1` sends these copies through the cache's own pinned staging memory and background uploads, in hot
spare mode on a GPU that has them (Vulkan). For each expert tensor the scheduler copies, it first waits for the
backend's earlier work, as the backend's own copy does, because the copy's destination shares the compute buffer with
tensors that earlier splits may still use. Then the copy threads fill one half of the staging memory while the other
half uploads, and the next graph waits for the uploads on the device, not on the host. The staging copies run on the
cache's copy threads, which the first fast copy starts if the cache hasn't yet (or it copies inline without them). On
the 1920X + R9700 they run at 26 GiB/s while copying.

The fast copies change the timing of the cache's own uploads, so a few other experts can be resident afterwards, and
where an answer's experts run changes its rounding: an answer can come out with other text than with the backend's
copies, the same in every run.

To check or time the copies: `LLAMA_OFFLOAD_COPY_STATS=1` prints at exit the time the scheduler's expert copies took
and the bytes they uploaded, with or without the fast copies; with `-v` the cache's statistics add the fast copies'
GiB, uploads and waits.

**On the ladder** (rung 6, with the split) the 18.6k-token prompt, which releases the cache, goes from 223 to 208 s on
the 1920X + RX480x2, and from 41.8 to 35.4 s (Q4) and from 50.9 to 40.0 s (Q6) on the 1920X + R9700.

### Released prompts: the prefetch into slots

*Built on `polaris` (branch `ti-prefill`).*

The fast copies still wait at every expert tensor: the scheduler waits for the split's backend to finish before it
copies an input (a full synchronize when there are no pipeline events), the copy reads the router's picks back to
copy only the experts used, the fast copy drains the backend because its destination shares the compute buffer, and
the hot spare records each layer's picks on the CPU (a CPU split that waits for the GPU at every layer). So a layer's
upload never runs while the GPU computes. `LLAMA_OFFLOAD_PREFETCH=1` removes those waits for a released batch:
- the scheduler calls a new early copy hook (`ggml_backend_sched_set_copy_callback_early`) for a host weight before
  its wait for the backend;
- each expert tensor goes whole into the next of a ring of device slots of its own (`LLAMA_OFFLOAD_PREFETCH_SLOTS`,
  3, each the size of the largest expert tensor, with a tail for the tensor's scales), through the cache's staging
  and background uploads, and the operation reads it there; the host waits only for the slot's previous tensor's
  operation to finish, on an event;
- the batch doesn't record the picks in the graph: they stay outputs of the graph and the host counts them for the
  cache after the compute (`LLAMA_OFFLOAD_PREFETCH_NO_PICKS=1` drops them, as before: the restore after a released
  prompt then knows nothing of the prompt's routing: on the 1920X + R9700, Flash-Next's answers after a 21k-token
  prompt swapped 4,268 experts that way, 3,462 with the picks counted, 3,512 without the prefetch);
- the slots go with the large batches' buffers, before the cache comes back.

A looped model's expert tensors serve several passes, so the scheduler made one copy of each for the whole graph and
kept it across the loop (6.9 GB of Inkling 2 Mini's 7.9 GB prompt buffer), and the prefetch's slots would be reused
under it. With `LLAMA_LOOP_EXPS_COPY=1` the passes after the first read their experts, and their NVFP4 scales,
through aliases of the same host data, each with a copy of its own; `LLAMA_LOOP_EXPS_COPY_MIN=N` uses them from N
tokens a batch (above `--moe-cache-batch`, so that kept batches still find the cache's experts). Inkling 2 Mini's
prompt buffer goes from 7.9 to 1.7 GB.

On the 14600KF + RTX 4070 Ti, Inkling 2 Mini UD-Q4_K_XL with the cache released above 512 tokens at `-ub 2048`: the
review's 3.6k-token prompt reads at 723–729 tok/s with the prefetch and the aliases, 466–472 without them; the
perplexity of released batches is the same to the last digit with and without them
([Inkling 2 Mini's guide](inkling2-mini.md#released-prompts-and-the-drafter-on-the-rtx-4070-ti)).

## Speculative decoding with MTP

Models with a multi-token prediction head draft tokens with it (`--spec-type draft-mtp`), for example
Qwen3.8-Flash-Next with Unsloth's separate head (`-md mtp-Qwen3.8-Flash-Next-Q8_0.gguf`, the self-contained one; the
`shared` heads need a build that borrows the main model's embedding and output head). The draft context has no MoE
cache of its own.

- **Put the draft on the GPU with the most room** (`-ngld 99 -devd Vulkan0`). A draft on the CPU (`-ngld 0`) reads its
  output head for every drafted token and is slower than no draft.
- **Its experts go on the GPU too where there is room,** at the cost of cache space. On the 1920X + R9700 they take
  2550 MiB, and that measured faster than a larger cache with the draft's experts on the CPU. On the 1920X + RX480x2,
  short of memory, they stay on the CPU (`-cmoed`).
- **The draft's compute buffers are sized for its batch:** for Flash-Next's head, 980 MiB at the default `-ub 512` and
  8 MiB at 16. With `--moe-cache-resize` the draft keeps its large buffers only while it reads a prompt
  ([Prompts](#prompts---moe-cache-resize)), so `--spec-draft-n-ubatch 2048` reads prompts faster at no cost during
  generation. Without it, use `--spec-draft-n-ubatch 16` (or 31, the largest that stays small).
- **Size the cache per GPU around the draft,** with the [headroom](#sizing-the-cache) for the compute buffer that is
  reserved again.
- **How many drafts** (`--spec-draft-n-max`): each drafted token makes the CPU compute the experts of one more token per
  pass, so the best count depends on how many of the selections miss the cache. The 1920X + R9700 runs three and the
  1920X + RX480x2 one, where the cache holds less: with three, that setup generates 15% slower (the ladder's side row).
- **After a prompt that released the cache, the first token waits for more than the decode:** the release and the
  large reserve before it, then the rows handed to the draft, the draft's catch-up and its reserve back to small, a
  checkpoint, and the cache's restore with its reserve.
- **The target's rows.** Upstream's draft-mtp keeps the target's h rows in a device buffer (a row per batch token, 640
  MiB at `-b 16384`), and the catch-up reads them in place; each pass it uploads the pending row and reads one back.
  This fork queues those two transfers on the backend's compute queue (`llama_context::set_h_nextn_rows`,
  `get_h_nextn_rows`), where they don't wait behind the hot spare's background uploads on the transfer queue. The
  buffer counts against the memory beside the cache, and `LLAMA_MTP_DEV_ROWS=0` keeps the rows on the host instead: on
  the 1920X + R9700 with the draft's experts on the GPU and one batch size for both contexts, the buffer takes the fit
  from 1024 tokens to 256 ([Which batches keep the cache](#which-batches-keep-the-cache---moe-cache-batch)).

### The draft's catch-up

*Branch `moe-tuning`.*

The draft's catch-up (the accepted tokens after each pass, and every prompt) adds its tokens without an output row: the
attention has to write their KV cells, but nothing reads the FFN's result there. In Flash-Next's draft graph those rows
stop after the attention, and the draft layer's 512 experts run for the output rows only. The answers are the same, and
1k and 2k prompts arrive 2% sooner on the 1920X + R9700. `LLAMA_MTP_FFN_ALL=1` keeps the FFN on every row, to compare.

## Sizing the cache

The cache gets whatever VRAM is left on each GPU. Everything else on the card comes first:

```
cache on a GPU ≈ VRAM - weights - KV and recurrent state - compute buffer - draft model - headroom
```

All of these are printed at load with `-v`, one line per device:

| Part | Log line | Notes |
| --- | --- | --- |
| weights | `load_tensors: Vulkan0 model buffer size` | the dense layers on that card and, on the last card, the output head |
| KV and recurrent state | `llama_kv_cache: ... KV buffer size`, `llama_memory_recurrent: ... RS buffer size` | grow with the context (`-c`) |
| compute buffer | `sched_reserve: Vulkan0 compute buffer size` | without `--moe-cache-resize`, the first GPU holds the experts of one layer while a prompt batch runs on the GPU (batches from 32 tokens, `GGML_OP_OFFLOAD_MIN_BATCH`); `--no-op-offload` removes that part, and prompts then compute their experts on the CPU |
| draft model (speculative decoding) | the same lines after `creating MTP draft context` | see [Speculative decoding with MTP](#speculative-decoding-with-mtp) |
| the cache itself | `impl: Vulkan0 MoE cache size = ... for ... MiB of host experts` | |
| headroom | | see below |

**Headroom.** Keep 200–300 MiB free on each GPU for the driver, more if it drives a display. If something changes the
graph after load, llama.cpp reserves the compute buffers again: speculative decoding with MTP does, when it switches
the main model to output embeddings for the draft. The new compute buffer is allocated while the old one is being
released, so **the GPU with the large compute buffer then needs that buffer's size free at load**. Upstream's automatic
fit leaves 1024 MiB free per GPU for the same reasons.

**The quick way:** run once with a guess and `-v`, and read the memory breakdown printed at the end of the run, one
line per device under this header:

```
| memory breakdown [MiB]   | total   free     self   model   context   compute    unaccounted |
```

The cache is part of `context`, and a draft model on the same GPU shows as `unaccounted`. The new size for a GPU is its
current cache size plus its `free`, minus the headroom. Give each GPU its own size with a list: one size for all is
split by free memory at load, before a draft model is loaded, so it can leave one GPU idle and overfill the other.
`free` is only valid if the breakdown was printed while the model was still loaded (llama-cli, llama-server,
llama-speculative-simple): a negative `unaccounted` means it was not.

**Too big:** on NVIDIA the allocation fails. On Linux with AMD cards (amdgpu) it does not: a buffer that does not fit
is placed in system memory, and generation becomes much slower without an error. Watch `mem_info_gtt_used` in
`/sys/class/drm/card*/device/` during a run: if it grows by hundreds of MiB after the model loads, a buffer went there.
A small monitor that prints the peaks of a run:

```bash
llama-server ... & pid=$!
while kill -0 $pid 2>/dev/null; do
    for d in /sys/class/drm/card*/device; do [ -f $d/mem_info_vram_used ] && \
        echo "$(basename $(readlink -f $d)) $(( $(cat $d/mem_info_vram_used)/1048576 )) $(( $(cat $d/mem_info_gtt_used)/1048576 ))"; done
    sleep 2
done | awk '{ if ($2 > v[$1]) v[$1] = $2; if ($3 > g[$1]) g[$1] = $3 } END { for (k in v) print k ": peak vram " v[k] " MiB, peak gtt " g[k] " MiB" }'
```

The sizes the lab's two machines use, and what they leave room for, are in
[Setups](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#setups).

### Sizing with `--moe-cache-resize`

With `--moe-cache-resize` ([Prompts](#prompts---moe-cache-resize)) the cache and the compute buffers of large batches
take turns, so size the cache for generation and check that the prompt phase fits without it: weights, KV, the compute
buffers of `-ub` tokens and a draft model. The compute buffers grow with the ubatch: on the 1920X + RX480x2 with
Flash-Next UD-IQ4_XS at 16k context, 1.8 and 2.4 GB on the two cards at 2048 tokens against 1.0 and 0.5 at 512. During
generation they are a few MiB, so the cache gets nearly all the memory that the prompt's compute buffers take, minus
what the batches that keep the cache need. Note that `-ub` is capped by `-b`.

With `-ub 4096` on that machine the pinned host compute buffer is 233 MiB, which shows in `mem_info_gtt_used` without
slowing anything.

### How many hits to expect

The share of the experts that fits is `cache MiB / host expert MiB` (the `for ... MiB of host experts` of the log).
Routing is skewed, so the hit rate is much higher than that share. On the ladder's requests, with the resident set
ranked by the decayed scores from a saved set (rung 3):

- the 1920X + RX480x2 holds 8.0 GiB of UD-IQ4_XS's 55 GiB of experts and serves 55% of the selections;
- the 1920X + R9700 holds 20.4 GiB of UD-Q4_K_XL's 72 GiB and serves 74%.

On the 14600KF + RTX 4070 Ti, Qwen3-Coder-30B-A3B UD-Q4_K_XL with 3000 of 15864 MiB (19%) hits 46–52% on code answers
of 256 tokens.

For your own workload, record which experts the router picks with `llama-moe-trace` and replay the trace against cache
sizes with `moe_cache_sim.py`; `hot_spare_sim.py` replays a recorded session through the refresh logic, to compare
half-lives, refills, budgets and margins offline ([tools/moe-trace](../tools/moe-trace/README.md)). A larger upload
budget raises the hit rate, but its copies and uploads cost time too, so judge it by speed.

## Tests

- **The fused adds:** `test-backend-ops -o ADD`, `-o ADD_ID` and `-p multi_add=1` pass on an RX 480, and on the
  14600KF + RTX 4070 Ti with `GGML_VK_DISABLE_F16=1`, which takes the code paths of a GPU without fp16.
- **The cache's statistics:** with `-v`, the cache prints at exit its hit rate, swaps, MiB uploaded per token, the time
  of the update between ubatches (for batches of up to 32 tokens and larger ones apart) and, with `--moe-cache-resize`,
  how often it was released.
- **Timings:** `GGML_SCHED_TIMING=1` and `GGML_VK_HOST_TIMING=1` print where a pass spends its time on the host
  ([Environment variables](#environment-variables)), and `llama-upload-bench` measures what the link uploads, by size
  and queue.
- **Sessions:** `session-bench.py` runs a multi-turn session against a server
  ([tools/moe-trace](../tools/moe-trace/README.md)).

### Tests on `moe-predictor`

*Branch `moe-predictor`.*

- **`llama-moe-logit-drift`** reads the positions of a greedy answer again in other batch sizes or with other settings
  and compares the logits ([tools/moe-trace](../tools/moe-trace/README.md#logits-against-batch-size)). A change that
  only moves work shows the rounding's level; a bug shows as a jump. With `--moe-cache-jit` (Flash-Next Q4, batches of
  64–256 tokens, also with N = 1) the positions of batches of 1 move by a mean KL of 0.0011–0.0012, with or without it.
- **`LLAMA_MOE_CACHE_JIT_CHECK=1`** reads every upload of the jit back, compares it with the host expert and checks
  every map entry: no difference in 180,360 uploads of a run on the 1920X + R9700.
- **`LLAMA_MOE_CACHE_JIT_MODE=resident`** moves resident experts to the jit slots instead of uploading missing ones:
  the output should match a run without the jit. `LLAMA_MOE_CACHE_JIT_SYNC=1` waits for each layer's uploads before
  its cache branch, a test of their ordering.
- **`test-backend-ops -o MUL_MAT`** has cases with 9–32 columns and a long k, the shape of a short prompt's batch.
- **Work beside the MoE:** on the 1920X + R9700, Q4 writes the same text with it and with `LLAMA_MOE_SIDE=0`; read
  again in batches of 1 and 3 tokens with the refill in the foreground, so that a run repeats exactly, Q6's positions
  give the same flips and the same KL with and without it.

### Tests on `moe-tuning`

*Branch `moe-tuning`.*

- **`llama-mmid-glu-check`** compares the CPU's fused expert ops with the same ops unfused
  (`GGML_CPU_MMID_GLU=1 GGML_CPU_MMID_FFN=1 GGML_CPU_MMID_FLAT=128 llama-mmid-glu-check [--threads N] [--glu-ref]`);
  with `--glu-ref` the reference has the gate/up fusion, and only down is apart.
- **`test-backend-ops -o MUL_MAT_SCALE_UNARY`** checks the mat-vec store fusion (`MUL_MAT_UNARY` the one without the
  SCALE), `-o CLIP_ROWS` and `-o SSM_CONV_RES_SCALE` Inkling 2's other fusions, `-o SCALE` a scale of a view, and
  `test-backend-ops perf -o MUL_MAT_ID -b CPU` has Flash-Next's expert shapes as the hot spare leaves them to the CPU.
- **`LLAMA_OFFLOAD_FAST_CHECK=1`** reads every part of a fast copy back after its upload and compares it with the host
  weights: all 29,104 parts of a run on the 1920X + R9700 were the same. A long greedy answer read again in batches of
  1 agrees with itself as well with the fast copies as without them (`llama-moe-logit-drift`, 512 tokens after a
  released 1,075-token prompt: 91.4% of the top tokens the same and a mean KL of 0.0529, against 92.0% and 0.0530).
- **`LLAMA_MOE_CACHE_VERIFY=1`** reads every resident expert of the cache back at exit and before each release, once
  every upload is done, and compares it with the host weights (slow); it prints how many were read back, how many
  differ and how many were still uploading.

## Reference

### Options

Every option also has an environment form, `LLAMA_ARG_MOE_CACHE_...` (`llama-server --help`). `--moe-cache-mib` with
one size, the lru mode and `--moe-cache-cpu-share` come from upstream; this fork adds the list form, the hot spare mode
and the other options.

| Option | Default | Effect |
| --- | --- | --- |
| `--moe-cache-mib N[,N1,...]` | 0, disabled | GPU cache size in MiB for the MoE experts kept on the CPU. One size is split among the GPUs like the layers (`--tensor-split`); a list gives each GPU its size, in the order of the model's devices (`--device`) |
| `--moe-cache-mode {lru,hot-spare}` | `lru` | `lru`: upstream's cache, which uploads a missing expert before it runs on the GPU or leaves a share of the misses to the CPU; `hot-spare`: the resident experts run on the cache device while the CPU runs the others |
| `--moe-cache-cpu-share F` | 0.00 | lru mode: the share of the misses that the CPU computes instead of uploading them, once the cache is full, from 0 to 1 |
| `--moe-cache-device NAME` | each GPU caches the layers assigned to it | hot spare mode: one device for the cache of all layers, one of the devices of `-dev` |
| `--moe-cache-hot FNAME` | | hot spare mode: a file with the resident experts, one "layer expert" pair per line, most used first; they change after the prompt only within the budget |
| `--moe-cache-save FNAME` | | hot spare mode: write the resident experts to this file at exit, for `--moe-cache-hot` |
| `--moe-cache-half-life N` | 64 | hot spare mode: half-life in tokens of the expert scores that pick the resident experts; 0 = they never change |
| `--moe-cache-margin N` | 0.50 | hot spare mode: a new expert replaces a resident one if its score is higher by this much |
| `--moe-cache-budget MIB` | 10 | hot spare mode: MiB of experts uploaded per token to replace resident ones, not counting empty slots and the rebalance after a prompt |
| `--moe-cache-refill N` | 128 | hot spare mode: after a prompt, rebalance the resident experts once from the selections of the first N generated tokens; 0 = never |
| `--moe-cache-resize` | off | hot spare mode: release the cache's GPU memory while large batches (prompts) run, so that their compute buffers can use it, and restore the cache for generation ([Prompts](#prompts---moe-cache-resize)) |
| `--moe-cache-batch N` | 512 | with `--moe-cache-resize`: batches of up to N tokens keep the cache and run on the hot spare, if their compute buffers fit next to it, else the largest smaller size that fits; 0 = up to `--ubatch-size` ([Which batches keep the cache](#which-batches-keep-the-cache---moe-cache-batch)) |

`llama-moe-trace` also takes `--trace-conversation FNAME`, see [tools/moe-trace](../tools/moe-trace/README.md).

### Options on `moe-predictor`

*Branch `moe-predictor`.*

| Option | Default | Effect |
| --- | --- | --- |
| `--moe-cache-jit N` | 0, off | hot spare mode: in batches above 32 tokens that keep the cache, each layer uploads the experts that at least N of its tokens select and that are not resident, just before it runs, so the GPU runs them instead of the CPU; up to `LLAMA_MOE_CACHE_JIT_SLOTS` (64) a layer ([Medium prompts](#medium-prompts---moe-cache-jit)) |
| `--moe-cache-predictor FNAME` | | hot spare mode: a predictor file ranks the experts, instead of the decayed scores and the refill ([docs/moe-predictor.md](moe-predictor.md), with `--moe-cache-predictor-device`, `--moe-cache-predictor-start`, `--moe-cache-predictor-answer-gain` and `--moe-cache-predictor-answer-cap`) |
| `--moe-cache-refill N` | 0 with a predictor | as above; a predictor leaves the refill off unless it is set |

### Environment variables

**The cache's uploads**

| Variable | Effect |
| --- | --- |
| `LLAMA_MOE_CACHE_BG=0` | expert uploads on the compute queue instead of in the background |
| `LLAMA_MOE_CACHE_ASYNC=0` | expert copies to the staging memory on the generation thread |
| `LLAMA_MOE_CACHE_COPY_THREADS=N` | the copies to the staging memory spread over N threads (default 4; with memcpy on the 1920X one thread copies at ~9 GB/s and four at ~20, and more are no faster) |
| `LLAMA_MOE_CACHE_COPY_NT=0` | the copies to the staging memory use memcpy instead of non-temporal stores. The stores are the default: they skip reading the destination lines and leave the caches to the CPU's experts (on the 1920X with 4 threads, 29.5 GB/s instead of 20) |
| `LLAMA_MOE_CACHE_REFILL_BG=1` | the full rebalances (the refill of `--moe-cache-refill`, and the first rebalance after a prompt without `--moe-cache-hot`) run in the background over the next ubatches, staging what fits without waiting, instead of stalling the generation until all their uploads are done |
| `LLAMA_MOE_CACHE_STAGING_MIB=N` | the staging memory of the uploads (default: two halves of 8 tokens of the budget, at least 64 MiB each, and 512 MiB each with `LLAMA_MOE_CACHE_REFILL_BG=1`) |
| `LLAMA_MOE_FREE_SETTLE_MS=N` | the wait after a release also ends once the free memory has held for N ms (default off; 20 on a 2 GB card, see the release above) |

**The scheduler and Vulkan**

| Variable | Effect |
| --- | --- |
| `GGML_SCHED_OVERLAP=0` | the cache branch is not a split of its own, so it doesn't run while the CPU computes the misses |
| `GGML_SCHED_ASYNC_READS=0` | the copies of split inputs to the CPU that the prefetch does not cover are synchronous reads |
| `GGML_VK_FLOPS_PER_SUBMIT=N` | Vulkan: a fixed number of flops between submits for every graph, instead of upstream's rule and the one-submit rule; 0 = no cut by flops ([Vulkan submits](#vulkan-submits-ggml_vk_flops_per_submit)) |
| `GGML_VK_MAX_NODES_PER_SUBMIT=N` | Vulkan (upstream): a submit at least every N nodes (default 100); a graph within it is submitted once |
| `GGML_VK_ALLOW_GRAPHICS_QUEUE=1` | Vulkan (upstream): compute on the graphics queue family. On the R9700 only with `RADV_PERFTEST=transfer_queue` (the driver's); on an RX 480 by itself ([The compute queue on RADV](#the-compute-queue-on-radv)) |
| `GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296` | Vulkan (upstream): one allocator chunk per compute buffer instead of 1 GiB chunks, so the resize fit does not pay for the unused tail of each chunk ([Which batches keep the cache](#which-batches-keep-the-cache---moe-cache-batch)) |
| `LLAMA_MTP_DEV_ROWS=0` | the MTP draft keeps the target's h rows on the host instead of upstream's device buffer (640 MiB at `-b 16384`) ([Speculative decoding with MTP](#speculative-decoding-with-mtp)) |
| `GGML_VK_DISABLE_MULTI_ADD=1` | Vulkan (upstream): no fused adds |
| `GGML_VK_DISABLE_FUSION=1` | Vulkan (upstream): no fused operations at all, to measure what fusion is worth on a GPU |

**Diagnostics**

| Variable | Effect |
| --- | --- |
| `GGML_SCHED_TIMING=1` | at exit, time per graph in each backend's copies (and how long they waited for each other backend) and computes |
| `GGML_SCHED_TIMING_EACH=N` | with `GGML_SCHED_TIMING=1`: print each graph of N splits or more as it ends, and start its count again |
| `GGML_VK_HOST_TIMING=1` | Vulkan: host time of each graph_compute by phase, and its queue submits |
| `GGML_VK_PERF_LOGGER=1` | Vulkan (upstream): GPU time of each operation; it adds a barrier per operation, so short operations look longer than they are |
| `LLAMA_MOE_FREE_TRACE=1` | logs the free memory as it changes while a release or a restore waits for it |
| `LLAMA_MOE_TRACE_OFF=1` | `llama-moe-trace` runs without recording, to time the same run |

### Environment variables on `moe-predictor`

*Branch `moe-predictor`.*

The predictor's own variables (`LLAMA_MOE_PREDICTOR_...`) are in [docs/moe-predictor.md](moe-predictor.md). With a
predictor the staging halves of the uploads are 512 MiB each, as with `LLAMA_MOE_CACHE_REFILL_BG=1`.

| Variable | Effect |
| --- | --- |
| `LLAMA_MOE_CACHE_JIT_SLOTS=N` | `--moe-cache-jit`: the most experts a layer uploads, and the slots of each group (default 64) |
| `LLAMA_MOE_CACHE_JIT_THREADS=N` | `--moe-cache-jit`: the threads that copy its experts to the staging memory (default 4) |
| `LLAMA_MOE_SIDE=0` | the tensors a model computes beside the MoE (Flash-Next's shared expert) stay after the CPU's experts instead of joining the cache branch, to compare ([Work beside the MoE](#work-beside-the-moe)) |
| `GGML_VK_ASYNC_TRANSFER_MIN=N` | Vulkan, with the cache's background uploads: asynchronous writes smaller than N bytes go through the compute queue, so they don't wait behind the uploads on the transfer queue; larger ones stay there (default 1048576) |

**Diagnostics**

| Variable | Effect |
| --- | --- |
| `LLAMA_MOE_CACHE_JIT_CHECK=1` | `--moe-cache-jit`: read every upload back and compare it with the host expert, check every map entry, report at exit (slow) |
| `LLAMA_MOE_CACHE_JIT_SYNC=1` | `--moe-cache-jit`: wait for each layer's uploads before its cache branch, a test of their ordering |
| `LLAMA_MOE_CACHE_JIT_MODE=resident` | `--moe-cache-jit`: move resident experts to the jit slots instead of uploading missing ones, a test of the slots (the output should match off's) |
| `LLAMA_MOE_CACHE_JIT_BG=0` | `--moe-cache-jit`: uploads on the transfer queue that every synchronization waits for, so the CPU's experts wait for them, to compare |
| `LLAMA_MOE_CACHE_JIT_PINNED_MAPS=0` | `--moe-cache-jit`: the device maps written from the host maps (each write synchronizes the device), to compare |
| `LLAMA_WINDOW_TIMING=1` | `llama-server`: host time of a pass with drafts by step, after each answer and so far |
| `LLAMA_WINDOW_TIMING=2` | the same, and at exit the host time of the batches that do not output all their tokens (a prompt's), by step: graph build, the scheduler's allocation, inputs, compute |
| `GGML_VK_DEBUG_FUSION_CANCEL=1` | Vulkan: name each fusion the graph build cancels because its output shares memory with an input |
| `GGML_VK_HOST_DELAY_US=N` | Vulkan: spin N µs at each graph_compute; if a pass slows by all of it, host time on the Vulkan side is on its critical path |
| `GGML_VK_DMMV_LARGE_M=N` | Vulkan on AMD: large mul_mat_vec workgroups for matrices of up to N rows and at least 1024 columns, as NVIDIA and Intel always choose them |
| `GGML_VK_DMMV_SUBGROUP=N` | Vulkan: the mul_mat_vec subgroup size, where the device allows it (RDNA reports 64 and allows 32) |
| `GGML_VK_PERF_LOGGER_NODES=1` | Vulkan: the perf logger also keys each timing by the node and its sources' names; `ggml_backend_vk_perf_mark(label)` (proc address) labels the timings from then on, for `llama-moe-logit-drift`'s `LLAMA_DRIFT_PROFILE` |

### Environment variables on `moe-tuning`

*Branch `moe-tuning`.*

**Prompts**

| Variable | Effect |
| --- | --- |
| `LLAMA_MOE_RESIZE_SPLIT=N` | with `--moe-cache-resize`: batches of up to N tokens keep the cache and run in ubatches of the size that fits next to it, instead of releasing it (default 0, off; 3072 in both setups) ([Splitting a prompt](#splitting-a-prompt-llama_moe_resize_split)) |
| `LLAMA_OFFLOAD_FAST=1` | in hot spare mode, the scheduler's copies of host experts to a GPU (prompts that release the cache) go through the cache's pinned staging memory and background uploads ([Released prompts](#released-prompts-the-fast-expert-copies)) |
| `LLAMA_MOE_HOST_SUM=N` | in batches of N tokens and more the CPU branch sums its own experts' outputs and sends one vector a token (default 0, off; 64 in both setups) ([The CPU's sum in kept batches](#the-cpus-sum-in-kept-batches-llama_moe_host_sum)) |
| `LLAMA_MOE_RESIZE_DRAFT=N` | with `--moe-cache-resize`: a context without the cache (the MTP draft) takes kept prompts in ubatches of at most N tokens, so the main context's kept batch can grow (default 0, the draft follows the main context; 512 in both setups) ([The draft's share](#the-fits-steps-and-the-drafts-share-llama_moe_resize_draft)) |
| `LLAMA_MOE_CACHE_JIT_SHARE=1` | the jit's slots hold resident experts while no batch uses the jit, and are lent to a batch that does ([Shared jit slots](#shared-jit-slots-llama_moe_cache_jit_share)) |
| `LLAMA_MOE_CACHE_JIT_TOKENS_PER_SLOT=N` | a layer of a ubatch uploads at most one expert per N of its tokens, at least 64, and a group lends as many slots (default 0, no cap) |
| `LLAMA_MTP_FFN_ALL=1` | Flash-Next's MTP draft runs its FFN on the rows without an output too, to compare ([The draft's catch-up](#the-drafts-catch-up)) |

**The CPU and Vulkan**

| Variable | Effect |
| --- | --- |
| `GGML_CPU_MMID_FLAT=C` | the CPU's MUL_MAT_ID (the missed experts) hands out the rows of all active experts in C-row chunks instead of a slice of each expert per thread, for up to 8 tokens per expert (off by default; 128 in both setups) ([The CPU's experts](#the-cpus-experts)) |
| `GGML_CPU_MMID_GLU=1` | with `GGML_CPU_MMID_FLAT`, up to 8 tokens: the CPU's MUL_MAT_ID of gate and up and their SWIGLU in one op (on in both setups) |
| `GGML_CPU_MMID_FFN=1` | with `GGML_CPU_MMID_FLAT`, up to 8 tokens: gate, up, the SWIGLU and down in one op, without a barrier between the halves (on in both setups) |
| `GOMP_SPINCOUNT=N` | GCC's OpenMP (not this fork's): how long the CPU's threads spin before they sleep; 30000000 (~32 ms) in both setups |
| `GGML_VK_SPIN_WAIT=N` | Vulkan: when the host synchronizes an event, poll its semaphore for up to N µs before blocking (default 0, off; 2000 in both setups) ([Polling the GPU](#polling-the-gpu-ggml_vk_spin_wait)) |
| `LLAMA_GRAPH_CACHE=N` | a scheduler and graph of its own for each of up to N small batch lengths, so a verify batch of another length than the last one reuses its graph instead of rebuilding and reallocating it (default 0, off; 8 in both setups) ([A graph per batch length](#a-graph-per-batch-length-llama_graph_cache)) |
| `LLAMA_GRAPH_CACHE_TOKENS=N` | the longest batch that gets a graph of its own with `LLAMA_GRAPH_CACHE` (default 16) |
| `GGML_VK_GRAPH_OPT_WINDOW=N` | Vulkan: how many nodes ahead the graph optimizer looks for independent work (default 20) |
| `GGML_VK_DISABLE_MM_POST=1` | Vulkan: no fused MUL_MAT → SCALE → SiLU/sigmoid or MUL_MAT → tanh/sigmoid in the mat-vec's store |
| `GGML_VK_F32_ACC=1` | Vulkan: every matmul accumulates in f32 (by default quantized and f16 matmuls may accumulate in f16, always with coopmat2); `test-moe-cache` sets it, so that its fixtures' logits don't move with the ubatch size |
| `GGML_VK_DISABLE_CLIP_ROWS=1` | Vulkan: no fused row clip ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_DEPTH_MIX=1` | Vulkan: no fused depth mix ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_CTRL_BLEND=1` | Vulkan: no fused blend of Inkling 2's loop controllers ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_CONCAT_RMS_NORM=1` | Vulkan: no fused norm of Inkling 2's loop controller input ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_BIAS_MASK=1` | Vulkan: Inkling 2's biased F16 mask built by separate ops ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_SITU=1` | Vulkan: Inkling 2's SITU activation of the experts as separate ops ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_CONV_SPLIT=1` | Vulkan: Inkling 2's short convolution with its CONCAT and state store as separate ops ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_ORDERED_RMS_NORM=1` | Vulkan: upstream's plain norm for one row, not the one in the ADD partials' order ([docs/moe-testing.md](moe-testing.md#the-one-row-norms-order)) |
| `GGML_VK_DISABLE_ADD_RMS_FUSION=1` | Vulkan: no partial sums from an ADD for the one-row RMS_NORM after it, so that a new fusion can be compared with the graph before it to the bit ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_CONV_RES=1` | Vulkan: no fused SSM_CONV → ADD(residual) → SCALE |
| `GGML_VK_DISABLE_DEPTH_MIX_BATCH=1` | Vulkan: Inkling 2's depth mix fused for one token only ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_SITU_SCALE=1` | Vulkan: the experts' scale as a pass of its own before the SITU activation ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_MOE_SUM=1` | Vulkan: the experts' scale, routing weights and sum as separate ops ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_MOE_SUM_UNSCALED=1` | Vulkan: the routing weights and the sum in one pass also for experts without weight scales (off: [Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_BIAS_MASK_HOIST=1` | Vulkan: the nodes that land inside Inkling 2's biased-mask chain stay there, and those layers build the mask unfused ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_FUSION_ALLOC_DEPS=1` | Vulkan: the fork's fused chains do not keep their inputs allocated; the allocator's placement then decides which of them fuse ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_FUSION_ELIDE=1` | Vulkan: the inner nodes of a fused chain are allocated in full ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_FA_MASK_BASE=1` | Vulkan: flash attention scans every head's mask for masked blocks, also where they are one mask plus a bias ([Inkling 2's small ops](#inkling-2s-small-ops)) |
| `GGML_VK_DISABLE_CTRL_BLEND_TANH=1` | Vulkan: the two TANH of Inkling 2's loop controller apart from its blend ([Inkling 2's small ops](#inkling-2s-small-ops)) |

**Diagnostics**

| Variable | Effect |
| --- | --- |
| `LLAMA_MOE_CACHE_VERIFY=1` | read every resident expert back at exit and before each release, once every upload is done, and compare it with the host weights; prints the count to stderr (slow) |
| `LLAMA_OFFLOAD_FAST_CHECK=1` | with `LLAMA_OFFLOAD_FAST=1`: wait for the fast copies' uploads, read every part back and compare it with the host weights, report at exit (slow) |
| `LLAMA_OFFLOAD_COPY_STATS=1` | at exit, the time the scheduler's expert copies took and the GiB they uploaded |
| `LLAMA_OFFLOAD_PREFETCH=1` | a released batch's host experts go whole into a ring of device slots of their own, without the copies' waits ([The prefetch into slots](#released-prompts-the-prefetch-into-slots)) |
| `LLAMA_OFFLOAD_PREFETCH_SLOTS=N` | with the prefetch: the slots in the ring (default 3) |
| `LLAMA_OFFLOAD_PREFETCH_NO_PICKS=1` | with the prefetch: a released batch's picks are not counted for the cache (for comparisons) |
| `LLAMA_LOOP_EXPS_COPY=1` | a looped model's later passes read their experts and scales through aliases, each pass its own copy (needed by the prefetch on such a model) |
| `LLAMA_LOOP_EXPS_COPY_MIN=N` | with `LLAMA_LOOP_EXPS_COPY`: from N tokens a batch (default 32) |
| `LLAMA_CKPT_PREFAULT=0` | llama-server: the next context checkpoint's state buffer is not prepared ahead (by default it is allocated and its pages touched on a thread while the batches compute: a fresh 164 MiB buffer faulted its pages in during the state copy, 100-470 ms a checkpoint on the RTX 4070 Ti, 17-22 ms into touched pages) |
| `LLAMA_CKPT_TIMING=1` | llama-server: log each context checkpoint's wait for the devices and its target and draft state copies |
| `GGML_CPU_OP_STATS=1` | at exit, per batch size, each CPU op's wall time, its threads' work, and MUL_MAT_ID's experts and GB/s by weight type; graphs without a MUL_MAT_ID in a group of their own |
| `GGML_CPU_OP_STATS_SKIP=N` | `GGML_CPU_OP_STATS` leaves out the first N graphs |
| `GGML_CPU_MMID_PREFETCH=R` | the CPU's MUL_MAT_ID prefetches its weights R rows ahead; slower on the 1920X, kept to measure other CPUs |

### Tuning a machine

*Branch `moe-predictor`.*

The best settings depend on the CPU, the link and the model. `tools/moe-trace/moe-hot-spare-tune.py` searches them with
real runs in stages, within a time budget, and writes a results file you can share. Its stages are the predictor, the
refill, the MTP drafts, the upload budget, the cache's size and the copy threads. What each stage does and what it
picked in the lab is in [FORK.md](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#tuning-a-machine); the
method and its options are in [tools/moe-trace](../tools/moe-trace/README.md#tuning-a-machine).

### Tuning stages on `moe-tuning`

*Branch `moe-tuning`.*

The tuning script has six more stages: `omp-spin` (`GOMP_SPINCOUNT`), `cpu-chunks` (`GGML_CPU_MMID_FLAT`),
`cpu-threads` (`-t`), `submits` (`GGML_VK_FLOPS_PER_SUBMIT`), `answer-cap` (the predictor's answer gain or cap) and
`jit` (`--moe-cache-jit`). The stages run in the order of what depends on what, and one the build or the machine can't
use is skipped.

## Measured

The lab's results are one benchmark, [the ladder](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#the-ladder)
in FORK.md: one request set on each machine, each rung adding one thing to the rung before it, from upstream llama.cpp
to the [setups](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#setups). The "On the ladder" lines of this
guide are its numbers, and its tables have every rung with the rungs' flags.

From upstream llama.cpp (rung 0) to everything on `polaris` (rung 10), with the same number of drafts at both ends:

- 1920X + RX480x2, Flash-Next UD-IQ4_XS: prompts at 3.3× upstream's speed, and a verify step from 172.4 to 94.3 ms;
- 1920X + R9700, UD-Q4_K_XL: prompts at 7.9×, a verify step from 153.3 to 60.3 ms;
- 1920X + R9700, UD-Q6_K_XL: prompts at 9.0×, a verify step from 175.6 to 75.6 ms.

The hot spare against upstream's own cache at the same memory is in
[The fork and upstream](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#the-fork-and-upstream).

Outside the lab, on the 14600KF + RTX 4070 Ti, Qwen3-Coder-30B-A3B UD-Q4_K_XL with a 3000 MiB cache generated one
256-token answer at 43.3 tok/s against 29.2 without the cache.
