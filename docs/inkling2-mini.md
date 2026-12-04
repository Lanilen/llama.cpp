# Inkling 2 Mini on the fork

> **One tuned setup, two measured ones.** The 14600KF + RTX 4070 Ti setup below was searched by hand on Unsloth's
> UD-Q4_K_XL; the RX 480 and R9700 numbers are measurements of the fork against upstream, not tuned setups.

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`inkling2_loop` in llama.cpp) is a 26.4B
mixture of experts: 24 stored layers, each with 128 routed experts of which a token uses 8, and no shared expert.
Layers 6–17 run three times a token, each pass with its own attention and convolution state but the same weights, so a
token makes 48 layer passes over 24 layers' experts. The experts are most of the model and ship in NVFP4.

What the fork adds for it:
- **Vulkan fuses most of its small ops:** five fusions
  ([Inkling 2's small ops](moe-hot-spare.md#inkling-2s-small-ops)).
- **The hot spare cache keeps one resident set per physical layer,** so an expert cached for one pass serves the
  other two ([Looped models](moe-hot-spare.md#looped-models)).
- **An expert predictor trained for it,** on 718 traces ([its results](moe-predictor.md#inkling-2-mini)), on Hugging
  Face as [Lanilen/Inkling-2-Mini-Expert-Predictor](https://huggingface.co/Lanilen/Inkling-2-Mini-Expert-Predictor),
  for requests through the chat template.
- **Speculative decoding with the model's own drafter** (DSpark), from upstream's open
  [#32218](https://github.com/ggml-org/llama.cpp/pull/32218) taken early, and a Vulkan ARGMAX fast enough for its
  vocabulary-sized rows ([DSpark](#speculative-decoding-with-its-dspark-drafter)).
- **A 256k context on one R9700:** flash attention reads the model's position bias by index for long prompts, from
  upstream's [#32740](https://github.com/ggml-org/llama.cpp/pull/32740) and the open
  [#32898](https://github.com/ggml-org/llama.cpp/pull/32898) taken early ([Long context](#long-context)).

## Contents

- [Quick start](#quick-start)
- [The files](#the-files)
- [A 6–12 GB NVIDIA GPU: 14600KF + RTX 4070 Ti](#a-612-gb-nvidia-gpu-14600kf--rtx-4070-ti)
- [One RX 480: 1920X + RX 480](#one-rx-480-1920x--rx-480)
- [Whole on one GPU: 1920X + R9700](#whole-on-one-gpu-1920x--r9700)
- [Long context](#long-context)
- [Speculative decoding with its DSpark drafter](#speculative-decoding-with-its-dspark-drafter)
  - [The Draft Kit: a dictionary and a learned exit](#the-draft-kit-a-dictionary-and-a-learned-exit)
- [What a token waits on](#what-a-token-waits-on)
- [Tried and not kept](#tried-and-not-kept)
- [Still to measure](#still-to-measure)

## Quick start

The commands Local Coder's presets run on these machines (2026-11-29), on `polaris` from `c96e591b1` with the
[Draft Kit](https://huggingface.co/Lanilen/Inkling-2-Mini-Draft-Kit)'s files v2 and the
[expert predictor](https://huggingface.co/Lanilen/Inkling-2-Mini-Expert-Predictor). They pass Inkling's own sampling
(`--temp 1.0 --top-p 1.0 --top-k 0`): a request at a temperature above 0 gets sampled drafts with their own exit, one at
temperature 0 greedy drafts with the first exit. They also pass `--reasoning off --reasoning-effort none`, which makes
Inkling think the least it can (a few lines before a simple answer): for more thinking, give `--reasoning-effort low`,
`medium` or `high`, or leave both out. The drafting works per token either way; longer reasoning makes longer answers.

**Whole on one GPU (1920X + R9700, 32 GB):**

```bash
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 LLAMA_GRAPH_CACHE=8 \
GGML_VK_ALLOW_GRAPHICS_QUEUE=1 RADV_PERFTEST=transfer_queue GGML_VK_SPIN_WAIT=2000 GGML_VK_FLOPS_PER_SUBMIT=100000000 \
GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296 \
llama-server -m Inkling-2-Mini-UD-Q4_K_XL.gguf -dev Vulkan2 -ngl 99 -c 32768 -np 1 -b 2048 -ub 2048 \
  -md dspark-Inkling-2-Mini-Q8_0.gguf -devd Vulkan2 -ngld 99 --spec-type draft-dspark --spec-draft-n-max 4 \
  --spec-draft-dict inkling2-dict-24k.txt --spec-draft-dict-families inkling2-families-1024.txt \
  --spec-draft-exit-model inkling2-exit-v1.txt --spec-draft-exit-model-sampled inkling2-exit-sampled-v1.txt -bs \
  --temp 1.0 --top-p 1.0 --top-k 0 --reasoning off --reasoning-effort none
```

`Vulkan2` is the R9700 on that machine (`llama-server --list-devices`). The preset's environment there also holds the
machine's settings for its other models (the hot spare cache's and the CPU experts' switches), which do nothing for a
model with no cache and no experts on the CPU.

**Experts in RAM (14600KF + RTX 4070 Ti 12 GB, 32 GB of RAM):**

```bash
GOMP_SPINCOUNT=30000000 GGML_CPU_MMID_FLAT=128 LLAMA_GRAPH_CACHE=8 GLIBC_TUNABLES=glibc.malloc.hugetlb=1 \
LLAMA_OFFLOAD_FAST=1 LLAMA_LOOP_EXPS_COPY=1 LLAMA_LOOP_EXPS_COPY_MIN=513 LLAMA_OFFLOAD_PREFETCH=1 \
llama-server -m Inkling-2-Mini-UD-Q4_K_XL.gguf --device Vulkan0 -ngl 99 -ot _exps=CPU -t 6 -c 16384 -np 1 \
  -b 2048 -ub 2048 --load-mode none \
  --moe-cache-mode hot-spare --moe-cache-resize --moe-cache-mib 8000 --moe-cache-batch 512 \
  --moe-cache-predictor inkling2-pred-v5.moepred --moe-cache-predictor-start inkling2-start-v5.moepred \
  --moe-cache-predictor-device Vulkan0 --moe-cache-refill 0 --moe-cache-predictor-answer-gain 8 \
  -md dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 4 -ngld 99 \
  --spec-draft-dict inkling2-dict-24k.txt --spec-draft-dict-families inkling2-families-1024.txt \
  --spec-draft-exit-model inkling2-exit-v1.txt --spec-draft-exit-model-sampled inkling2-exit-sampled-v1.txt -bs \
  --temp 1.0 --top-p 1.0 --top-k 0 --reasoning off --reasoning-effort none
```

`--load-mode none` pins the experts in RAM (about 15 GB more, prompts +15–27%); without the RAM for it, leave it out.
The 8000 MiB cache leaves room for a minimal desktop on the card; with a full desktop session, lower it. The sections
below explain each setting ([the cache, the predictor](#a-612-gb-nvidia-gpu-14600kf--rtx-4070-ti),
[released prompts](#released-prompts-and-the-drafter-on-the-rtx-4070-ti), and the
[RX 480's setup](#released-prompts-and-the-drafter-on-the-rx-480)).

The two everyday requests through these commands (answers in tokens a second, review / notes; at temperature 1.0 the
medians of ten passes):

| | no drafter | the shipped drafter | with the Draft Kit |
| --- | --- | --- | --- |
| R9700, temperature 0 | 65.4 / 65.5 | 76.1 / 80.4 | **96.4 / 96.7** |
| R9700, temperature 1.0 | 60.4 / 60.5 | 54.3 / 59.5 | **80.9 / 83.4** |
| RTX 4070 Ti, temperature 0 | 36.5 / 36.0 | 43.1 / 47.9 | **55.3 / 59.0** |
| RTX 4070 Ti, temperature 1.0 | 35.7 / 35.4 | 36.6 / 40.2 | **49.4 / 52.3** |

The presets' reasoning options change the prompts and the answers: the RTX 4070 Ti's numbers further down, from a
direct command with reasoning on, are not comparable with these (its answers there draft better; its steps cost 7–13%
more).

## The files

**The model:** Unsloth's [Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF). Since 2026-11-23
its files are in the layout llama.cpp reads (the same files as under `Mainline_Support/`, where they end in
`.gguf_file`). A file downloaded before that day is in Unsloth's own looped layout, now under `Old_Support/`, which
neither this fork nor upstream loads: its UD-Q4_K_XL has 17,629,759,456 bytes, the current one 17,629,760,736.

Every UD quant keeps the experts in NVFP4, as the model ships them, and keeps the dense weights (attention and the
rest) at 8 bits. They differ in the few layers whose experts aren't NVFP4:

| file | size | dense weights | experts |
| --- | --- | --- | --- |
| UD-Q4_K_XL | 17.63 GB | Q8_0 | NVFP4, Q8_0 in 4 layers |
| UD-Q4_K_M | 16.61 GB | Q8_0 | NVFP4, Q5_K / Q8_0 in 4 layers |
| UD-IQ4_XS | 15.73 GB | Q8_0 and Q6_K | NVFP4, smaller types in 4 layers |

The setup below uses UD-Q4_K_XL; UD-Q4_K_M has the same dense part and should run at about the same speed. A Q4_K_M
requantized from ggml-org's Q8_0, which squeezes the dense part to 4 bits as well and requantizes the experts, runs
faster wherever the dense part is on the GPU's critical path (one RX 480: 16.7 tokens a second against 14.3 on the
requests below) at a cost in quality. Against ggml-org's Q8_0 by KL divergence (1024-token chunks of upstream's
`docs/build.md` and `function-calling.md`, and of `src/llama-vocab.cpp`):

| file | mean KLD, prose / code | 99th percentile | the Q8_0's top token |
| --- | --- | --- | --- |
| UD-Q4_K_XL | 0.0022 / 0.0031 | 0.025 / 0.043 | 98.4% / 98.8% |
| Q4_K_M from the Q8_0 | 0.0109 / 0.0120 | 0.108 / 0.155 | 96.9% / 97.6% |

The Q8_0's dense part has UD's precision and its experts are the NVFP4 ones converted up, so UD's numbers are mostly
the reference's own rounding: UD-Q4_K_XL is the release to within that, and the Q4_K_M 4–5 times further off.

**Without upstream's loop fix** the UD files give wrong output: perplexity 95.8 against 6.22 on a 768-token text.

**The predictor:** `inkling2-pred-v5.moepred` and its start file `inkling2-start-v5.moepred` from
[Lanilen/Inkling-2-Mini-Expert-Predictor](https://huggingface.co/Lanilen/Inkling-2-Mini-Expert-Predictor). It was
trained on the routing of ggml-org's Q8_0 and serves the UD files as well.

**It is made for the chat template:** llama-server's chat endpoint, or `llama-cli` in conversation mode. On raw
completion (`llama-completion -no-cnv`, or the server's `/completion` with a plain prompt) it makes the cache 2–3%
slower than without it: a continued document keeps its prompt's topic, so there is no new turn to predict, and the
cache's own recent counts already hold its experts ([Raw completion](moe-predictor.md#raw-completion)). Leave out
`--moe-cache-predictor` and `--moe-cache-predictor-start` there.

**The drafter:** `dspark-Inkling-2-Mini-Q8_0.gguf` from the same repository (0.50 GB), Unsloth's conversion of the
drafter Thinking Machines ship with the model (`mtp.safetensors`). The 0.40 GB `dspark-Inkling-2-Mini-Q8_0_Old.gguf`
beside it is in Unsloth's own format.

## A 6–12 GB NVIDIA GPU: 14600KF + RTX 4070 Ti

The 14600KF (6 performance and 8 efficiency cores) with 32 GB of DDR5, the RTX 4070 Ti (12 GB, PCIe 4.0 x16: 23 GB/s
of uploads from pinned memory), Linux, Vulkan, the desktop on the same GPU. UD-Q4_K_XL at 16k context, its experts in
system memory:

```bash
GOMP_SPINCOUNT=30000000 GGML_CPU_MMID_FLAT=128 LLAMA_GRAPH_CACHE=8 \
llama-server -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -ngl 99 -ot _exps=CPU --no-op-offload -t 6 -c 16384 -b 512 -ub 512 \
  --moe-cache-mode hot-spare --moe-cache-mib 3500 --moe-cache-resize --moe-cache-batch 16384 \
  --moe-cache-predictor inkling2-pred-v5.moepred --moe-cache-predictor-start inkling2-start-v5.moepred \
  --moe-cache-predictor-device Vulkan0 --moe-cache-refill 0 --moe-cache-predictor-answer-gain 8
```

**30–32 tokens a second generating, 70 on a 1.3k-token prompt, 6.4 GB of VRAM at peak** (a light desktop's 0.1 GB
included; two passes of chat requests, 256 tokens each). With a 7500 MiB cache on the same card: **35–37 tokens a
second in 10.4 GB.**

| setting | why |
| --- | --- |
| `-ngl 99 -ot _exps=CPU` | attention and the rest on the GPU, the experts in system memory |
| `--no-op-offload` | **needed on NVIDIA when prompts keep the cache,** as here. Without it, a prompt's ubatch reserves 8.5–10 GB for whole copies of the looped layers' experts beside the cache, which the driver refuses ([Looped models](moe-hot-spare.md#looped-models)); with it, the compute buffer is 0.65 GB. Not needed for [released prompts](#released-prompts-and-the-drafter-on-the-rtx-4070-ti) |
| `-t 6` | the performance cores. More threads put work on the efficiency cores, and every expert op waits for the slowest thread (below) |
| `-b 512 -ub 512`, `--moe-cache-batch 16384` | prompts keep the hot spare: the cache is released for a batch larger than `--moe-cache-batch`, judged on the whole batch the server hands over |
| `--moe-cache-mib 3500` | the hot spare's size (below) |
| the predictor | 66.0% of the selections served against 62.7% without it (version 3) |
| NVIDIA's PowerMizer on "Prefer Maximum Performance" | `nvidia-settings -a "[gpu:0]/GpuPowerMizerMode=1"` (until the X session ends). With the experts on the CPU the GPU works in short bursts, and in the default Auto mode the driver keeps it in its lowest power state through a prompt: every burst then runs at idle clocks. Prompts are 16–18% faster with it (below); generation is the same, and the idle card draws 43 W where it drew 13 |
| `GOMP_SPINCOUNT`, `GGML_CPU_MMID_FLAT`, `LLAMA_GRAPH_CACHE` | the CPU's threads keep spinning between the expert ops, the CPU's expert rows are cut in one list, a graph is kept per batch length ([FORK.md](../FORK.md#setups) has them for the other setups) |

**The cache size.** Everything but the cache takes about 2.7 GB with this file, so the cache can be the free VRAM
less about 3.2 GB:

| `--moe-cache-mib` | VRAM at peak | selections served | generation |
| --- | --- | --- | --- |
| 1500 | 4.4 GB | 43.7% | 23.3–26.6 tok/s |
| 3500 | 6.4 GB | 67.1% | 30.3–32.1 tok/s |
| 7500 | 10.4 GB | 88.0% | 34.9–37.1 tok/s |

That is about 2.5 GB on a 6 GB card, 4.5 GB on an 8 GB card with no desktop on it, and 8.5 GB on a 12 GB one. The
VRAM figures are of the build of 2026-11-25, 1.2 GB lower than before: a prompt batch's compute buffer is 0.65 GB
where it was 1.9 GB, since the inner nodes of the fused chains get no memory
([Inkling 2's small ops](moe-hot-spare.md#inkling-2s-small-ops)). Measured again at 3500 (6.7 GB with a 0.45 GB
desktop on the card, 8.7 GB without the change) and with an 8500 MiB cache, which now fits this card: 11.7 GB with
that desktop, and 93.0% of the selections served in the two requests below, where 7500 serves 89.8%. Generation is
the same with and without the change.

**Two everyday requests** through the chat endpoint, warm, two passes: a code review (10 KB of C++ and a report of a
hang, 3.6k tokens of prompt, a 1,200-token answer) and release notes drafted from 10 KB of notes (3.3k and 900):

| `--moe-cache-mib` | review: answer, prompt, whole request | notes: answer, prompt, whole request | selections served |
| --- | --- | --- | --- |
| 1500 | 26.7–27.1 tok/s, 44 tok/s, 127 s | 26.0–26.5, 48, 103–105 s | 49.7% |
| 3500 | 29.3–32.2, 48–50, 110–116 s | 27.9–31.4, 61–62, 83–86 s | 72.0% |
| 7500 | 36.2–36.3, 62, 91 s | 36.5–36.6, 103, 57 s | 89.8% |

The answers' text differs from pass to pass: what the cache holds changes which experts the CPU computes, and the
CPU rounds differently.

Those were measured with PowerMizer on Auto. On "Prefer Maximum Performance", the build of 2026-11-25 reads the
review's prompt at 58 tokens a second and the notes' at 72–73 with the 3500 MiB cache (50 and 63 on Auto, the card in
P8 for most of a prompt), and at 78 and 131–135 with 8500 MiB; the answers come at 31–32 and 37–38 tokens a second
in either mode, and the whole requests take 100 s and 75 s (3500), 78 s and 49 s (8500).

**Threads** (the requantized Q4_K_M, the same settings with `--moe-cache-jit 8`): 6 threads read prompts at 118 tokens
a second and generate at 31–32; 8 threads 82 and 28; 12 threads 101 and 28; 14 threads 99 and 23–27.

### Released prompts and the drafter on the RTX 4070 Ti

The settings above keep the cache for every prompt, so its misses run on the CPU and a 3.6k-token prompt reads at
about 60 tokens a second. Prompts above 512 tokens can instead release the cache and run on the GPU with op offload, and
with the prefetch (`LLAMA_OFFLOAD_PREFETCH=1`) their experts upload while the GPU computes the layers before
([Released prompts](moe-hot-spare.md#released-prompts-the-prefetch-into-slots)). With the drafter and
[the Draft Kit](#the-draft-kit-a-dictionary-and-a-learned-exit):

```bash
GOMP_SPINCOUNT=30000000 GGML_CPU_MMID_FLAT=128 LLAMA_GRAPH_CACHE=8 \
LLAMA_OFFLOAD_FAST=1 LLAMA_LOOP_EXPS_COPY=1 LLAMA_LOOP_EXPS_COPY_MIN=513 LLAMA_OFFLOAD_PREFETCH=1 \
llama-server -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -ngl 99 -ot _exps=CPU -t 6 -c 16384 -b 2048 -ub 2048 \
  --moe-cache-mode hot-spare --moe-cache-mib 8000 --moe-cache-resize --moe-cache-batch 512 \
  --moe-cache-predictor inkling2-pred-v5.moepred --moe-cache-predictor-start inkling2-start-v5.moepred \
  --moe-cache-predictor-device Vulkan0 --moe-cache-refill 0 --moe-cache-predictor-answer-gain 8 \
  -md dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 4 -ngld 99 \
  --spec-draft-dict inkling2-dict-24k.txt --spec-draft-dict-families inkling2-families-1024.txt \
  --spec-draft-exit-model inkling2-exit-v1.txt -bs
```

The two everyday requests, warm, two passes, the build of 2026-11-27 with an 8000 MiB cache and a minimal desktop on
the card (0.1 GB), PowerMizer on "Prefer Maximum Performance":

| | review: answer, prompt | notes: answer, prompt | VRAM at peak |
| --- | --- | --- | --- |
| prompts kept (the settings above, no drafter) | 35.7–36.9, 67–68 tok/s | 36.4–37.1, 117 | 10.8 GB |
| released with the prefetch, no drafter | 34.7–35.6, 723–729 | 35.8–35.9, 648–651 | 11.1 GB |
| + the shipped drafter | 54.3–59.5, 704–706 | 54.3–56.3, 640–644 | 11.6 GB |
| + the drafter with the Draft Kit and `-bs` | **59.6–59.8, 704–709** | **63.1–64.1, 639–646** | 11.7 GB |

The prompts read 10.8x (the review) and 5.5x (the notes) faster released with the prefetch than kept; without the
prefetch, released, they read at 466–472 and 412–425. Generation after a released prompt is about 3% slower than with
the cache kept (the restore, still to look at). At the model's sampling (temperature 1.0, top-p 1.0, top-k 0; medians
of five passes): 34.9 / 42.3 / **51.4** tok/s on the review and 34.8 / 47.8 / **52.8** on the notes, without a drafter
/ with the shipped one / with the kit. `--no-op-offload` is left out: with the cache released, op offload's buffers
fit. The cache: 6900 / 7500 / 8000 / 8500 MiB serve 87.6 / 89.7 / 91.0 / 92.3% of the selections with the kit, at
10.9 / 11.5 / 11.7 / 11.8 GB, with answers the same within the runs' spread from 7500 up.

**Pinned experts and the prompt's edges** (the landing of 2026-11-28). With `--load-mode none` the experts sit in
pinned host memory (`-ot _exps=CPU` puts them in Vulkan_Host when the file isn't mapped) and the uploads read them
where they are, without the staging copy (it costs ~15 GB of RAM: the experts are no longer the file's pages). The
cache's start prediction skips a prompt whose later batches release the cache (the restore predicts for the answer),
and the server prepares each context checkpoint's buffer ahead (`LLAMA_CKPT_PREFAULT`). The everyday requests with the
kit, minimal desktop, warm, two passes each:

| | review: prompt, answer, request | notes: prompt, answer, request |
| --- | --- | --- |
| the build of 2026-11-27 | 713 tok/s, 52.5, 27.9 s | 649, 54.3, 21.7 s |
| this landing, the file mapped | 747, 51.9, 27.9 s | 686, 55.1, 21.1 s |
| this landing, `--load-mode none` | **910, 53.8, 26.3 s** | **825, 56.0, 20.1 s** |

The checkpoints themselves split each prompt (upstream #20288: at the last user message, and 4 + n_ubatch and 4 tokens
before its end), and on the RTX 4070 Ti those splits are most of what a prompt costs past its batches:
`--ctx-checkpoints 0` reads the same prompts 37-44% faster, but a follow-up that diverges inside the cached prompt (a
template that drops the last turn's thinking) then reads the whole conversation again.

**The desktop on the same GPU costs about a third of the speed** with the experts in RAM: with a full desktop session
on the card (0.55 GB, the same PowerMizer setting) every arm generated about a third slower, 23.9 / 32.5 / 39.4 and
23.8 / 38.4 / 42.1 tok/s at 6900 MiB, the prompts the same. A generated token is ~2,600 small dispatches, and the
desktop's work (or its own power policy) lands between them.

## One RX 480: 1920X + RX 480

One Radeon RX 480 (8 GB) with the Threadripper 1920X (12 cores), the dense part on the card and the experts in system
memory, a 5000 MiB hot spare. These are the settings the measurements ran with, not a tuned setup:

```bash
GOMP_SPINCOUNT=30000000 GGML_CPU_MMID_FLAT=128 GGML_CPU_MMID_GLU=1 GGML_CPU_MMID_FFN=1 \
  GGML_VK_FLOPS_PER_SUBMIT=25000000 LLAMA_GRAPH_CACHE=8 \
llama-server -m Inkling-2-Mini-Q8_0.gguf -dev Vulkan3 -ngl 99 -ot _exps=CPU -t 12 -np 1 \
  --moe-cache-mode hot-spare --moe-cache-mib 5000 --moe-cache-resize \
  --moe-cache-predictor inkling2-pred-v5.moepred --moe-cache-predictor-start inkling2-start-v5.moepred \
  --moe-cache-predictor-device Vulkan3 --moe-cache-refill 0 --moe-cache-predictor-answer-gain 8
```

`Vulkan3` is the RX 480 on that machine (`llama-server --list-devices`). RADV places a compute buffer larger than the
card in system memory, so the prompts' 8 GB reservation runs here
without `--no-op-offload`.

**Against the CPU alone,** a 1,267-token document then 256 generated tokens (llama-completion, the plain hot spare):

| file | CPU alone | the hot spare | selections served |
| --- | --- | --- | --- |
| ggml-org's Q8_0 | 6.4 tok/s, prompt 25 tok/s | 14.9 tok/s, prompt 34 tok/s | 66.7% |
| Q4_K_M from the Q8_0 | 7.3 tok/s, prompt 26 tok/s | 17.9 tok/s, prompt 57 tok/s | 80.3% |
| UD-Q4_K_XL | | 15.3 tok/s, prompt 62 tok/s | 80.5% |

UD-Q4_K_XL generates more slowly than the Q4_K_M here because its 8-bit dense weights run on the card every token,
in the chain a token waits on ([below](#what-a-token-waits-on)); it reads prompts fastest. The CPU-alone
column was measured before the fusions of 2026-11-23, which don't change the CPU's work; the hot spare's on the build
of 2026-11-25 (its prompts were 33, 48 and 56 before the prompt work).

**Two everyday requests** (the ones in the 4070 Ti section above), with the predictor:

| file | review: answer, prompt, whole request | notes: answer, prompt, whole request | selections served | VRAM at peak |
| --- | --- | --- | --- | --- |
| UD-Q4_K_XL | 14.5–14.6 tok/s, 58 tok/s, 144 s | 14.6, 55, 122 s | 81.3% | 7.9 GB |
| Q4_K_M from the Q8_0 | 16.6–16.7, 48, 146 s | 16.7, 46, 126 s | 79.0% | 8.0 GB |

UD-Q4_K_XL's row is of the build of 2026-11-25, whose prompt batches are faster on every card
([Inkling 2's small ops](moe-hot-spare.md#inkling-2s-small-ops)): it read these prompts at 46–49 tokens a second
before, and a request took 157 and 134 s. The Q4_K_M's row was measured before.

**With the predictor,** chat requests through llama-server: it serves 7–10 points more of the selections at an
answer's start and on a conversation's second turn, and generates 3.2% faster with the Q8_0 and 2.6% with the Q4_K_M
([the table](moe-predictor.md#live-against-the-plain-hot-spare)). On the document above, without the chat template, it
serves fewer (61.8% against 66.7% at Q8_0) and a token takes 80.1 ms against 77.5: leave it out for raw completion.

**The fusions of 2026-11-23** (the loop controllers, the short convolutions, the SITU activation, the attention's
biased mask) shorten a token by 10%: 75.5 → 67.8 ms with the Q8_0 on the document above, with the same text.

### Released prompts and the drafter on the RX 480

The RTX 4070 Ti's release (above) works on the 8 GB card too: prompts above 512 tokens release the cache and run on the
GPU at `-b 2048 -ub 2048`, with the fast copies and the loop's aliases. Without `--no-op-offload` RADV places what
doesn't fit in system memory, so watch GTT: at `-ub 1024` the same setup spilled 7 GB there and read prompts slower
than with the cache kept. The prefetch (`LLAMA_OFFLOAD_PREFETCH`) buys nothing here and costs the answers a little,
so it is left out:

```bash
GOMP_SPINCOUNT=30000000 GGML_CPU_MMID_FLAT=128 GGML_CPU_MMID_GLU=1 GGML_CPU_MMID_FFN=1 \
  GGML_VK_FLOPS_PER_SUBMIT=25000000 LLAMA_GRAPH_CACHE=8 \
  LLAMA_OFFLOAD_FAST=1 LLAMA_LOOP_EXPS_COPY=1 LLAMA_LOOP_EXPS_COPY_MIN=513 \
llama-server -m Inkling-2-Mini-UD-Q4_K_XL.gguf -dev Vulkan3 -ngl 99 -ot _exps=CPU -t 12 -np 1 -b 2048 -ub 2048 \
  --moe-cache-mode hot-spare --moe-cache-mib 5000 --moe-cache-resize --moe-cache-batch 512 \
  --moe-cache-predictor inkling2-pred-v5.moepred --moe-cache-predictor-start inkling2-start-v5.moepred \
  --moe-cache-predictor-device Vulkan3 --moe-cache-refill 0 --moe-cache-predictor-answer-gain 8 \
  -md dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 4 -ngld 99 \
  --spec-draft-dict inkling2-dict-24k.txt --spec-draft-dict-families inkling2-families-1024.txt \
  --spec-draft-exit-model inkling2-exit-v1.txt -bs
```

The two everyday requests with the kit, warm, two passes (the build of 2026-11-28):

| | review: prompt, answer, request | notes: prompt, answer, request |
| --- | --- | --- |
| prompts kept (the settings of the section above + the kit) | 61.9 tok/s, 21.2, 116.6 s | 58.4, 21.8, 97.6 s |
| released at `-ub 2048` | **119.7, 21.0–21.2, 86.6–87.6 s** | **115.8–116.0, 20.8–22.2, 69.2–71.7 s** |

The prompts read about twice as fast, and a request takes a quarter less time. Pinned experts (`--load-mode none`)
change nothing on this card: the link, not the staging copy, bounds the uploads there.

**The cache size** with the drafter and this prompt path (generation hits, answers, VRAM at peak):

| `--moe-cache-mib` | selections served | answers | VRAM at peak |
| --- | --- | --- | --- |
| 4000 | 73.5% | 20.3–21.4 tok/s | 7.4 GB |
| 4500 | 77.4% | 20.1–21.3 | 7.9 GB |
| 5000 | 80.0% | 20.7–22.2 | 7.9 GB |
| 5250 | 81.3% | 15.2–17.0 | 8.2 GB |

At 5250 the card is full (8,170 of 8,192 MiB) and the answers lose a quarter; 5000 is the size to run.

## Whole on one GPU: 1920X + R9700

Inkling fits a Radeon AI PRO R9700 (32 GB) whole, so it needs no cache. llama-bench on one R9700, two passes each, the
fork (the build of 2026-11-25) against upstream llama.cpp at `e300919cc` (2026-11-22), with Vulkan and with ROCm 7.2.4:

| file | build | generation | at depth 2048 | prompts of 512 | at depth 2048 |
| --- | --- | --- | --- | --- | --- |
| UD-Q4_K_XL | **the fork** | **63.9 tok/s** | **62.3** | **1960 tok/s** | **1837** |
| UD-Q4_K_XL | upstream, Vulkan | 37.1–37.3 | 37.2–37.4 | 1195–1204 | 965–970 |
| UD-Q4_K_XL | upstream, ROCm | 33.7 | 35.1 | 1278 | 656–657 |
| Q8_0 | **the fork** | **60.1** | **58.4** | **2307** | **2072** |
| Q8_0 | upstream, Vulkan | 36.2 | 36.2 | 1308–1313 | 1043–1045 |
| Q8_0 | upstream, ROCm | 31.2 | 32.2 | 1453–1458 | 701 |

- **Generation:** the fork is 66–72% faster than upstream's Vulkan and 90–93% faster than ROCm, from the fusions of
  the model's small ops ([Inkling 2's small ops](moe-hot-spare.md#inkling-2s-small-ops)).
- **Prompts:** at 512 tokens the fork is 63–76% ahead of upstream's Vulkan and 53–59% ahead of ROCm; at a depth of
  2048, 90–98% ahead of the first and at 2.8–3.0 times the second's speed. Before the prompt work of 2026-11-24 it
  read 512 tokens at 1360–1382 (UD-Q4_K_XL) and 1554–1558 (Q8_0), 6–8% ahead of ROCm.
- **UD-Q4_K_XL against the Q8_0:** 6% faster at generation, because its dense weights are 8-bit too.
- **The two everyday requests** of the 4070 Ti section, warm: UD-Q4_K_XL answers at 59.9–60.1 tok/s and reads the
  prompts at 1,464–1,504 (the review takes 22.4 s, the notes 17.2 s), in 17.8 GB of VRAM. With the drafter, 79–86
  tok/s ([DSpark](#speculative-decoding-with-its-dspark-drafter)). Before the prompt work below it read them at
  1,110–1,140, and the Q8_0 at 1,230–1,270 with answers at 55.3.
- **`-b 2048 -ub 2048` for long prompts:** the server's default ubatch is 512. With 2048 the same prompts read at
  1,883–1,909 tokens a second (+27%) for 3.6 GB more VRAM (21.4 GB); generation is the same. An expert's weights are
  walked once for the tokens it gets in a batch, so a larger batch gives each expert more of them: a 3.5k-token
  prompt alone reads at 1,547 with 512 and 2,017 with 2048.
- **A larger context with a larger ubatch:** before the indexed bias ([Long context](#long-context)) ubatch × context
  could not pass 2048 × 16384 on Vulkan, so 32k took `-ub 1024` and 64k `-ub 512`. Now 32k takes `-ub 2048`: with the
  drafter, the two requests above read at 2,003–2,026 tokens a second (1,705–1,797 with `-ub 1024`) and a 29k prompt at
  1,661, in 23.4 GB.
- **`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`** in the server's environment (glibc 2.35 and later, with transparent
  huge pages on `madvise` or `always`): the prompts read at 1,553–1,606 tokens a second (+7%), and at 2,054–2,087
  with `-ub 2048` (+9%). For a model with windowed attention and recurrent state the server saves two context
  checkpoints near the end of every prompt, as upstream does on every backend: 164 MiB each here, read back from the
  card into a fresh allocation, about 127 ms each on the 1920X. With huge pages that allocation takes 2 MiB pages
  and far fewer page faults. Generation is unchanged.
- **Prompt batches:** seven changes of 2026-11-24 took these prompts from 1,121–1,169 tokens a second to those
  numbers, and a prompt batch's compute buffer from 1,863 to 633 MiB (7,728 to 3,916 MiB at 2048 tokens)
  ([Inkling 2's small ops](moe-hot-spare.md#inkling-2s-small-ops)).
- **Upstream's own fix for the SCALE of a view** (#32735, after the fork's base) took its Vulkan from 18.5 to 36.2
  tokens a second on the Q8_0. Before it, two scales a layer pass ran on the CPU, as they did in the fork until its own
  fix.

## Long context

Its GGUF gives a context of 1,048,576 tokens. Its full attention is 8 of the 48 layer passes a token (layers 5, 11
and 17 in each of their passes, and 23); the others see a window of 1024. A cell of the full layers' K/V cache takes 32
KiB in F16 for the 8 passes, so 262,144 cells take 8 GiB in F16 and 4.25 GiB in q8_0.

**The position bias.** Each attention head adds a bias by the distance from the query to the cell (1024 learned
distances, one more for all farther cells). Upstream builds it as a mask per head, ubatch × context × 24 heads in F32,
and Vulkan allows 4 GiB a buffer (`maxBufferSize` on RADV and NVIDIA): at 262,144 cells the ubatch can be at most 170.
Past that the bias runs on the CPU. The fork takes upstream's flash attention with an indexed bias: the attention reads
the distances (one int32 a query and cell) and a small table per query and head, and the per-head mask is never built.
- **The contract** is upstream's [#32740](https://github.com/ggml-org/llama.cpp/pull/32740) (merged), the **Vulkan
  kernels** its open [#32898](https://github.com/ggml-org/llama.cpp/pull/32898) by 0cc4m (every path: scalar,
  coopmat1 and its flip, coopmat2, Intel's), and the **graph side** pwilkin's, written for #32740 and moved out of it
  before the merge.
- **Small batches keep the mask.** The fork's fused mask is faster for answers and draft checks: with the indexed
  bias for every batch, answers at 250k cells came at 24 tokens a second against 33. A batch of up to 16 tokens keeps
  the per-head mask while its F32 size is at most `LLAMA_ATTN_BIAS_DENSE_SMALL_MIB` (1024 by default), a larger batch
  while it is at most `LLAMA_ATTN_BIAS_DENSE_MIB` (64 by default; 0 takes the indexed bias for every batch). A prompt
  batch's mask grows with the context (1024 tokens at 8k: 768 MiB), and past the first batch the indexed bias reads
  it faster. Against 1024 MiB for every batch, on the R9700 with UD-Q4_K_XL: `-ub 2048` prompts at 2k / 4k of context 2,368 /
  2,342 → 2,470 / 2,418 tok/s, `-ub 512` at 16k 1,452 → 1,547, the everyday prompts of the 32k preset +3%; an RX 480
  with the experts in system memory, `-ub 1024` at 2k / 4k 105.9 / 103.7 → 108.6 / 114.7. A prompt's first batch, at
  depth 0, is 1–3% slower. Answers take the same time a verify step (the 32k preset 28.6 / 29.5 → 27.6 / 28.7 ms, the
  256k preset at 250k cells 62.3 → 60.5 ms), where a 64 MiB cap for every batch took 64.5.
- **The old path** in the same build: `GGML_VK_DISABLE_FA_INDEXED_BIAS=1`.
- **The logits** against the per-head mask: mean KL divergence 0.0017–0.0036 (chunks of 4k and 16k, prose and code),
  the same top token 98.2–98.9% of the time. The flip path adds the bias in F32 as the CPU's reference does; the mask
  rounded mask and bias together to F16.

Local Coder's preset on the R9700 with the drafter (`--spec-type draft-dspark --spec-draft-n-max 4`), UD-Q4_K_XL, the
two everyday requests of the 4070 Ti section and prompts of the fork's own sources:

| `-c 262144` | everyday prompts | everyday answers | prompts of 60k / 120k / 250k | answer at 250k | VRAM |
| --- | --- | --- | --- | --- | --- |
| per-head mask, `-ub 160`, q8_0 K/V | 875–897 tok/s | 67–77 tok/s | 775 / 629 / 445 | 32.9 tok/s | 27.2 GB |
| indexed, `-ub 2048`, q8_0 | 1,906–1,918 | 68–84 | 1,333 / 908 / 525 | 33.1 | 28.0 GB |
| indexed, `-ub 512`, q8_0 | 1,501–1,542 | 69–79 | – / – / 624 | 32.3 | 26.2 GB |
| indexed, `-ub 512`, F16 | 1,481–1,534 | 65–82 | – / – / 589 | 36.5 | 28.5 GB |

- **A 250k-token prompt** takes 6.7 minutes with `-ub 512` and q8_0 (9.4 before); the answer that follows comes at
  32–37 tokens a second, against 68–84 near the start of the context.
- **`-ub 2048` against 512:** 25% faster on everyday prompts, 16% slower on a 250k one (the distances, an int32 a query
  and cell, are filled on the CPU and uploaded with each ubatch: 2 GiB at 2048 tokens of a full context).
- **F16 K/V** answers at depth 13% faster than q8_0 and fits one R9700 at `-ub 512` with about 4 GiB to spare; at
  `-ub 2048` it does not fit, and the card fell back to system memory and then reset.
- **One R9700 is enough** for 256k; the second is not needed.

## Speculative decoding with its DSpark drafter

Thinking Machines ship Inkling 2 Mini with a drafter of its own (`mtp.safetensors`, 318M parameters): three dense
layers read the target's hidden states at three points of its layers and after its final norm, draft a block of up to
eight tokens in one pass, and a small Markov head then picks the block's tokens one after another. It borrows the
target's embeddings and output head. Upstream's support is [#32218](https://github.com/ggml-org/llama.cpp/pull/32218)
by pwilkin, still under review; the fork has it merged as it stands, with [Unsloth's
conversion](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) of the drafter ([The files](#the-files)).

```bash
LLAMA_GRAPH_CACHE=8 llama-server -m Inkling-2-Mini-UD-Q4_K_XL.gguf -ngl 99 -c 16384 \
  -md dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 4 --spec-draft-p-min 0.8 -ngld 99
```

The drafter spans the target's devices (it reads their output head), so it takes no `-devd` of its own.

**On the R9700,** the model whole, the two everyday requests and a third that writes new code (a C++ bounded queue and
its tests, a 1,200-token answer), warm, two passes:

| drafts | review | notes | new code | drafts accepted: review / notes / code |
| --- | --- | --- | --- | --- |
| none | 59.9 tok/s | 60.1 | 61.3 | |
| 2 | 75.1 | 71.4 | 64.5 | 87% / 80% / 64% |
| 3 | **81.9** | 81.9 | 64.1 | 76% / 76% / 49% |
| 4 | 79.0 (+32%) | **86.0 (+43%)** | **68.4 (+12%)** | 60% / 69% / 47% |

The rows without drafts and with four are of the build of 2026-11-25; the two-draft row was measured before the
ARGMAX change below and the three-draft row before the prompt work, when the model alone gave 57.5, 57.4 and 59.0.
- **English answers about code and notes gain most,** new code least, where fewer drafts land.
  [A measurement on an RX 9070 XT](https://github.com/ggml-org/llama.cpp/pull/32773) found code best and prose (in
  French) losing.
- **The costs:** prompts are 8% slower (1,464–1,504 tok/s → 1,342–1,386; 6% with `-ub 2048`, 1,765–1,806), since
  the drafter's context reads them too, and the drafter takes 1.5 GB more VRAM (19.3 GB; 25.6 GB with `-ub 2048`).
  They were 17–21% slower until a fix of the fork's: with a drafter the target keeps rollback slots for its
  convolution state, and the nodes that builds landed inside the attention's bias-mask chain, so its fusion stopped
  matching in every layer. The Vulkan graph optimizer now moves them out of the chain
  (`GGML_VK_DISABLE_BIAS_MASK_HOIST=1` turns it off), with the same answers and drafts.
- **The text at temperature 0 differs** from the run without drafts: the target checks a draft as a batch, which
  rounds a little differently from one token at a time.
- **A graph per batch length** (`LLAMA_GRAPH_CACHE`) covers what that RX 9070 XT report found costly with drafts of
  varying length: the graph built again for each verify batch of another length.

**Stopping a draft where the drafter is unsure** (`--spec-draft-p-min 0.8`). Inkling's drafter has no confidence head,
which `--spec-draft-p-min` needed for DSpark; for a drafter without one the fork stops a draft at the drafter's own
top-1 probability, as upstream's draft-simple does, but keeps the first token. On the R9700, UD-Q4_K_XL whole, temp 0:

| drafts | 35 varied prompts (first turns of the predictor's traces, 300-token answers) | the three requests above (total time) | notes |
| --- | --- | --- | --- |
| up to 4, no stop | 64.5 tok/s | 48.4 s | 86.6 tok/s |
| up to 4, `--spec-draft-p-min 0.8` | **69.1 (+7.1%)**, faster on 27 of 35 | **47.4 s (−2.1%)** | **88.9 (+2.7%)** |
| up to 3, `--spec-draft-p-min 0.8` | 69.7 (+8.0%) | 47.8 s | 85.7 |
| up to 3, no stop | 68.0 (+5.3%) | 47.3 s | 85.5 |

- **The drafter pays for every position of its block,** whatever the stop keeps: its Markov head is a chain in the
  graph, about 0.5 ms a position on the R9700 (blocks of 2 / 4 / 7: 2.4 / 3.5 / 5.1 ms). So the cap still matters:
  with up to 7 drafts and the stop every step cost 4 ms more and the requests got slower.
- **The first token is kept** because a draft that would stop there still runs the whole block, then checks one token;
  dropping it gave +2.6% instead of +7.1% on the varied prompts.
- **Text that accepts few drafts gains most,** and much of that is the shorter block (up to 3 without the stop:
  +5.3%); only up to 4 with the stop also gains on prose that accepts long drafts (the notes request, the same text in
  every run: +2.7%). The threshold matters little: 0.7 to 0.85 give the same within 0.2%.
- **Tried and not kept:** a block length from the last few steps' acceptance (their mean plus 1 or 2) instead of a fixed
  cap: +5–6%, never better than a fixed one.

**A Vulkan ARGMAX for long rows** (branch `vk-argmax`). The drafter takes an ARGMAX over the vocabulary (200,058
logits) at each of its Markov steps. Vulkan ran a row as one workgroup of 64 threads, each reading about 3,100 values
in turn: 1.23 ms a row on the R9700 and 2.06 ms on an RX 480, 41% of a draft step. Rows longer than 4096 now take a
1024-thread workgroup: 59 µs on the R9700, 129 µs on an RX 480 and 15 µs on the RTX 4070 Ti (229 before); shorter
rows are unchanged. A draft step went from 5.6 to 3.5 ms on the R9700, and each request got 3–4% faster with the same
text and drafts. The ARGMAX also returns the CPU's index now when the largest value repeats (the last one), which
`test-backend-ops` checks with cases that have ties.

**With the expert predictor:** both read the target's hidden states from the same per-layer slots, which agree for
the first 18 layer visits (the first six layers and the first pass). Inkling's predictor reads layers 8 and 16 there,
and on one RX 480 with the hot spare and the predictor, the build with the drafter's support gives the same hits,
predictions and text as the build without it. A predictor that read a later layer would collide with the drafter's
taps.

**The drafter's reading of the prompt.** The drafter injects the target's hidden states into its K/V for every prompt
token; its two sliding-window layers (1,024) only ever read the prompt's last window, so for a long prompt the server
gives the drafter the prompt's end (`common_speculative_set_prompt_end`) and an injection chunk older than it by the
window and a margin writes only the full-attention layer (`llama_set_inject_skip_swa`). Exact (the same drafts and
answers to the hash on both cards); on the everyday 3.5k prompts a third of the rows skip and the prompts gain under 1%
(+0.6% / +0.3% on the R9700). `LLAMA_DFLASH_INJECT_ALL=1` writes every layer, `LLAMA_DFLASH_INJECT_SWA_MARGIN=N` the
margin (default 256).

### The Draft Kit: a dictionary and a learned exit

Two additions to the DSpark drafter, in [Inkling-2-Mini-Draft-Kit](https://huggingface.co/Lanilen/Inkling-2-Mini-Draft-Kit)
on Hugging Face ([FORK.md](../FORK.md#drafting-over-a-dictionary-with-a-learned-exit) has the options). The target still
verifies every drafted token over its whole vocabulary, so the answers are the model's own.
- **The dictionary** (`--spec-draft-dict inkling2-dict-24k.txt --spec-draft-dict-families inkling2-families-1024.txt`):
  the drafter drafts over about 35k tokens instead of 200k: the 24,576 most frequent tokens of Inkling's answers, a
  ring of 2,048 for the prompt's and the answer's other tokens, and 32 blocks of 256 for token families (clusters of
  the output head's rows) that an answer token outside the dictionary loads, the least recently used out. The
  drafter's graph goes from 3.04 to 1.49 ms on the R9700 at 4 drafts; across seven kinds of text, four of them other
  languages, the drafts accepted are the same within a fraction of a percent.
- **The learned exit** (`--spec-draft-exit-model inkling2-exit-v1.txt`, in place of `--spec-draft-p-min`): a LightGBM
  model (300 trees, 33 inputs: the drafter's candidates at each position, the token's kind, and the request's recent
  acceptance) stops a draft before the first token it predicts rejected, at a probability of 0.5. The first token is
  kept. Over the 0.8 stop: +1.9% at temperature 0, +2.2% at 1.0 on 35 varied prompts.
- **`-bs`** (the target's sampling on the GPU, an upstream option): +5.4% at temperature 0 and +4.5% at 1.0 on the
  same prompts, with the same answers at temperature 0. Since the landing of 2026-11-28 a request's sampler chain of
  the same kinds as the last one keeps the scheduler, so prompts no longer pay for it: on the R9700 the everyday
  requests' prompts read at 2,014 and 1,984 tok/s with `-bs`, within 1.0–1.4% of no `-bs` (1,916 and 1,887 before).
- **Sampled drafts at temperature > 0** (`--spec-draft-sampling probabilistic`, the default for DSpark with `-bs` and
  a stop for sampled drafts): the drafter samples its tokens and the target accepts or rejects them by rejection
  sampling, which keeps the model's own distribution and accepts more drafts than matching an argmax. With `-bs` the
  target's filtered probabilities come from the GPU and the rejection reads them in place. At the model's temperature
  of 1.0 (top-p 1, top-k 0) with the 0.8 stop, the everyday requests (medians of ten passes) run 8.0% / 2.6% faster
  than greedy drafts on the R9700 (review / notes; 56.9 → 64.9% of the drafts accepted on the review) and 8.3% / −1.3%
  on the RTX 4070 Ti; the 35 prompts 3.5% faster on the R9700. A sampled draft needs a stop: without one each runs to
  `--spec-draft-n-max` (−5.2% / −2.2% on the RTX 4070 Ti), so the default stays greedy unless the drafter has
  `--spec-draft-exit-model-sampled` or `--spec-draft-p-min` above 0; `--spec-draft-sampling greedy` turns it off. At
  temperature 0 both give the same answers. The server's log names the mode at start (`drafts at a temperature above
  0: ...`).
- **The exit for sampled drafts** (`--spec-draft-exit-model-sampled inkling2-exit-sampled-v1.txt`, threshold
  `--spec-draft-exit-threshold-sampled`, 0.5): the greedy exit lost to the 0.8 stop on sampled drafts (−0.3% on the 35
  prompts, −1.2% / −2.6% on the everyday requests), so sampled drafts take the stop unless they have their own model.
  This one is the same kind (LightGBM, 300 trees, the same 33 inputs), trained on 72,088 steps of sampled drafts up to
  7 long with no stop (the 746 requests of the oracle collection, both R9700s), each position labelled with the
  chance rejection sampling accepts it, min(1, p / q), known at every position since the target computes them all
  (held-out soft log loss 0.544 against the greedy exit's 0.582). Against the 0.8 stop on the R9700 at temperature
  1.0: the 35 prompts +0.7%, the everyday requests +1.2% / +3.4% (review / notes); the C++ evaluator matches LightGBM
  to 5e-10 on 7,603 live decisions. A named exit model takes precedence over `--spec-draft-p-min`: the exit decides
  greedy drafts and the sampled exit sampled ones, so `p-min` stops only sampled drafts without a model of their own,
  and the server warns when it is given and unused.
- **Draft Kit v2 cumulative-survival exits (`inkling2-exit-v2.txt`, `inkling2-exit-sampled-v2.txt`):** `v1` evaluated
  each position `j >= 1` conditionally (`p_j < 0.5`), ignoring how likely token 1 (`j = 0`) was to land, and
  `exit-sampled-v1` never saw the drawn token's own probability `q_drawn` (on 38% of sampled positions the draw is not
  top-1). `v2` auto-detects `35`-feature greedy and `42`-feature sampled models (`default` survival threshold `0.38`),
  predicts conditional acceptance at every position including `j = 0`, and stops when cumulative survival
  `S_j = prod_{i=0..j} p_i` falls below the threshold. For sampled drafts, `42`-feature models add `q_drawn`,
  `q_drawn / p0`, `log(q_drawn)`, `rank_drawn`, and prefix `q_drawn` summaries (76.8% of total split gain) trained with
  survival weights `W_j = prod_{i<j} min(1, p_i / q_i)` on 746 requests (73,047 steps / 511,329 rows; 5-fold OOF soft
  log loss `0.4878` vs `v1`'s `0.544`, C++ parity `max err <= 5.0e-10`). Optional `--spec-draft-exit-first-threshold[-sampled]`
  (default `0.0`) drops the whole draft (`L = 0`) when `S_0 < P`. Live gains over `v1` (`cap 4, L >= 1, th = 0.38`
  except where noted):
  - `1920X + R9700`: `temp = 0` 35 prompts `86.16 → 87.61 tok/s` (+1.68%, +1.66% on 29/35 identical hashes), everyday
    `review` `87.21 → 88.04` (+0.95%, same hash) and `notes` `92.00 → 93.66` (+1.80%, same hash); `temp = 1.0` 35
    prompts `+1.06% / +1.32%` (4/4 rounds won), everyday (10 passes/arm) `review` `79.39 → 82.16` (**+3.48% med /
    +4.68% mean**) and `notes` `81.69 → 85.12 tok/s` (**+4.20% med / +4.12% mean**).
  - `14600KF + RTX 4070 Ti` (8000 MiB hot spare, minimal desktop): `temp = 0` (`cap 5, L >= 0, f = 0.40`) `review`
    `53.27 → 54.45` (+2.20%), `notes` `53.73 → 55.31` (+2.93%), `code` `53.96 → 54.53` (+1.06%); `temp = 1.0` (10
    passes/arm, `cap 4, L >= 1, th = 0.42`) `review` `46.73 → 48.32` (**+3.39% med**) and `notes` `50.94 → 52.50`
    (**+3.06% mean**).
  - `1920X + RX 480` (5000 MiB hot spare, quiet CPU): `temp = 0` `notes` `21.87 → 22.27` (+1.81%) / `22.30` (`f = 0.34`,
    +1.99%), `review` verify step `157.1 → 141.6 ms` (−9.9%); `temp = 1.0` (6 passes/arm) `review` `19.91 → 20.54`
    (**+3.16% med**) and `notes` `19.18 → 19.75 tok/s` (**+3.00% med / +3.3% mean**).

Checks: `LLAMA_MOD_CHECK=1` reads the dictionary's slots back after each change and compares them with the host's map;
`LLAMA_MOD_FULL_LOGITS=1` scatters the drafter's logits to the whole vocabulary as before the slot sampler;
`LLAMA_SPEC_EXIT_LOG=FILE` writes each exit decision's inputs (33 for `v1`, 35 or 42 for `v2`) and probability and `LLAMA_SPEC_CAP_LOG=FILE` each cap's 19 (the kit's
`inkling2-exit-v2-check.txt` / `inkling2-exit-sampled-v2-check.txt` have rows to check an implementation of the exit against).

The everyday requests at temperature 0, answers in tokens a second (no drafter / the shipped drafter, 4 drafts, no stop /
with the kit and `-bs`):

| | review | notes | review ÷ notes, shipped / kit |
| --- | --- | --- | --- |
| R9700, UD-Q4_K_XL whole | 64.1 / 69.1 / **92.9** | 64.3 / 82.7 / **96.6** | 0.84 / 0.96 |
| RTX 4070 Ti, the hot spare at 8000 MiB, a minimal desktop | 35.1 / 56.9 / **59.7** | 35.9 / 55.3 / **63.6** | 1.03 / 0.94 |
| one RX 480, the hot spare at 5000 MiB | 14.6 / 15.9 / **22.0** | 14.6 / 19.4 / **22.4** | 0.82 / 0.98 |

The shipped drafter slows down on text it predicts badly: it verifies four drafts every step, and on hard text most
are rejected. The exit stops those drafts, so hard text runs almost as fast as easy text. On text the shipped drafter
already drafts well the kit is 5–15% ahead (the RTX 4070 Ti's answers, whose text at temperature 0 depends on the
cache's residency, came out easy for it: 61–70% of its drafts accepted on the review); where text is hard or the
sampling hot its gain over no drafter is 1.4–2.2x the shipped drafter's (the R9700's review: 5.7x; the RTX 4070 Ti at
temperature 1.0: 2.2x on the review, 1.4x on the notes). On the
RX 480 the kit fits the 8 GB card (8.15 GB of VRAM at peak) with the cache's hits at 78.8% (80.2% with the shipped
drafter).

## What a token waits on

Profiled on one RX 480 with the plain hot spare, before the fusions of 2026-11-23 (which take a token in the RTX 4070
Ti setup from 4,541 dispatches to 2,652):

- **A token is 97 Vulkan calls,** three splits a layer pass: the dense part, the cached experts beside the CPU's
  misses, and the join. Recording a call costs the host 0.23 ms, and about half of that is on the critical path.
- **The GPU ran about 4,300 dispatches a token** (after the earlier fusions), most of them small ops of a few microseconds
  each on an RX 480: about half of its time. The expert mat-muls, the dense mat-vecs, attention and the output head
  are the rest.
- **Hits matter less as they rise.** Above 67% of the selections served, a miss costs about 0.1 ms: the CPU's experts
  are mostly done before the GPU's chain is. From 59% to 67% the Q8_0 gains 2.6 ms of a 77.5 ms token.
- **The link is far from busy.** On the RTX 4070 Ti, a prompt's just-in-time uploads used about 1 GB/s of 23.
  Prompts are held back by the loop instead: the uploads serve a looped layer's first pass, and with the op offload
  off its second and third passes compute their experts on the CPU.
- **UD-Q4_K_XL's dense weights are 8-bit,** and they run every token on the GPU: its dense mat-vecs take 17.5 µs
  against 7.5 µs for a 4-bit quant's. Its NVFP4 experts cost about the same as Q4_K ones (48 against 43 µs).

## Tried and not kept

- **`--moe-cache-jit` on UD-Q4_K_XL:** the same generation and prompts 5% slower (65.5 against 69 tokens a second).
  On the requantized Q4_K_M, the jit with shared slots (`LLAMA_MOE_CACHE_JIT_SHARE=1 LLAMA_MOE_CACHE_JIT_SLOTS=128
  LLAMA_MOE_CACHE_JIT_TOKENS_PER_SLOT=8 --moe-cache-jit 8`) read prompts 14% faster; without shared slots it costs
  generation 4–10%.
- **More jit slots (256)** and **larger swap budgets for generation (40 and 100 MiB a token):** nothing gained.
- **Submit sizes on the RX 480:** 5M flops a submit is 1% faster than 25M, 100M and 1G 3% slower.
- **A just-in-time upload between the passes of a generated token** (what an earlier pass missed, for the later ones):
  it would catch about 20% of the misses, but a miss costs little on these setups (above), so it was not built.
- **Drafting with fewer passes of the loop:** one pass of layers 6–17 picks the full model's next token 71–77% of the
  time (two passes 73–78%), but costs half a token (0.48× on the R9700, 0.50× on an RX 480), and checking two tokens
  costs 1.36× / 1.46× one: 0.95× / 0.89× the speed of plain decoding. Overlapping consecutive tokens' passes in one
  sweep of the loop (the passes share their weights), with such drafts, comes out below a trained drafter in a model of
  these cards' batch costs.
- **Flash attention's indexed bias for every batch:** see [Long context](#long-context); small batches keep the
  per-head mask.
- **Longer drafts with the exit:** at `--spec-draft-n-max` 5 / 6 / 7 the 35 prompts run 0.8 / 2.0 / 4.6% slower than
  at 4 on the R9700. A verified token costs ~4.7 ms there at every batch size from 2 to 8 tokens, and the drafter
  computes all its positions however early the exit stops it. A learned cap (each step's length from the request's
  history) lost 1.1% at temperature 0.
- **Extending a confident draft** (`--spec-draft-extend K`, `--spec-draft-extend-gate 0.85`, off by default): a draft
  the exit keeps whole, with P(all accepted) at least the gate, gets up to K more tokens from a second pass of its
  block with the drafted tokens in its rows. Inkling's drafter gives the block's rows after the anchor learned mask
  embeddings whatever their token, so the new rows are what a longer block drafts, paid for only on the steps that
  pass the gate. On the R9700 with sampled drafts and their exit (n-max 4 / 4 + 2 / 3 + 3): the 35 prompts at
  temperature 1.0 79.15 / 78.95 / 78.64 tok/s, at 0 86.65 / 86.02 / 86.45, the everyday requests at 1.0 within −0.1 to
  −3.8%. Up to 475 drafts a run were extended; their steps cost 0.4–1.3 ms more for about 0.1 more tokens.
- **Three drafts instead of four:** +1.4% / +1.6% on the 35 prompts (temperature 0 / 1.0), −0.7% / −2.1% on the
  everyday requests: on long, predictable prose the fourth token is accepted often enough to pay for its verify.
- **An entry gate** (`--spec-draft-gate PREFIX`, off by default): skip the drafter on steps whose first drafted token
  would fail, which a third to almost half of the steps do (a perfect gate: +8.5–13.7% in a replay of logged drafts).
  Before the drafter runs, the request's history and the target's confidence separate them at an AUC of 0.66, the
  target's taps of the token before the anchor plus the anchor's embedding at 0.75 (one tap of the four carries
  almost all of it: tap 2 + the anchor 0.748; a small network on the raw inputs does no better); the drafter, which
  attends over the whole context, reaches 0.85. Live on the R9700 at temperature 0, with that gate at 0.5 / 0.4: the 35
  prompts −4.7% / −3.9%, the everyday requests −18.7% / −9.0% (review) and −4.6% / −3.1% (notes). It skipped the
  steps the replay said (20%), but a step that drafts nothing still costs 17.6 ms with the drafter loaded (plain
  decoding: ~15.6), and evaluating the gate added 1.15 ms to every drafted step; free, it would have gained ~0.3%.
- **The target's confidence as an input to the exit:** in the same replay the exit gains nothing from it, and the
  cap model 0.4–1.0 points, before the replay's own optimism past the fourth position.
- **A learned exit at the first token** (the same kind of model on the first position's candidates and the request's
  history; held-out AUC 0.854, the top-1 probability alone 0.830): verifying no draft below 0.3 ran 1.2% faster at
  temperature 0 and 1.6% at 1.0 on the 35 prompts, but 0.8% slower at both on 20 everyday-style requests (code
  reviews, document summaries: 2.5% more steps at 1.4% less each) and 6% slower on the review request. A step that
  verifies only the target's own token still costs 17.3–17.9 ms on the R9700.
- **Upstream's n-gram drafts** (`ngram-simple`, `ngram-mod`) on the two everyday requests: 3–20% slower on the R9700
  and up to 12% on an RX 480. The answers copy too little of their prompts.

## Still to measure

- **Reading a shared expert once in a verify batch:** the tokens of a batch share about half their experts, and the
  dense mat-vec's extra columns are nearly free (1 / 2 / 8 columns: 74 / 74 / 128 µs); a first kernel lost to its own
  overhead.
- **A just-in-time upload for a looped layer's later passes in prompts,** where the misses are on the critical path.
- **Why the indexed bias slows answers at depth** (24 against 33 tokens a second at 250k cells): one answer step's
  profile, and whether `-ub 1024` is the better middle at 256k.
- **The distances on the GPU:** they are a query's position minus a cell's, filled on the CPU and uploaded with every
  ubatch.
- **The drafter's block at the exit's length:** the drafter computes all `--spec-draft-n-max` positions however early
  the exit stops (at 7 it costs 0.5 ms a step more than at 4, on every step).
