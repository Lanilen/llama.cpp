# MoE expert predictor (experimental)

The [hot spare cache](moe-hot-spare.md) keeps a MoE model's most used experts in GPU memory and picks them from decayed
counts of the router's past choices. Those counts look back. The expert predictor looks ahead: it's a small learned
model that ranks each layer's experts by how often the router will pick them over the next tokens. The cache then
loads what the answer is about to need instead of what the last answer used.

- **The predictor file** is a GGUF of its own (`general.architecture = moe-predictor`). It holds the weights and says
  what the model reads, so a retrained predictor needs no code change.
- **It runs inside the cache** (`--moe-cache-predictor FILE`): at each answer's start and every 16 generated tokens,
  as a ggml graph on the CPU (a few ms per prediction) or on a GPU (`--moe-cache-predictor-device`).
- **The answer's start is limited by what each swap gains** (`--moe-cache-predictor-answer-gain G`): it makes only the
  swaps that bring at least G more of the predicted selections, many where the topic changed and few in the next turn
  of the same work. `--moe-cache-predictor-answer-cap N` limits it by a count instead.
- **A second, optional file** (`--moe-cache-predictor-start FILE`) predicts from a turn's text before its prompt is
  processed, so the experts upload while the prompt computes. It saves uploads and is slower overall where it was
  measured ([The text start](#the-text-start)).
- **Training is offline**, with the Python scripts in [`tools/moe-predictor`](../tools/moe-predictor): record which
  experts the model picks on a set of conversations, turn the traces into records, train, export, check. That
  pipeline is the main part of this document ([Training](#training)), because a predictor is only as good as its data
  and every model needs its own.

**Two models have a predictor:** Qwen3.8-Flash-Next and GLM-5.3-Flash. The files, where to get them and what each
was measured to do are in [Available predictors](#available-predictors) and, in full, in [Results](#results).

## Contents

- [Available predictors](#available-predictors)
- [What it does in the cache](#what-it-does-in-the-cache)
  - [The start from a turn's text](#the-start-from-a-turns-text)
  - [Options and environment variables](#options-and-environment-variables)
- [Results](#results)
  - [At a glance](#at-a-glance)
  - [Qwen3.8-Flash-Next](#qwen38-flash-next)
    - [Offline, on held-out conversations](#offline-on-held-out-conversations)
    - [What more traces add](#what-more-traces-add)
    - [The predictor against the decayed scores](#the-predictor-against-the-decayed-scores)
    - [The answer's start by gain](#the-answers-start-by-gain)
    - [The tuning script's stages for it](#the-tuning-scripts-stages-for-it) (`moe-tuning`)
    - [The text start](#the-text-start)
    - [On the CPU or on a GPU](#on-the-cpu-or-on-a-gpu)
  - [GLM-5.3-Flash](#glm-53-flash)
    - [Its data](#its-data)
    - [Offline scores](#offline-scores)
    - [Live, against the decayed scores](#live-against-the-decayed-scores)
    - [Its start predictor](#its-start-predictor)
    - [In the tuning search](#in-the-tuning-search)
    - [Still to measure](#still-to-measure)
  - [Inkling 2 Mini](#inkling-2-mini)
    - [Its data](#its-data-1)
    - [Offline scores](#offline-scores-1)
    - [The passes in the pool](#the-passes-in-the-pool)
    - [Live, against the plain hot spare](#live-against-the-plain-hot-spare)
    - [Raw completion](#raw-completion)
    - [What more traces added](#what-more-traces-added)
    - [Its start predictor](#its-start-predictor-1)
    - [Still to measure](#still-to-measure-1)
- [The model](#the-model)
- [Training](#training)
  - [1. Traces](#1-traces)
  - [2. Records](#2-records)
  - [3. Training the main predictor](#3-training-the-main-predictor)
  - [4. Training the start predictor](#4-training-the-start-predictor)
  - [5. Export and check](#5-export-and-check)
  - [6. Use](#6-use)
  - [What the experiments found](#what-the-experiments-found)
  - [Another model](#another-model)
- [The file format](#the-file-format)

## Available predictors

A predictor belongs to one model: its layers, its experts and its router. These exist:

| Model | Predictor file | Trained on | Where to get it | Results |
|---|---|---|---|---|
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | `flashnext-pred-v4.moepred` (arch v2), and an optional start file, `flashnext-start-v4.moepred` | 1,169 traces of UD-Q4_K_XL's routing (1,181 minus 12 calib), ~21M tokens | Hugging Face: [Lanilen/Qwen3.8-Flash-Next-Expert-Predictor](https://huggingface.co/Lanilen/Qwen3.8-Flash-Next-Expert-Predictor) | [Qwen3.8-Flash-Next](#qwen38-flash-next) |
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | `glm53-pred-v2.moepred` (arch v2), and an optional start file, `glm53-start-v2.moepred` | 190 traces of UD-Q3_K_XL's routing, 2.9M tokens | Hugging Face: [Lanilen/GLM-5.3-Flash-Expert-Predictor](https://huggingface.co/Lanilen/GLM-5.3-Flash-Expert-Predictor) | [GLM-5.3-Flash](#glm-53-flash) |
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | `inkling2-pred-v7.moepred` (arch v2, `H=128`), and a start file, `inkling2-start-v7.moepred` | 718 traces of ggml-org's Q8_0's routing, 2.03M tokens | Hugging Face: [Lanilen/Inkling-2-Mini-Expert-Predictor](https://huggingface.co/Lanilen/Inkling-2-Mini-Expert-Predictor) | [Inkling 2 Mini](#inkling-2-mini) |

**Qwen3.8-Flash-Next** (`qwen4exp`: 48 MoE layers, 512 experts, 10 used per token).
- **Version 3,** the third file for this model. Most of this document's measurements are of it or of the file before
  it.
- **Quants:** trained on UD-Q4_K_XL, and it serves UD-Q6_K_XL and UD-IQ4_XS as it is
  ([Other quants](#offline-on-held-out-conversations)).
- **In use:** both of the lab's setups run this one file, with UD-Q4_K_XL and UD-Q6_K_XL on the 1920X + R9700 and with
  UD-IQ4_XS on the 1920X + RX480x2 ([FORK.md](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#setups)). What
  it adds there is rung 4 of [the ladder](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#the-ladder), the
  reference benchmark for every speed of those setups.

**GLM-5.3-Flash** (`glm5-next`: 3 dense layers, then 42 MoE layers of 288 experts, 8 used per token).
- **Version 1,** a first file, on 190 traces where Flash-Next's has 1,181. The scripts made it as they are: they read
  the model's shape from the traces, and the file lists the model's MoE layers (`moe_predictor.layers`). A build of
  the fork from before 2026-11-17 refuses such a file.
- **Quants:** trained and measured on UD-Q3_K_XL only.
- **In use:** measured on the 1920X + R9700x2 (two R9700s: the first computes most layers and caches their experts,
  the second holds the last seven layers whole). That layout isn't one of FORK.md's setups yet.
- **No start file:** one was trained and added nothing ([Its start predictor](#its-start-predictor)).

**Inkling 2 Mini** (`inkling2_loop`: 24 MoE layers of 128 experts, 8 used per token; layers 6–17 run three passes a
token, so a token makes 48 layers' worth of selections from 24 layers' experts).
- **Version 5.** The predictor ranks the 24 physical layers, and the cache counts a looped layer's prediction once per
  pass ([A looped model](#another-model)). Versions 1 and 2 were trained on chat sessions alone, 3 added raw text, 4
  more chat sessions and 5 more raw text.
- **Quants:** traced on ggml-org's Q8_0. Measured live on a Q4_K_M requantized from the Q8_0, and version 3 on
  Unsloth's UD-Q4_K_XL (the mainline layout).
- **In use:** the 14600KF + RTX 4070 Ti setup of [docs/inkling2-mini.md](https://github.com/Lanilen/llama.cpp/blob/polaris/docs/inkling2-mini.md),
  and one RX 480.
- **Chat only:** it is made for requests through the chat template. On raw completion it makes the cache slower, so
  leave it out there ([Raw completion](#raw-completion)).
- **With its start file:** every live measurement below ran with both files.

A published repository holds the file, the test vectors for `llama-moe-predictor-check` and a card with the command
line. Any other model needs a predictor trained on its own routing: [Another model](#another-model).

## What it does in the cache

With `--moe-cache-predictor FILE` the hot spare cache:

- **At each answer's start** (the first ubatch that outputs all its tokens), predicts from the prompt's last token. The
  predicted experts replace the others in a rebalance in the background, best swap first. A swap's gain is how many
  more selections over the next 128 tokens the new expert is predicted to serve than the one it replaces.
  - `--moe-cache-predictor-answer-gain G` stops at the first swap that gains less than G.
  - `--moe-cache-predictor-answer-cap N` stops after N swaps.
  - With both, it stops at whichever limit comes first. With neither, it makes every swap over `--moe-cache-margin`: a
    full rebalance.

  The budgeted refresh does the rest. Which limit suits is in [The answer's start by gain](#the-answers-start-by-gain).
- **After a release** (`--moe-cache-resize`), the restore uploads the whole predicted set, whatever the limits: every
  expert is uploaded then anyway, and that time is part of the prompt's. The answer's start that follows finds almost
  nothing to swap. A prompt that keeps the cache has no restore, so its answer starts with the limited swaps, made
  while it generates.
- **Every 16 generated tokens** (the file sets the interval), predicts again. The budgeted refresh
  (`--moe-cache-budget`) then ranks by the prediction instead of the decayed scores: the expected selections over the
  next tokens, the file's horizons averaged.
- **The refill is off by default with a predictor**
  ([the measurement](#the-predictor-against-the-decayed-scores)). `--moe-cache-refill N` turns it on: it then
  rebalances in full from the prediction.
- **At position 0** (a new conversation), starts its counts again. It assumes one conversation at a time (`-np 1`).

The predictor reads two kinds of input, both kept by the cache:

- **Count maps:** how often each expert of each layer was picked, over several windows (decayed over everything, over
  the context, the current turn's prompt, the previous answer, the answer so far, and a static prior). The cache
  records them from the router's choices at no extra cost.
- **Hidden rows:** the input of a few layers (the residual stream) at the newest token: layers 16 and 32 for
  Flash-Next, 15 and 30 for GLM-5.3-Flash. The graph keeps only the newest token's row of those layers.

**Where it runs.** By default it's a ggml graph on the CPU with 4 threads (`LLAMA_MOE_PREDICTOR_THREADS`); the
generation thread waits for it, and the model's threads are idle then. `--moe-cache-predictor-device DEV` runs it, and
a start file with it, on a device instead ([On the CPU or on a GPU](#on-the-cpu-or-on-a-gpu)).

**What a model needs.** The hidden rows come from the layer inputs the model's graph exposes (`t_layer_inp`, set by
most model graphs in llama.cpp; the fork adds it to `qwen4exp` and to `glm5-next`, as the mean over the residual
streams). A model whose graph doesn't set it can't use a predictor with hidden inputs.

**Checking a file.** `llama-moe-predictor-check FILE VECTORS [DEVICE]` runs the file in llama.cpp on test vectors
written by its exporter and compares with the PyTorch model. A good file agrees to about 1e-7 and picks the same top
experts.

**Statistics.** With `-v`, the cache's statistics at exit count the predictions and their time, and the swaps the
answers' starts asked for and made. `LLAMA_MOE_PREDICTOR_ANSWER_LOG=1` prints them for each answer's start.

### The start from a turn's text

`--moe-cache-predictor-start FILE` takes a second file, with the role `start`, that predicts before a turn's prompt
is processed. It reads the counts up to the turn and the mean of the model's token embeddings over the turn's tokens
(a table lookup, no model pass). When the prompt runs with the cache in device memory, its experts upload while the
prompt computes:

- up to 1600 experts (`LLAMA_MOE_PREDICTOR_START_SWAPS`);
- the copies are submitted first, behind gates that a thread opens as it fills the staging memory;
- the answer's start then tops up from the main predictor, at most 1000 swaps (`LLAMA_MOE_PREDICTOR_TOPUP`). That
  limit takes the answer cap's place; a gain applies as well.

A prompt that releases the cache has no text start: its restore uploads the main predictor's set. Neither of the lab's
setups uses a start file ([The text start](#the-text-start)).

### Options and environment variables

All of them need `--moe-cache-mode hot-spare`.

| option | what it does |
|---|---|
| `--moe-cache-predictor FNAME` | the predictor file (role `main`) |
| `--moe-cache-predictor-device DEV` | the device it runs on (default: CPU) |
| `--moe-cache-predictor-answer-gain G` | the answer's start only makes the swaps that bring at least G more predicted selections than the expert they replace, 0 = every swap over `--moe-cache-margin` (default: `LLAMA_MOE_PREDICTOR_ANSWER_GAIN`, else 0) |
| `--moe-cache-predictor-answer-cap N` | the most swaps the answer's start makes, 0 = all of them (default: `LLAMA_MOE_PREDICTOR_ANSWER_CAP`, else 0); after a text start, `LLAMA_MOE_PREDICTOR_TOPUP` takes its place |
| `--moe-cache-predictor-start FNAME` | a start file (role `start`), with `--moe-cache-predictor` |
| `--moe-cache-refill N` | the refill after a prompt; default 0 with a predictor (128 without) |

Each option also reads its `LLAMA_ARG_` variable (`LLAMA_ARG_MOE_CACHE_PREDICTOR`, and so on).

| variable | what it does |
|---|---|
| `LLAMA_MOE_PREDICTOR_THREADS=N` | the CPU threads of the predictor (default 4) |
| `LLAMA_MOE_PREDICTOR_ANSWER_GAIN=G` | the answer's least gain when the option isn't given (default 0: every swap) |
| `LLAMA_MOE_PREDICTOR_ANSWER_CAP=N` | the answer cap when the option isn't given (default 0: all) |
| `LLAMA_MOE_PREDICTOR_ANSWER_LOG=1` | a log line for each answer's start: the swaps the prediction asks for, and how many of them gain at least 1, 2, 4, ... 64 selections |
| `LLAMA_MOE_PREDICTOR_START_SWAPS=N` | the most experts the text start uploads during a prompt (default 1600) |
| `LLAMA_MOE_PREDICTOR_START_ALWAYS=1` | with `--moe-cache-resize`, the text start predicts also for a prompt whose later batches release the cache (by default it skips them: the restore after the prompt uploads the answer's experts, and the start's swaps would be undone; the server gives the prompt's end, `llama_set_prompt_end`) |
| `LLAMA_MOE_PREDICTOR_TOPUP=N` | after a text start, the most swaps the answer's start makes (default 1000) |
| `LLAMA_MOE_PREDICTOR_HORIZON=SPEC` | how multi-horizon predictor outputs are combined: `mix` (default, equal average), `first`/`last`, a horizon value such as `128`, or comma-separated weights such as `0.8,0.2` |

## Results

Each predictor has two kinds of numbers:

- **Offline scores** come from held-out conversations, ones the training never saw. The hit rate is the share of an
  answer's next 128 tokens' expert selections that the experts the predictor ranks highest would serve, with as many
  experts per layer as the cache holds. Beside it are the same share for the decayed scores (the cache without a
  predictor) and for the best set in hindsight.
- **Live measurements** are of one option at a time, each with the configuration it ran in: their speeds compare
  within a table, not between tables. Where the text of two arms differs, the measure is the time of a verify step
  (one pass of the model over the newest token and its drafts), which doesn't depend on how well each text drafts.

The speed of the lab's setups as a whole is in
[the ladder](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#the-ladder). To find the settings for another
machine, use [`moe-hot-spare-tune.py`](../tools/moe-trace/README.md#tuning-a-machine).

### At a glance

| | Qwen3.8-Flash-Next, version 3 | GLM-5.3-Flash, version 1 | Inkling 2 Mini, version 5 |
|---|---|---|---|
| traces behind it | 1,181 (34,603 answers) | 190 (4,882 answers) | 718 (2,879 answers) |
| experts per layer the cache holds | 164 of 512 (32%), UD-Q4_K_XL | 53 of 288 (18%), UD-Q3_K_XL | 25 of 128 (20%), Q8_0 in 5000 MiB |
| **offline,** at an answer's start: decayed scores → predictor | 75.8% → **86.7%** | 44.2% → **53.0%** | 54.1% → **62.8%** |
| best possible in hindsight | 95.7% | 65.4% | 70.2% |
| **live,** selections served by the cache | 74.5% → 80.5% | 44.1% → 51.6% | 55.8% → 63.5% (a chat request, cold) |
| **live,** speed | −23.6% a verify step after a prompt, −5.1% in long answers | −10.6% a verify step over the test's seven requests | +2.6–3.2% generation in chat (no drafts); −3% on raw completion |
| measured on | 1920X + R9700, [rung 4 of the ladder](#the-predictor-against-the-decayed-scores) | 1920X + R9700x2, [its own test](#live-against-the-decayed-scores) | 1920X + one RX 480, [its own test](#live-against-the-plain-hot-spare) |

The two live columns are different tests: other requests, and Flash-Next's answers start with the swaps a gain of 8
allows where GLM's rebalance in full. GLM's hit rates are far lower because its cache is far smaller against the
model: even hindsight serves 65% from 53 experts a layer.

### Qwen3.8-Flash-Next

The measurements of the file for Flash-Next. They are of version 3, trained on 1,181 traces, unless a paragraph names
the file before it, trained on 948. The ladder's rung for the predictor is
[here](#the-predictor-against-the-decayed-scores).

#### Offline, on held-out conversations

The Flash-Next file's 1,181 traces hold 21.0M tokens and 34,603 answers. Every 5th trace of each source is held out:
6828 answers that the training never sees.

The hit rate is the share of an answer's next 128 tokens' expert selections that the experts the predictor ranks
highest would serve. The cache sizes are 164 experts per layer for UD-Q4_K_XL (7860 slots) and 115 for UD-Q6_K_XL
(5543 slots), the slots of a 23500 MiB cache; the 1920X + R9700's setup has 20900 MiB.

| tokens into the answer | decayed scores (the cache without a predictor) | predictor | best possible in hindsight |
|---|---|---|---|
| 0 (the answer's start) | 75.8% | **86.7%** | 95.7% |
| 64 | 80.5% | **86.7%** | 95.7% |
| 256 | 84.2% | **86.5%** | 95.6% |

- **At UD-Q6_K_XL's cache size:** 65.8% → 78.2% at the answer's start.
- **The predictor is furthest ahead at the answer's start,** where the decayed scores still describe the last answer.
  They catch up as the answer goes on.
- **The best possible column** knows the future window. A perfect forecaster of the window's rates would get about 92%;
  the rest is chance that no predictor can reach.

**Other quants.** The file is trained on UD-Q4_K_XL's routing and serves the model's other quants without retraining.
- **UD-Q6_K_XL:** on 46 conversations traced through both quants, it selects 93.8% of the same experts at each token
  and layer, and most of the differences are in the router's lowest-ranked picks (99.4% agree on the first pick, 71.5%
  on the tenth). A predictor that had seen none of those conversations scored 84.1% on both, at the same cache size.
- **UD-IQ4_XS** has no traces, so no offline score. Live on the 1920X + RX480x2 the same file raises the share of the
  selections the cache serves (the first row of [the table below](#the-predictor-against-the-decayed-scores)). A file
  trained on its own routing is unmeasured.

**With a file trained on 948 traces.** The offline results below exist for that file only. It is scored on its own
4455 held-out answers, where it serves 86.7% at the answer's start against 76.0% for the decayed scores.
- **Replays at the cache's default budget.** The held-out answers are replayed with a refresh every 16 tokens at
  1.7 swaps per token. The cache without a predictor, with the refill at 64 tokens, serves 79.2% at 11.5 swaps per
  token; the predictor 85.8% at 1.6 swaps per token: more hits with a seventh of the uploads.
- **Whole sources held out** (the model's own sessions, a coding agent's runs, math; 5778 answers): 74.1% → 83.5% at
  the start. It carries over to kinds of conversation it never saw.
- **The text start** reaches 84.3% of the selections from the turn's text alone, against 87.1% at the end of the
  prompt and 76.7% for the decayed score at the answer's start. It leaves about 1400 swaps to reach the end-of-prompt
  set, against about 2700 from what the cache holds. In a replay on the first 160 traces, with up to 1600 of its
  experts uploaded during a short prompt and a top-up capped at 1000, the answers after short turns got 85.7% hits with
  4.9 uploads per generated token; the main predictor alone got 86.1% with 13.7.

#### What more traces add

Data limits the predictor, not the model's size:
- **160 traces → 948.** On the 4455 answers above, a predictor trained on the first 160 traces (5944 answers) gets
  85.1% at the answer's start and 79.9% over the next 512 tokens; trained on all 948 it gets 86.7% and 82.2%. A larger
  model (rank 256) gets the same 86.7% on either amount of data.
- **948 traces → 1,181.** The 236 traces of the 14600KF + RTX 4070 Ti are 7.9M tokens of other public conversations,
  36% of them agent turns. On the 6828 answers of the table above, at the answer's start:

  | cache | decayed scores | trained on 948 traces | trained on 1,181 |
  |---|---|---|---|
  | UD-Q4_K_XL, 164 per layer | 75.8% | 86.4% | **86.7%** |
  | UD-Q6_K_XL, 115 per layer | 65.8% | 77.9% | **78.2%** |

  By source, over the points from the answer's start to 512 tokens in, the file trained on 1,181 is level or better on
  55 of 64. It gains most on agent turns (+1.2 to +1.3 points on one coding agent's runs) and multilingual chat (+3.3,
  +6 at the answer's start). It loses up to 6 points on long-context fills, 256 tokens into the answer, where the
  decayed scores beat both files anyway.
- **Live, the two files are close.** On the 1920X + R9700 (3 drafts, the cache at 20900 MiB, answer caps of 500 on Q4
  and 125 on Q6, `--moe-cache-jit 8`; a story, questions after 2k and 20k tokens of code, a 4-turn session and ten
  recorded agent turns, two passes), generation from the file trained on 948 traces to the one trained on 1,181:

  | | UD-Q4_K_XL | UD-Q6_K_XL |
  |---|---|---|
  | usual answers | −0.5% | +0.3% |
  | follow-up turns | +6.0% | +2.0% |
  | agent turns | −0.7% | +1.9% |
  | hits | 81.13% → 81.18% | 71.27% → 72.03% |

The gap to hindsight is widest on agent conversations, so those are the traces to add.

#### The predictor against the decayed scores

Rung 4 of [the ladder](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#the-ladder) adds the predictor to
rung 3, the hot spare with its decayed scores and its refill: `--moe-cache-predictor` with
`--moe-cache-predictor-answer-gain 8` and no refill, and nothing else. The same requests on each machine, two passes:

| | selections served by the cache | a verify step after a prompt | a verify step in long answers |
|---|---|---|---|
| 1920X + RX480x2, UD-IQ4_XS, cache 5150,3050 MiB, 1 draft, predictor on the CPU | 55.0% → 65.3% | 129.1 → 114.7 ms (−11.2%) | 116.7 → 115.0 ms (−1.5%) |
| 1920X + R9700, UD-Q4_K_XL, cache 20900 MiB, 3 drafts, predictor on the GPU | 74.5% → 80.5% | 87.9 → 67.1 ms (−23.6%) | 80.0 → 75.9 ms (−5.1%) |
| 1920X + R9700, UD-Q6_K_XL, the same | 67.7% → 75.1% | 109.1 → 82.8 ms (−24.0%) | 94.9 → 89.3 ms (−5.9%) |

- **The selections served** are the selected experts found in the cache while generating. Every token of a verify
  batch counts, rejected drafts too.
- **After a prompt** is the three answers of about 128 tokens that follow the prompts of 2k and 18.6k tokens: the
  topic has just changed, and the decayed scores know least. Those prompts release the cache at this rung, so the
  restore loads the predicted set before the answer starts.
- **Long answers** are the story, the function and the essay, 400–512 tokens each. The decayed scores catch up within
  an answer, as in the offline table, so the predictor moves them little.

In the rungs after it, more prompts keep the cache, and their answers start with the swaps the gain allows instead of
a restore; what that does to an answer at a change of topic is in the ladder's notes.

**Why the refill is off with a predictor.** It adds uploads for hits the predictor already has. Measured on the
1920X + R9700 with a file trained on 948 traces, the cache at 23500 MiB, 2 drafts, budget 5, a full rebalance at each
answer's start and no work beside the MoE, on a story, three questions after 2k and 20k tokens of code and a 4-turn
session (two passes, generation over every request, weighted by tokens):
- **With the predictor,** a refill at 64 tokens takes Q4 from 30.80 to 29.89 tok/s and Q6 from 26.45 to 25.72, with
  the hits from 87.0% to 88.1% and from 78.9% to 78.6%.
- **With the decayed scores,** the same refill is what brings the answer's own experts in: 27.28 → 29.17 tok/s on Q4
  and 22.36 → 25.60 on Q6, with the hits from 68.8% to 82.1% and from 57.1% to 74.0%.

The two passes of a configuration differ by about 0.2 tok/s. The lab's searches keep the refill off on both machines
([FORK.md](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#tuning-a-machine)).

#### The answer's start by gain

An answer's start without a limit is a full rebalance, and its uploads land while the answer generates. A short
answer ends before they pay. What the prediction asks for differs a lot from one start to the next: with
`LLAMA_MOE_PREDICTOR_ANSWER_LOG=1` the cache prints it. On the 1920X + R9700 with UD-Q4_K_XL (the cache at 20900 MiB),
every start has 500 to 3600 swaps over the margin, and of those the swaps that gain at least 8 selections are:

| answer's start | swaps that gain 8 or more |
|---|---|
| a story as the first request | 996 |
| a question about code right after the story | 1045 |
| an essay after code | 392 |
| follow-up turns of a chat | 22–105 |
| most of an agent's turns | 9–82 |
| two agent turns whose tool output changed the subject | 1063 and 802 |
| after a prompt that released the cache (the restore loaded the prediction) | 0–1 |

A cap takes the same number at every start: too few where the topic changed, too many in the next turn of the same
work. A gain takes the swaps worth their upload, however many they are.

**Gain against cap.** On the 1920X + R9700, `--moe-cache-predictor-answer-gain 8` or `16` with no cap, against caps of
500 swaps on Q4 and 125 on Q6. The configuration is that machine's
[setup](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#1920x--r9700) without the compute queue switch
(3 drafts, the cache at 20900 MiB, the file trained on 1,181 traces, the predictor on the GPU), four passes. The first
three columns are the tuning script's requests by kind, in ms a verify step, which doesn't depend on how well each
text drafts; then their balance in tok/s, the geometric mean of the three kinds; then eleven other requests with more
changes of topic (a story, questions after 2k–3k tokens of code and of documentation, an essay, a function,
follow-ups):

| | after a large prompt | long answers | agent's answers | balance | eleven requests, whole set |
|---|---|---|---|---|---|
| Q4, gain 8 | −2.6% | +0.2% | −0.9% | 45.08 → 46.03 tok/s (+2.1%) | 95.8 → 94.1 s (−1.8%) |
| Q4, gain 16 | −2.2% | +0.1% | −2.6% | 45.59 (+1.1%) | 95.4 s (−0.4%) |
| Q6, gain 8 | −3.9% | −4.3% | +2.3% | 35.50 → 35.69 tok/s (+0.5%) | 123.4 → 121.4 s (−1.6%) |
| Q6, gain 16 | −3.8% | −3.6% | +0.9% | 35.26 (−0.7%) | 122.3 s (−0.9%) |

- **Gain 8 is what both setups use.** On Q4 every pass of it is ahead of every pass of the cap. On Q6 the balance is
  inside the spread between passes: the first answers after a change of topic (the story, the code question after it)
  are 7–11% faster a step, against 3–8% on Q4, and the agent's answers pay for it.
- **Gain 32** makes too few swaps: +0.9% (Q4) and −1.0% (Q6) on the balance in two passes.
- **The uploads change little:** 16% fewer swaps than the cap of 500 on Q4, 19% more than the cap of 125 on Q6, with
  0.5 and 3.1 more points of hits.
- **A larger cap is a trade between kinds of work.** On the same machine and requests (two passes, tok/s by kind), a
  cap of 1000 in place of 500 and 125 makes the agent's answers 4.8% slower on Q4 and 8.5% on Q6, and long answers
  3.4% and 1.9% faster. On the eleven requests it makes the set 1.1% and 4.0% shorter, and no cap at all gains
  nothing.

**Why limit it at all.** Against a full rebalance at each answer's start, a cap of 1000 swaps makes the agent's turns
11.7% faster on Q4 and 8.1% on Q6 (9 of 10 turns on Q4, all 10 on Q6), for 2.6% and 0.8% on the usual answers. The
hits go from 83.17% to 82.25% and from 72.39% to 71.33%, the uploads from 40.8 to 22.7 and from 51.2 to 28.7 MiB a
token. A cap of 300 on Q4 gives the agent's turns 14.8% and costs the usual answers 5.7%. The full rebalance buys
about a point of hits, and the uploads behind it cost more than that point saves; only the long answers on a new topic
gain from it. This is the 1920X + R9700 with 2 drafts, a file trained on 948 traces and the card's clock below the
COMPUTE profile's in every arm, on the usual answers (a story, three questions after 2k and 20k tokens of code, a
4-turn session) plus 10 recorded agent turns, two passes. On the 1920X + RX480x2, with its slower uploads, a full
rebalance at each start costs the agent's answers 4.9%
([FORK.md](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#tuning-a-machine)).

#### The tuning script's stages for it

*Branch `moe-tuning`.*

[`moe-hot-spare-tune.py`](../tools/moe-trace/README.md#tuning-a-machine) searches the answer's start with the rest of
a machine's settings:
- its `predictor` stage judges the predictor at a full rebalance and with each gain of `--answer-gains` (4, 8, 16)
  against the decayed scores, so a predictor that only pays with a limit isn't dropped;
- its `answer-cap` stage then tries caps (`--answer-cap-shares`, shares of the cache's slots) and gains against each
  other, and keeps whichever is ahead on the machine.

#### The text start

The text start moves uploads out of the answer and into the prompt. On the 1920X + R9700 it loses overall, and
neither setup uses it. Measured with a file trained on 948 traces and the start file trained with it, 2 drafts, the
work beside the MoE and the draft head's experts on the GPU, against the main predictor with a full rebalance at each
answer's start, on the same usual answers and 10 recorded agent turns as [above](#the-answers-start-by-gain), two
passes:

- **Generation** goes from 33.27 to 32.63 tok/s on Q4 and from 27.04 to 27.02 on Q6, and the whole run takes 8 s and
  11 s longer.
- **It splits by prompt length.** Agent turns with prompts of 150–950 tokens generate 7–20% faster. The story and
  the follow-up turns, with prompts of 23–36 tokens, lose up to 13% (turn 4 on Q4: 36.6 → 32.0 tok/s).
- **A larger top-up** (3000 in place of 1000) brings the hits back, but not the speed.
- **Used only for prompts of 64 tokens or more,** it would give +1.8% (Q4) and +1.4% (Q6) by these runs' per-request
  numbers, and the run would still take 3–5 s longer.
- **Why:** about 4 GiB of uploads (1375 experts on Q4) take about 0.3 s on the R9700's PCIe 3.0 x16 link. That's more
  than a short prompt takes, so the answer starts later.

In the runs of [Why limit it at all](#the-answers-start-by-gain), with the same file and drafts, a cap of 1000 does
better than the text start: Q4's agent turns gain 11.7% against 8.3%, the usual answers lose 2.6% against 3.3%, and
the text start's prompts are 4% slower and its run 10 s longer. It does cut the uploads, from 40.8 to 24.6 MiB a token.
There is no measurement of the text start on the 1920X + RX480x2.

#### On the CPU or on a GPU

On the 1920X's CPU a prediction takes 3.7 ms with the default 4 threads, every 16 tokens.
- **The 1920X + R9700** runs it on the R9700 (`--moe-cache-predictor-device Vulkan0`): a verify step is 1.0% shorter on
  Q4 and 0.6% on Q6 than with it on the CPU. More CPU threads for it, or a prediction every 8 or 4 tokens, gain
  nothing there.
- **The 1920X + RX480x2** runs it on the CPU: its cards have no memory to spare.

### GLM-5.3-Flash

The measurements of the first file for GLM-5.3-Flash, all with UD-Q3_K_XL on the 1920X + R9700x2:

- **The layout.** The first R9700 computes layers 0–37; the experts of its 35 MoE layers (104 GiB) stay in RAM under
  a 19900 MiB hot spare. The second R9700 holds layers 38–44 and the model's MTP layer whole, experts included.
- **The cache is small against the model:** 53 experts of a layer's 288 on average, 18%. Flash-Next's setup holds 32%.

#### Its data

- **190 traces,** 2.9M tokens and 4,882 answers, recorded in 20 hours on that machine.
- **114 sessions the model wrote itself:** its own answers to the first messages of the corpus, in multi-turn
  sessions. In 75 of them it answers with `reasoning_effort` low, in 39 it thinks first.
- **76 conversations read as given** from the same corpus as Flash-Next's traces ([1. Traces](#1-traces)).
- **Split:** every 5th trace of each source is held out, 348 answers; the other 4,534 train it.
- **Training** took 4 minutes on one R9700 (PyTorch on ROCm, 6 epochs), on the machine that recorded the traces. The
  exported file agrees with PyTorch to 6.0e-7 on its 24 test vectors, at 2.0 ms a prediction on the CPU.

#### Offline scores

On the 348 held-out answers, at 53 experts per layer:

| tokens into the answer | decayed scores (the cache without a predictor) | predictor | best possible in hindsight |
|---|---|---|---|
| 0 (the answer's start) | 44.2% | **53.0%** | 65.4% |
| 64 | 48.7% | **52.1%** | 64.9% |
| 256 | 50.6% | **52.2%** | 65.0% |

- **The same shape as Flash-Next's table:** furthest ahead at the answer's start, and the decayed scores catch up as
  the answer goes on.
- **Over the next 512 tokens,** at the answer's start: 39.4% → 47.2%, against 57.6% in hindsight.
- **Replays at the cache's default budget.** The held-out answers replayed with a refresh every 16 tokens at 1.7 swaps
  per token: the cache without a predictor, with the refill at 64 tokens, serves 48.7% at 5.1 swaps per token; the
  predictor 52.5% at 1.6. At twice the budget, 50.3% at 6.5 swaps against 53.8% at 3.3.
- **How much is left.** The predictor closes 8.8 of the 21.2 points between the decayed scores and hindsight at the
  answer's start. Flash-Next's closes 10.9 of 19.9, on 1,181 traces.

#### Live, against the decayed scores

`--moe-cache-predictor` and nothing else, against the hot spare with its decayed scores and its refill. 2 drafts from
the MTP layer, the predictor on the CPU, every answer's start a full rebalance (no gain, no cap). Seven requests of
about 2,800 generated tokens, two alternating passes, in ms a verify step:

| request | decayed scores | predictor | |
|---|---|---|---|
| a story, 512 tokens, thinking | 174.9 | 157.6 | −9.9% |
| a question after 2k tokens of code | 197.6 | 184.6 | −6.6% |
| another, thinking | 208.5 | 181.0 | −13.2% |
| a session's first turn, after 1.8k tokens of code | 208.7 | 173.2 | −17.0% |
| its second turn | 195.2 | 192.1 | −1.6% |
| its third turn | 208.4 | 177.5 | −14.8% |
| its fourth turn | 192.5 | 173.7 | −9.8% |
| **all** | **198.0** | **177.1** | **−10.6%** |

- **Selections served by the cache:** 44.1% → 51.6%, about the offline table's gap.
- **Generation:** 11.1–13.0 → 13.0–13.8 tok/s by request.
- **Every request is ahead in both passes.** A pass differs from the other by 1–3%.
- **Thinking or not** makes no clear difference: the two requests where the model thinks gain 9.9% and 13.2%.
- **After a prompt that releases the cache,** the restore uploads the predicted set, as for Flash-Next: 15.9 GiB in
  about 1.35 s on this machine.

#### Its start predictor

A start file was trained with the main one and isn't published:

- **Offline,** over the first 128 tokens of 248 held-out answers: what the cache holds from the turn before serves
  36.4%, the decayed scores at the answer's start 44.3% and the text start 48.0%, against 52.9% at the end of the
  prompt.
- **Live,** in the test above: 179.3 ms a verify step with it against 177.1 without (−9.4% against −10.6% over the
  decayed scores), 50.3% of the selections served against 51.6%, and the 2k-token prompts at 30.7 tok/s against 32.9.

As on Flash-Next ([The text start](#the-text-start)), it moves uploads into the prompt and gains nothing overall.

#### In the tuning search

[`moe-hot-spare-tune.py`](../tools/moe-trace/README.md#tuning-a-machine) searched this layout from nothing set: 99 runs
at half scale (answers of 48–256 tokens, prompts of up to 9k), the model answering with `reasoning_effort` low. Its
predictor stage, with 2 drafts and before the just-in-time uploads, by the balance of its three kinds of request:

| the answer's start | balance | uploads per generated token | selections served |
|---|---|---|---|
| no predictor (decayed scores, refill) | 11.41 tok/s | 151 MiB | 40.4% |
| predictor, a full rebalance | 12.30 (+7.8%) | 189 MiB | 49.7% |
| predictor, gain 4 | **12.42** (+8.8%) | 48 MiB | 47.3% |
| predictor, gain 8 | 11.67 | 32 MiB | 44.5% |
| predictor, gain 16 | 11.77 | 25 MiB | 41.2% |
| predictor, caps of 140 / 280 / 560 swaps | 11.74 / 11.89 / 11.98 | 36 / 48 / 72 MiB | 43.7 / 45.3 / 47.2% |

- **The search kept the predictor with a gain of 4,** a tie with the full rebalance on its requests (two passes of one
  configuration differ by up to 0.5 tok/s there) at a quarter of the uploads. A refill on top adds nothing.
- **Its whole result,** with 2 drafts, the CPU's chunks and `--moe-cache-jit 4`: a balance of 12.19 tok/s against 10.11
  for nothing set (+20.5%), and an agent's whole turns 51% faster
  ([FORK.md](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#tuning-a-machine) has the method).
- **On longer answers the gain loses.** The requests of the [live test](#live-against-the-decayed-scores) (answers of
  256–512 tokens), with the search's result around it, two passes: 183.9 ms a verify step with a gain of 4 against
  179.9 with a full rebalance (+2.2%), and 48.2% of the selections served against 50.7%. So this setup rebalances in
  full.
- **Unlike Flash-Next,** where a gain of 8 beats the full rebalance
  ([The answer's start by gain](#the-answers-start-by-gain)). The likely reason: there the cache holds a third of each
  layer and most starts need few swaps; here it holds 18%, more of every answer misses, and each miss is a larger
  expert on the CPU, so a swap left out costs more than its upload.

#### Still to measure

- **The predictor on a GPU** (`--moe-cache-predictor-device`).
- **Recorded agent turns.** The search's agent turns are made up from source code, and the gain's trade between short
  and long answers is decided by the work.
- **Other quants,** UD-IQ4_XS first.
- **More traces.** Flash-Next's file kept gaining from 160 to 1,181 traces
  ([What more traces add](#what-more-traces-add)), and this one has 190, with the model's thinking in a third of its
  own sessions.

### Inkling 2 Mini

The measurements of version 5 for Inkling 2 Mini, unless a paragraph names another version. The file is on Hugging
Face: [Lanilen/Inkling-2-Mini-Expert-Predictor](https://huggingface.co/Lanilen/Inkling-2-Mini-Expert-Predictor).

- **The loop.** Layers 6–17 run three passes a token, each with its own attention and state but the same experts. The
  hot spare keeps one resident set per physical layer, and the predictor predicts the 24 physical layers: a looped
  layer's prediction counts three times in the cache's ranking, as its decayed scores do.
- **The cache is small against the model:** at 5000 MiB, 25 experts of a layer's 128 with the Q8_0 and 43 with a
  4-bit quant, in one pool of slots that the looped layers draw more of.
- **Made for the chat template.** Its gain is at the start of an answer, where a new turn needs other experts than the
  last one. On raw completion it makes the cache slower ([Raw completion](#raw-completion)).

#### Its data

- **718 traces,** 2.03M tokens and 2,879 answers, recorded with the Q8_0 whole on the R9700s of the 1920X + R9700x2.
- **213 sessions the model wrote itself,** on the corpus's first messages, through the chat template: 149 at
  `reasoning_effort` 0.1, 64 at its default, which thinks longer. 25 conversations of the corpus read as given.
- **480 raw-text sessions** (`gen_sessions.py --raw`): 240 starts of documents to continue and 240 bare prompts,
  answered through `/completion` without the chat template, 512 tokens each.
- **Split:** every 5th trace of each source is held out, 306 answers; 2,573 train it. A source's split doesn't move
  when traces of other sources are added, so the versions compare on the same held-out answers.
- **Training** took 157 s on one R9700 (6 epochs) and the start file 19 s more. The exported files agree with PyTorch
  to 3.0e-7 and 2.2e-7 on their 24 test vectors, at 0.56 and 0.43 ms a prediction on the CPU.

#### Offline scores

On the 306 held-out answers, the next 128 tokens' selections. *Per layer* gives every layer its 25 experts; *pooled*
gives the layers 600 slots between them, as the cache does, so the looped layers hold more:

| tokens into the answer | decayed scores, per layer | predictor, per layer | hindsight, per layer | decayed scores, pooled | predictor, pooled | hindsight, pooled |
|---|---|---|---|---|---|---|
| 0 (the answer's start) | 54.1% | **62.8%** | 70.2% | 59.8% | **67.7%** | 74.7% |
| 64 | 60.2% | 62.1% | 69.9% | 65.5% | 67.4% | 74.5% |
| 256 | 59.7% | 61.4% | 69.5% | 65.3% | 66.9% | 74.2% |

- **The same shape as the other models':** furthest ahead at the answer's start, and the decayed scores catch up.
- **At 43 experts a layer, pooled** (a 4-bit quant in 5000 MiB): 75.5% → 82.2% at the start, against 88.6% in
  hindsight.
- **By source,** at 43 experts a layer, pooled, at the start: chat 75–77% → 84–86%; a raw document 75–81% →
  80–82%, a bare prompt 71–72% → 74–75%, against 86–90% in hindsight for both.

#### The passes in the pool

The cache ranks all layers' experts in one pool. The predictor gives each physical layer a distribution, which the
cache multiplies by the passes that run the layer; scaled like a layer that runs once, the looped layers got about the
slots of the others. With the true counts of the next 128 tokens in place of a prediction, that cost 4.3 points of
hits at 25 experts a layer and 2.5 at 43. Live on one RX 480, a document to continue: 59.0% → 64.1% of the selections
served (Q8_0) and 74.5% → 78.4% (Q4_K_M) once fixed.

#### Live, against the plain hot spare

One RX 480 with the 1920X, a 5000 MiB hot spare with `--moe-cache-resize`, llama-server with the chat template,
temperature 0, 256 tokens a request, both files on the RX 480. A request's hits come from the counters of servers run
on longer and longer sequences of the same requests:

| request | Q8_0, plain | Q8_0, predictor | Q8_0, generation | Q4_K_M, plain | Q4_K_M, predictor | Q4_K_M, generation |
|---|---|---|---|---|---|---|
| cold | 55.8% | **63.5%** | 11.96 → 12.47 tok/s | 66.3% | **73.4%** | 14.05 → 14.41 |
| after the same request once | 57.8% | **63.2%** | 12.02 → 12.37 | 69.1% | **74.1%** | 14.19 → 14.42 |
| after a request on another topic | 57.3% | **63.6%** | 12.04 → 12.42 | 69.1% | **73.9%** | 14.19 → 14.41 |
| the conversation's second turn | 53.3% | **63.0%** | 11.99 → 12.38 | 66.6% | **75.9%** | 14.31 → 14.54 |

- **Over the nine answers** of these sequences, generation is 3.2% faster at Q8_0 (11.97 → 12.35 tok/s) and 2.6% at
  Q4_K_M (14.07 → 14.43). The predictor changes the answers' text a little (GPU and CPU round differently), so the
  speed is the measure: every answer is 256 tokens.
- **The second turn is where it pays:** the plain cache holds the first answer's experts there, and the predictor
  ranks for the new turn.
- **Speed moves less than hits:** on one RX 480 the token waits on the GPU's chain of small ops more than on the CPU's
  experts. Above 67% hits a miss costs about 0.1 ms.
- **UD-Q4_K_XL on the 14600KF + RTX 4070 Ti** (3500 MiB, [the setup](https://github.com/Lanilen/llama.cpp/blob/polaris/docs/inkling2-mini.md)):
  version 3 served 66.0% of the selections against 62.7% without a predictor, its traces having been of another file.

#### Raw completion

A document to continue without the chat template (`llama-completion -no-cnv`, 1,267 tokens of prompt then 255
generated), on the same RX 480 and cache:

| | plain hot spare | version 3 | version 4 | version 5 |
|---|---|---|---|---|
| Q8_0, selections served | **66.7%** | 63.9% | 62.7% | 61.8% |
| Q8_0, time a token | **77.5 ms** | 79.3 ms | 79.8 ms | 80.1 ms |
| Q4_K_M, selections served | **80.3%** | 78.8% | 77.5% | 76.7% |

The Q8_0's text is the same in every arm; repeated runs of an arm differ by about 0.3 ms. The predictor costs 2–3% a
token here, and 400 more raw-text traces didn't change that:

- **No turn to predict across.** A continued document keeps its prompt's topic, so the decayed scores already hold the
  experts the continuation needs. Offline the predictor is 1–5 points ahead on raw text at an answer's start, against
  8–10 on chat.
- **A full predicted set at the start.** Without a predictor a cold cache fills its free slots with what the text uses
  as it goes; with one it loads the set it predicts, then changes it only within its upload budget.

So it is a predictor for the chat template. For raw completion, run the hot spare without `--moe-cache-predictor`.

#### What more traces added

The three versions on the same 306 held-out answers and the same RX 480 requests:

| | version 3 | version 4 | version 5 |
|---|---|---|---|
| traces (raw text among them) | 161 (80) | 318 (80) | 718 (480) |
| offline, pooled at the start, 25 experts a layer | 66.2% | 67.5% | 67.7% |
| live, chat, Q8_0 hits cold → second turn | 61.0% → 61.8% | 63.3% → 62.6% | 63.5% → 63.0% |
| live, chat, generation over nine answers, Q8_0 / Q4_K_M | 12.25 / 14.38 tok/s | 12.35 / 14.40 | 12.35 / 14.43 |

The chat sessions of version 4 added 1–2.5 points; the raw text of version 5 changed nothing offline or live, on chat
or on raw text.

#### Its start predictor

Over the first 128 tokens of 302 held-out answers, 600 pooled slots: what the cache holds from the turn before serves
50.1%, the decayed scores at the answer's start 59.8%, the text start 64.0%, against 67.2% at the end of the prompt. It
was not measured live on its own.

#### Still to measure

- **The start file alone,** live.
- **Longer conversations:** the recording stopped after three device losses on conversations past 37k tokens.
- **Version 5 on the 14600KF + RTX 4070 Ti** with UD-Q4_K_XL.
- **A just-in-time upload for a looped layer's later passes:** with the op offload off, a prompt's second and third
  passes compute their experts on the CPU.

## The model

For each MoE layer `l` and expert `e`, a head for horizon `H` (the next 128 and the next 512 tokens) computes

```
logit[l, e] = bias[l, e] + sum_f w[f, l, b] * log(p_f[l, e] + 1e-4) + v[l, e] . z
z = MLP([layernorm(hidden), onehot(b)])          (2560*2 -> 512 -> 128 for Flash-Next)
```

and the prediction for layer `l` is the softmax over `e`: the expected share of that layer's selections each expert gets
over the next `H` tokens.

- **`p_f`** are the count maps, each turned into a per-layer distribution:

  | map | counts of the selections over |
  |---|---|
  | `live64` | everything so far, decayed with a half-life of 64 tokens (the cache's own score) |
  | `ctx512` | everything so far, half-life 512 |
  | `context` | everything before the answer, plain counts |
  | `turn` | the current turn's prompt (since the previous answer) |
  | `prev_answer` | the previous answer |
  | `answer`, `answer32`, `answer8` | the answer so far: plain, half-life 32, half-life 8 |
  | `prior` | a static distribution: the training answers' average |

- **`b`** is a bucket of the answer position: 0, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, the nearest
  one is used. The map weights `w` depend on it: at an answer's start the context matters, later the answer's own
  history does.
- **`hidden`** is the newest row of the hidden layers' inputs.
- **The low-rank term** `v . z` (rank 128) is what the hidden state adds: what this text is about, beyond what was
  counted.
- **For the refresh, the two heads' predictions are averaged.**

The file is about 35 MB in float32.

The **start predictor** has the same form with one bucket. Its inputs are 5 maps (`live64`, `ctx512`, `context`,
`prev_answer` and `prior`, all at the turn's start) and the mean token embedding of the turn's tokens, scaled by 100,
instead of the hidden rows.

## Training

The pipeline, from nothing to a file the cache loads:

```
build_corpus.py ─┐                      ┌─ train.py ──────── export_predictor.py ───┐
                 ├─ llama-moe-trace ─ prep.py                                       ├─ llama-moe-predictor-check ─ llama-server
gen_sessions.py ─┘   (traces)        (records)  └─ train_pre.py ── export_start.py ─┘
                                        ↑
                                 token_embd.py (for the start predictor)
```

Requirements:
- a build of this fork with `llama-moe-trace`, `llama-moe-predictor-check` and `llama-server`;
- Python 3 with NumPy and PyTorch for prep, training and export (a CUDA GPU helps but isn't needed); the corpus and
  session scripts need only the standard library;
- `gguf-py` from this checkout (the scripts find it).

What it takes, for Flash-Next:
- **Disk:** 948 traces (13.1M tokens) take 21 GB with their hidden rows, and their records about 22 GB, then the same
  again for the store that training reads.
- **Time:** the file's training, on 27,775 answers of 1,181 traces, takes about 11 minutes on the
  14600KF + RTX 4070 Ti, plus 1.5 minutes to load the records.
- **Memory:** neither the records nor the training need much: the training reads the records from disk, per batch.

### 1. Traces

A trace records, for every token of a conversation, which experts each layer's router picked, and optionally the
hidden rows. `llama-moe-trace` reads a whole conversation as one sequence (`--trace-conversation`), and marks which
parts are prompts and which are answers:

```bash
LLAMA_MOE_TRACE_HIDDEN=16,32 LLAMA_MOE_TRACE_HIDDEN_STRIDE=16 \
llama-moe-trace -m model.gguf <the placement flags you serve with> -b 4096 -ub 4096 \
    --trace-conversation conversation.json -o traces/name
```

- **The outputs:**
  - `name.npy`: the router's choices, `[tokens, MoE layers, experts used]`;
  - `name.json`: the conversation's segments, its tokens and the model's shape;
  - `name.hid.npy`: the hidden rows.
- **`LLAMA_MOE_TRACE_HIDDEN`** names the layers whose input is saved. It saves every `STRIDE`-th token and around each
  answer's start.
  - For Flash-Next, 16 and 32, a third and two thirds of the depth. Either one alone does almost as well
    ([What the experiments found](#what-the-experiments-found)).
  - Without it there are no hidden rows. A predictor can still be trained for evaluation (`--no-hidden`), but version
    1 of the file needs them.
- **Use the batch sizes you serve with.** Routing depends slightly on them, because the kernels round differently.
- **Trace through a quant close to the one you'll run.** The Flash-Next file, trained on UD-Q4_K_XL's routing, also
  serves UD-Q6_K_XL and UD-IQ4_XS ([Other quants](#offline-on-held-out-conversations)). To check another quant, score
  the predictor on a few of its traces (`HOLDOUT=all`, below).
- **Traces of two machines can be mixed.** The Flash-Next file's are.

Two kinds of conversation are worth tracing:

- **The model's own answers.** Session plans (lists of user turns) are answered by `llama-server` with the sampling
  you use, then traced:
  ```bash
  python3 tools/moe-predictor/gen_sessions.py --plans corpus/session-prompts.json --out gen --url 127.0.0.1:8080
  ```
  Each saved session is a conversation for `--trace-conversation`. The predictor gains most on these: they are
  what it sees live.
  - A model that thinks writes its thinking too: `gen_sessions.py` keeps it with each answer (`reasoning_content`),
    sends it back with the next turn, and `llama-moe-trace` renders it, so the thinking is part of the traced answer.
  - `--chat-template-kwargs '{"reasoning_effort": "low"}'` (any JSON object) goes with every request and into the
    session's file, and `llama-moe-trace` renders the session with it. Generate the sessions the ways the model will
    be used: with a model served both ways, some thinking and some not.
  - `--raw` sends each plan's text to `/completion` without the chat template (as `llama-completion -no-cnv` runs
    it) and marks the session `"raw": true`, which `llama-moe-trace` reads as plain text. `raw_plans.py` makes such
    plans from the corpus: `--kind docs` (the start of an article, a story or a code answer, for the model to go on) or
    `--kind prompts` (a bare request). Write each kind to its own `--out` directory: a session number written under
    any prefix counts as done. A slice of raw text keeps a chat-trained predictor from ranking raw text worse;
    `train.py --by-source` scores each source apart ([Inkling 2 Mini's scores](#offline-scores-1)).
- **Datasets read teacher-forced.** Real conversations from public datasets: the model reads the dataset's answers as
  if it had written them. They are cheaper (no generation: about 110 tokens/s traced with hidden rows on the
  1920X + R9700) and much more varied. `build_corpus.py` samples them through the Hugging Face datasets-server API (no
  full downloads, standard library only):
  ```bash
  python3 tools/moe-predictor/build_corpus.py --out corpus --plan v3 --scale 1.0 --seed 1
  ```
  It packs several conversations of one source into each file. A pack reads like a chat that changes subject, which
  gives the traces real topic switches. The sources are:
  - coding agents with tool calls;
  - real user chats (several languages);
  - coding Q&A, math, function calling, news to summarize, Wikipedia in four languages;
  - this checkout's docs.

  `--plan` picks the mix, and the script's help lists every source and its license. It writes the packs
  (`<source>-NN.json`), a `manifest.json` of where each conversation starts, and `session-prompts.json`: the session
  plans for `gen_sessions.py`. They are 5-turn sessions of several kinds (coding, writing, how-to, math), switching
  subject on purpose.

To trace them all, the packs and the sessions but not the manifest or the plans:

```bash
for c in corpus/*-[0-9][0-9].json gen/*.json; do
  LLAMA_MOE_TRACE_HIDDEN=16,32 llama-moe-trace -m model.gguf <placement> -b 4096 -ub 4096 \
      --trace-conversation $c -o traces/$(basename $c .json)
done
```

How much: the 948 traces of the 1920X + R9700 are 340 dataset packs, 596 generated sessions and 12 calibration runs,
and the Flash-Next file uses 945 of them; the 236 of the 14600KF + RTX 4070 Ti are dataset packs. More and more varied
traces are what improves it ([What more traces add](#what-more-traces-add)).

### 2. Records

`prep.py` turns traces into per-answer records:

```bash
python3 tools/moe-predictor/token_embd.py model.gguf tok-embd.npy        # only for the start predictor
python3 tools/moe-predictor/prep.py --traces traces --work work --tok-embd tok-embd.npy
```

- **An answer** is a "generated" segment of at least 32 tokens, capped at 2048.
- **For each answer** it stores what the cache would know at its start:
  - the counts over the context (decayed with half-lives 64 and 512, plain, over the turn's prompt, over the previous
    answer, over all earlier answers);
  - the answer's own expert choices;
  - the hidden rows from shortly before the answer to its end;
  - what is known before the turn's prompt (counts and the last hidden row), and the mean token embedding of the
    turn's tokens, for the start predictor.
- **The model's shape** comes from the first trace and goes to `work/model.json`. Traces of another shape are
  skipped.
- **`--resume`** skips the traces that already have records; `--jobs` (or `JOBS`, default 8) sets the processes.
- **The other scripts** find the records through `MOE_PRED_WORK` (default `./work`). The first training run joins them
  into one memory-mapped file per kind under `work/store`, and reads those per batch.

### 3. Training the main predictor

```bash
export MOE_PRED_WORK=$PWD/work MOE_PRED_SLOTS=q4=164,q6=115
python3 tools/moe-predictor/train.py --hid-last-only --save pred.pt --sim 1.7
```

**The split.** Every 5th trace of each source is held out (sources are the trace names without the trailing
`-NN`). `HOLDOUT=src1,src2` holds out whole sources instead, to test how it carries over. `HOLDOUT=all` with `--load`
scores a saved model on other traces, such as another quant's.

**The samples.** A sample is an answer `a` at a position `t` (its first `t` tokens generated, `t = 0` right after the
prompt), for every position in `--probes` that leaves at least 32 tokens. The default positions are 0, 16, 32, 48, 64,
96, 128, 192, 256, 384, 512, 768 and 1024. The inputs are built on the GPU per batch from the records:
- the count maps, as they would be at `t`;
- the newest hidden row before `t`.

**The target.** For each horizon `H`, each layer's actual distribution of selections over tokens `[t, t + H)`. The loss
is the cross entropy between that and the head's softmax, averaged over layers and summed over the heads.

**The start.** The model is initialised as the cache's decayed score:
- the weight of `live64` is 1, the others 0;
- the bias is the log of the prior;
- `v = 0`.

So training starts from the decayed score's ranking and learns corrections to it.

**Optimiser:** AdamW, learning rate 1e-3 with a one-cycle schedule (10% warm-up), weight decay 1e-4, batch 32,
6 epochs.

**What it prints.** The held-out hit rates at each position (`--eval-probes`) and horizon, for:
- `live`, the decayed score;
- `gen` and `gen32`, the answer so far (the refill's rule);
- `model`;
- `oracle`, the best set in hindsight.

They are given at each cache size in `MOE_PRED_SLOTS`: named sizes in experts per layer, the cache's slots over its
MoE layers (default one size, a third of the experts).
- `--sim 1.7` also replays a third of the held-out answers at that swap budget (swaps per generated token over all
  layers; a list such as `1.7,8.4` replays at each), the way the cache would refresh: the decayed score's rule against
  the model's priorities.
- `--by-source` gives the hit rates per source.

**Options:**

| option | what it does |
|---|---|
| `--hid-last-only` | only the newest hidden row (the form llama.cpp provides); without it two means of earlier rows are added, which don't help |
| `--horizons 128,512` | the heads; priority averages them |
| `--probes ...` | the answer positions trained on, which are also the buckets |
| `--eval-probes 0,32,64,128,256,512` | the answer positions the held-out hit rates are reported at |
| `--rank 128`, `--epochs 6`, `--lr`, `--batch` | the model's size and the schedule |
| `--no-hidden`, `--no-counts`, `--hid-layer i` | ablations: counts only (80–82% for Flash-Next), hidden only, one hidden layer |
| `--answers-map` | a map of all earlier answers' selections (no gain) |
| `--switch-weight a` | weights samples by how far their target is from the decayed score, to train for large swaps (no gain) |
| `--source-input` | the answer's source as a one-hot input: an oracle, to measure what knowing the kind of conversation would add (the file format has no such input) |
| `--load pred.pt` | evaluates a saved model without training |
| `--init pred.pt` | starts from a saved model, keeping its prior: fine-tuning, for example on another quant's traces |

A model saved on a GPU loads with `--load` or `--init` on a machine without one.

### 4. Training the start predictor

```bash
python3 tools/moe-predictor/train_pre.py --end pred.pt --no-hidden --save start.pt
```

- **The samples:** answers at position 0, with the inputs known before their turn's prompt:
  - the count maps up to the turn's start;
  - the mean token embedding of the turn (from `prep.py --tok-embd`).
- **The target and loss:** the same as the main predictor's; 12 epochs by default.
- **`--no-hidden`** is the form llama.cpp runs, because the last hidden row adds nothing offline. `--no-text` leaves
  out the turn's embedding (counts only).
- **What it prints:** the hit rate of the text start on the first 128 tokens, next to:
  - what the cache holds before the turn;
  - the decayed score at the answer's start;
  - the end-of-prompt predictor (`--end`).

  It also gives how many swaps are left to reach the end-of-prompt set. Short turns (≤ 256 tokens) are reported apart:
  they're where the start pays.

### 5. Export and check

```bash
python3 tools/moe-predictor/export_predictor.py pred.pt pred.gguf --vectors pred.vec --name "My model expert predictor"
python3 tools/moe-predictor/export_start.py start.pt pred.pt start.gguf --vectors start.vec
llama-moe-predictor-check pred.gguf pred.vec
llama-moe-predictor-check start.gguf start.vec
```

The check runs the file through llama.cpp's own code on held-out inputs (the exporters write 24, `--n-vectors`) and
compares with PyTorch. For example:

```
24 vectors: largest difference 8.2e-08 (relative 3.04e-06), top-164 sets agree on 100.00% of their experts, 2.21 ms per prediction
```

`random_predictor.py` writes a file of any shape with random weights, to test the llama.cpp side on a small model.

### 6. Use

```bash
llama-server -m model.gguf <placement> -np 1 \
    --moe-cache-mode hot-spare --moe-cache-resize --moe-cache-mib 8000 \
    --moe-cache-predictor pred.gguf --moe-cache-predictor-answer-gain 8
```

The gain of 8 is the lab's on both machines, and their whole commands are in
[FORK.md](https://github.com/Lanilen/llama.cpp/blob/polaris/FORK.md#setups).
[What it does in the cache](#what-it-does-in-the-cache) has the other options and the statistics to read.

### What the experiments found

These were measured on Flash-Next. They're here so a retraining doesn't repeat them.

- **Data, not model size, limits it** ([What more traces add](#what-more-traces-add)).
- **The newest hidden row is enough**, and one hidden layer gives almost all of it: layer 32 alone gets 85.8% at an
  answer's start against 86.1% for both, in models trained on the first 160 traces.
- **About 4 of the 10 points to the best set are chance** ([the offline table](#offline-on-held-out-conversations)).
  Experts used once or twice in a window can't be known in advance.
- **The misses are near misses:** experts ranked just below the cut, mostly in the first layers and on digits,
  identifiers and indentation. A model that knew more history (all earlier answers) doesn't find them.
- **Short-lived experts can't be told apart once an answer is under way** (AUC about 0.5), so they don't justify a cache
  tier of their own.
- **Reacting to misses** (swapping a missed expert in at once) lowers the replays by 1.3–1.8 points. Each such swap
  evicts an expert with more expected use.
- **Training for large swaps** (`--switch-weight`) changes nothing. A burst of swaps when a large change is predicted
  is worth no more than the same uploads spent evenly. Large swaps are the cache lagging a drift, and a larger budget
  is what catches up.

### Another model

What depends on the model:

- **The hidden layers** (`LLAMA_MOE_TRACE_HIDDEN`): a third and two thirds of the depth are a reasonable start. The
  model's graph must expose the layer inputs (`t_layer_inp`) for the live predictor.
- **The cache size you'll run** (`MOE_PRED_SLOTS`, experts per layer): it only changes the reports, not the training.
- **The token embeddings** (`token_embd.py`): the start predictor's input.

The rest of the pipeline reads the shape from the traces: the number of MoE layers, experts, experts used and the
embedding size. Trace your own use: the predictor learns the routing of the text it is trained on.

[GLM-5.3-Flash](#glm-53-flash) is the worked example: another architecture, whose first three layers have no experts.
Its file took 20 hours of traces and 4 minutes of training with these scripts, and gave a first gain on 190 traces.

**A looped model** (Inkling 2 Mini, `inkling2_loop`: layers 6 to 17 run three passes a token, the later ones in cache
slots 24 to 47 that reuse those layers' expert tensors) needs nothing extra. The cache keeps one resident set per
physical layer for all its passes (see [docs/moe-hot-spare.md](moe-hot-spare.md)), so the predictor predicts the
physical layers:

- `llama-moe-trace` writes a column per slot and names each slot's physical layer (`"phys"` in the json's `layers`).
- `prep.py` pools the passes: the count maps have a row per physical layer, `model.json`'s `layer_of` gives each
  trace column its row, and the answers keep every column. `train.py` and the replays add each column's experts to
  its row, so a core layer's target is the selections of its three passes.
- The files name the physical layers (`layers` 0 to 23), and the cache ignores a file whose layers include a later
  pass's slot.
- The predictor gives each physical layer a distribution over its experts, and the cache multiplies a layer's by the
  number of passes that run it, so a looped layer ranks in the cache's pool as its decayed scores do
  ([The passes in the pool](#the-passes-in-the-pool)). `train.py` weighs each layer's loss by its passes too
  (`--layer-weight`), and its tables and replays add pooled columns (`/p`).
- The hidden layers are slots: `LLAMA_MOE_TRACE_HIDDEN=8,16` reads layers 8 and 16 in the first pass.

`tools/moe-predictor/selftest.py --loop` runs the whole pipeline on made-up traces of a looped model.

## The file format

`moe_predictor.version` 1 and 2, written by `export_predictor.py` and `export_start.py` and read by
`src/llama-moe-predictor.cpp`:

- **Metadata:**
  - `n_layer`, `n_expert`, `n_expert_used`, `n_embd`: the MoE model it predicts for. A file whose `n_layer`,
    `n_expert` or `n_embd` differs from the model's doesn't load.
  - `role`: `main` or `start`.
  - `layers` (optional): the model's layer of each of its `n_layer` layers, for a model whose every layer isn't a
    MoE layer (GLM-5.3-Flash: layers 3 to 44 of 45), and for a looped model, whose file covers its physical layers
    but not the later passes' cache slots (Inkling 2 Mini: 0 to 23 of 48). Without it `n_layer` must be the model's
    layer count.
  - `hidden_layers`: the layers whose input it reads.
  - `hidden_slots`: what it reads of them, `last` (the newest row) or `turn_embd_mean` (the start predictor), with
    `turn_embd_scale`.
  - `maps`: the count maps, in order, by the names above.
  - `buckets`, `horizons`, `every` (tokens between predictions), `norm_eps`, `map_eps`.
  - **Version 2 optional metadata:**
    - `basis`: string array of count-map basis functions (`["logp", "sqrtp"]` -> `n_chan = 2 * n_maps`; default `["logp"]`).
    - `map_stats` (`u32`): when `1`, appends `[log1p(mean_mass / K) / 8, mean_mass > 0, norm_entropy]` per map (`3 * n_maps` floats) to the MLP input.
    - `overlap_pairs` (`i32` array): flat `(a, b)` map index pairs; appends each pair's mean Bhattacharyya overlap `sum_e sqrt(p_a * p_b)` to the MLP input.
    - `route_maps` (`i32` array): map indices whose unit-sphere vectors `sqrt(p_raw) / sqrt(n_layer)` (zero when empty) are projected by `route.weight` (`[n_layer * n_expert, R_c]`) and concatenated onto the MLP input.
    - `dyn_gate` (`u32`): when `1`, each horizon adds `head.H.dw(z)` to its bucket count-map weights `head.H.w[b]`.
- **Tensors** (ggml order, the first dimension contiguous):
  - `prior [n_expert, n_layer]`;
  - `norm.weight`, `norm.bias [D]`;
  - `mlp.0.weight [D + n_buckets + D_extra, F]`, `mlp.0.bias [F]` (`D_extra = 0` in version 1);
  - `mlp.2.weight [F, R]`, `mlp.2.bias [R]`;
  - version 2 optional: `route.weight [n_layer * n_expert, R_c]` (when `route_maps` is non-empty);
  - per horizon: `head.H.w [n_buckets, n_chan, n_layer]` (`n_chan = n_maps` in v1), version 2 optional
    `head.H.dw.weight [R, n_chan * n_layer]` and `head.H.dw.bias [n_chan * n_layer]` (when `dyn_gate = 1`),
    `head.H.bias [n_expert, n_layer]`, `head.H.v [R, n_expert * n_layer]`.

Version 1 files remain supported without change. A file that keeps to either contract replaces another without code changes.
