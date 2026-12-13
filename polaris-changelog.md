# Polaris changelog

What changed in the fork's `polaris` branch at each landing and each upstream merge, with the measurements that
accepted it, newest first. [FORK.md](FORK.md) describes the fork as it is; this file is its history.

## 2026-12-13: Upstream merge 8 (to `442cadfdc`)

`polaris` `182f1aa79` → `9bdd3bab1` (plus this docs commit), staged across 28 merge stages (`A`–`AB`, 273 upstream
commits from `51b2562cd` to `442cadfdc`, past `v1.1.1-dev`) across all 8 branches (`vk-sparse-attn`, `vk-rdna4`,
`vk-argmax`, `cpu-zen-pdep`, `moe-hot-spare`, `moe-predictor`, `moe-tuning`, `polaris`).

**Upstream integrations & conflict resolutions:**
- **Adopted upstream fp32 `LIGHTNING_INDEXER` (#33937):** Dropped the fork's custom shader on `vk-sparse-attn`
  (264/264 supported cases pass on RX 480 with zero non-fp8 CPU fallbacks; `vk-sparse-attn` is now doc-only).
- **Scheduler separate host weight copies (#33256) & in-place growth (#34398):** Adopted upstream's per-split host
  copies (replacing the `inkling2_loop` `shared_exps` workaround), updated `overlap` checks to `next->inputs[k].tensor`,
  and migrated `hv_tensor_overlap` inside `ggml_backend_sched_set_graph_size`.
- **MoE cache direct I/O (#33698, #34226) & in-graph lookup/fill (#33963):** Integrated cleanly with `hot-spare`;
  disabled auto direct I/O under `mlock` / `mmap+mlock` (where locked pages shrink `mem_avail`) and made
  `upload_experts` return `false` when `!reader->ok` so `LLAMA_OFFLOAD_FAST` always runs; dropped upstream's
  `g.scale_rows` check since fork per-expert scales run in-graph by expert ID.
- **Vulkan RDNA4 / GCN / fusions (#33651, #33710, #33726, #33784, #34028):** Added `cm1_magic_bias` to RDNA4
  `l_warptile_mmqid_cm1_int`, guarded `SIGMOID -> SCALE -> DSV4_HC_POST` in `ggml_vk_is_mm_unary_at` + `start_cover`,
  raised `bias_mask_pattern` hoist `max_extra` from 8 to 64 so `BIAS_MASK` keeps fusing all 48 layers of Inkling 2 Mini
  after `#33726` moved `bias` expansion before the KV stores, and kept `vk-argmax` `ties` alongside upstream `neg_inf`.

**Verification & acceptance (`182f1aa79` base vs `9bdd3bab1` final):**
- **`14600KF + RTX 4070 Ti` (`moe-check.sh`):** `ctest -L moe` **89/89** (1 skipped), `test-backend-ops`
  **26,538/26,538**, `ops-no-fp16`, `cpu-fusions`, `predictor-files` (7/7), `predictor-tools`, `py-compile`, `py-types`,
  `tuner-mock`, `tuner-server`, `canary-mode`, `docs` all **PASS**; `ctest -LE moe` 76/78 (only known non-fork
  `test-quant-type-selection` and `test-conversion-fp8`). Updated `moe-check.sh` `ops-sparse` to ignore Vulkan-unsupported
  `type_K=f8_e4m3`.
- **`1920X + R9700`, `1920X + RX 480`, `1920X + RX Vega 56` (`test-backend-ops` & `test-vulkan-norm-order`):**
  **26,607/26,607** ops pass on all three cards (plus `1,518/1,518` `MUL_MAT_ID` re-verified on R9700 after the
  `cm1_magic_bias` fix); `test-vulkan-norm-order` **0/32 differ** on all three cards; `groups` and `splits` (99 splits,
  49 CPU) identical.
- **Logit drift (2,048 pos Q4/Q6 on R9700; 1,024 pos IQ4_XS on RX 480 + RX Vega 56):** All rounds (`1, 3, 8, 64, 1024,
  2048, 1`) within 1× base-vs-base rounding noise (`Q4` mean KL `0.043` vs `0.043`, `Q6` `0.044` vs `0.045`, `RX` `0.038`
  vs `0.042`). Upstream kernel rounding-order changes (`#31022`, `#33267`, `#33170`, `#33937`) shift strict 0.001 canary
  logits vs the 2026-12-03 recording; all four canary setups pass `fit`, `hit_rate`, `release`, read-back `checks`
  (0 bad experts), and timings.
- **Speed parity (interleaved `base` / `final`):**
  - `1920X + R9700` Flash-Next Q4 `fill20k`: `641.7 / 636.0 → 642.9 / 656.8 t/s` (**+1.7%**), `after` step `60.2 → 59.4 ms`.
  - `1920X + R9700` Flash-Next Q6 `fill20k`: `568.0 / 564.2 → 579.5 / 573.5 t/s` (**+1.8%**), `step ms` flat.
  - `1920X + RX 480 + RX Vega 56` Flash-Next IQ4_XS: prompts `92.9 / 93.7 → 95.1 / 96.2 t/s` (**+2.5%**), decode step
    `81.82 → 81.70 ms`; canary `step1_ms` **−14.6%**, `after_step1_ms` **−16.2%**.
  - `1920X + R9700x2` GLM-5.3-Flash UD-Q3_K_XL: `q2k` prompt `142.3 → 142.7 t/s` (**+0.3%**), canary `step1_ms` **−1.8%**.
  - Inkling 2 Mini (`BIAS_MASK` 48/48 layers fused): R9700 Q4 `pp512` `2106 → 2099 t/s`, Q8_0 `2321 → 2316 t/s`; RX 480
    Q8_0 hot-spare `66.79 / 66.85 → 66.85 ms/tok` (bit-identical hash `8a2fa908`).

## 2026-12-04: Draft Kit v2 cumulative-survival exit

`polaris` `2a34d9fa7` → `759c7f146` (`draftkit-v2` `ded45394a`, plus this docs commit). Upgrades DSpark's learned exit
in `common/{common.h,arg.cpp,speculative.cpp}` to cumulative-survival stopping while preserving 100% backward
compatibility with `v1` 33-feature exit models:

- **Cumulative survival (`v2`):** Auto-detects `v1` (`33` features, conditional threshold default `0.50`) vs `v2`
  (`35` greedy / `42` sampled features, default survival threshold `0.38` unless overridden). `v2` predicts conditional
  acceptance at every position including `j = 0` and accumulates `S_j = prod_{i=0..j} p_i`, cutting wasted `pos >= 2`
  drafts whenever token 1 is unlikely to land.
- **Drawn-token features for sampled drafts (`42` features):** Extracts the drawn token's exact draft probability
  `q_drawn`, `q_drawn / p0`, `log(q_drawn)`, `rank_drawn`, and prefix `q_drawn` summaries directly from `h_nextn` in
  `read_block` (accounting for `76.8%` of split gain on `inkling2-exit-sampled-v2.txt`).
- **Survival-weighted sampled training (`oracle6`, 746 requests / 73,047 steps / 511,329 rows):** Weights position `j` by
  `W_j = prod_{i<j} a_i` (`a_i = min(1, p_i / q_i)`), removing post-rejection prefix pollution. 5-fold OOF soft log loss
  drops from `0.544` (`exit-sampled-v1`) to **`0.4878`** (`j >= 1`) / `0.4960` (`j = 0`), calibrated within
  `0.001–0.003` across all positions.
- **Optional token-1 drop (`--spec-draft-exit-first-threshold[-sampled] P`, default `0.0`):** Drops the whole draft
  (`L = 0`) when `S_0 < P`. Kept off by default so `L >= 1` (`th = 0.38`) is a zero-regression win across all cards;
  available as an opt-in knob for steeper verify curves (e.g. `14600KF + RTX 4070 Ti` at `temp = 0`).
- **O(1) fence scan:** Replaces the per-step `O(L)` `text.find("```")` rescan in `hist_update` with incremental
  `fence_count` / `fence_scan` tracking.

**Verification & live measurements (`v2` vs `v1` baseline, C++ `lgbm_tiny` parity `max err <= 5.0e-10` on 2,000 rows each):**
- **Backward compatibility:** `exit-v1` matched prior `polaris` **35/35** on both answer hashes and draft counts at
  `temp = 0` (`86.07` vs `86.16 tok/s`).
- **`1920X + R9700` (UD-Q4_K_XL whole, `cap 4, L>=1, th=0.38`):**
  - `temp = 0`, 35 prompts: `86.16 →` **`87.61 tok/s` (+1.68%; +1.66% on 29/35 identical hashes)**, `ms/step`
    `25.47 → 24.64`, `dr/step` `1.97 → 1.75`, draft acc `60.8% → 66.2%`.
  - `temp = 0`, everyday (`review` / `notes`, same hashes): `87.21 →` **`88.04`** (**+0.95%**, `ms/step −2.7%`) /
    `92.00 →` **`93.66 tok/s`** (**+1.80%**, `ms/step −3.5%`).
  - `temp = 1.0`, 35 prompts (4 interleaved rounds across both R9700s): `79.05 → 79.88` (**+1.06%**) and
    `79.74 → 80.80` (**+1.32%**), winning **4/4 rounds**.
  - `temp = 1.0`, everyday (10 passes/arm): `review` `79.39 →` **`82.16 tok/s`** (**+3.48% med / +4.68% mean**, acc
    `64.5% → 68.4%`), `notes` `81.69 →` **`85.12 tok/s`** (**+4.20% med / +4.12% mean**, acc `67.6% → 70.8%`).
- **`14600KF + RTX 4070 Ti` (8000 MiB hot spare, predictor v5, minimal desktop):**
  - `temp = 0`, everyday (`cap 5, L>=0, f=0.40`): `review` `53.27 →` **`54.45`** (**+2.20%**), `notes` `53.73 →`
    **`55.31`** (**+2.93%**), `code` `53.96 →` **`54.53 tok/s`** (**+1.06%**); `ms/step −4.2% to −5.2%`
    (`cap 4 L>=1` cut `ms/step` `−2.1% to −6.4%`).
  - `temp = 1.0`, everyday (10 passes/arm, `cap 4, L>=1, th=0.42`): `review` `46.73 →` **`48.32 tok/s`** (**+3.39% med**,
    acc `64.8% → 69.5%`), `notes` `50.94 →` **`52.50 mean`** (**+3.06% mean**, acc `68.4% → 75.0%`).
- **`1920X + RX 480` (8 GB Polaris, 5000 MiB hot spare, predictor v5, quiet CPU):**
  - `temp = 0`, everyday (4 passes/arm, `cap 4, th=0.38`): `notes` `21.87 →` **`22.27`** (`L>=1`, **+1.81%**, `ms/step −2.5%`) /
    **`22.30`** (`L>=0 f=0.34`, **+1.99%**, `ms/step −3.0%`); `review` (different temp-0 hash) `ms/step`
    `157.05 →` **`141.55 ms`** (**−9.9%**).
  - `temp = 1.0`, everyday (6 passes/arm, 746-req `exit-sampled-v2`, `cap 4, L>=1, th=0.38`): `review` `19.91 →`
    **`20.54 tok/s`** (**+3.16% med**, acc `80.0% → 82.5%`), `notes` `19.18 →` **`19.75 tok/s`** (**+3.00% med /
    +3.3% mean**, acc `75.1% → 78.4%`).
- **Tried and not kept:** Lossless draft temperature scaling (`tau != 1.0`) and candidate tail truncation
  (`n_cand = 16/32/128` vs `64`) at `temp = 1.0` on `1920X + R9700`: flattening (`tau > 1.0`) lost `−1.5% to −6.8%`,
  sharpening (`0.75–0.90`) was flat to `−0.8%` live, and `n_cand = 16/32` lost `−3.2%`.

## 2026-12-03: MoE expert predictor version 2 architecture

`polaris` `84feccdb5` → `f1edc6812` (plus this docs commit). Adds `moe_predictor.version 2` support in
`src/llama-moe-predictor.cpp` (100% backward compatible with `version 1` files, zero changes to `llama-moe-cache.cpp`
or the `predict()` API), updates `tools/moe-predictor/{train.py,train_pre.py,export_predictor.py,export_start.py,random_predictor.py,selftest.py}`,
adds the `predictor-v2` test scenario in `tests/test-moe-cache.cpp`, and optimizes the `predict()` host loop with
zero-skipping and contiguous overlap buffers (`−29–35%` prediction latency on `1920X` CPU).

Version 2 architecture additions (validated via single-feature and combined ablations across all three models):
- **Dual count-map basis (`["logp", "sqrtp"]`):** separates smooth frequency from sharp presence/absence (`n_chan = 2 * n_maps`).
- **Count-map summary stats (`map_stats`, `overlap_pairs`):** per-map log token mass, nonempty indicator, normalized
  entropy, and pairwise Bhattacharyya overlaps (`sum_e sqrt(p_a * p_b)`).
- **Cross-expert routing encoder (`route.weight [n_layer * n_expert, 64]`):** projects exact unit-sphere
  `sqrt(p_raw) / sqrt(n_layer)` (zero when empty) of `[live64, turn, prev_answer, answer8]` (main) or
  `[live64, context, prev_answer]` (start) into the MLP, breaking v1's diagonal per-expert barrier.
- **Input-conditioned dynamic map gating (`head.H.dw.{weight,bias}`) + wider regularized MLP (`F=768`, `dropout=0.1`):**
  adds `dw(z)` to static bucket weights `w[b]`.

**Verification & live measurements (all 6 models checked at 100.00% top-K CPU+Vulkan parity, `8.9e-8`–`3.0e-7` max diff):**
- **Tests:** `ctest -L moe` **89/89** (including `predictor-v2` on `qwen4exp`, `glm5-next`, `inkling2_loop`),
  `selftest.py --loop --check` & `--check` **8/8** (`v2` + `v1`), `ty check` and `check-docs.py` **0** errors.
- **Qwen3.8-Flash-Next (`1920X + R9700`, 20900 MiB, MTP 3 drafts, `gain=8`, 2 interleaved passes):**
  - `UD-Q4_K_XL`: `nopred` `41.58` → `v3` `44.98` → **`v4` (`v2`) `46.53 tok/s`** (**+3.4%** vs `v3`, **+11.9%** vs
    `nopred`; `long` `45.12 → 47.45 tok/s` +5.2%, `after-pp` `59.87 → 59.10 ms/step`, hits `78.80% → 79.12%`).
  - `UD-Q6_K_XL`: `nopred` `32.73` → `v3` `35.50` → **`v4` (`v2`) `36.06 tok/s`** (**+1.6%** vs `v3`, **+10.2%** vs
    `nopred`; `long` `76.76 → 75.79 ms/step`).
- **GLM-5.3-Flash (`1920X + R9700x2`, `UD-Q3_K_XL`, 19900 MiB, MTP 2 drafts, 7 full prompts, 2 interleaved passes):**
  - `nopred` `45.22%` / `187.4 ms/step` / `12.20 tok/s` → `v1` `48.40%` / `179.2 ms/step` / `12.99 tok/s` →
    **`v2` `49.78%` (+1.38 pts) / `175.2 ms/step` (−2.2%) / `13.12 tok/s` / `12,770` swaps (−7.3%)**.
- **Inkling 2 Mini (`v7`, `v2`, single horizon `H=128`):**
  - `14600KF + RTX 4070 Ti` (8000 MiB, Draft Kit, `gain=8`, interleaved): `requests.py` `92.33%` (`v5`) → **`93.45%`**
    (**+1.12 pts**, fewest swaps `27,707`, `code` prompt eval `+15.4%`); multi-turn `45.45 →` **`44.61 ms/step`**
    (**−1.85%**), `−32%` start swaps, `+22%` Turn-2 prompt eval.
  - `1920X + RX 480` (5000 MiB, 9-answer chat suite): `Q8_0` `cold/after-A/after-W/turn2` `63.76/63.42/63.37/63.13%`
    → **`64.87/64.99/64.85/63.80%`** (**+0.67–1.57 pts**, `14.12 → 14.22 tok/s`); `Q4_K_M` `74.31/74.27/74.45/76.35%`
    → **`75.36/75.46/75.65/77.54%`** (**+1.05–1.20 pts**).

## 2026-12-03: upstream merge 7 (to 51b2562cd)

`polaris` 5a8878a90 → 6913807f3 (plus this docs commit). Upstream's 107 commits from `8e23278c7` to `51b2562cd`
in 14 stages A–N, merges never rebases, across all nine branches in dependency order:
`master` `51b2562cd`, `vk-sparse-attn` `153b9acc0`, `vk-rdna4` `375f8011f`, `vk-argmax` `8beb69990`,
`cpu-zen-pdep` `a1048b300`, `moe-hot-spare` `512a44584`, `moe-predictor` `bb4172a4a`, `moe-tuning` `f18364205`,
`polaris` `6913807f3`.

Kept, adopted, or adapted at conflicts and logic boundaries:
- **FA bias API cleanup (#33178):** adapted `LLAMA_ATTN_BIAS_DENSE_MIB`, `LLAMA_ATTN_BIAS_DENSE_SMALL_MIB`, and
  `GGML_VK_DISABLE_FA_INDEXED_BIAS` to `ggml_flash_attn_ext_set_bias` / `ggml_flash_attn_ext_bias_is_indexed`; kept
  `attn_mask.rows` (`kv_rows`), `kq_mask_f32` small-batch caching, `rel_bias_padded`, and the fork's extra indexed-bias
  ops tests; updated `prefill_state.multi_head_mask` for the `has_bias` → `bias_indexed` rename.
- **Vulkan `ADD_ID` past 65,535 tokens (#33232):** adopted upstream's shader loop on `vk-sparse-attn` and dropped the
  fork's z-dispatch workaround (`4d8aaf706`), cleaning up an auto-merged duplicate `ne2` push-constant field.
- **Vulkan FP8 & scaled matmul (#29791, #33431):** relocated the fork's `MAT_VEC_FUSION_FLAGS_POST_*` flags from
  `0x10..0x80` to `0x100..0x800` in both `ggml-vulkan-types.h` and `mul_mat_vec_iface.glsl` to avoid colliding with
  upstream `WEIGHT_SCALE*`; guarded `ggml_vk_can_fuse_mm_post` off on scaled matmuls; kept Merge 6's flat-gathered
  graph-level scales for MoE `MUL_MAT_ID` while dense `MUL_MAT` uses native Vulkan scaled support.
- **Decision model API (#33305):** updated `llama_context::output_embd_spans()` and both embedding extraction blocks to
  read `sched_active()` instead of `sched.get()` for `LLAMA_GRAPH_CACHE` safety.
- **Vulkan `topk_moe` bias (#32957):** adopted upstream's generalized `ggml_vk_topk_moe_norm_pattern` and `norm_bias`,
  dropping the fork's duplicate `topk_moe_sigmoid_norm_bias_eps` while keeping trailing scale fusion
  (`ctx->fused_topk_moe_scale`); removed an auto-merged duplicate `norm_bias` field and updated `ggml_vk_is_mm_unary_at`
  and `start_cover` for both `<GGML_OP_CLAMP>` and `<GGML_OP_SCALE>`.
- **`qwen4exp` PLE conv (#33380):** kept upstream's `IM2COL + MUL_MAT` simplification (25 fewer graph nodes). Because
  switching layer-1 PLE conv from 4× `MUL+ADD` to `MUL_MAT` changes floating-point reduction order (1 float32 ULP on
  Polaris, FP16 shared-memory staging on RDNA4 for `n_tok >= 3`), it shifts exact-bitmatch canary trajectories on
  Flash-Next while full 2048-position logit drift matches base-vs-base noise; Flash-Next canary references (`q4`, `q6`,
  `rx`) are re-recorded at this landing.

**Verification:**
- **14600KF + RTX 4070 Ti** (Vulkan, minimal desktop): `moe-check` passes all fork checks (**86/86** `ctest -L moe`,
  `ops-no-fp16`, `ops-sparse`, `cpu-fusions`, `predictor-files`, `predictor-tools`, `py-compile`, `py-types`,
  `tuner-mock`, `tuner-server`, `canary-mode`, `docs`; `ops-all` 25,735/25,735 with 5/5 repeat on `SET_ROWS(q2_0)`;
  only upstream's two known failures in `upstream`). Head-to-head A/B: Inkling 2 Mini bit-identical default (`19f23f20`)
  and indexed bias (`6cb8c824`), exact `TOPK_MOE` (`816 vs 816`) and `MUL_MAT_SCALE_UNARY` (`218 vs 218`) dispatch
  counts, NVFP4 perplexity clean (`21.8080 +/- 1.53840`), and DSpark Draft Kit temp-0 (`review` `54.01` vs `52.35 tok/s`,
  exact `175/214` draft accepts; `notes` `54.15` vs `55.34 tok/s`).
- **1920X + R9700 & 1920X + RX480x2** (full acceptance, `5a8878a90` vs `6913807f3`):
  - Full `test-backend-ops`: R9700 **25,764/25,764**, RX 480 **25,764/25,764**; `test-vulkan-norm-order` **0/32**
    differ on R9700 and both RX 480s; bank `groups` and RX480x2 `splits` (`99 splits, 49 on CPU`) exact match.
  - Full logits: Q4 2048-pos mean KL `0.0407` vs `0.0404` base-vs-base (`bs=2048`: `0.0701` vs `0.0746`); Q6 `0.0400`
    vs `0.0387` (`bs=2048`: `0.0682` vs `0.0659`); RX480x2 1024-pos `0.0379` vs `0.0417` (`bs=1024`: `0.0416` vs
    `0.0429`).
  - R9700 tuned rungs (`base / final / base2`): Q4 prompts `442.9 / 443.6 / 445.0 tok/s`, gen `44.13 / 44.99 / 45.42`,
    step `62.85 / 62.44 / 62.12 ms`; Q6 prompts `373.0 / 369.3 / 359.6`, gen `37.33 / 37.53 / 36.48`, step
    `76.78 / 76.38 / 77.15 ms`. GLM-5.3-Flash 4/4 interleaved passes green; canary `glm` `0` flips (`max_diff 0.000000`).
  - Inkling 2 Mini: R9700 UD-Q4_K_XL `2097 → 2127 pp`, `64.65 → 64.80 tg`; Q8_0 `2304 → 2311 pp`, `59.92 → 60.09 tg`;
    RX 480 bit-identical text hash `8a2fa908` (`14.98 vs 14.93 tok/s`).
  - R9700 `q4_K` `n=1..8` pinned to `COMPUTE`: `m=14336, n=8, k=4096` `58.68` vs `59.26 us` (`+1.0%`), `m=6144, n=8`
    `30.68` vs `29.71 us` (`-3.2%`).

## 2026-12-02: MoE expert predictor runtime and training pipeline fixes

`polaris` 38fac8f67 → `pred-runtime-fix` (90192c620, merged `bfdabe37c`) + `pred-pipeline-fix` (7dd6dc0ed, merged `4f2daf240`) + empirically calibrated defaults.
- **Runtime fixes (`llama-moe-cache`, `llama-context`, `llama-graph`, `llama-completion`, `llama-moe-predictor-check`):**
  - Speculative decoding rollback (`R1`): rollback-safe `pending_gen` state prevents rejected DSpark/MTP draft tokens from corrupting `live64`/`ctx512`/`answer*` maps, cadence, and `pred_gen_tok`.
  - Prompt tail & SWA-safe prefix-cache reset (`R2`/`R4`): handles prompt tails of any length without leaking into answer maps, skips 1-token server warmup starts, and resets predictor state on new conversations sharing a cached system prefix without falsely resetting SWA Turn-2 checkpoint restores.
  - Per-layer decay & released-prompt restore (`R3`/`R6`): decays `live64`/`ctx512`/`answer*` per layer (matching `prep.py` on looped models) and runs an immediate prediction on released-prompt restore so the cache reloads the new answer's set rather than stale prior experts.
  - Configurable horizon blending (`T1`, `LLAMA_MOE_PREDICTOR_HORIZON`), `llama-completion` multi-turn boundary notification (`R5`), and dynamic `min(n_expert/2, 164)` parity checking in `llama-moe-predictor-check` (`M1`).
- **Training & export pipeline (`tools/moe-trace`, `tools/moe-predictor`):**
  - `moe-trace` records `conv_starts` for packed multi-conversation files and `prep.py` resets `live64`/`ctx512`/`context`/`prev_answer`/`hid_pre` at conversation boundaries (`D2`); `common.py` adds deterministic hash-stratified splitting (`D1`) and `MOE_PRED_EXCLUDE`.
  - `train.py` / `train_pre.py` align probes to exact live lag-1 hidden states (`t = hpos + 1`, `T3`), zero-mask dead `w[answer*, :, 0]` weights, support single-horizon v1 `.moepred` export (`T1`), `map_location="cpu"` loading, and opt-in `--horizon-mask` / `--answer-weight` / `--val-frac` / `--target-decay`. Three-model ablations (Qwen3.8-Flash-Next, Inkling 2 Mini, GLM-5.3-Flash) showed unmasked horizons and uniform sample weighting beat masking/`inv_sqrt` on replay 3-for-3, so those remain the defaults.
- **Measurements (Inkling 2 Mini single-horizon `128` retrain vs published `v5`):**
  - **14600KF + RTX 4070 Ti** (minimal desktop, UD-Q4_K_XL + DSpark Draft Kit, `8000 MiB` hot spare, temperature 0): on `requests.py` (`review` / `notes` / `code`, 4 measured passes/arm), `53.48 / 57.33 / 53.50` (`v5`, 92.73% hits) → **`53.62 / 60.81 / 56.93 tok/s`** (**93.10% hits**, fewer swaps); on multi-turn + prefix-reset (`ti_pred_ab`), `49.77` (no pred) / `51.61` (`v5`) → **`53.82 tok/s`** (+8.1% / +4.3%, `14.04 ms/evtok`). At `3500 MiB` (`6500 MiB` desktop-safe), live hits moved `71.14% → 72.38%` (+1.24 pts).
  - **1920X + RX 480** (`5000 MiB` hot spare, 9-answer chat sequence, 256 tok/req): `Q8_0` `14.01` (spare) / `14.72` (`v5`) → **`14.75 tok/s`** (`after A/W` `+0.30–0.41 pts`); `Q4_K_M` `16.99` / `17.44` → **`17.46 tok/s`** (`cold/after A/W` `+0.15–0.43 pts`, −4% swaps).
  - Offline replay (`inkling2-all`, 718 traces): `c25/p` `69.7/70.1/70.1% → 70.3/70.9/71.0%`; `c43/p` `83.9/84.3/84.4% → 84.3/84.9/85.1%`.
- **Checks:** 86/86 `ctest -L moe` (including `predictor-horizon`, `predictor-edges`, `predictor-mtp` across `qwen4exp`, `glm5-next`, `inkling2_loop`), `moe-check --quick` on the RTX 4070 Ti, `ty check`, `check-docs.py`, and `selftest.py --loop --check` all pass.

## 2026-12-01: a split's host inputs queued on NVIDIA

`polaris` 943f1de7d → the merge of `moe-tuning` with `vk-async-input-mt` 611481e05 merged into it.
- **Vulkan opts into the scheduler's `fast_async_host_input` on NVIDIA:** a split's host inputs are queued and
  synchronized once instead of one blocking copy each; the staging buffer holds one pending write at a time (a second
  synchronizes first). `GGML_VK_FAST_ASYNC_INPUT=1` / `0` forces it on / off on every device.
- **RTX 4070 Ti** (14600KF, minimal desktop), Inkling 2 Mini UD-Q4_K_XL with the DSpark kit, on against off, the same
  answers at temperature 0: review 53.34 → 54.99 tok/s, notes 60.79 → 63.16; at temperature 1.0 (ten passes) 49.88 →
  50.98 and 53.12 → 54.16; prompts +2.5–3%. The injection 1.61 → 0.48 ms a step, the draft 2.25 → 1.96. Without the
  drafter flat. The default (nothing set) took the fast path in the gated build: +1.8 / +3.5%.
- **Not on AMD:** on the 1920X + R9700 the same change made every verify step slower (Inkling 2 Mini +5.0–5.8% with
  or without the graphics queue, Flash-Next with MTP +7–9%; the draft 1.88 → 2.67 ms, the injection 0.45 → 0.79), and
  an RX 480's hot spare +2%; the canary failed q4, q6 and rx on step time. Gated, the canary passes with the AMD step
  times on their references (q4 34.27 ms against 34.52, q6 41.44 against 41.59, rx 65.08 against 64.78).
- **Checks:** moe-check on the 4070 Ti before the gate (all pass but upstream's two known failures; NVIDIA's path is
  unchanged by the gate); the landed code is the tested tree's.

## 2026-11-30: the release wait's settle rule made opt-in

`polaris` ddd24dc8f → the merge of `moe-tuning` with `moe-hot-spare` 4f723bc2a merged up.
- **`LLAMA_MOE_FREE_SETTLE_MS` is off by default** (landed earlier the same day at 20 ms, below). On the 1920X +
  R9700 with Flash-Next UD-Q6_K_XL's 20900 MiB hot spare, the free memory pauses for 20 ms before the released cache
  is all back, and the compute buffer came on top of it: the lab canary's released 16384-token prompt took 184 s
  against the recorded 64 s (three runs alike), and in another run the card was lost. With the rule off the canary
  passed (63.7 s, the restore 2.08 s against 2.09). Q4, GLM-5.3-Flash and the RX480x2 setup had passed with it.
- **For small cards:** the 2 GB RX 460, where the free memory a released 640 MiB cache leaves settles at ~87% of it,
  sets `LLAMA_MOE_FREE_SETTLE_MS=20` (each released prompt about 2 s faster).

## 2026-11-30: the attention bias's dense cap by batch size

`polaris` 20d589c18 → the merge of `moe-tuning` with `vk-fa-bias` 9849dc440 merged into it.
- **Inkling 2 Mini's per-head bias mask** stays dense up to 1 GiB for batches of up to 16 tokens (answers and draft
  checks, `LLAMA_ATTN_BIAS_DENSE_SMALL_MIB`) and up to 64 MiB for larger ones (prompts, `LLAMA_ATTN_BIAS_DENSE_MIB`,
  was 1 GiB for every batch); `LLAMA_ATTN_BIAS_DENSE_MIB=0` still takes the indexed bias for every batch. This is the
  rule the entry below held the plain 64 MiB default for.
- **Prompts**, against the old cap, UD-Q4_K_XL: on the 1920X + R9700 `-ub 2048` at 2k / 4k of context 2,368 / 2,342 → 2,470 /
  2,418 tok/s, `-ub 512` at 16k 1,452 → 1,547, the 32k preset's everyday prompts 2,029 / 2,009 → 2,085 / 2,055 tok/s;
  on an RX 480 with the experts in system memory, `-ub 1024` at 2k / 4k 105.9 / 103.7 → 108.6 / 114.7, at 8k 57.7 →
  62.2 (the earlier test). A prompt's first batch, at depth 0, is 1–3% slower (2,739 → 2,723; 2,141 → 2,119; 109.6 →
  106.6). A 250k prompt of the 256k preset 874 → 880 tok/s.
- **Answers** take the same time a verify step, or a little less: the 32k preset's everyday requests 28.6 / 29.5 →
  27.6 / 28.7 ms (review's text changed with the prompt's rounding, and its drafts were accepted less often: 96.3 →
  88.2 tok/s), the 256k preset after the 250k prompt 62.3 → 60.5 ms at temperature 0. The plain 64 MiB cap took 64.5
  ms there.
- **Checks:** the landed code is the measured branch's (bias-small-dense b51343e3e), built and run on the 1920X +
  R9700 and an RX 480.

## 2026-11-30: two pieces of the 2600X + RX 460 branch

`polaris` adea74ca2 → the merge of `moe-tuning` (with `moe-hot-spare` and `moe-predictor` merged up). From the work on
Inkling 2 Mini GSQ-RCO on a 2600X + RX 460 2 GB, the parts that are not specific to that machine, each on the feature
branch that owns its code:
- **The hot spare's release wait settles** (`moe-hot-spare`). After a release the cache waited for 90% of its memory
  to show as free, up to 2 s. On the RX 460 (RADV) the free memory a released 640 MiB cache leaves settles at about
  87%, so every released prompt waited the full 2 s. The wait now also ends once the free memory has held for 20 ms
  (`LLAMA_MOE_FREE_SETTLE_MS`, -1 off); the restore keeps its full target. On the 2600X + RX 460, 48-token released
  prompts 8.6 → 7.2 s and 512-token ones 15.3 → 13.4 s, with no more memory in GTT. `LLAMA_MOE_FREE_TRACE=1` logs the
  free memory while a release or restore waits. On the RX 480s (8 GB) no batch released in the tests (the fit keeps
  the cache), so the rule changes nothing there.
- **`GGML_CPU_OP_STATS` sees an output head on the CPU** (`moe-tuning`): graphs without a MUL_MAT_ID get a group of
  their own, a MUL_MAT counts its weights' bytes, and `GGML_CPU_OP_STATS_SKIP=N` leaves out the first N graphs.
- **Not landed:**
  - `vk-mmvq-iq`, int8 mat-vecs for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ4_NL. They are correct on the R9700 (114 +
    305 op tests). But a dense one-token mat-vec there is 1.7x slower than the float path, and Inkling GSQ-RCO
    generates 72.4 tok/s against 76.3. On GCN4 the driver emulates the int8 dot, and the float path stays 2x faster
    there too.
  - A 64 MiB default for `LLAMA_ATTN_BIAS_DENSE_MIB` (was 1 GiB): 1024-token prompts at 8k came 6.4% faster on the
    R9700 (2,069 → 2,201 tok/s) and 7.8% faster on an RX 480 (57.7 → 62.2), the same at 16k and 32k, and single
    tokens within 1%. But it would also move a 3-5 token draft check at 250k cells to the indexed bias, where the
    guide measured answers at 24 tok/s against 33. So it waits for a rule that keeps small batches dense. The 2 GB
    card runs with 0: the per-head mask grew its compute buffer past the card from a ~6k context.
- **Checks:** the code is that of the test build measured above on the 1920X + R9700 and an RX 480, without
  `vk-mmvq-iq` and the bias default; the cache tests (`ctest -L moe`) on the 14600KF with lavapipe as
  the Vulkan device: 69 of 78 pass; the other 9 (offload-fast, kit, predictor-start: lavapipe makes no offload
  copies and fails a background upload) fail the same way with the old wait (`LLAMA_MOE_FREE_SETTLE_MS=-1`); the
  CPU fusion check passes. No GPU run on the RTX 4070 Ti for this landing.

## 2026-11-29: sampled drafts and their exit for Inkling 2 Mini's drafter

`polaris` 6bde198c5 → the merge of `spec-prob-exit` (c3369e53c, a branch of `polaris` 6bde198c5).
- **Sampled drafts by default.** At a temperature above 0, DSpark samples its drafts and the target verifies them by
  rejection sampling, the default with `-bs` and a stop for sampled drafts (`--spec-draft-exit-model-sampled` or
  `--spec-draft-p-min` above 0), else greedy; `--spec-draft-sampling` decides when given, and the server's log names
  the mode. On the 1920X + R9700, the deployed preset at temperature 1.0 (the everyday requests, medians of ten passes):
  review 73.8 → 79.7 tok/s (+8.0%), notes 80.9 → 82.9 (+2.6%); the 14600KF + RTX 4070 Ti +8.3% / −1.3% with the 0.8
  stop; without a stop −5.2% / −2.2% (every draft runs to n-max), hence the rule.
- **The exit for sampled drafts.** The learned exit now also runs on sampled drafts (the draw rows carry the
  candidates' logits), with its own model (`--spec-draft-exit-model-sampled FILE`, `--spec-draft-exit-threshold-sampled
  P`): `inkling2-exit-sampled-v1`, trained on 72,088 steps of sampled drafts with soft labels min(1, p / q). Without
  that model sampled drafts keep the p-min stop (the greedy exit lost to it there: −0.3% / −1.2% / −2.6%). With it,
  against the 0.8 stop on the R9700: the 35 prompts +0.7%, the everyday requests +1.2% / +3.4%. The C++ evaluator
  matches LightGBM to 5e-10 on 7,603 live decisions.
- **Off by default, measured and not kept:** `--spec-draft-extend K` (a second pass of a confident draft's block: −0.1
  to −3.8% at 4 + 2 and 3 + 3) and `--spec-draft-gate PREFIX` (skip the drafter when the target's state says the first
  token will fail: −4.7% / −3.9% on the 35 prompts at temperature 0, a drafted-nothing step still costs 17.6 ms). The chained pass needed the drafter's per-sequence outputs, the draft memory and
  the target's recurrent snapshots (`n_rs_seq`) to count the extension.
- **Checks:** at temperature 0 the branch's answers equal polaris's (the everyday requests' hashes, R9700 and RTX 4070
  Ti); `moe-check.sh --quick` on the RTX 4070 Ti: 14/14.
- **IQ1 on Zen 1, a second CPU:** the 2026-11-29 fix below measured on the Threadripper 1920X too (Zen 1, `-march=native`
  defines `__znver1__`): a 4096 × 14336 mat-mul at one token, IQ1_S 9.74 → 0.64 ms and IQ1_M 13.9 → 0.90 ms (15x),
  IQ2_XXS 0.52 ms either way; the same on upstream master with only the two `#if` lines changed, proposed upstream as
  such (branch `up-pr/zen-pdep`).

## 2026-11-29: the prefetch counts a released batch's picks; the guide's night results

`polaris` 797a837ce → the merges of `pf-picks` (f3ceff579) and `docs-1129` (9923276a4), both branches of `polaris`
a03733d85.
- **`LLAMA_OFFLOAD_PREFETCH` no longer forgets a released batch's routing.** The prefetch left the hot spare's record
  op out of every batch (its read on the CPU waits for the GPU at each layer), so the cache's restore after a released
  prompt knew nothing of that prompt. The picks now stay graph outputs (`t_moe_picks`) and the host counts them with
  the record op's own code after the compute; `LLAMA_OFFLOAD_PREFETCH_NO_PICKS=1` gives the old behaviour. On the
  1920X + R9700, Flash-Next with the prefetch, answers after a 21k-token prompt: 4,268 → 3,462 swaps (3,512 without the
  prefetch), 16.1 → 13.3 MiB uploaded a token, and the long answers bit-identical to the run without the prefetch. The
  prefetch's prompts keep their gain (685 → 930 tok/s on the 21k prompt). Still open: a verify step after a released
  prompt stays ~5–8% slower with the prefetch, in the small input copies onto the GPU (5.3 → 9.2 ms a graph;
  `GGML_VK_ASYNC_TRANSFER_MIN=0` recovers a third), and the prefetch's fit loses 138.9 MiB. `moe-check.sh --quick` on
  the RTX 4070 Ti: 14/14.
- **docs/inkling2-mini.md:** `-bs` no longer slows prompts, probabilistic verification at temperature > 0, the RX 480's
  released prompts (the recipe, kept vs released, the cache size: 5,000 MiB stays, 5,250 fills the card), and the night's
  measured negatives (longer drafts, the learned cap, extending a full draft, the target's confidence, dropping the first
  drafted token) under Tried and not kept.

## 2026-11-29: IQ1 on Zen 1 and Zen 2

`polaris` a03733d85 → the merge of `cpu-zen-pdep` (3afee4a29, a branch of its own on upstream 8e23278c7). The AVX2
IQ1_S and IQ1_M dot products used pdep whenever `__BMI2__` was defined; Zen 1 and Zen 2 run it in microcode, so a
native build there skips it now (`__znver1__` / `__znver2__`). Measured on the 2600X + RX 460 2 GB with Inkling 2 Mini
GSQ-RCO Q2_K_XL (ISTA-DASLab's 3-bit file: 17 of 48 gate/up tensors IQ1, experts on the CPU):
- 8 experts of 2304 × 2304 at one token: IQ1_S 11.5 → 0.81 ms, IQ1_M 16.4 → 1.15 ms (IQ2_XXS 0.67 ms).
- A one-token step 256 → 131 ms; with a 900 MiB hot spare 168 → 102 ms. llama-server: 3.9 → 7.7 tokens/s, 9.9 with
  the hot spare (800 MiB: 9.6, with 100 MiB of the card free).
- test-backend-ops, the RX 460 against the CPU on IQ1_S / IQ1_M: MUL_MAT 98/98, MUL_MAT_ID 8/8, GET_ROWS 16/16.
  Other CPUs keep pdep (the 14600KF builds the same code as before).

## 2026-11-28: upstream merge 6 (to 8e23278c7) and the weekend's engine work

`polaris` 4d5a0e84c → the merge of `start-skip` on 928002879. Upstream's 180 commits from f4f6f2e7d to 8e23278c7
(master that day) in 17 stages A–Q, merges never rebases, each branch in the fork's order (log: lab-jobs
`fork/merges/`, ~/ClaudeCode/upstream-merge-6/plan.md). Kept or adapted at the collisions:
- **Inkling 2's graph:** the fork's mix() layout (its Vulkan fused mix reads it; upstream #32855 puts the scores first),
  upstream's clip via `ggml_l2_norm` (#32940) taken, and the Vulkan `CLIP_ROWS` fusion taught that form ([MUL,] L2_NORM,
  SCALE: without it Inkling generated 4.2% slower on the 1920X + R9700); upstream's Vulkan FA compact bias (#32898
  final) in place of the fork's early copy of it.
- **Quant scales (#28898):** upstream applies a weight's scale inside the mat-mul and gives its MoE cache per-slot scale
  banks; the fork keeps a MUL_MAT_ID's per-expert scale in the graph, gathered by expert id from one flat copy of the
  layer's selected experts, so the hot spare's slots need no banks (measured before the merge: an op-level scale gains
  nothing over it, the flat gather +1.8% on the R9700's 1-token step). `ggml_mul_mat_id` may build a scaled type without
  its scale, and the loader probes an expert tensor's placement without it (upstream's Vulkan takes no scaled op until
  its #29791, so the experts would have gone to the CPU). The MoD heads take the full matrix's scale
  (`build_lora_mm_rows`).
- **Recurrent states read in place (#30139):** Inkling's conv history reads the gathered copy (`build_rs` gathered):
  in place, the fused conv's output shared memory with its input and the allocator check cancelled `SSM_CONV_SPLIT`
  (Inkling's prompts -2.7% on the R9700).
- Smaller: the async host-input copies (#30685) folded into the fork's copy hook; the Vulkan ADD_ID dispatch puts the
  tokens past 65,535 in z (upstream's new 70,000-token test; its Vulkan ADD_ID has the same limit); `test-moe-cache`'s
  fixture lists per-expert scales and keeps K/V scales at 1 (upstream's loader makes a scale only where the file has
  one).

The weekend's branches, merged on top:
- **`bs-reserve`:** a request's sampler chain of the same kinds as the last one keeps the scheduler (with `-bs` every
  request re-reserved it: Inkling's prompts on the R9700 -bs 1,916 → 2,014 tok/s).
- **`spec-bs-fast`:** with backend sampling the host's candidates are filled only when read, and the rejection verify
  reads the backend's probabilities where they are (probabilistic drafting at temp 1.0 +3.9-7.6% on the R9700).
- **`pin-exps`:** experts in pinned host memory (`--load-mode none` with `-ot ...=CPU`) upload straight from where they
  are, the offload copies and the cache's own (the restore 547 → 269 ms on the RTX 4070 Ti).
- **`inject-swa`:** the drafter's injection writes only the full-attention layer for prompt rows no draft window reaches
  (exact; under 1% on the everyday prompts).
- **`start-skip`:** with `--moe-cache-resize` the start predictor skips a prompt whose later batches release the cache
  (`llama_set_prompt_end`, `LLAMA_MOE_PREDICTOR_START_ALWAYS=1` = before), and llama-server prepares each context
  checkpoint's buffer on a thread (`LLAMA_CKPT_PREFAULT`, `LLAMA_CKPT_TIMING`).

**Checks.** `moe-check` full on the RTX 4070 Ti: every fork check, ops 24,479 / 24,479; upstream's
test-quant-type-selection fails on upstream's own tree too, test-conversion-fp8 needs a newer torch than the lora env's.
The lab acceptance (perseus, final df17fa87c): logits within rounding, splits, groups, norm, rdna, ink, speed (Flash-Next
Q4 / Q6 step within ±1%), GLM; its ops reran on e70126235 (24,479 / 24,479 on the R9700 and an RX 480); the canary's
Flash-Next and RX480x2 references re-recorded after the merge. Inkling's perplexity on the 4070 Ti within rounding
(7.4312 vs 7.4454). Inkling whole on the R9700 (llama-bench, 3 passes): UD-Q4_K_XL pp512 2,107 vs 2,102-2,107, tg128
64.81 vs 64.45-64.50; Q8_0 2,322 vs 2,350-2,357, 59.96 vs 59.93-60.10.

**The RTX 4070 Ti's everyday requests** (Kallista's preset with the kit, minimal desktop): prompts review 713 → 747
tok/s, notes 649 → 686 with the file mapped, **910 and 825 with `--load-mode none`** (answers 52.5 → 53.8 and 54.3 →
56.0); docs/inkling2-mini.md has the table.

## 2026-11-27: Inkling 2 Mini's Draft Kit, the Ti's prompts, and four fixes

`polaris` 9408fc66d → 2d124df1a (the integration branch `integ-1127`), with no upstream commits. Merged:
- **`mod-fam`** (on `dspark-mod`): DSpark drafting over a dictionary (MoD): a fixed core, a ring of the prompt's and
  the answer's other tokens, and blocks of token families loaded as the answer needs them
  (`--spec-draft-dict`, `--spec-draft-dict-reserve`, `--spec-draft-dict-families`, `--spec-draft-dict-family-slots`),
  the drafter's chain and its sampler run over the dictionary's slots; the learned exit
  (`--spec-draft-exit-model`, `--spec-draft-exit-threshold`, a LightGBM model evaluated by `common/lgbm-tiny.h`); a
  learned cap (`--spec-draft-cap-model`, `--spec-draft-cap-delta`), off by default (it lost live); the drafter's
  reserve capped (a token graph without the Markov state reserved n_ubatch x 200k logits: 5.3 GB with the dictionary).
- **`ti-prefill`:** a released prompt's host experts go whole into a ring of device slots through the cache's fast
  copies, without the drain, the router's read-back or the CPU's record of the picks (`LLAMA_OFFLOAD_PREFETCH=1`,
  `LLAMA_OFFLOAD_PREFETCH_SLOTS`), from a new early copy hook in the scheduler
  (`ggml_backend_sched_set_copy_callback_early`); a looped model's later passes read their experts and NVFP4 scales
  through aliases of their own (`LLAMA_LOOP_EXPS_COPY=1`, `LLAMA_LOOP_EXPS_COPY_MIN`), which cuts Inkling 2 Mini's
  prompt buffer from 7.9 to 1.7 GB; `GGML_SCHED_TIMING_EACH=N` (diagnostic).
- **`samp-row-align`:** the backend sampler's logits rows padded to 64 floats (NVIDIA's binding alignment: the
  drafter's 200,058-wide rows crashed its TOP_K on the RTX 4070 Ti); `moe-check.sh` runs upstream's model tests on
  Qwen3-0.6B.
- **`moe-cache-unwind`:** the MoE cache is destroyed before the backends when a context fails to initialize (a failed
  compute buffer no longer segfaults in the hot spare's destructor).
- **`spec-reject-fast`:** speculative sampling's verify reads the target's candidates unsorted and keeps q dense (the
  accept test 23 ms → 0.04 ms a position; probabilistic drafting at break-even with greedy now).

**Checks.** The acceptance chain (polaris against `integ-1127` b718b5ad3, Windmill 01a219ff): every check passed
(builds, ops 23,527 / 23,527 on the R9700 and an RX 480, rdna, norm order, the hot spare's groups, Flash-Next Q4 / Q6
and RX480x2 logits within their own reruns, splits, the RX480x2, GLM's preset, Inkling, speed); the canary passed Q4,
Q6 and the RX480x2 and failed GLM only against its reference of 2026-11-18, which predates the norm order of
2026-11-23 (one other top token; its step within its own spread). The two later fixes (the aliases' scales, the
drafter's reserve) gave the same answers and drafts on 35 prompts at temperature 0 (b718b5ad3 against 2d124df1a).
`moe-check` on the RTX 4070 Ti: 15 / 15 (one bf16 DIV case at 1.01e-7 over its 1e-7 bound, then 10 / 10 clean on
both builds). Released-prompt perplexity on the 4070 Ti: the release, the aliases and the prefetch the same to the
last digit.

**The everyday requests** (a code review and release notes, temperature 0, answers in tok/s; no drafter / the shipped
drafter / with the kit):

| | review | notes |
| --- | --- | --- |
| 1920X + R9700, the model whole | 64.1 / 69.1 / **92.9** | 64.3 / 82.7 / **96.6** |
| 14600KF + RTX 4070 Ti, the hot spare at 8000 MiB, a minimal desktop | 35.1 / 56.9 / **59.7** | 35.9 / 55.3 / **63.6** |
| 1920X + RX 480, the hot spare at 5000 MiB | 14.6 / 15.9 / **22.0** | 14.6 / 19.4 / **22.4** |

At the preset's temperature 1.0 on the RTX 4070 Ti (medians of five passes): 34.9 / 42.3 / **51.4** (review),
34.8 / 47.8 / **52.8** (notes): the kit's gain over no drafter is 2.2x and 1.4x the shipped drafter's there. With a full
desktop session on the card every arm was about a third slower.

**The RTX 4070 Ti's prompts**, released with the prefetch (`-b 2048 -ub 2048 --moe-cache-batch 512`, op offload on):
the review's 3.6k tokens at 723–729 tok/s and the notes' 3.3k at 648–651, against 67–68 and 117 with the cache
kept; generation the same within a few percent.

## 2026-11-23: upstream merge

**The merge of 2026-11-23** (42 upstream commits, in eleven stages): the fork's tests pass, Inkling 2 Mini's answers
and peak memory in the hot-spare setup are the same as before, Flash-Next's scheduler splits are the same, and
`test-backend-ops` passes. Two of the fork's own parts needed a change: the cache tests' random model now sets its
per-tensor weight scales to 1, since the graph applies every one it finds, and the copy rule above. The acceptance on
the R9700 and the RX 480s (with the Inkling fusions of the same day) passed: all 23,422 op tests on the R9700 and an
RX 480, the logits of Flash-Next and of the RX480x2 setup within rounding, the tuned rungs' verify steps the same as
before (Q4 61.7 / 61.5 ms, Q6 75.2 / 75.5, RX480x2 92.8 / 92.8). It found one slowdown of the fork's own: the Vulkan
graph optimizer's guards for the new fusions searched every node, 3–5% of a Flash-Next verify step on the R9700, fixed
by looking up which nodes a fusion can cover once a call. A flash-attention case that ran slower once ran the same in
an interleaved rerun; one of upstream's RDNA4 decode cases at 2k of context has two speeds, on either build.

## 2026-11-21: upstream merge

**The merge of 2026-11-21** (128 upstream commits to Inkling 2 Mini, in seventeen stages, the same rule) was accepted
the same way:

| | verify step before | after | prompts before | after |
|---|---|---|---|---|
| 1920X + R9700, UD-Q4_K_XL | 61.60 / 60.29 ms | 61.05 ms | 438 / 438 tok/s | 439 tok/s |
| 1920X + R9700, UD-Q6_K_XL | 75.21 / 75.53 ms | 74.49 ms | 361 / 361 tok/s | 365 tok/s |
| 1920X + RX480x2, UD-IQ4_XS | 92.26 / 92.31 ms | 92.12 ms | 78 / 78 tok/s | 78 tok/s |

Every difference is within the build's own spread. Logits over 2048 positions on the R9700 are the same to the last
digit for one token at a time and within the run-to-run spread for the larger rounds, where the chunked delta net
rounds differently; over 1024 positions on the RX 480s likewise (the same for one token at a time, within the spread
for the rest). `test-backend-ops` passes on the R9700 and an RX 480 (23247 cases each, the
sparse-attention ops 248 of 248), and the scheduler's splits are the same. GLM-5.3-Flash on its preset runs at the
same speed (prompts 141–142 tok/s, answers 10.8–13.5 tok/s on both builds), with other answers at temperature 0 from the
first request on: its delta net rounds differently too; its logits were not measured.

The merge brought two bugs of the hot spare to light, both on looped models and both fixed: the cache branch forced
its ops onto the cache's device even where that device can't run them (Vulkan's SCALE wants a contiguous input, and
Inkling's activation scales a strided view), and upstream's copy of the selected experts only, for a weight that the
scheduler copies once per graph, left the later passes of a layer reading experts that were never copied (a weight
that several layers share is now copied whole). Unsloth's first UD-Q4_K_XL of Inkling 2 Mini is in the format from
before upstream's merge (`inkling2`, `loop_*` tensors) and loads in neither build; ggml-org's Q8_0 is in the final one.

## 2026-11-18: upstream merge

**The merge of 2026-11-18** (103 upstream commits, in ten stages, each with at most one upstream change to a path the
fork's features run through) was accepted the same way, on the tuned rung with kept prompts. The build before ran
twice, first and last, to show its own spread:

| | verify step before | after | prompts before | after |
|---|---|---|---|---|
| 1920X + R9700, UD-Q4_K_XL | 60.13 / 60.85 ms | 61.25 ms | 433 / 435 tok/s | 437 tok/s |
| 1920X + R9700, UD-Q6_K_XL | 76.29 / 75.34 ms | 75.16 ms | 360 / 361 tok/s | 358 tok/s |
| 1920X + RX480x2, UD-IQ4_XS | 92.85 ms | 92.62 ms | 78 tok/s | 78 tok/s |

Every difference is within the build's own spread; the 20k-token prompt on Q4 is 3% faster (595 to 611 tok/s, the
flash attention above). Logits over 2048 positions (1024 on the RX 480s) are within the run-to-run spread: on the
RX 480s they are the same to the last digit, and on the R9700 the new flash attention moves them a little, at the
same mean KL as a rerun. `test-backend-ops` passes on the R9700 and an RX 480 (22496 cases each, the sparse-attention
ops 248 of 248). GLM-5.3-Flash on its preset gives the same answers, draft acceptance, swaps and hit rate before and
after.

## 2026-11-14: upstream merge

**The merge of 2026-11-14** (131 upstream commits, in six stages so that a break had few suspects) was accepted on
the tuned setups, the build before against the build after, back to back, two passes each:

| | verify step before | after | prompts before | after |
|---|---|---|---|---|
| 1920X + R9700, UD-Q4_K_XL | 60.68 ms | 60.00 ms | 413 tok/s | 435 tok/s |
| 1920X + R9700, UD-Q6_K_XL | 76.73 ms | 75.24 ms | 351 tok/s | 362 tok/s |
| 1920X + RX480x2, UD-IQ4_XS | 94.02 ms | 94.57 ms | 95 tok/s | 101 tok/s |

Logits against the build before are within the run-to-run spread of either build, and `test-backend-ops` passes on
the R9700 and on an RX 480 (22425 cases each). [The ladder](#the-ladder) is as measured on 2026-11-13, at upstream
`3b4d6ab3f`.
