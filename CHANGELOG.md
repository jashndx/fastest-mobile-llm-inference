# Changelog

## [0.6.2] - 2026-12-15 17:41 (+05:30)
### Changed
- Replaced internal project labels (`Path I-A`, `Path I-B`, `Path II`) with standard technical descriptions in `d:\Strawberries\fastest_mobile_llm_inference\README.md` and `d:\Strawberries\fastest_mobile_llm_inference\app\chat_compare_app.py` (`Hybrid Speculative Decoding`, `TinyDraft-1L + Suffix>=2 + NEON p=4`, `Training-Free Suffix Speculation`, `Zero-Shot FFN Tile Pruning`) for external readability.

### Rollback / Escape Plan
- **Rollback:** `git revert HEAD` on `main`.

## [0.6.1] - 2026-12-15 17:34 (+05:30)
### Added
- Created `d:\Strawberries\fastest_mobile_llm_inference\.gitignore` (excluding `models/*.gguf`, `models/*2l*`, `bin/`, `logs/`, `.tldr/`, and caches while keeping source, headers, scripts, results, tests, and the `12.95 MiB` `TinyDraft-1L` checkpoint).
- Created `d:\Strawberries\fastest_mobile_llm_inference\README.md` with verified Vivo Y27 benchmark tables, core innovations (`p mod 4` NEON tile alignment, O(1) ShortConv rollback, `--lm-none`, `TinyDraft-1L`), honest creative-task trade-offs, and quickstart instructions.

### Rollback / Escape Plan
- **Rollback:** Delete `.gitignore` and `README.md` to restore `[0.6.0]`.

## [0.6.0] - 2026-12-15 16:01 (+05:30)
### Added
- Created interactive Streamlit side-by-side chat & benchmark web app `d:\Strawberries\fastest_mobile_llm_inference\app\chat_compare_app.py` (`streamlit 1.64.0`, `width="stretch"`), driving `markov_spec_bench` on Vivo Y27 (`10BDB71QKF001F4`) over ADB with multi-turn ChatML formatting (`format_lfm2_multiturn`, `--raw-prompt`) and sequential comparison of **Baseline LFM2.5** (`-k 0`) vs **Our Framework (`Path I-B`)** (`-k 3 --tile-pad --drafter-model tinydraft_1l_d384_v16384.bin --suffix-min 2 --draft-thresh 1.25 --draft-threads 1 --lm-none -t 6` with `taskset fc`).
- Added offline helper unit test `test_chat_compare_app_helpers` in `d:\Strawberries\fastest_mobile_llm_inference\testing\test_bench_parser.py` and `py_compile` check for `app/chat_compare_app.py` in `d:\Strawberries\fastest_mobile_llm_inference\testing\run_all_test_scripts.sh`.
- Updated `d:\Strawberries\fastest_mobile_llm_inference\ARCHITECTURE_DIAGRAM.mmd` (Phase 7) and `d:\Strawberries\fastest_mobile_llm_inference\ARCHITECTURE_DOCUMENTATION.md`.

### Architectural Decisions & Empirical Rationale
1. **Sequential ADB Execution + Multi-Turn `--raw-prompt`:** Running Baseline and Our Framework sequentially avoids thermal/memory contention on the 6 GB Helio G85 device while keeping `Peak RSS < 810 MB`. Live `JSON Edit` verification (`n_predict=96`) achieved `24.88 tok/s` (`2.35×` vs `10.58 tok/s` Baseline, `mean_tau=3.087`, `48/63` draft accepted, `801,596 KB` RSS) with `100%` bit-exact `token_ids` parity (`71` tokens).

### Rollback / Escape Plan
- **Rollback:** Delete `d:\Strawberries\fastest_mobile_llm_inference\app\chat_compare_app.py` and remove `test_chat_compare_app_helpers` to return cleanly to `[0.5.1]`.

## [0.5.1] - 2026-12-15 14:52 (+05:30)
### Added
- Added cross-turn rolling `512 KB` 3-gram session cache to `TinyDraftHybridDrafter` in `d:\Strawberries\fastest_mobile_llm_inference\src\markov_spec_bench.cpp` and `ver=2` multi-layer support in `d:\Strawberries\fastest_mobile_llm_inference\src\tinydraft_1l.hpp`.
- Created `d:\Strawberries\fastest_mobile_llm_inference\research\train_tinydraft_2l.py` and `d:\Strawberries\fastest_mobile_llm_inference\scripts\bench_path1c.py`, training `d:\Strawberries\fastest_mobile_llm_inference\models\tinydraft_2l_d384_v16384.bin` (`14.468 MiB`, `int8_val mean_tau=2.4205`) and benchmarking ABBA on Vivo Y27 in `d:\Strawberries\fastest_mobile_llm_inference\results\path1c_tinydraft2l_09d7e24202.json`.

### Architectural Decisions & Empirical Rationale
1. **1-Layer `TinyDraft-1L` + Cross-Turn Session Cache Remains Active Champion (`14.19–14.81 tok/s`):** On-device ABBA (`path1c_tinydraft2l_09d7e24202.json`, `HARD_PASS_GATE=PASS`, `0` mismatches) showed `path1b_tile_k3` (`14.19 tok/s`, `1.411×` vs `10.05` `dense_k0`, `tau=1.697`, `acc=221/476`, `draft=1480.37 ms`) outperforming `path1c_2l_t125` (`12.67 tok/s`, `tau=1.513`, `acc=181/440`, `draft=2203.10 ms`) due to lower drafter latency and better out-of-sample probability calibration.

### Rollback / Escape Plan
- **Forward-fix:** Select `tinydraft_1l_d384_v16384.bin` (default in `bench_path1b.py`) vs `tinydraft_2l_d384_v16384.bin` via `--drafter-model`.

## [0.5.0] - 2026-12-15 11:28 (+05:30)
### Added
- Built Win-x64 `llama.dll` `cb_eval` activation extractor and tile-sparsity evaluator (`d:\Strawberries\fastest_mobile_llm_inference\research\path2_gguf_lab.cpp` -> `d:\Strawberries\fastest_mobile_llm_inference\bin\llama-b12728-win-x64\path2_gguf_lab.exe`) and layer-by-layer co-activation clustering + `TilePredictor` (`2048 -> 64 -> 128`, `int8`) trainer (`d:\Strawberries\fastest_mobile_llm_inference\research\train_path2_predictors.py`).
- Executed device-side Path II Milestone 1 (`lfm2moe` GGUF probes via `ggml_mul_mat_id`), Milestone 1B (standalone ARMv8.2 `Q4_0_4x4` & `Q4+Q2_4x4` `vdotq_s32` dynamic tile kernels), `b12728` sub-4-bit (`Q2_0`, `Q2_K`, `Q3_K`) + `p=1..8` hardware probes on Vivo Y27 (`V2249`), and PC `QAD-Q4_0_emb4` quality + `Batch-Union M=4` + `GPTQ-FWHT` evaluations persisted in `d:\Strawberries\fastest_mobile_llm_inference\results\path2_sparsity_gate_summary.json`.
- Added Path II empirical gate test `test_path2_sparsity_gate_summary` in `d:\Strawberries\fastest_mobile_llm_inference\testing\test_bench_parser.py` and syntax check in `d:\Strawberries\fastest_mobile_llm_inference\testing\run_all_test_scripts.sh`.

### Architectural Decisions & Empirical Rationale (Milestone 2 Quality Gate — Falsification Before Mobile Build)
1. **Option 2-A Falsified (`lfm2moe` / `ggml_mul_mat_id` at `p=4`):** Native token-routed `lfm2moe` fragments the `M=4` verification tile (`dense p=4: 118.40 ms` vs `E=8 k=4: 168.55 ms`, `E=16 k=8: 147.22 ms`, `E=32 k=16: 171.96 ms`; `+24.3%` to `+45.2%` slower), motivating the pre-approved fallback to standalone NEON (`Option 2-B`).
2. **Standalone `Q4_0_4x4` `vdotq_s32` Kernel Scaling Proven, Yet Sub-4-Bit Kernels & Compute Bounds Constrain `m=4`:** Dynamic tile-parallel `Q4_0_4x4` scaled linearly (`128/128: 83.81 ms -> 64/128: 46.14 ms` at `m=1`, `116.89 -> 58.97 ms` at `m=4`). However, `b12728`'s built-in `Q2_0`/`Q2_K`/`Q3_K` fallback kernels ran `2.7×–3.2×` slower on Vivo Y27 (`6.42–7.65 tok/s` vs `20.51 tok/s` for `QAD-Q4_0_emb4` at `k=3`), and even a custom `Q2_4x64` `vdotq_s32` microkernel hit compute/unpacking limits at `m=4` (`95.84 ms` at `0/128 Q4` vs `58.97 ms` for 50% sparse `Q4_0_4x4`) despite `35.76 ms` at `m=1`.
3. **Zero-Shot FFN Pruning Falsified by Reasoning Loss & `Batch-Union M=4` Inflation:** Element-level `P_elem` clustering improved top-50% SwiGLU energy capture from `66.6–79.0%` (`P_id`) to `72.8–93.5%` (`P_blk32` gained only `+0.001–0.009`), and `int8` `TilePredictor` recovered `~80–90%` oracle set recall. Yet hard zeroing `50%` even under **100% Oracle** degraded `val_ppl` (`4.754 -> 5.714`, `+20.2%`) and corrupted multi-step math (`open_math_t1`), `62.5%` Predicted degraded `val_ppl` (`5.582 -> 7.236`, `+29.6%`, `top1=0.752`), and `Batch-Union M=4` over 4 consecutive verify tokens inflated `62.5%` (`k=80`) -> `84.3%` active (`93.1%` at `k=96`, `84.0–84.2%` even in graduated/deep-only schedules), erasing whole-model speedup (`~4.9–11.3%` theoretical budget remaining). Linear low-rank bypasses (`r=128`: `0.513 -> 0.493`), static `5120` Adam-STE (`0.386 -> 0.288`), and `GPTQ-FWHT` `2-bit` (`0.556`) confirmed compact `1.2B` `QAD` SwiGLU lacks un-retrained sparsity slack. Kept `Path I-B` (`14.81 tok/s`, `100%` bit-exact) as active production baseline pending next-phase selection.

### Rollback / Escape Plan
- **Forward-fix:** Production mobile runner (`bin/markov_spec_bench`) and `Path I-B` checkpoint (`models/tinydraft_1l_d384_v16384.bin`) are untouched and immediately deployable. Next speedups target lossless `Path I-C` (`TinyDraft-2L` + Session Hash + `token_embd` shortlist) or GPU-backed End-to-End Sparse-KD.
- **Rollback:** Delete `research/path2_gguf_lab.cpp`, `research/train_path2_predictors.py`, `bin/llama-b12728-win-x64/path2_gguf_lab.exe`, and `results/path2_sparsity_gate_summary.json` to restore pure `[0.4.0]`; scratch artifacts remain outside tracked source in the conversation brain directory.

## [0.4.0] - 2026-12-13 21:30 (+05:30)
### Added
- Built PC-side `b12728` feature extractor (`d:\Strawberries\fastest_mobile_llm_inference\research\extract_teacher_features.cpp` -> `d:\Strawberries\fastest_mobile_llm_inference\bin\llama-b12728-win-x64\extract_teacher_features.exe`), leakage-free corpus + `25×` on-policy `Hot-Vocab` builder (`d:\Strawberries\fastest_mobile_llm_inference\research\build_calibration_corpus.py`), and PyTorch EAGLE-style distiller (`d:\Strawberries\fastest_mobile_llm_inference\research\train_tinydraft_1l.py`).
- Trained and exported `int8` 1-layer causal GQA + SwiGLU drafter `d:\Strawberries\fastest_mobile_llm_inference\models\tinydraft_1l_d384_v16384.bin` (`13,580,840` B / `12.952 MiB <= 15 MiB`, summary `d:\Strawberries\fastest_mobile_llm_inference\results\tinydraft_1l_train_summary.json`: `fp32_val mean_tau=1.9266`, `int8_val mean_tau=1.9248`, `73.1%` accept at `p >= 0.40`, `oov_s0_frac=0.0227`).
- Implemented NEON `vdotq_s32` 4-row matvec microkernel (`d:\Strawberries\fastest_mobile_llm_inference\src\tinydraft_1l.hpp`), `TinyDraftHybridDrafter` (`W=16` local KV priming, `llama_set_embeddings_layer_inp(ctx, 15, true)`, `--tile-pad` Bellman `E_acc` gate) in `d:\Strawberries\fastest_mobile_llm_inference\src\markov_spec_bench.cpp`, and ABBA benchmark runner `d:\Strawberries\fastest_mobile_llm_inference\scripts\bench_path1b.py`.
- Verified C++/PyTorch 4/4 greedy parity (`730,898,522,898`) and recorded `HARD_PASS_GATE=PASS` ABBA results in `d:\Strawberries\fastest_mobile_llm_inference\results\path1b_tinydraft_47778976df.json`.

### Architectural Decisions & Empirical Rationale
1. **`p mod 4` ARMv8.2 NEON Verification Sawtooth (`--tile-pad -k 3` -> `p=4`):** Microbenchmarking `p=1..5` (`all logits=1`, `-t 6`, `taskset fc`) on `QAD-Q4_0_emb4` revealed `p=1: 87.55 ms`, `p=2: 144.71 ms`, `p=3: 192.48 ms`, **`p=4: 124.60 ms`** (1 exact 4-row `sdot` tile), `p=5: 188.64 ms`. Aligning verification strictly to `p=1` (`k=0`) or `p=4` (`k=3`) eliminated `p=2/3/5` stalls, lifting `path1a` from `12.48` to `13.48 tok/s` (`1.322x`) and `path1b_tile_k3` to **`14.81 tok/s` (`1.453x`)**.
2. **Bellman Expected-Bonus Gating (`E_acc >= 1.25`) over Ungated Drafting:** Ungated `path1b_hybrid_k4` (`tau=1.853`, `249/1155`) dropped to `8.79 tok/s` (`0.863x`), confirming unconfident draft tokens lose on LPDDR4X verify cost. Pruning via `E_acc = p_0 + p_0*p_1 + p_0*p_1*p_2 >= 1.25` (with step-0/step-1 early exits) lifted `path1b_tile_k3` to **`14.81 tok/s`** overall (`23.91 tok/s` JSON edit, `15.60` code refactor, `14.96` grounded QA, `14.53` open math; `0` token mismatches, `0` rollback failures, `822,388 KB` Peak RSS).
3. **CPU Core Isolation (`-t 6 --taskset fc`) over All-8 Cores (`ff`) and Per-Burst `sched_setaffinity`:** Reserving little cores `0–1` for Android OS/audio daemons (`audioserver`, `googlequicksearchbox`) prevented ggml barrier preemptions (`11.56 tok/s` vs `10.45` `t8/ff` and `10.37` `t4/f0`). Per-burst `sched_setaffinity` and `--draft-threads 2` degraded decode latency (`13.34`/`11.63 tok/s`) and were reverted in `tinydraft_1l.hpp`.
4. **CPU/Skin Thermal & Swap Telemetry Gate:** Detected MediaTek Helio G85 CPU/skin throttling (`CPU 62.3 C / SKIN 40.0 C` capping `policy6` to `1850/1710 MHz` even at `26.5 C` battery) and swap thrashing (`MemAvailable < 2.1 GB`), enforcing `c0max >= 1625 MHz`, `c6max >= 1850 MHz`, `avail >= 2.1 GB`, and `idle >= 680%`.

### Rollback / Escape Plan
- **Forward-fix:** Disable `--drafter-model` / `--tile-pad` or fall back to `-k 3 --no-session-cache --tile-pad` (`path1a_k3_tile`), `-k 4 --no-session-cache` (`path1a_suffix_k4`), or `-k 0` (`dense_k0`) via CLI flags with zero recompilation.
- **Rollback:** Remove `/data/local/tmp/llm_bench/tinydraft_1l_d384_v16384.bin` and `/data/local/tmp/llm_bench/probe_batch` on device; revert `src/tinydraft_1l.hpp`, `src/markov_spec_bench.cpp`, and `scripts/bench_path1b.py` to `[0.3.0]`.

## [0.3.0] - 2026-12-13 16:30 (+05:30)
### Added
- Built standalone `aarch64-linux-android35` C++ benchmark binary (`d:\Strawberries\fastest_mobile_llm_inference\src\markov_spec_bench.cpp` -> `d:\Strawberries\fastest_mobile_llm_inference\bin\markov_spec_bench`) using minimal Android NDK `r28b` LLVM (`-static-libstdc++`), linking directly against prebuilt `llama.cpp` `b12728` `.so` libraries (`include\llama.h`, `include\gguf.h`).
- Implemented `IDrafter` interface + `MarkovSuffixSessionDrafter` (`Suffix Match 2..16` + `<512 KB` rolling session 2/3-gram hash table) and explicit `llama_context_params.n_rs_seq = K` with `O(1)` `llama_memory_seq_rm(mem, 0, cur_pos + 1 + accepted, -1)` suffix rollback.
- Quantized `LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf` (`628.25 MiB` / `631M` on device via `llama-quantize`, converting only `token_embd.weight` from `Q6_K` to `Q4_0`).
- Created telemetry-gated ADB benchmark harness (`d:\Strawberries\fastest_mobile_llm_inference\scripts\bench_path1a.py`) and recorded validated multi-domain results in `d:\Strawberries\fastest_mobile_llm_inference\results\path1a_markov_spec_dbb9a82dc8.json`.
- Added offline Path I-A schema, RSS, and exact token-equality tests in `d:\Strawberries\fastest_mobile_llm_inference\testing\test_bench_parser.py`.

### Architectural Decisions & Empirical Rationale
1. **Direct C-API `n_rs_seq` bypassed upstream CLI double-eval bug:** Setting `cparams.n_rs_seq = K` in C++ enabled zero-failure LFM2 recurrent-state rollback (`rollback_failures == 0`, `100%` bit-for-bit greedy `token_ids` equality across all `48` prompt runs on both models, `draft_ms = 3.19 ms` total over `543` tokens).
2. **`LLAMA_LOAD_MODE_NONE` (`--lm-none`) over default `mmap` on 6 GB Android:** Default `mmap` kept both file-backed weights and ARMv8.2 repacked buffers competing for RAM (`1,349,376 kB` Peak RSS, `+1,156` `pgmajfault`, collapsing to `3.94 tok/s` when `MemFree` dipped below `100 MB`). `--lm-none` cut Peak RSS by `-41.5%` (`789,996 kB` isolated / `803–805 MB` full session on `emb4`), cut `pgmajfault` by `-96.8%` (`1,156 -> 37`), and prevented LMK/swap stalls.
3. **Ablation (`K=4 suffix_only` > `K=4 session_markov` > `K=6`):** On clean `QAD-Q4_0_emb4`, `suffix_only_k4` hit `12.87 tok/s` (`1.212x` overall vs `10.62 tok/s` dense; `21.07 tok/s` / `1.94x` on `json_edit_t1`; `24.63 tok/s` / `2.02x` in cool smoke test; `14.94 tok/s` / `1.81x` on `code_refactor_t1`). Unconfident session 2-grams (`16.7%` marginal hit rate) and `K=5..6` tails (`10.1%` marginal yield) diluted net speed (`12.59` and `10.68 tok/s`), confirming that general-domain `2.0x+` gains require Path I-B's `<= 15 MB` learned drafter.
4. **CPU-idle & clock gating:** Added pre-run `top` idle (`>= 640%/800%`) and `scaling_max_freq` checks after catching background Play Store/Vivo updater spikes (`550%` CPU).

### Rollback / Escape Plan
- **Forward-fix:** Toggle `--lm-none`, `-k 0|4|6`, or `--no-session-cache` via runtime CLI flags without recompilation; `QAD-Q4_0.gguf` remains untouched alongside `QAD-Q4_0_emb4.gguf`.
- **Rollback:** Delete `/data/local/tmp/llm_bench/markov_spec_bench`, `LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf`, and `/data/local/tmp/llm_bench/prompts_path1a` on the device; revert host changes in `src/markov_spec_bench.cpp` and `scripts/bench_path1a.py`.

## [0.2.0] - 2026-12-13
### Added
- Completed Phase 1 hardware roofline characterization on Vivo Y27 (`p=1..128`, KV depth, `--poll 0/50/100`, `Q4_0` LM-head vs `Q6_K`, `Q2_K`, `TQ2_0`, and `llama-cli` `ngram-simple` trace).
- Completed Phase 2 PyTorch/GGUF sensitivity profiling (`d:\Strawberries\fastest_mobile_llm_inference\research\profile_lfm25_bottlenecks.py`) producing `d:\Strawberries\fastest_mobile_llm_inference\results\lfm25_bottleneck_profile_93c7e04feb.json`.
- Created formal roofline break-even proofs (`d:\Strawberries\fastest_mobile_llm_inference\research\roofline_proofs.py`) and comprehensive research synthesis (`d:\Strawberries\fastest_mobile_llm_inference\research\BOTTLENECKS_PROOFS_AND_LITERATURE_REVIEW.md`).

### Key Empirical & Theoretical Decisions
1. **Quantized LM-head (`Q6_K → Q4_0`) unlocks `SDOT` repacking:** Cut `p=4` batch verification latency by `-32.4%` (`127.9 ms → 86.4 ms`) while keeping `92.71%` greedy match with FP16 (`100%` JSON, `95.8%` math/code).
2. **Identified L3 Cache Horizon Bound (`K + 1 ≤ 8`):** Marginal compute is `10.8–12.0 ms/tok` inside `1 MB` L3 (`p ≤ 8`) and jumps `+54%` (`18.5 ms/tok`) at `p = 16`.
3. **Falsified 5 dead-end optimizations before writing custom C++:** RHT (`kurtosis 3.12–3.46`), zero-shot early-exit (`0%–10%` L5–L11), `Q2_K` (`3.16×` slower at `p=4`), LM-head SVD/Cauchy-Schwarz safe screening (`86%–98%` survival), and static PowerInfer hot-neuron skew (`55.9%–61.5%` top-50% energy in layers `0..14`).
4. **Targeted Path I + Path II:** Zero-copy Markov-2 ShortConv ring-buffer rollback + `≤ 15 MB` distilled/shortlisted drafter and dynamic `64`-tile SwiGLU predictor (`73%–92%` activation sparsity, `70.8%` match at `top-50%` unclustered).

## [0.1.0] - 2026-11-25
### Added
- Selected `LiquidAI/LFM2.5-1.2B-Instruct` (`QAD-Q4_0` at 695.8 MB and `Q4_K_M` at 730.9 MB) for Vivo Y27 (`V2249`, MediaTek Helio G85 / `mt6768`, 6 GB LPDDR4X).
- Deployed official prebuilt `ggml-org/llama.cpp` `b12728` Android ARM64 binaries (`libggml-cpu-android_armv8.2_2.so` selected automatically at runtime, utilizing hardware `asimddp` DotProd & `asimdhp` FP16 on all 8 cores).
- Created ADB benchmark harness `d:\Strawberries\fastest_mobile_llm_inference\scripts\bench_vivo_y27.py` with structured JSONL logging, thermal/memory telemetry, and quality/RSS verification.
- Added benchmark report `d:\Strawberries\fastest_mobile_llm_inference\results\VIVO_Y27_BENCHMARK_REPORT.md`, architecture docs, and local test suite `d:\Strawberries\fastest_mobile_llm_inference\testing\run_all_test_scripts.sh`.

### Architectural Decisions & Rationale
1. **Skipped custom NDK/CMake build in Phase 1:** `llama.cpp` release `b12728` ships multi-variant `libggml-cpu-android_armv8.2_2.so` with runtime feature dispatch and online weight repacking (`repack: true`), avoiding toolchain setup overhead while achieving hardware `asimddp` acceleration.
2. **All-8-core execution (`-t 8`, `taskset ff`) over 2-big-core pinning (`-t 2`, `taskset c0`):** Empirical device probe revealed all 8 cores (`6× Cortex-A55` + `2× Cortex-A75`) support `asimddp`, and `-t 8` improved prefill by 2.51× (22.73 → 57.13 tok/s) and decode by 21.7% (9.13 → 11.11 tok/s).
3. **Explicit `-c 2048` context cap for `llama-completion`:** Default `n_ctx=128000` inflated Peak RSS to 2,607.6 MB and dropped decode to 4.89 tok/s; capping to `-c 2048` cut Peak RSS by 47.1% to 1,378.4 MB and cut model load time from 8.42s to 3.71s.

### Rollback / Escape Plan
- All device artifacts are isolated in `/data/local/tmp/llm_bench/` on the Vivo Y27. Remove cleanly via:
  `C:\Users\Admin\AppData\Local\Android\Sdk\platform-tools\adb.exe shell rm -rf /data/local/tmp/llm_bench`
