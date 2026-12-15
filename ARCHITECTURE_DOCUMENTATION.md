# Architecture Documentation

## Overview
This project benchmarks and tunes on-device LLM inference for **Vivo Y27 4G (`V2249`)** powered by MediaTek Helio G85 (`mt6768`, 6 GB LPDDR4X).

## Components
- **Host Orchestrator:** `d:\Strawberries\fastest_mobile_llm_inference\scripts\bench_vivo_y27.py`
  - Uses `C:\Users\Admin\AppData\Local\Android\Sdk\platform-tools\adb.exe` to deploy runtime binaries and models to `/data/local/tmp/llm_bench/`.
  - Collects `/proc/meminfo` (`MemAvailable`, `SwapFree`), `dumpsys battery` temperature, `llama-bench` JSON metrics, and `/proc/<pid>/status` `VmHWM` peak RSS.
  - Emits correlation-ID-tagged JSONL logs under `d:\Strawberries\fastest_mobile_llm_inference\logs\` and structured benchmark snapshots under `d:\Strawberries\fastest_mobile_llm_inference\results\`.
- **On-Device Runtime:** `ggml-org/llama.cpp` `b12728` (`arm64-v8a`)
  - Automatically loads `libggml-cpu-android_armv8.2_2.so` for ARMv8.2-A `asimddp` (DotProd) + `asimdhp` (FP16) acceleration with online weight repacking (`repack: true`).
- **Target Model:** `LiquidAI/LFM2.5-1.2B-Instruct-GGUF`
  - `LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf` (695.8 MB, primary official baseline with `Q6_K` LM-head)
  - `LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf` (`628.25 MiB` / `658.8 MB`, `token_embd.weight` re-quantized to `Q4_0` via `llama-quantize`, unlocking `SDOT` repacking and flat `p=4` speculative verification)
  - `LFM2.5-1.2B-Instruct-Q4_K_M.gguf` (730.9 MB, comparison baseline)
- **Path I-A Native Speculative Runner & Host Orchestrator:**
  - `d:\Strawberries\fastest_mobile_llm_inference\src\markov_spec_bench.cpp` compiled via minimal Android NDK `r28b` LLVM (`aarch64-linux-android35-clang++.cmd -static-libstdc++`) against headers in `d:\Strawberries\fastest_mobile_llm_inference\include\` (`b12728`, `ea7229481`) into `d:\Strawberries\fastest_mobile_llm_inference\bin\markov_spec_bench`.
  - Uses `IDrafter` + `MarkovSuffixSessionDrafter` (`Suffix 2..16` + `<512 KB` rolling session 2/3-gram table), explicit `cparams.n_rs_seq = K`, `llama_memory_seq_rm` `O(1)` rollback, and `--lm-none` (`LLAMA_LOAD_MODE_NONE`) to cut Peak RSS by `-41.5%` on 6 GB Android.
  - `d:\Strawberries\fastest_mobile_llm_inference\scripts\bench_path1a.py` executes 6-prompt multi-domain + 2nd-turn sessions with CPU-idle/frequency telemetry gating, asserts bit-for-bit greedy `token_ids` equivalence vs `K=0`, and emits structured results under `d:\Strawberries\fastest_mobile_llm_inference\results\`.
- **Verification Suite:** `d:\Strawberries\fastest_mobile_llm_inference\testing\run_all_test_scripts.sh` & `d:\Strawberries\fastest_mobile_llm_inference\testing\test_bench_parser.py`
- **Research & Roofline Profiler (Phase 2/3):**
  - `d:\Strawberries\fastest_mobile_llm_inference\research\profile_lfm25_bottlenecks.py` (PyTorch activation sparsity, residual norm, early-exit, vocab shortlist, and draft agreement profiler)
  - `d:\Strawberries\fastest_mobile_llm_inference\research\roofline_proofs.py` (Helio G85 roofline and speculative break-even throughput model)
  - `d:\Strawberries\fastest_mobile_llm_inference\research\BOTTLENECKS_PROOFS_AND_LITERATURE_REVIEW.md` (Empirical bottlenecks, falsified hypotheses, mathematical proofs, and literature review)
  - `d:\Strawberries\fastest_mobile_llm_inference\research\extract_teacher_features.cpp`, `d:\Strawberries\fastest_mobile_llm_inference\research\build_calibration_corpus.py`, `d:\Strawberries\fastest_mobile_llm_inference\research\train_tinydraft_1l.py` (Offline QAD-Q4_0_emb4 hidden-state extraction, on-policy `Hot-Vocab` dataset, and 1-layer EAGLE distillation)
  - `d:\Strawberries\fastest_mobile_llm_inference\src\tinydraft_1l.hpp` (`<= 15 MiB` int8 NEON `vdotq_s32` bottleneck GQA + SwiGLU drafter runtime)
  - `d:\Strawberries\fastest_mobile_llm_inference\models\tinydraft_1l_d384_v16384.bin` (`12.952 MiB` int8 v2 drafter checkpoint)
  - `d:\Strawberries\fastest_mobile_llm_inference\scripts\bench_path1b.py` (`ABBA` telemetry-gated Path I-B benchmark harness writing `d:\Strawberries\fastest_mobile_llm_inference\results\path1b_tinydraft_47778976df.json`)

## Path I-B Hardware-Aligned Neural Speculative Pipeline
1. **Zero-Copy Feature Hook:** Target verification enables `llama_set_embeddings_layer_inp(ctx, 15, true)` with `cparams.embeddings = false`, exposing layer-14 residual states alongside logits (`87.55 ms` vs `88.99 ms` at `p=1`).
2. **Dual-Tier Hybrid + NEON `p=4` Tile Alignment (`-t 6 --taskset fc`):** On `mt6768`, reserving CPUs `0–1` for Android daemons (`taskset fc`) eliminates barrier preemption, while `--tile-pad -k 3` snaps multi-token verification exclusively to `p=1` (`87.55 ms`) or the `M=4` 4-row `sdot` tile (`p=4`, `124.60 ms`), avoiding `p=2` (`144.71 ms`), `p=3` (`192.48 ms`), and `p=5` (`188.64 ms`). `TinyDraftHybridDrafter` checks verbatim `Suffix>=2` first (`0` neural compute), then runs `TinyDraft-1L` (`W=16` local window) with early-pruning Bellman gate `E_acc = p_0 + p_0*p_1 + p_0*p_1*p_2 >= 1.25`.
3. **Observed ABBA Performance (`path1b_tinydraft_47778976df.json`):** `14.81 tok/s` overall (`1.453x` vs `10.19 tok/s` `dense_k0`, vs `12.48` `path1a_suffix_k4` and `13.48` `path1a_k3_tile`), `0` greedy mismatches, `0` rollback failures, `822,388 KB` Peak RSS.

- **Path II FFN Sparsity & Mixed-Precision Investigation Lab (`0.5.0`, Gated / Halted Before Mobile Export):**
  - `d:\Strawberries\fastest_mobile_llm_inference\research\path2_gguf_lab.cpp` (`-> d:\Strawberries\fastest_mobile_llm_inference\bin\llama-b12728-win-x64\path2_gguf_lab.exe`): Win-x64 `llama.dll` `cb_eval` lab extracting `7,138` token activations across all `16` layers (`QAD-Q4_0_emb4.gguf` `< 900 MB` host RAM) and evaluating exact tile masking (`eval` mode) for `val_ppl`, `top1_parity`, `Batch-Union M=4` active fraction, and 6-prompt greedy generation.
  - `d:\Strawberries\fastest_mobile_llm_inference\research\train_path2_predictors.py`: Layer-by-layer balanced `P_elem` and `P_blk32` `128 × 64` clustering + low-rank `TilePredictor` (`2048 -> 64 -> 128`, `int8`).
  - `d:\Strawberries\fastest_mobile_llm_inference\results\path2_sparsity_gate_summary.json`: Persists device probes (`lfm2moe`, NEON `Q4_0_4x4`, `Q4+Q2_4x4`, `b12728` `p=1..8` and `Q2_0`/`Q2_K`/`Q3_K` tests) plus PC quality/Batch-Union ablations establishing why `Path I-B` remains the active champion (`14.81 tok/s`, `100%` lossless).
- **Interactive Side-by-Side Comparison App (`0.6.0`):**
  - `d:\Strawberries\fastest_mobile_llm_inference\app\chat_compare_app.py`: Streamlit (`1.64`) web UI driving `markov_spec_bench` on Vivo Y27 over ADB. Formats multi-turn ChatML histories (`format_lfm2_multiturn`), runs Baseline `LFM2.5` (`dense_k0`) and Our Framework (`Path I-B`: `TinyDraft-1L` + `--tile-pad -k 3` + `--lm-none` + `-t 6 --taskset fc`) sequentially, and displays `tok/s`, speedup `×`, `mean_tau`, accepted tokens, Peak RSS, and bit-exact `token_ids` parity.

## Rollback / Cleanup
- No root access, APK installation, or system partition edits are made.
- Delete `/data/local/tmp/llm_bench` on the phone to completely revert device state.
