# Fastest Mobile LLM Inference (`LFM2.5-1.2B` on Vivo Y27 / Helio G85)

Hardware-aligned **lossless speculative decoding** (`Path I-B`) for `LiquidAI/LFM2.5-1.2B-Instruct` on a **6 GB RAM** smartphone (**Vivo Y27 4G / MediaTek Helio G85**, ARMv8.2-A `asimddp`), achieving **`14.81 tok/s` ABBA average (`1.453×`)** and **`23.91–24.88 tok/s` (`2.35×`)** on structured JSON edits with **`100%` bit-exact output parity** and **`~801–822 MB` Peak RSS**.

---

## Key Results (Vivo Y27, `6 GB` LPDDR4X, `-t 6 --taskset fc`)

| Configuration | Overall / Task | Decode Speed | Speedup vs Baseline | Peak RSS | Parity |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Baseline (`dense_k0`, `QAD-Q4_0_emb4`)** | 6-Prompt ABBA | `10.19 tok/s` | `1.00×` | `~780 MB` | — |
| **Path I-A (`suffix_k4`, training-free)** | 6-Prompt Suite | `12.48–13.48 tok/s` | `1.22×–1.32×` | `~790 MB` | `100%` |
| **Path I-B (`TinyDraft-1L` + `Suffix>=2` + `p=4`)** | **6-Prompt ABBA** | **`14.81 tok/s`** | **`1.453×`** | **`822 MB`** | **`100%`** |
| **Path I-B (Live Streamlit App, `JSON Edit`)** | Structured JSON | **`24.88 tok/s`** | **`2.35×`** | **`802 MB`** | **`100%`** |
| **Path I-B (Live App, Algebra / Cross-Turn Code)** | Math / Python | `15.44–16.39 tok/s` | `1.50×–1.74×` | `772–828 MB` | `100%` |
| **Path I-B (Open-Ended Creative Writing)** | High-entropy prose | `8.40–10.39 tok/s` | `0.76×–0.97×` | `770–818 MB` | `100%` |

---

## Core Innovations

1. **`p mod 4` ARMv8.2-A NEON `sdot` Tile Alignment (`--tile-pad -k 3`):**
   Microbenchmarking verification batches on Helio G85 uncovered a sharp sawtooth: `p=1: 87.55 ms`, `p=2: 144.71 ms`, `p=3: 192.48 ms`, **`p=4: 124.60 ms`**, `p=5: 188.64 ms`. Aligning verification strictly to `p=1` or `p=4` (1 exact 4-row `vdotq_s32` tile) avoids `p=2/3/5` stalls.
2. **Zero-Snapshot O(1) ShortConv Rollback (`cparams.n_rs_seq = K`):**
   LFM2.5 uses `10` causal ShortConv (`l_cache=3`) + `6` GQA blocks. `src/markov_spec_bench.cpp` bypasses `llama-cli`'s speculative checkpoint re-evaluation bug and rewinds both KV cache and ShortConv ring-buffer states in `O(1)`.
3. **`12.95 MiB` `TinyDraft-1L` + `Suffix >= 2` + Bellman `E_acc >= 1.25` Gate:**
   - **Tier 1 (`Suffix >= 2` + 512 KB cross-turn 3-gram cache):** Zero-compute verbatim drafting.
   - **Tier 2 (`TinyDraft-1L`, `int8`, `16,384` Hot-Vocab):** Reuses target layer-14 residual states (`llama_set_embeddings_layer_inp(ctx, 15, true)`) with a NEON `vdotq_s32` microkernel (`src/tinydraft_1l.hpp`).
   - **Tier 3 (Bellman Gate):** Skips `p=4` verification whenever expected acceptance `E_acc = p0 + p0*p1 + p0*p1*p2 < 1.25`.
4. **6 GB RAM Systems Fixes (`--lm-none` & `Q4_0` LM-Head):**
   - `Q6_K → Q4_0` on `token_embd.weight` unlocks `SDOT` repacking (`-32.4%` `p=4` latency).
   - `--lm-none` (`LLAMA_LOAD_MODE_NONE`) cuts Peak RSS by **`-41.5%`** (`~790–822 MB`), eliminating `pgmajfault` flash thrashing on 6 GB Android.
5. **Honest Scope & Falsified Path (`Path II`):**
   Zero-shot FFN tile pruning was rigorously tested and falsified (`results/path2_sparsity_gate_summary.json`): `Batch-Union M=4` inflates `62.5%` active channels to `84.3%`, and oracle 50% pruning degrades `val_ppl` (`4.75 → 5.71`).

---

## Repository Structure

- `src/` — `markov_spec_bench.cpp` (native ARM64 speculative runner) & `tinydraft_1l.hpp` (NEON `vdotq_s32` drafter)
- `include/` — `llama.cpp` (`b12728`) headers for compiling `markov_spec_bench`
- `app/` — `chat_compare_app.py` (Streamlit side-by-side live ADB comparison app)
- `scripts/` — `bench_vivo_y27.py`, `bench_path1a.py`, `bench_path1b.py`, `bench_path1c.py`
- `research/` — Bottleneck proofs, literature review (`BOTTLENECKS_PROOFS_AND_LITERATURE_REVIEW.md`), teacher feature extractor, `TinyDraft` distillers, and `Path II` sparsity gate scripts
- `results/` — Verified JSON benchmark & gate summaries
- `testing/` — `test_bench_parser.py` & `run_all_test_scripts.sh`

---

## Quickstart

### 1. Prerequisites
- Target model: Download `LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf` from `LiquidAI/LFM2.5-1.2B-Instruct-GGUF` and re-quantize `token_embd.weight` to `Q4_0` (`LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf`) using `llama-quantize`.
- Android NDK `r28b` (`aarch64-linux-android35-clang++`) + `llama.cpp` `b12728` `arm64-v8a` shared libraries (`libllama.so`, `libggml*.so`), pushed to `/data/local/tmp/llm_bench/` via `adb`.

### 2. Run the Live Side-by-Side Comparison App
```powershell
pip install streamlit
python -m streamlit run "app/chat_compare_app.py"
```

### 3. Run Offline Unit & Parity Gate Tests
```bash
bash testing/run_all_test_scripts.sh
```
