# Fastest Mobile LLM Inference (`LFM2.5-1.2B` on Vivo Y27 / Helio G85)

Hardware-aligned **lossless speculative decoding** for `LiquidAI/LFM2.5-1.2B-Instruct` on a **6 GB RAM** smartphone (**Vivo Y27 4G / MediaTek Helio G85**, ARMv8.2-A `asimddp`), combining a **12.95 MiB 1-layer neural drafter (`TinyDraft-1L`)**, **zero-compute verbatim suffix matching**, **O(1) ShortConv state rollback**, and **4-token ARM NEON `sdot` tile alignment (`p = 4`)**.

Achieves **`14.81 tok/s` ABBA average (`1.453×`)** and **`23.91–24.88 tok/s` (`2.35×`)** on structured JSON edits with **`100%` output parity** and **`~801–822 MB` Peak RSS**.

---

## Key Results (Vivo Y27, `6 GB` LPDDR4X, `-t 6 --taskset fc`)

| Configuration | Workload | Decode Speed | Speedup vs Baseline | Peak RSS | Parity |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Baseline (`LFM2.5-1.2B-QAD-Q4_0_emb4`, `k=0`)** | 6-Prompt ABBA Suite | `10.19 tok/s` | `1.00×` | `~780 MB` | — |
| **Training-Free Suffix Speculation (`Suffix >= 2`, `k=3/4`)** | 6-Prompt Suite | `12.48–13.48 tok/s` | `1.22×–1.32×` | `~790 MB` | `100%` |
| **Our Hybrid Framework (`TinyDraft-1L` + `Suffix >= 2` + `p=4`)** | **6-Prompt ABBA Suite** | **`14.81 tok/s`** | **`1.453×`** | **`822 MB`** | **`100%`** |
| **Our Hybrid Framework (Live App, `JSON Edit`)** | Structured JSON | **`24.88 tok/s`** | **`2.35×`** | **`802 MB`** | **`100%`** |
| **Our Hybrid Framework (Live App, Algebra / Cross-Turn Code)** | Math / Python | `15.44–16.39 tok/s` | `1.50×–1.74×` | `772–828 MB` | `100%` |
| **Our Hybrid Framework (Open-Ended Creative Writing)** | High-entropy prose | `8.40–10.39 tok/s` | `0.76×–0.97×` | `770–818 MB` | `100%` |

---

## Why Baseline Is Slow on Mobile CPUs (and How We Speed It Up)

Generating 1 token at a time (`p = 1`) streams **`~628 MiB`** of `Q4_0` weights from LPDDR4X RAM into the CPU for **every single token** (`87.55 ms/token` at `8.05 GB/s` sustained bandwidth).

1. **`p mod 4` ARMv8.2-A NEON `sdot` Verification Tile Alignment (`--tile-pad -k 3`):**
   Microbenchmarking verification batch sizes on Helio G85 uncovered a sharp latency sawtooth: `p=1: 87.55 ms`, `p=2: 144.71 ms`, `p=3: 192.48 ms`, **`p=4: 124.60 ms`**, `p=5: 188.64 ms`. Because ARM `vdotq_s32` computes 4 output rows per tile, verifying **4 tokens together** costs only `+37.05 ms` over 1 token—and is actually *faster* than `p=2` or `p=3`. Our `--tile-pad` flag snaps every speculative verify call strictly to `p = 1` or `p = 4`.
2. **Zero-Snapshot O(1) ShortConv Rollback (`cparams.n_rs_seq = K`):**
   LFM2.5 interleaves `10` causal ShortConv blocks (`l_cache = 3`) with `6` GQA blocks. Standard `llama-cli` speculative decoding re-evaluates accepted tokens on checkpoint mismatch. Our C++ runner (`src/markov_spec_bench.cpp`) sets `cparams.n_rs_seq = K` and rewinds both the KV cache (`llama_memory_seq_rm`) and ShortConv ring-buffer states in `O(1)`.
3. **Dual-Tier Hybrid Drafter (`Suffix >= 2` + `12.95 MiB` `TinyDraft-1L` + Bellman Gate):**
   - **Tier 1 (Zero-Compute Suffix & Cross-Turn 3-Gram Cache):** Copies exact repeated spans from the prompt or previous chat turns in microseconds.
   - **Tier 2 (`TinyDraft-1L`, `int8`, `16,384` Hot-Vocab):** A `12.95 MiB` 1-layer causal GQA + SwiGLU drafter (`src/tinydraft_1l.hpp`) that reads the target model's layer-14 hidden state (`llama_set_embeddings_layer_inp(ctx, 15, true)`) with a custom NEON `vdotq_s32` kernel.
   - **Tier 3 (Bellman Expected-Bonus Gate):** Computes `E_acc = p0 + p0*p1 + p0*p1*p2` and skips `p=4` verification whenever `E_acc < 1.25`.
4. **6 GB RAM Systems Fixes (`--lm-none` & `Q4_0` LM-Head):**
   - Re-quantizing `token_embd.weight` from `Q6_K → Q4_0` unlocks `SDOT` repacking (`-32.4%` `p=4` latency).
   - `--lm-none` (`LLAMA_LOAD_MODE_NONE`) cuts Peak RSS by **`-41.5%`** (`~790–822 MB`), eliminating Android flash-eviction (`pgmajfault`) stalls on 6 GB RAM phones.

---

## Honest Scope & What We Ruled Out

- **Structured/Technical vs. Creative Tasks:** On JSON, Python code, and step-by-step algebra, tight syntax and repetition yield `tau = 1.77–3.09` (`1.50×–2.35×` speedup). On high-entropy creative writing (poems, surrealist fiction), next-token uncertainty causes frequent draft misses (`tau = 1.04–1.07`), dropping throughput to `0.76×–0.97×` due to drafting overhead.
- **Ruled Out — Zero-Shot FFN Tile Pruning & Native MoE Routing:** We evaluated dynamic 64-channel SwiGLU pruning and `lfm2moe` (`ggml_mul_mat_id`) in `research/path2_gguf_lab.cpp` (`results/path2_sparsity_gate_summary.json`): native `ggml_mul_mat_id` at `p=4` stalled `+24.3%..+45.2%`, `Batch-Union` over 4 verify tokens inflated active FFN channels from `62.5% → 84.3%`, and even oracle 50% pruning hurt `val_ppl` (`4.75 → 5.71`).

---

## Repository Structure

- `src/` — `markov_spec_bench.cpp` (ARM64 speculative runner) & `tinydraft_1l.hpp` (NEON `vdotq_s32` drafter)
- `include/` — `llama.cpp` (`b12728`) headers for building `markov_spec_bench`
- `app/` — `chat_compare_app.py` (Streamlit side-by-side live ADB comparison app)
- `scripts/` — On-device ADB benchmark harnesses (`bench_vivo_y27.py`, `bench_path1a.py`, `bench_path1b.py`, `bench_path1c.py`)
- `research/` — Roofline proofs & literature review (`BOTTLENECKS_PROOFS_AND_LITERATURE_REVIEW.md`), teacher feature extractor, `TinyDraft` distillers, and FFN pruning ablation scripts
- `results/` — Verified JSON benchmark & ablation outputs
- `testing/` — `test_bench_parser.py` & `run_all_test_scripts.sh`

---

## Quickstart

### 1. Prerequisites
- Download `LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf` from `LiquidAI/LFM2.5-1.2B-Instruct-GGUF` and re-quantize `token_embd.weight` to `Q4_0` (`LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf`) using `llama-quantize`.
- Build `src/markov_spec_bench.cpp` with Android NDK `r28b` (`aarch64-linux-android35-clang++`) against `llama.cpp` `b12728` `arm64-v8a` shared libraries (`libllama.so`, `libggml*.so`), and push binaries, target GGUF, and `models/tinydraft_1l_d384_v16384.bin` to `/data/local/tmp/llm_bench/` via `adb`.

### 2. Run the Live Side-by-Side Comparison App
```powershell
pip install streamlit
python -m streamlit run "app/chat_compare_app.py"
```

### 3. Run Offline Unit & Verification Tests
```bash
bash testing/run_all_test_scripts.sh
```
