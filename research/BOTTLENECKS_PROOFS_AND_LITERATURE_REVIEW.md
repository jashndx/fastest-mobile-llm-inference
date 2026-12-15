# First-Principles Bottleneck Analysis, Mathematical Proofs & Literature Review
**Target Model:** `LiquidAI/LFM2.5-1.2B-Instruct` (`1.17B` params, `16` blocks: `10` ShortConv `l_cache=3` + `6` GQA `32Q/8KV`)  
**Target Hardware:** Vivo Y27 4G (`V2249`), MediaTek Helio G85 (`mt6768`), `6× Cortex-A55 @ 1.8 GHz` + `2× Cortex-A75 @ 2.0 GHz` (all 8 cores `asimddp` + `asimdhp`), `1 MB` shared L3, `6 GB` LPDDR4X (`14.4 GB/s` peak)

---

## 1. Exact Empirical Bottlenecks (Observed on Hardware & PyTorch)

### 1.1 Model Weight Anatomy (`LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf`, `693.37 MB`)
| Component | Shapes / Count | Format | Size (MB) | Share of DRAM Read |
| :--- | :--- | :--- | ---: | ---: |
| **SwiGLU FFN** | `16 × 3 × (2048 × 8192)` | `Q4_0` | **453.12 MB** | **65.35%** |
| **Tied Embed / LM-Head** | `2048 × 65536` | `Q6_K` | **110.10 MB** | **15.88%** |
| **ShortConv (LIV)** | `10` blocks (`in 2048×6144`, `out 2048×2048`, `conv 3×2048`) | `Q4_0` / `F32` | **94.62 MB** | **13.65%** |
| **GQA Attention** | `6` blocks (`2,5,8,10,12,14`; `q/o 2048`, `k/v 512`) | `Q4_0` | **35.53 MB** | **5.12%** |
| **RMSNorms** | `33 × 2048 + 12 × 64` | `F32` | **0.52 MB** | **0.07%** |

### 1.2 Hardware Roofline & Engine Findings (Vivo Y27 `llama-bench` `b12728`)
1. **Memory-Bandwidth Wall (`8.05 GB/s` Sustained):**  
   `QAD-Q4_0` dense decode hits **`11.61 tok/s`** (`86.1 ms/tok` at `693.37 MB` → **`8.05 GB/s`**, `~56%` of `14.4 GB/s` peak). Any batch-1 pass reading `693 MB` hits a hard physical wall around `12–15 tok/s`.
2. **`Q6_K` LM-Head Small-Batch Penalty (`+48%` Latency):**  
   `Q6_K` lacks `asimddp` `SDOT` repacking for batch ≥ 2. Re-quantizing ONLY `token_embd.weight` `Q6_K → Q4_0` (`658.8 MB` total) gave:
   - `p = 1`: `72.9 ms` min (`13.72 tok/s` vs `10.47 tok/s`)
   - **`p = 4`: `86.4 ms` avg (`46.30 tok/s`) vs `127.9 ms` (`31.27 tok/s`)** — **`-32.4%` latency**, costing only **`+5.3 ms`** above `p = 1` (`81.1 ms` avg) for **4× tokens**, while retaining **`92.71%` exact greedy match** with FP16 (`95.8%` math/code, `100%` JSON).
3. **`1 MB` Shared L3 Cache Capacity Knee (`K + 1 ≤ 8`):**  
   With `Q6_K` LM-head (`taskset ff -lm mmap`), marginal batch compute slope is **`c_tok ≈ 10.8–12.0 ms/tok` for `p ≤ 8`** (`p=1: 95.5 ms → p=4: 127.9 ms → p=8: 175.8 ms`), then jumps **`+54%` to `18.5 ms/tok` at `p = 16` (`324.2 ms`)** as `[16, 8192]` FFN intermediate activations spill the `1 MB` L3 cache.
4. **Sub-4-Bit Kernel Trade-Off (`Q2_K` vs `TQ2_0`):**
   - `Q2_K` (`481.0 MB`) is a **compute trap** (`p = 4`: `273.4 ms` = `3.16×` slower than `Q4_0_emb4`; `p = 128`: `15.46 tok/s`) due to non-`SDOT` unpacking.
   - `TQ2_0` (`377.7 MB`, 2.06 bpw ternary) hits **`18.28 tok/s` at `p = 1` (`54.7 ms`)** and **`16.80 tok/s` decode sample** (`2.65×` faster than warm `Q4_0`), yet trails `Q4_0_emb4` at `p = 8` (`268.7 ms` vs `147.8 ms`).
5. **Android Systems Bottlenecks (`--poll 0`, Background `imanager`, `llama.cpp` Speculative Rollback Bug):**
   - `--poll 0` dropped decode **3.5×** (`5.58 → 1.60 tok/s`) across `~112` thread barriers/token.
   - Background `com.vivo.imanager:releasable` (`178% CPU`) + `zram` pressure degraded decode to `3–6 tok/s`.
   - `llama-cli --spec-type ngram-simple` (`v_ng.txt`) achieved `69.8%` acceptance (`37/53`) yet dropped to `6.94 tok/s` (`5.7 tok/s` when capped at `M=8`) because: (a) uncapped `#draft=48` spilled L3 and computed `48×65,536` `Q6_K` logits (`12 MB` buffer), and (b) `restoring speculative checkpoint (0.157 MiB)` discarded verified states and **re-evaluated all 33 accepted tokens a second time (`3,714 ms` wasted)**.

---

## 2. Falsified Hypotheses vs. Validated Levers (Phase 2 PyTorch & GGUF Profiling)

| Hypothesis Tested | Measured Result | Verdict |
| :--- | :--- | :--- |
| **RHT (Hadamard) for 2-bit `LFM2.5`** | Weight kurtosis is already Gaussian (`3.12–3.46`); `2b_RHT = 8.11 dB` vs `2b_noRHT = 8.16 dB` | **Falsified** (`0` gain) |
| **Zero-Shot Early Exit (`LayerSkip`-style)** | `rel_delta_norm = 0.61–1.08` across all 16 layers; agreement: L5=`0%`, L7=`0%`, L9=`3.1%`, L11=`10.4%`, L13=`58.3%` | **Falsified** (anti-redundant 16-layer geometry) |
| **Skipping 5 or 8 Conv-Block FFNs** | `skip_5_conv_ffns`: `α = 0.4167` (`τ(4)=1.69`); `skip_8`: `α = 0.0000` | **Falsified** |
| **Training-free 2-bit FFN draft (`ffn_q2_g32`)** | `α = 0.6354` (`τ(4)=2.46`) with `~470 MB` draft → `~7.7 tok/s` (`0.66×`) | **Falsified** (fails break-even bound) |
| **LM-Head SVD / Cauchy-Schwarz Safe-Screening** | `SVD rank 128 = 30.5%` energy; `Q2` Cauchy-Schwarz retains `86%–98%` of 65K rows at `cos=0.25–0.35` | **Falsified** (too high-rank) |
| **Static Hot-Neuron Permutation (`PowerInfer`-style)** | Held-out top-50% energy stays `55.9%–61.5%` across layers `0..14` (only layer 15 = `73.4%`) | **Falsified for static** (sparsity is input-dynamic!) |
| **Dynamic SwiGLU `64`-Channel Tile Pruning** | `73.0%–92.3%` elements `< 5%` max; unclustered `top-50%` `64`-tile mask gets **`α = 0.7083`** (`83.3%` code, `79.2%` JSON) | **Validated** (needs lightweight dynamic tile predictor!) |
| **`Q3` FFN (`ffn_q3_g32`) & `Q4_0` LM-Head** | `ffn_q3_g32`: **`α = 0.9062`** (`τ(4)=4.15`); `Q4_0 FFN + Q4_0 LM-head`: **`α = 0.9271`** (`-32.4%` `p=4` latency!) | **Validated** |

---

## 3. Mathematical Proofs & Speedup Bounds

### Theorem 1 (L3-Bounded Verification Cost Law)
Let $M_{\text{verify}}$ be the verification bytes streamed from LPDDR4X at sustained bandwidth $B_{\text{eff}}$. Inside Helio G85's `1 MB` L3 cache ($B = K+1 \le 8$, intermediate `[B, 8192]` FFN activations $\le 256\text{ KB}$ FP32), verification latency follows:
$$T_{\text{verify}}(K+1) = \frac{M_{\text{verify}}}{B_{\text{eff}}} + K \cdot c_{\text{tok}}, \quad c_{\text{tok}} \approx 11.5\text{ ms/tok (Q6\_K head)} \text{ or } \sim 2\text{--}10\text{ ms/tok (Q4\_0 head)}$$
For $K+1 = 16$, `[16, 8192]` exceeds per-core L2/L3 and $c_{\text{tok}}$ rises $+54\%$ to $18.5\text{ ms/tok}$. Hence optimal batch verification horizon satisfies **$K^* \le 7$**.

### Theorem 2 (Mobile CPU Speculative Break-Even Law)
Under i.i.d. draft-target acceptance $\alpha$, expected accepted tokens + 1 bonus token is $\tau(K) = \frac{1 - \alpha^{K+1}}{1 - \alpha}$. Achieving speedup $S = \text{TPS}(K) / \text{TPS}_{\text{dense}} > 1$ requires:
$$M_{\text{draft}} < B_{\text{eff}} \cdot \left(\frac{\tau(K) \cdot T_0}{S \cdot K} - \frac{T_0}{K} - c_{\text{tok}} - T_{\text{comp,draft}}\right)$$
Evaluating with $T_0 = 86.1\text{ ms}$, $B_{\text{eff}} = 8.05\text{ GB/s}$, $K = 4$, $\alpha = 0.80$ ($\tau = 3.36$):
- **External 350M / 2-bit full draft ($M_{\text{draft}} = 220\text{--}310\text{ MB}$):** yields **`0.96×–1.12×`** (cannot hit `1.5×`).
- **To reach `2.0×+` (`≥ 23.2 tok/s`) losslessly:** requires **$M_{\text{draft}} \le 15\text{ MB}$** (`~1.5–2 ms/tok`, e.g., 1-layer bottleneck MTP/EAGLE + `Hot-Vocab`) **or** zero-weight lookup ($M_{\text{draft}} \approx 0$).

### Theorem 3 (Zero-Snapshot Markov-2 ShortConv Rollback)
In LFM2.5, 10 of 16 blocks use causal depthwise ShortConv with `l_cache = 3`. State at token $t+a$ depends strictly on $(z_{t+a}, z_{t+a-1})$ (`2 × 2048 × 2B = 8 KB/layer`, `80 KB` total across all 10 layers — fits in L1/L2). During batched $K$-token verification, all $K$ pre-conv vectors $Z_{t:t+K}$ are already materialized inside a $(K+2) \times 2048$ ring buffer. Rewinding to any accepted prefix $a \in \{0,\dots,K\}$ is **$O(1)$ pointer arithmetic (`cursor = (cursor_0 + a) mod (K+2)`)** with **zero checkpoint allocation, zero copy, and zero re-evaluation**.

### Projected End-to-End Speedups (`LFM2.5-1.2B-Instruct`, `K=4`, `q40_emb4` Verify `~98 ms`)
1. **Path I-A (Markov-2 Ring Rollback + Zero-Cost Suffix/N-gram, Training-Free, Lossless on Grounded Tasks):**  
   At $\alpha = 0.70\text{--}0.85$ ($\tau = 2.8\text{--}3.7$): **`28.0–37.0 tok/s` (`2.4×–3.2×`)**.
2. **Path I-B (Markov-2 Ring Rollback + Distilled `15 MB` 1-Layer Bottleneck Drafter + `Hot-Vocab`, General Tasks):**  
   `4 × 2 ms + 98 ms = 106 ms` → at $\alpha = 0.75\text{--}0.85$: **`28.8–35.0 tok/s` (`2.5×–3.0×`)**.
3. **Path II (Single-Pass Dynamic `64`-Tile SwiGLU Predictor `top-50%` + `Q4_0` LM-Head):**  
   Drops `M_verify` from `659 MB → ~432 MB` (`~54 ms` DRAM time) → **`~18 tok/s` dense**; combined with Path I-B → **`~35–42+ tok/s` (`3.0×–3.6×`)**.

---

## 4. Literature Review & Novelty Gap Matrix

| Work | Venue / arXiv ID | Core Mechanism | Why It Falls Short on `LFM2.5` + Helio G85 |
| :--- | :--- | :--- | :--- |
| **LFM2 Technical Report** (Liquid AI) | `arXiv:2511.23404` (2025) | Hardware-in-the-loop hybrid: `10` ShortConv (`l_cache=3`) + `6` GQA blocks | Defines backbone; no speculative decoding, dynamic FFN sparsity, or LM-head compression |
| **MNN-LLM** (Wang et al., Alibaba) | `arXiv:2506.10443` (2025) | Block-64 HQQ 4-bit (`lm_quant_bit=4`), `C4` layout, QKV/Gate-Up fusion | Single-pass dense `B=1` still hits the `8.05 GB/s` (`~13–14 tok/s`) DRAM speed-of-light |
| **PowerInfer-2** (Xue et al.) | `arXiv:2406.06282` (2024) | Exploit static power-law hot neurons + neuron-cluster flash/DRAM split | Falsified on `LFM2.5`: static top-50% FFN energy is only `55.9%–61.5%` in layers `0..14` |
| **HeteroLLM** (Chen et al.) | `arXiv:2501.14794` (2025) | Partition tensors across mobile CPU + GPU + NPU | Helio G85 lacks an LLM NPU and shares a single `14.4 GB/s` bus + `1 MB` L3 |
| **LayerSkip** (Elhoushi et al.) & **FlexEE** | `arXiv:2404.16710` (ACL '24) / `arXiv:2609.17008` (ACL '26) | Early-exit self-speculation + shared LM head (FlexEE adds top-K vocab) | Zero-shot early exit fails completely on 16-block 1.2B (`0%–10%` at L5–L11); ignores ShortConv state |
| **VocabTrim** / **FR-Spec** (Zhao et al.) | `arXiv:2506.22694` / `arXiv:2502.14856` (2025) | Frequency-ranked shortlist LM-head for draft/speculative sampling | Requires empirical frequency permutation (raw BPE IDs `<2048` hit only `64.6%`); does not address `Q6_K` vs `Q4_0` `SDOT` repacking |
| **BitNest** & **RRQ** (Yang et al. / Luo et al.) | `arXiv:2610.02800` / `arXiv:2608.04048` (2026) | Nested bit-plane speculative drafting (`2b` draft, `2b+2b` verify) | Fails Mobile CPU Break-Even Law (`M_draft ≈ 300 MB` = `0.96×` on Helio G85); `Q2_K` dequant stalls `3.16×` |
| **DFlash / LiLiCorr** | `llama.cpp` / recent block-diffusion | Parallel block diffusion drafter conditioned on target hidden states | Closest to Path I-B! Adapting it to a `≤15 MB` corpus-shortlisted head + Markov-2 ShortConv rollback for mobile CPUs is open & novel |

---

## 5. Empirical Path I-A Validation on Vivo Y27 (2026-12-13)

Implemented standalone C++ runner [`markov_spec_bench.cpp`](file:///d:/Strawberries/fastest_mobile_llm_inference/src/markov_spec_bench.cpp) linked directly against prebuilt `b12728` `libllama.so`, setting `cparams.n_rs_seq = K` and `llama_memory_seq_rm(mem, 0, cur_pos + 1 + accepted, -1)` to bypass upstream `llama-cli`'s `common.h` `need_n_rs_seq()` omission.

### 5.1 Systems Discovery: `--lm-none` Cures 6 GB Android Flash-Eviction Stalls
Default `LLAMA_LOAD_MODE_AUTO` (`mmap`) keeps clean file-backed weights (`token_embd.weight`: `72–105 MB`) resident alongside ARMv8.2 online repacked buffers (`1,349–1,432 MB` total RSS). Under background app pressure (`MemFree < 100 MB`), Linux evicts clean `mmap` pages and triggers `pgmajfault` refaults from flash, collapsing decode to `3.94 tok/s`. On identical Prompt 4 isolated runs (`QAD-Q4_0_emb4`):

| Load Mode | Peak RSS | `pgmajfault` Delta | `workingset_refault_file` | Prompt 4 Decode |
| :--- | ---: | ---: | ---: | ---: |
| Default `mmap` (`AUTO`) | `1,349,376 kB` | `+1,156` | `+1,521` | `10.28 tok/s` (`3.94` under pressure) |
| **`--lm-none` (`NONE`)** | **`789,996 kB` (`-41.5%`)** | **`+37` (`-96.8%`)** | **`+42` (`-97.2%`)** | **`11.33 tok/s` (`+10.2%`)** |

### 5.2 Multi-Domain Session Results (`results/path1a_markov_spec_dbb9a82dc8.json`)
Benchmarked `6` prompts (JSON edit Turn 1, Code refactor Turn 1, Grounded QA Turn 1, Open Math Turn 1, plus schema/convention follow-up Turns 2) with `--lm-none -t 8 -c 2048 -n 96`. **Hard Pass Gate: `PASS`** (`0` `token_id_mismatches`, `0` `rollback_failures`, `actual_n_rs_seq == k_max` across all `48` runs).

On steady-clock `LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf` (`cpu0max: 1625 -> 1500 MHz`, `cpu6max: 1850 -> 1710 MHz`, `idle >= 691%/800%`, Peak RSS `803–805 MB`):

| Prompt / Workload | `dense_k0` | `suffix_only_k4` | `session_markov_k4` | `session_markov_k6` |
| :--- | ---: | ---: | ---: | ---: |
| `json_edit_t1` (67/71 tok) | `10.88 tok/s` | **`21.07 tok/s` (`1.94×`, `tau=2.84`)** | `20.73 tok/s` (`1.91×`) | `18.11 tok/s` (`1.67×`, `tau=3.23`) |
| `code_refactor_t1` (96 tok) | `8.27 tok/s` | **`14.94 tok/s` (`1.81×`, `tau=1.48`)** | `13.34 tok/s` (`1.61×`) | `11.48 tok/s` (`1.39×`) |
| `grounded_qa_t1` (96 tok) | `11.78 tok/s` | `11.11 tok/s` (`0.94×`, `tau=1.57`) | **`11.87 tok/s` (`1.01×`)** | `9.53 tok/s` (`0.81×`) |
| `open_math_t1` (96 tok) | `10.53 tok/s` | `11.05 tok/s` (`1.05×`, `tau=1.39`) | **`11.87 tok/s` (`1.13×`)** | `10.37 tok/s` (`0.99×`) |
| `json_edit_t2` (88 tok) | `11.34 tok/s` | **`12.12 tok/s` (`1.07×`)** | `10.45 tok/s` (`0.92×`) | `8.11 tok/s` (`0.72×`) |
| `code_refactor_t2` (96 tok) | `12.05 tok/s` | **`12.33 tok/s` (`1.02×`)** | `12.12 tok/s` (`1.01×`) | `11.41 tok/s` (`0.95×`) |
| **Aggregate (543 tok)** | **`10.62 tok/s`** | **`12.87 tok/s` (`1.212×`)** | **`12.59 tok/s` (`1.185×`)** | **`10.68 tok/s` (`1.005×`)** |

*(Note: in an isolated cool JSON-edit smoke test before thermal settling, `Q4_0_emb4` reached **`12.18 -> 24.63 tok/s` (`2.02×`, `tau=2.94`)**; on `QAD-Q4_0` with `Q6_K` head in `dbb9a82dc8`, `session_markov_k4` ran cleanly at **`10.67 tok/s`** (`19.72 tok/s` JSON edit), while `QAD-Q4_0` `dense_k0` (`6.93 tok/s`) and `suffix_only_k4` (`5.53 tok/s`, `post_idle=659%`) experienced transient OS background bursts on prompts `[1]` and `[5]`.)*

### 5.3 Precision-Gated Ablation & Handoff to Path I-B / Path II
1. **Zero drafter CPU bottleneck:** `MarkovSuffixSessionDrafter` spent `3.19–4.31 ms` total across `543` tokens (`< 0.01%` of decode latency).
2. **Precision dominates draft length:** `suffix_only_k4` (`184/428 = 43.0%` accept) beat `session_markov_k4` (`193/482 = 40.0%`; marginal session 2-gram precision only `9/54 = 16.7%`) and `session_markov_k6` (`208/630 = 33.0%`; marginal `K=5..6` yield `15/148 = 10.1%`). Unconfident speculative tokens pay batch verification cost without saving steps.
3. **Next frontier proven:** Because `O(1)` LFM2 RS rollback + `Q4_0` LM-head verification (`~785–805 MB` RSS) now works losslessly at `< 10%` batch overhead (`K=4`), replacing zero-parameter n-gram lookup on non-copy tasks (`tau ~ 1.39–1.57`) with **Path I-B** (`<= 15 MB` neural drafter + suffix hybrid targeting `alpha = 0.75–0.85` across open text/math) and **Path II** (`64`-tile SwiGLU predictor) directly targets `28–42+ tok/s`.

---

## 6. Empirical Path I-B: `LFM-TinyDraft-1L` & NEON `p=4` Tile Alignment (2026-12-13)

### 6.1 Architecture, Distillation & On-Policy `Hot-Vocab`
- **Model (`tinydraft_1l_d384_v16384.bin`, `12.952 MiB` / `13,580,840` B):** 1-layer causal GQA (`d_draft=384`, `n_heads=6`, `n_kv=2`, `head_dim=64`, `rope_theta=1e6`) + SwiGLU (`d_ffn=1024`) + factorized `d_tok=64` embeddings + `Hot-Vocab` (`V_hot=16,384`) trained with `0.65` top-8 KL + `0.35` CE in `train_tinydraft_1l.py`.
- **Teacher Feature Extraction (`extract_teacher_features.cpp`):** Reused exact `QAD-Q4_0_emb4` layer-15 hidden states via `llama_set_embeddings_layer_inp(ctx, 15, true)` across `565` train sequences (`505` domain + `60` on-policy greedy `QAD-Q4_0_emb4` completions) and `195` held-out validation sequences (`0` benchmark prompt leakage). Re-ranking `Hot-Vocab` with `25×` on-policy weight cut held-out OOV (`oov_s0_frac`) to `0.0227`.
- **Validation Fidelity (`tinydraft_1l_train_summary.json`):** `fp32_val mean_tau = 1.9266`, `int8_val mean_tau = 1.9248` (`99.9%` int8 retention), `73.1%` acceptance (`11,301/15,457`) at `p >= 0.40`. C++ `check_tinydraft_parity.exe` (`-7.5f` logit early-filter, NEON `vdotq_s32`) matched PyTorch 4/4 greedy tokens (`730,898,522,898`).

### 6.2 Silicon Discovery: `p mod 4` Verification Sawtooth & Core Isolation (`-t 6 fc`)
Direct verification profiling (`probe_batch`, `QAD-Q4_0_emb4`, `-t 6 --taskset fc`, `all logits=1`) exposed a sharp non-monotonic sawtooth caused by `libggml-cpu-android_armv8.2_2.so`'s 4-row (`M=4`) repacked `Q4_0` NEON `sdot` kernel:

| Verify Batch (`p = 1 + k`) | `use_h15=0` (`ms`) | `use_h15=1` (`ms`) | Hardware Microkernel Regime |
| :--- | ---: | ---: | :--- |
| **`p = 1` (`k = 0`)** | `88.99` | **`87.55`** | Fast `M=1` GEMV baseline (`0 ms` `h15` penalty) |
| `p = 2` (`k = 1`) | `144.03` | `144.71` | Half-empty GEMM stall (`+57.16 ms` for 1 draft) |
| `p = 3` (`k = 2`) | `188.89` | `192.48` | Unaligned 2–3 pass fallback (`+104.93 ms`!) |
| **`p = 4` (`k = 3`)** | `131.78` | **`124.60`** | **Exact 1× 4-row `sdot` tile (`67.88 ms` faster than `p=3`!)** |
| `p = 5` (`k = 4`) | `186.39` | `188.64` | 1× 4-row tile + 1× remainder pass (`+64.04 ms`!) |

Adding `--tile-pad` (`k = 3`, snapping proposals to `0` or `3`) plus Bellman expected-bonus gating `E_acc = p_0 + p_0 p_1 + p_0 p_1 p_2 >= 1.25` (with early exit at steps `0` and `1`) keeps every verification step in `{p=1, p=4}`. Combined with `-t 6 --taskset fc` (isolating Android `audioserver`/`googlequicksearchbox` background load to little cores `0–1`, yielding `11.56 tok/s` vs `10.45` on `-t 8 ff` and `10.37` on `-t 4 f0`), ABBA interleaved runs achieved zero errors and consistent speedups:

### 6.3 Verified ABBA Results (`results/path1b_tinydraft_47778976df.json`)
`LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf` (`--lm-none`, `-t 6`, `taskset fc`, `c0max >= 1625 MHz`, `c6max >= 1850 MHz`, `mem_avail >= 2.1 GB`, `idle >= 680%`, **`HARD_PASS_GATE=PASS`**, `0` greedy token mismatches, `0` rollback failures):

| Configuration | Aggregate `tok/s` | Speedup | `mean_tau` | Accepted / Proposed | `draft_ms` | Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_k0` | `10.19 tok/s` | `1.000×` | `1.000` | `0 / 0` | `0.00 ms` | `802,228 KB` |
| `path1a_suffix_k4` | `12.48 tok/s` | `1.225×` | `1.517` | `184 / 428` | `3.27 ms` | `803,968 KB` |
| `path1a_k3_tile` | `13.48 tok/s` | `1.322×` | `1.471` | `173 / 356` | `3.45 ms` | `803,760 KB` |
| `path1b_hybrid_k4` *(ablation)* | `8.79 tok/s` | `0.863×` | `1.853` | `249 / 1155` | `2,296.29 ms` | `823,928 KB` |
| **`path1b_tile_k3`** *(winner)* | **`14.81 tok/s`** | **`1.453×`** | **`1.675`** | **`218 / 473`** | **`1,377.76 ms`** | **`822,388 KB`** |

Per-domain breakdown for `path1b_tile_k3` vs `dense_k0`:
- `json_edit_t1`: **`23.91 tok/s`** (`2.157×`, `tau=3.087`, `48/63`)
- `code_refactor_t1`: **`15.60 tok/s`** (`1.428×`, `tau=1.778`, `42/84`)
- `grounded_qa_t1`: **`14.96 tok/s`** (`1.510×`, `tau=1.714`, `39/87`)
- `open_math_t1`: **`14.53 tok/s`** (`1.698×`, `tau=1.655`, `37/81`)
- `json_edit_t2`: **`12.43 tok/s`** (`1.145×`, `tau=1.375`, `24/90`)
- `code_refactor_t2`: **`12.90 tok/s`** (`1.220×`, `tau=1.412`, `28/68`)

---

## 7. Empirical Path II Findings: Hardware Kernel Walls & Falsification of Zero-Shot FFN Sparsity Under `M=4` Verify (`2026-12-15`)

Full quantitative data recorded in `d:\Strawberries\fastest_mobile_llm_inference\results\path2_sparsity_gate_summary.json`.

### 7.1 Milestone 1 & 1B: On-Device `lfm2moe`, Custom NEON `Q4_0_4x4`, and `b12728` Sub-4-Bit Silicon Probes
Tested directly on Vivo Y27 (`V2249`, `-t 6`, `taskset fc`, `--lm-none`):
1. **`lfm2moe` (`ggml_mul_mat_id`) Stalls at `p=4`:** Native token-level routing in `llama.cpp b12728` (`n_rs_seq=3`, `layer_inp(15)`) degraded `M=4` verify latency across all expert granularities: Dense `Q4_0_emb4`: `p=1 97.99 ms`, **`p=4 118.40 ms`** vs `E=8 k=4` (`p=1 78.61 ms`, **`p=4 168.55 ms`**, `+42.4%`), `E=16 k=8` (`130.59 / 147.22 ms`, `+24.3%`), and `E=32 k=16` (`98.29 / 171.96 ms`, `+45.2%`).
2. **Custom Dynamic-Queue ARMv8.2 `Q4_0_4x4` `vdotq_s32` Scales Linearly (`bench_neon_sparse_gemm`):** Across `16` layers × `128 × 64` tiles (`432 MiB`): `128/128`: `83.81 ms (m=1)` / `116.89 ms (m=4)` -> `80/128 (62.5%)`: `55.48 ms` / `73.23 ms` -> **`64/128 (50%)`: `46.14 ms (-45.0%)` / `58.97 ms (-49.6%)`**.
3. **Why Built-In Sub-4-Bit Kernels & Custom `Q2_4x64` Fail at `p=4`:**
   - Requantizing FFN weights into `b12728` sub-4-bit types (`Q2_0` `445.25 MiB`, `Q2_K` `481.25 MiB`, `Q3_K` `559.25 MiB`) collapsed `-k 3` speed from **`20.51 tok/s`** (`QAD-Q4_0_emb4`) to **`6.42–7.65 tok/s`** (`2.68×–3.19×` slower) because non-`Q4_0` blocks bypass `b12728`'s repacked `4×4` `vdotq_s32` kernels.
   - Custom `Q4+Q2_4x4` (`Q2_4x64`) accelerated `m=1` FFN linearly (`97.89 ms -> 48.71 ms` at `288 MiB`, `35.76 ms` at `240 MiB`), but at `m=4` `Q2_4x64` (`0/128 Q4`) took `95.84 ms` due to unpacking/arithmetic ops (`4 × 6.44B` ops across `6` cores), whereas hoisting unpacking spilled NEON registers (`157.19 ms`).
   - Re-profiling `QAD-Q4_0_emb4` across `p=1..8` (`all_lg=1`, warm clocks `950/1176 MHz`) confirmed `p=4` (`133.39 ms`) is a narrow `4`-row hardware optimum vs `p=2 (181.85 ms)`, `p=3 (279.94 ms)`, `p=5 (218.18 ms)`, `p=6 (793.44 ms)`, and `p=8 (285.78 ms)`.

### 7.2 Milestone 2: Co-Activation Clustering, `TilePredictor`, and `Batch-Union M=4` Falsification Gate
Using `path2_gguf_lab.exe` (`7,138` calibration tokens from `corpus_train.bin`) and `train_path2_predictors.py` (`r=64` bottleneck `int8` predictor, `L0` kept dense):
- **Co-Activation Clustering (`P_elem` vs `P_blk32` vs `P_id`):** Element-level balanced clustering lifted mean top-50% SwiGLU energy capture on held-out tokens (`L01..L15`) dramatically (`66.6–79.0%` `P_id` -> `72.8–93.5%` `P_elem`), whereas `32`-channel contiguous block clustering (`P_blk32`) barely improved (`+0.001–0.009`). `TilePredictor` (`r=64`) achieved `78–90%` oracle set recall.
- **Held-Out Quality & `Batch-Union M=4` Collapse (`QAD-Q4_0_emb4` GGUF, `dense_val_195 = 4.2623`):**

| Configuration (`L0` dense unless noted) | `val_seqs` | `val_ppl` | `top1_parity` | `e_keep` | `Batch-Union` (`union_act`) | Task & Reasoning Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `dense_s40` *(baseline)* | 40 | **`4.7544`** | `1.0000` | `1.0000` | `1.0000` | Clean JSON / Code / QA / Math |
| `oracle_elem_k64` (`50%`, `M=1`) | 40 | `5.7136` *(+20.2%)* | `0.7867` | `0.7649` | `0.5000` | Fails `open_math_t1` (`1 MB = 1,000 tokens`) |
| `dense_s16` *(baseline)* | 16 | **`5.5816`** | `1.0000` | `1.0000` | `1.0000` | Clean JSON / Code / QA / Math |
| `pred_elem_k80_m1` (`62.5%`, `int8`) | 16 | `7.2355` *(+29.6%)* | `0.7516` | `0.7940` | `0.6250` | Fails `open_math_t1` (`420 MB = 420k B`) |
| `pred_elem_k80_m4` (`62.5%`, `M=4`) | 16 | `5.9731` *(+7.0%)* | `0.8751` | `0.7980` | **`0.8429`** | Inflated to `84.3%` (~11% whole-model saving) |
| `pred_elem_k96_m1` (`75.0%`, `int8`) | 16 | `6.1099` *(+9.5%)* | `0.8218` | `0.8716` | `0.7500` | High PPL delta |
| `pred_elem_k96_m4` (`75.0%`, `M=4`) | 16 | `5.6842` *(+1.8%)* | `0.9179` | `0.8737` | **`0.9314`** | Inflated to `93.1%` (~4.9% saving) |
| `graduated` (`L6-11 k96, L12-15 k64`, `M=4`) | 16 | `6.0486` *(+8.4%)* | `0.9018` | `0.8341` | **`0.8397`** | Only ~10% model active saving |
| `deep80` (`L0-7` dense, `L8-15 k80`, `M=4`) | 16 | `5.8027` *(+4.0%)* | `0.9018` | `0.8207` | **`0.8416`** | Only ~7.9% saving; minor code slip (`req.get`) |

- **Why Compact `1.2B` `QAD` SwiGLU Resists Post-Hoc Compression/Recovery (`L04` Rel L2 Error):** Even after linear low-rank bypass (`r=128`: `0.513 -> 0.493` at `k=64`), 160-step Adam STE on static `5120`-width pruning (`0.386 -> 0.288`), or closed-form Cholesky `GPTQ + FWHT` (`Q4: 0.0960`, `Q3: 0.1694`, `Mix50Q4_50Q2: 0.3321`, `Pure_Q2: 0.5555`), non-`Q3+` regimes retain 2–4× the layerwise distortion of baseline `Q4_0` (`0.136`), while `Q2`/`Q3` lack `M=4` SDOT speedup on `mt6768`. Consequently, the Path II sparsity runner was halted before mobile export and `Path I-B` (`14.81 tok/s`, lossless) remains active.
