# Upstream `ggml-org/llama.cpp` Contributions (`b12728` on Android ARMv8.2 / LFM2.5)

Ready-to-file issue/PR writeups backed by reproducible measurements on **Vivo Y27 4G (`V2249`, MediaTek Helio G85 `mt6768`, 6 GB LPDDR4X, Android API 35)** running `ggml-org/llama.cpp` **`b12728`** (`libggml-cpu-android_armv8.2_2.so`, `asimddp` + `asimdhp`, `repack: true`) with **`LiquidAI/LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf`** (`628.25 MiB`, `10` ShortConv + `6` GQA blocks).

---

## 1. Performance Issue / PR: ARMv8.2 `Q4_0_4x4` `p mod 4` Remainder Stall (`p=2, 3, 5, 6`)

### Summary
On ARMv8.2-A (`asimddp`), `ggml_gemm_q4_0_4x4_q8_0` exhibits a sharp non-monotonic latency sawtooth when `n_tokens` (`p`) is not a multiple of `4`. Unaligned speculative verification batches (`p = 2, 3, 5, 6`) are **50%–230% slower** than `p = 4` (`1×` full 4-row `sdot` tile).

### Repro Environment
- **Build:** `llama.cpp` `b12728` (`aarch64-android`), `libggml-cpu-android_armv8.2_2.so`
- **Flags:** `-t 6`, `taskset fc` (isolating 4× A55 + 2× A75), `--lm-none` (`LLAMA_LOAD_MODE_NONE`), `cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED`
- **Model:** `LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf` (all `Q4_0` tensors repacked to `q4_0_4x4`)

### Empirical Data (`all logits=1`)
| Batch `p` (`1 + k`) | Isolated `ms` (cool, `use_h15=1`) | Warm `ms` (`950/1176 MHz`) | Behavior |
| ---: | ---: | ---: | :--- |
| **`1` (`k=0`)** | `87.55` | `121.03` | Fast `M=1` GEMV |
| `2` (`k=1`) | `144.71` | `181.85` | Unaligned remainder stall (`+65%` vs `p=1`) |
| `3` (`k=2`) | `192.48` | `279.94` | Unaligned remainder stall (`+120%` vs `p=1`) |
| **`4` (`k=3`)** | **`124.60`** | **`133.39`** | **Exact `1×` 4-row `sdot` tile (`67.88 ms` faster than `p=3`!)** |
| `5` (`k=4`) | `188.64` | `218.18` | `4×4` tile + scalar/remainder pass |
| `6` (`k=5`) | — | `793.44` | Severe unaligned fallback |
| `8` (`k=7`) | — | `285.78` | `2×` `4×4` tiles |

### Proposed Fix / Upstream Contribution
1. **Kernel (`ggml-cpu`):** Pad/mask `p=2, 3` batches inside `ggml_gemm_q4_0_4x4_q8_0` to execute the `M=4` tile (discarding unused output columns) instead of falling back to slow scalar/remainder loops.
2. **Speculative (`llama-speculative` / `common`):** Add an optional `--tile-pad` (`p mod 4 == 0`) alignment mode for ARMv8.2 `Q4_0_4x4` targets; snapping `k_max=3` (`p=4`) lifted our end-to-end speculative throughput from `12.48 tok/s` to `13.48 tok/s` (suffix) and `14.81 tok/s` (neural drafter).

---

## 2. Bug Report: `lfm2moe` `GGML_ASSERT(obj_new)` (`ggml.c:1829`) for `dense_lead <= 5` & `ggml_mul_mat_id` `p=4` Fragmentation

### Summary
1. **Crash:** Converting `LFM2.5-1.2B` to `lfm2moe` GGUF and loading it in `b12728` triggers `ggml.c:1829: GGML_ASSERT(obj_new)` whenever `lfm2.leading_dense_block_count <= 5` (`dense_lead >= 6` succeeds).
2. **Performance:** Even with `dense_lead >= 6`, `ggml_mul_mat_id` token-level routing fragments `p = 4` verify batches on ARMv8.2:
   - Dense `QAD-Q4_0_emb4`: `p=1: 97.99 ms`, **`p=4: 118.40 ms`**
   - `lfm2moe E=8 k=4`: `p=1: 78.61 ms`, **`p=4: 168.55 ms`** (`+42.4%` slower)
   - `lfm2moe E=16 k=8`: `p=1: 130.59 ms`, **`p=4: 147.22 ms`** (`+24.3%` slower)
   - `lfm2moe E=32 k=16`: `p=1: 98.29 ms`, **`p=4: 171.96 ms`** (`+45.2%` slower)

---

## 3. Android 6 GB Memory & LFM2 Hybrid Speculative Rollback Notes

### Summary
1. **`LLAMA_LOAD_MODE_NONE` (`--lm-none`) for `6 GB` Android:** Default `mmap` keeps both file-backed weights and online-repacked `q4_0_4x4` buffers resident, inflating Peak RSS to `1,349,376 KB` with `1,156` `pgmajfault` (collapsing decode to `3.94 tok/s` under memory pressure). Using `LLAMA_LOAD_MODE_NONE` cuts Peak RSS by **`-41.5%`** (`789,996 KB`) and `pgmajfault` by **`-96.8%`** (`37`).
2. **LFM2 Hybrid ShortConv + GQA Speculative Rollback:** Setting `cparams.n_rs_seq = K` with `llama_memory_seq_rm(mem, 0, cur_pos + 1 + accepted, -1)` enables `O(1)` 3-slot ShortConv ring-buffer rollback (`0` rollback failures, `100%` bit-for-bit greedy parity across `48` multi-turn runs), bypassing the upstream `llama-cli` `ngram-simple` double-eval/RS-checkpoint issue.
