# Vivo Y27 (`V2249`) Benchmark Report — `LFM2.5-1.2B-Instruct`

- **Device:** Vivo Y27 4G (`V2249`), MediaTek Helio G85 (`mt6768`), Android API 35
- **CPU:** `6× Cortex-A55 @ 1.8 GHz` + `2× Cortex-A75 @ 2.0 GHz` (all 8 cores support `asimddp` DotProd & `asimdhp` FP16)
- **RAM:** 6 GB LPDDR4X (`5,863,512 kB` total; ~2.4–2.6 GB `MemAvailable` during runs)
- **Runtime:** `ggml-org/llama.cpp` `b12728` (`libggml-cpu-android_armv8.2_2.so`, online repacking `repack: true`)

## 1. Core Affinity & Thread Sweep (`QAD-Q4_0`, `p=128`, `n=128`, `r=3`, `-fa on`, `-lm mmap`)

| Case ID | Affinity (`taskset`) | Threads | Prefill (`tok/s`) | Decode (`tok/s`) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `q4_0_a75_t2` | `c0` (`2× A75` only) | 2 | 22.73 | 9.13 | Conventional "big-core only" baseline |
| `q4_0_all_t2` | `ff` (all 8 cores) | 2 | 20.50 | 8.91 | Unpinned 2 threads |
| `q4_0_all_t4` | `ff` (all 8 cores) | 4 | 33.33 | 9.31 | High variance on sample 1 (`stddev=2.16`) |
| `q4_0_a75_a55_t4` | `f0` (`2× A75 + 2× A55`) | 4 | 36.26 | 11.00 | Clean 4-core pinning |
| `q4_0_all_t6` | `ff` (all 8 cores) | 6 | 46.44 | 10.44 | Near peak decode on warm samples (`11.47`) |
| **`q4_0_all_t8`** | **`ff` (all 8 cores)** | **8** | **57.13** | **11.11** | **Phase 1 winner (+151% prefill, +22% decode vs `t2`)** |

## 2. Backend Flags, Load Modes & Quantization (`-t 8`, `taskset ff`)

| Case ID | Model | Settings | Prefill (`tok/s`) | Decode (`tok/s`) | Battery Temp |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `q4_0_best_fa_off` | `QAD-Q4_0` | `-fa off`, `-lm mmap` | 53.02 | 11.25 | 31.3 → 31.2°C |
| `q4_0_best_lm_none` | `QAD-Q4_0` | `-fa on`, **`-lm none`** | 57.14 | **11.47** | 31.2 → 31.2°C |
| `q4_0_best_lm_dio` | `QAD-Q4_0` | `-fa on`, **`-lm dio`** | **57.81** | 11.44 | 31.2 → 31.5°C |
| `q4_0_best_ub256` | `QAD-Q4_0` | `-fa on`, `-ub 256` | **57.87** | 11.08 | 31.5 → 31.6°C |
| `q4_0_best_p512_r5` | `QAD-Q4_0` | `p=512`, `r=5` (thermal) | 56.61 | **11.61** *(samples: 12.27, 12.31, 12.28, 9.26, 11.95)* | 31.6 → 31.9°C |
| `q4_km_best_p128` | `Q4_K_M` | `p=128`, `-fa on` | 43.38 | 10.83 | 31.9 → 32.2°C |
| `q4_km_best_p512` | `Q4_K_M` | `p=512`, `-fa on` | 39.28 | 11.50 | 32.5 → 32.4°C |

## 3. End-to-End Inference (`llama-completion`): Critical `-c 2048` Context Discovery

| Run | Context (`-c`) | Model Load Time | Prompt Eval | Eval (Decode) | Peak RSS (`VmHWM`) | Output |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Default `n_ctx` | `128,000` | 8,421 ms | 25.47 tok/s | 4.89 tok/s | **2,607.6 MB** (`2,670,136 KB`) | `17 * 24 = 408` (correct) |
| **Tuned `-c 2048`** | **`2,048`** | **3,706 ms** | **35.13 tok/s** | **8.97 tok/s** | **1,378.4 MB** (`1,411,480 KB`) | `17 * 24 = 408` (correct) |

## 4. Recommended Winning Configuration
- **Model:** `LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf` (695.8 MB; +31.7% faster prefill than `Q4_K_M` at `p=128`, and QAD-trained for `Q4_0` fidelity)
- **Flags:** `-t 8 -c 2048 -fa on -lm none` (or `-lm dio` / `-lm mmap` for instant load)
