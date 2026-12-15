# Test Execution Log

## 2026-11-25 23:00 (+05:30) — `testing/run_all_test_scripts.sh`
- **Command:** `& "C:\Program Files\Git\bin\bash.exe" "d:/Strawberries/fastest_mobile_llm_inference/testing/run_all_test_scripts.sh"`
- **Outcome:** `PASS` (exit code `0`)
- **Output:**
  ```text
  test_absolute_paths_exist (testing.test_bench_parser.TestBenchHarness.test_absolute_paths_exist) ... ok
  test_saved_benchmark_results_valid (testing.test_bench_parser.TestBenchHarness.test_saved_benchmark_results_valid) ... ok

  ----------------------------------------------------------------------
  Ran 2 tests in 0.002s

  OK
  ```
- **On-Device Benchmark Correlation ID:** `51fbf7197a8f` (`results/vivo_y27_bench_51fbf7197a8f.json`) + `-c 2048` end-to-end verification (`RC=0`, `PEAK_RSS_KB=1411480`).

## 2026-12-13 15:21 (+05:30) — `testing/run_all_test_scripts.sh`
- **Command:** `& "C:\Program Files\Git\bin\bash.exe" "d:/Strawberries/fastest_mobile_llm_inference/testing/run_all_test_scripts.sh"`
- **Outcome:** `PASS` (exit code `0`)
- **Output:**
  ```text
  test_absolute_paths_exist (testing.test_bench_parser.TestBenchHarness.test_absolute_paths_exist) ... ok
  test_phase2_profile_and_roofline_proofs (testing.test_bench_parser.TestBenchHarness.test_phase2_profile_and_roofline_proofs) ... ok
  test_saved_benchmark_results_valid (testing.test_bench_parser.TestBenchHarness.test_saved_benchmark_results_valid) ... ok

  ----------------------------------------------------------------------
  Ran 3 tests in 0.014s

  OK
  ```
- **Phase 2 Profile:** `results/lfm25_bottleneck_profile_93c7e04feb.json` (`16` layers profiled + 8 draft variants).

## 2026-12-13 16:27 (+05:30) — `testing/run_all_test_scripts.sh`
- **Command:** `& "C:\Program Files\Git\bin\bash.exe" "d:/Strawberries/fastest_mobile_llm_inference/testing/run_all_test_scripts.sh"`
- **Outcome:** `PASS` (exit code `0`)
- **Output:**
  ```text
  test_absolute_paths_exist (testing.test_bench_parser.TestBenchHarness.test_absolute_paths_exist) ... ok
  test_path1a_markov_spec_results_and_exact_gate (testing.test_bench_parser.TestBenchHarness.test_path1a_markov_spec_results_and_exact_gate) ... ok
  test_phase2_profile_and_roofline_proofs (testing.test_bench_parser.TestBenchHarness.test_phase2_profile_and_roofline_proofs) ... ok
  test_saved_benchmark_results_valid (testing.test_bench_parser.TestBenchHarness.test_saved_benchmark_results_valid) ... ok

  ----------------------------------------------------------------------
  Ran 4 tests in 0.009s

  OK
  ```
- **On-Device Path I-A Validation:** `results/path1a_markov_spec_dbb9a82dc8.json` (`HARD_PASS_GATE=PASS`; `48/48` prompt runs matched `dense_k0` `token_ids` bit-for-bit, `rollback_failures=0`, `QAD-Q4_0_emb4 suffix_only_k4` `12.87 tok/s` / `1.212x` avg, `21.07 tok/s` JSON edit, `785 MiB` Peak RSS under `--lm-none`).

## 2026-12-13 21:28 (+05:30) — `testing/run_all_test_scripts.sh`
- **Command:** `& "C:\Program Files\Git\bin\bash.exe" "d:/Strawberries/fastest_mobile_llm_inference/testing/run_all_test_scripts.sh"`
- **Outcome:** `PASS` (exit code `0`)
- **Output:**
  ```text
  test_absolute_paths_exist (testing.test_bench_parser.TestBenchHarness.test_absolute_paths_exist) ... ok
  test_path1a_markov_spec_results_and_exact_gate (testing.test_bench_parser.TestBenchHarness.test_path1a_markov_spec_results_and_exact_gate) ... ok
  test_path1b_tinydraft_model_train_and_abba_gate (testing.test_bench_parser.TestBenchHarness.test_path1b_tinydraft_model_train_and_abba_gate) ... ok
  test_phase2_profile_and_roofline_proofs (testing.test_bench_parser.TestBenchHarness.test_phase2_profile_and_roofline_proofs) ... ok
  test_saved_benchmark_results_valid (testing.test_bench_parser.TestBenchHarness.test_saved_benchmark_results_valid) ... ok

  ----------------------------------------------------------------------
  Ran 5 tests in 0.053s

  OK
  ```
- **On-Device Path I-B Validation:** `results/path1b_tinydraft_47778976df.json` (`HARD_PASS_GATE=PASS`; `-t 6 --taskset fc`; `path1b_tile_k3` `14.81 tok/s` / `1.453x` vs `10.19 tok/s` `dense_k0`, `tau=1.675`, `218/473` accepts, `822,388 KB` Peak RSS, `0` token mismatches, `0` rollback failures; trained drafter `models/tinydraft_1l_d384_v16384.bin` `13,580,840` B / `12.952 MiB`, `int8_val mean_tau=1.9248`).

## 2026-12-15 11:27 (+05:30) — `testing/run_all_test_scripts.sh`
- **Command:** `& "C:\Program Files\Git\bin\bash.exe" "d:/Strawberries/fastest_mobile_llm_inference/testing/run_all_test_scripts.sh"`
- **Outcome:** `PASS` (exit code `0`)
- **Output:**
  ```text
  test_absolute_paths_exist (testing.test_bench_parser.TestBenchHarness.test_absolute_paths_exist) ... ok
  test_path1a_markov_spec_results_and_exact_gate (testing.test_bench_parser.TestBenchHarness.test_path1a_markov_spec_results_and_exact_gate) ... ok
  test_path1b_tinydraft_model_train_and_abba_gate (testing.test_bench_parser.TestBenchHarness.test_path1b_tinydraft_model_train_and_abba_gate) ... ok
  test_path2_sparsity_gate_summary (testing.test_bench_parser.TestBenchHarness.test_path2_sparsity_gate_summary) ... ok
  test_phase2_profile_and_roofline_proofs (testing.test_bench_parser.TestBenchHarness.test_phase2_profile_and_roofline_proofs) ... ok
  test_saved_benchmark_results_valid (testing.test_bench_parser.TestBenchHarness.test_saved_benchmark_results_valid) ... ok

  ----------------------------------------------------------------------
  Ran 6 tests in 0.060s

  OK
  ```
- **Path II Milestone 1–2 Gate Summary:** `results/path2_sparsity_gate_summary.json` (`VERDICT=FALSIFIED_ZERO_SHOT_FFN_SPARSITY_AT_M4`; device `lfm2moe p=4` `+24.3%..+45.2%` slower; custom NEON `Q4_0_4x4` `-45.0%` `m=1` / `-49.6%` `m=4`; `b12728` `Q2_0`/`Q2_K`/`Q3_K` `6.42–7.65 tok/s` vs `20.51 tok/s` `Q4_0_emb4`; PC gate `oracle_elem_k64` `val_ppl` `4.7544 -> 5.7136`, `pred_elem_k80_m4` `union_act=0.8429` (`val_ppl` `5.5816 -> 5.9731`, `M=1: 7.2355`); `Path I-B` `14.81 tok/s` preserved as active baseline).

## 2026-12-15 16:02 (+05:30) — `testing/run_all_test_scripts.sh` + Live App Verification
- **Command:** `& "C:\Program Files\Git\bin\bash.exe" "d:/Strawberries/fastest_mobile_llm_inference/testing/run_all_test_scripts.sh"`
- **Outcome:** `PASS` (exit code `0`)
- **Output:**
  ```text
  test_absolute_paths_exist (testing.test_bench_parser.TestBenchHarness.test_absolute_paths_exist) ... ok
  test_chat_compare_app_helpers (testing.test_bench_parser.TestBenchHarness.test_chat_compare_app_helpers) ... ok
  test_path1a_markov_spec_results_and_exact_gate (testing.test_bench_parser.TestBenchHarness.test_path1a_markov_spec_results_and_exact_gate) ... ok
  test_path1b_tinydraft_model_train_and_abba_gate (testing.test_bench_parser.TestBenchHarness.test_path1b_tinydraft_model_train_and_abba_gate) ... ok
  test_path2_sparsity_gate_summary (testing.test_bench_parser.TestBenchHarness.test_path2_sparsity_gate_summary) ... ok
  test_phase2_profile_and_roofline_proofs (testing.test_bench_parser.TestBenchHarness.test_phase2_profile_and_roofline_proofs) ... ok
  test_saved_benchmark_results_valid (testing.test_bench_parser.TestBenchHarness.test_saved_benchmark_results_valid) ... ok

  ----------------------------------------------------------------------
  Ran 7 tests in 1.578s

  OK
  ```
- **Live Vivo Y27 (`10BDB71QKF001F4`) `JSON Edit` (`n_predict=96`) App Smoke Check:**
  - Baseline (`dense_k0`): `10.58 tok/s`, `780,848 KB` Peak RSS, `71` tokens.
  - Our Framework (`Path I-B`): `24.88 tok/s` (`2.35x` speedup), `801,596 KB` Peak RSS, `71` tokens, `mean_tau=3.087`, `48/63` draft accepted.
  - Bit-Exact `token_ids` Parity: `True`.
  - Streamlit server (`http://127.0.0.1:8501`): `HTTP 200`.

## 2026-12-15 17:34 (+05:30) — `testing/run_all_test_scripts.sh` (Repo Prep `[0.6.1]`)
- **Command:** `& "C:\Program Files\Git\bin\bash.exe" "d:/Strawberries/fastest_mobile_llm_inference/testing/run_all_test_scripts.sh"`
- **Outcome:** `PASS` (exit code `0`, `Ran 7 tests in 1.079s — OK`) after creating `.gitignore`, `README.md`, and `CHANGELOG.md` `[0.6.1]`.

## 2026-12-15 17:41 (+05:30) — `testing/run_all_test_scripts.sh` (Terminology Cleanup `[0.6.2]`)
- **Command:** `& "C:\Program Files\Git\bin\bash.exe" "d:/Strawberries/fastest_mobile_llm_inference/testing/run_all_test_scripts.sh"`
- **Outcome:** `PASS` (exit code `0`, `Ran 7 tests in 1.008s — OK`) after updating `README.md`, `app/chat_compare_app.py`, and `CHANGELOG.md` `[0.6.2]`.
