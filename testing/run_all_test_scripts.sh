#!/usr/bin/env bash
set -euo pipefail

python -m py_compile "d:/Strawberries/fastest_mobile_llm_inference/scripts/bench_vivo_y27.py"
python -m py_compile "d:/Strawberries/fastest_mobile_llm_inference/scripts/bench_path1a.py"
python -m py_compile "d:/Strawberries/fastest_mobile_llm_inference/scripts/bench_path1b.py"
python -m py_compile "d:/Strawberries/fastest_mobile_llm_inference/scripts/bench_path1c.py"
python -m py_compile "d:/Strawberries/fastest_mobile_llm_inference/research/profile_lfm25_bottlenecks.py"
python -m py_compile "d:/Strawberries/fastest_mobile_llm_inference/research/roofline_proofs.py"
python -m py_compile "d:/Strawberries/fastest_mobile_llm_inference/research/build_calibration_corpus.py"
python -m py_compile "d:/Strawberries/fastest_mobile_llm_inference/research/train_tinydraft_1l.py"
python -m py_compile "d:/Strawberries/fastest_mobile_llm_inference/research/train_path2_predictors.py"
python -m py_compile "d:/Strawberries/fastest_mobile_llm_inference/app/chat_compare_app.py"
python -m unittest "d:/Strawberries/fastest_mobile_llm_inference/testing/test_bench_parser.py" -v
