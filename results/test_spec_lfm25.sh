#!/system/bin/sh
cd /data/local/tmp/llm_bench
echo "=== BASELINE_NO_SPEC ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-completion -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -n 128 --temp 0 --seed 42 -no-cnv -p "Summarize the key differences between ARM Cortex-A75 and ARM Cortex-A55 cores, specifically cache hierarchy, out-of-order execution, and memory bandwidth bottlenecks on MediaTek Helio G85." > out_base.txt 2> err_base.txt
grep -E "eval time|prompt eval|total time" err_base.txt

echo "=== NGRAM_CACHE ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-completion -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -n 128 --temp 0 --seed 42 -no-cnv --spec-type ngram-cache --spec-draft-n-max 6 -p "Summarize the key differences between ARM Cortex-A75 and ARM Cortex-A55 cores, specifically cache hierarchy, out-of-order execution, and memory bandwidth bottlenecks on MediaTek Helio G85." > out_ngc.txt 2> err_ngc.txt
echo "RC=$?"
grep -E "eval time|prompt eval|total time|draft|accept|spec" err_ngc.txt | tail -n 20

echo "=== NGRAM_MOD ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-completion -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -n 128 --temp 0 --seed 42 -no-cnv --spec-type ngram-mod --spec-ngram-mod-n-max 6 -p "Summarize the key differences between ARM Cortex-A75 and ARM Cortex-A55 cores, specifically cache hierarchy, out-of-order execution, and memory bandwidth bottlenecks on MediaTek Helio G85." > out_ngm.txt 2> err_ngm.txt
echo "RC=$?"
grep -E "eval time|prompt eval|total time|draft|accept|spec" err_ngm.txt | tail -n 20

echo "=== SYNTH_LEN_4 ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-completion -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -n 128 --temp 0 --seed 42 -no-cnv --spec-synth-len 4 --spec-draft-n-max 5 -p "Summarize the key differences between ARM Cortex-A75 and ARM Cortex-A55 cores, specifically cache hierarchy, out-of-order execution, and memory bandwidth bottlenecks on MediaTek Helio G85." > out_syn.txt 2> err_syn.txt
echo "RC=$?"
grep -E "eval time|prompt eval|total time|draft|accept|spec" err_syn.txt | tail -n 20