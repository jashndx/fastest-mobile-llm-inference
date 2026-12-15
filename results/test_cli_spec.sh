#!/system/bin/sh
cd /data/local/tmp/llm_bench
PROMPT="Summarize the key differences between ARM Cortex-A75 and ARM Cortex-A55 cores, specifically cache hierarchy, out-of-order execution, and memory bandwidth bottlenecks on MediaTek Helio G85."
echo "=== CLI_BASE ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-cli -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -st --no-display-prompt -n 64 --temp 0 -p "$PROMPT" > out_cb.txt 2> err_cb.txt
echo "RC_BASE=$?"
grep -E "eval time|prompt eval|total time|error" err_cb.txt | tail -n 10

echo "=== CLI_NGRAM_CACHE ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-cli -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -st --no-display-prompt -n 64 --temp 0 --spec-type ngram-cache --spec-draft-n-max 6 -p "$PROMPT" > out_ngc.txt 2> err_ngc.txt
echo "RC_NGC=$?"
tail -n 20 err_ngc.txt

echo "=== CLI_SYNTH_4 ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-cli -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -st --no-display-prompt -n 64 --temp 0 --spec-synth-len 4 --spec-draft-n-max 5 -p "$PROMPT" > out_syn.txt 2> err_syn.txt
echo "RC_SYN=$?"
tail -n 20 err_syn.txt