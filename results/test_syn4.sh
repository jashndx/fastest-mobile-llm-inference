#!/system/bin/sh
cd /data/local/tmp/llm_bench
PROMPT="Summarize the key differences between ARM Cortex-A75 and ARM Cortex-A55 cores, specifically cache hierarchy, out-of-order execution, and memory bandwidth bottlenecks on MediaTek Helio G85."
echo "=== CLI_SYNTH_4_WITH_NGRAM ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-cli -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -st --no-display-prompt -n 96 --temp 0 --spec-type ngram-cache --spec-synth-len 4 --spec-draft-n-max 5 -p "$PROMPT" > out_syn4.txt 2> err_syn4.txt
echo "RC_SYN=$?"
tail -n 15 out_syn4.txt
tail -n 15 err_syn4.txt