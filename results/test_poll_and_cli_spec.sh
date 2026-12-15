#!/system/bin/sh
cd /data/local/tmp/llm_bench
echo "=== CLI_FLAGS ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench ./llama-cli --help | grep -iE 'single-turn|-st,|poll|conversation' | head -n 15
echo "=== FREQ_BEFORE ==="
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq /sys/devices/system/cpu/cpu6/cpufreq/scaling_cur_freq 2>/dev/null
echo "=== POLL_50_64TOK ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-completion -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -n 64 --temp 0 -no-cnv -p "Summarize Cortex-A75 vs Cortex-A55." > /dev/null 2> err_p50.txt
grep -E "eval time|prompt eval" err_p50.txt
echo "=== POLL_0_64TOK ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-completion -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on --poll 0 -n 64 --temp 0 -no-cnv -p "Summarize Cortex-A75 vs Cortex-A55." > /dev/null 2> err_p0.txt
grep -E "eval time|prompt eval" err_p0.txt
echo "=== CLI_NGRAM_CACHE ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-cli -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -st -no-display-prompt -n 64 --temp 0 --spec-type ngram-cache --spec-draft-n-max 6 -p "Summarize the key differences between ARM Cortex-A75 and ARM Cortex-A55 cores, specifically cache hierarchy, out-of-order execution, and memory bandwidth bottlenecks on MediaTek Helio G85." > out_cli_ngc.txt 2> err_cli_ngc.txt
echo "RC_NGC=$?"
grep -E "eval time|prompt eval|draft|accept" err_cli_ngc.txt | tail -n 15
echo "=== CLI_SYNTH_4 ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-cli -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -st -no-display-prompt -n 64 --temp 0 --spec-synth-len 4 --spec-draft-n-max 5 -p "Summarize the key differences between ARM Cortex-A75 and ARM Cortex-A55 cores, specifically cache hierarchy, out-of-order execution, and memory bandwidth bottlenecks on MediaTek Helio G85." > out_cli_syn.txt 2> err_cli_syn.txt
echo "RC_SYN=$?"
grep -E "eval time|prompt eval|draft|accept" err_cli_syn.txt | tail -n 15