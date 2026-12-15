#!/system/bin/sh
cd /data/local/tmp/llm_bench
P='Repeat this exact JSON block and change only "ram_gb" to 6 and add "status":"ok": {"device":"Vivo Y27 4G","chipset":"MediaTek Helio G85","cores":"2x Cortex-A75 + 6x Cortex-A55","ram_gb":4,"storage_gb":128,"model":"LFM2.5-1.2B-Instruct-QAD-Q4_0","quant":"Q4_0"}'
echo "=== BASE ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-cli -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -st --no-display-prompt -n 96 --temp 0 -p "$P" 2>&1 | tail -n 10
echo "=== NGRAM_SIMPLE ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-cli -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -st --no-display-prompt -n 96 --temp 0 --spec-type ngram-simple --spec-draft-n-max 8 -p "$P" 2>&1 | tail -n 10