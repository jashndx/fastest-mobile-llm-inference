#!/system/bin/sh
cd /data/local/tmp/llm_bench
echo "=== THERMALS ==="
dumpsys thermalservice | grep -E "Temperature|CoolingDevice" | head -n 12
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq /sys/devices/system/cpu/cpu6/cpufreq/scaling_cur_freq 2>/dev/null
echo "=== VERBOSE_NGRAM ==="
P='Repeat this exact JSON block and change only "ram_gb" to 6: {"device":"Vivo Y27 4G","chipset":"MediaTek Helio G85","cores":"2x Cortex-A75 + 6x Cortex-A55","ram_gb":4,"storage_gb":128,"model":"LFM2.5-1.2B-Instruct-QAD-Q4_0","quant":"Q4_0"}'
LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-cli -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -c 2048 -fa on -st --no-display-prompt -n 64 --temp 0 --spec-type ngram-simple --spec-draft-n-max 8 --verbose -p "$P" > /data/local/tmp/llm_bench/v_ng.txt 2>&1
grep -iE "spec|draft|accept|eval|rollback|state|checkpoint|warn|error" /data/local/tmp/llm_bench/v_ng.txt | tail -n 30