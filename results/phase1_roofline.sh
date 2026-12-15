#!/system/bin/sh
cd /data/local/tmp/llm_bench
echo "=== SMALL_BATCH ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench ./llama-bench -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -fa 1 -lm none -p 1,2,4,6,8,12,16,32,64,128 -n 0 -r 5 -o json
echo "=== KV_DEPTH ==="
LD_LIBRARY_PATH=/data/local/tmp/llm_bench ./llama-bench -m /data/local/tmp/llm_bench/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf -t 8 -fa 1 -lm none -p 0 -n 64 -d 0,512,1024 -ctk f16,q8_0 -ctv f16,q8_0 -r 3 -o json