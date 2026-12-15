#!/system/bin/sh
cd /data/local/tmp/llm_bench
mkdir -p /data/local/tmp/llm_bench/tmp_q
LD_LIBRARY_PATH=/data/local/tmp/llm_bench ./llama-quantize --help | head -n 25

# Test 1: Q4_0 with token_embd also Q4_0 (drops 110MB Q6_K -> 73MB Q4_0)
LD_LIBRARY_PATH=/data/local/tmp/llm_bench ./llama-quantize --allow-requantize --token-embedding-type q4_0 --output-tensor-type q4_0 LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf tmp_q/q40_emb4.gguf Q4_0 4 >/dev/null 2>&1
# Test 2: Q2_K, IQ2_XS, TQ2_0 (speed benchmark only)
LD_LIBRARY_PATH=/data/local/tmp/llm_bench ./llama-quantize --allow-requantize LFM2.5-1.2B-Instruct-Q4_K_M.gguf tmp_q/q2k.gguf Q2_K 4 >/dev/null 2>&1
LD_LIBRARY_PATH=/data/local/tmp/llm_bench ./llama-quantize --allow-requantize LFM2.5-1.2B-Instruct-Q4_K_M.gguf tmp_q/iq2xs.gguf IQ2_XS 4 >/dev/null 2>&1
LD_LIBRARY_PATH=/data/local/tmp/llm_bench ./llama-quantize --allow-requantize LFM2.5-1.2B-Instruct-Q4_K_M.gguf tmp_q/tq20.gguf TQ2_0 4 >/dev/null 2>&1
ls -lh tmp_q/
for M in tmp_q/q40_emb4.gguf tmp_q/q2k.gguf tmp_q/iq2xs.gguf tmp_q/tq20.gguf; do
  if [ -f "$M" ]; then
    echo "=== BENCH $M ==="
    LD_LIBRARY_PATH=/data/local/tmp/llm_bench taskset ff ./llama-bench -m "$M" -t 8 -fa 1 -lm mmap -p 1,4,8,128 -n 64 -r 3 -o json
  fi
done
rm -rf /data/local/tmp/llm_bench/tmp_q