#!/usr/bin/env python3
"""
Path I-A Benchmark Runner (Markov-2 + <512 KB Session N-gram + O(1) LFM2 RS Rollback)

Runs dense K=0 vs Path I-A (K=4 suffix-only, K=4 suffix+session, K=6 suffix+session)
over a 6-prompt session covering 4 domains + 2 second-turn session repeats on BOTH:
  - LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf (official Q6_K LM-head)
  - LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf (Q4_0 LM-head)

Hard Pass Gate:
  - Every speculative run's token_ids per prompt must match dense K=0 bit-for-bit.
  - rollback_failures == 0 and actual_n_rs_seq == k_max for all k_max > 0 runs.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

DEFAULT_ADB = r"C:\Users\Admin\AppData\Local\Android\Sdk\platform-tools\adb.exe"
DEVICE_DIR = "/data/local/tmp/llm_bench"
DEVICE_BIN = f"{DEVICE_DIR}/markov_spec_bench"
DEVICE_PROMPT_DIR = f"{DEVICE_DIR}/prompts_path1a"

MODELS = [
    {
        "id": "qad_q4_0",
        "label": "LFM2.5-1.2B-Instruct-QAD-Q4_0 (Q6_K head)",
        "device_path": f"{DEVICE_DIR}/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf",
    },
    {
        "id": "qad_q4_0_emb4",
        "label": "LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4 (Q4_0 head)",
        "device_path": f"{DEVICE_DIR}/LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf",
    },
]

CONFIGS = [
    {"id": "dense_k0", "k_max": 0, "extra_args": []},
    {"id": "suffix_only_k4", "k_max": 4, "extra_args": ["--no-session-cache"]},
    {"id": "session_markov_k4", "k_max": 4, "extra_args": []},
    {"id": "session_markov_k6", "k_max": 6, "extra_args": []},
]

PROMPTS = [
    {
        "id": "json_edit_t1",
        "domain": "json_edit",
        "turn": 1,
        "text": (
            'Update the JSON record below by changing only "plan" to "pro" and "active" to true, '
            "keeping all other fields identical. Return only the updated JSON object.\n"
            '{"id":"usr_88412","email":"ananya.verma@example.org","role":"researcher",'
            '"plan":"free","active":false,"quota_mb":2048,"region":"ap-south-1",'
            '"webhook_url":"https://api.example.org/hooks/v2/events"}'
        ),
    },
    {
        "id": "code_refactor_t1",
        "domain": "code_refactor",
        "turn": 1,
        "text": (
            "Refactor the duplicated check below into a helper function `is_ready(item)` "
            "and rewrite both branches cleanly in Python.\n"
            "```python\n"
            'if req.get("status") == "ready" and req.get("schema_version") == "v2" and req.get("retries", 0) < 3:\n'
            '    dispatch(req["payload"], req["schema_version"])\n'
            'if job.get("status") == "ready" and job.get("schema_version") == "v2" and job.get("retries", 0) < 3:\n'
            '    dispatch(job["payload"], job["schema_version"])\n'
            "```"
        ),
    },
    {
        "id": "grounded_qa_t1",
        "domain": "grounded_qa",
        "turn": 1,
        "text": (
            "Answer each question strictly using exact values from the device note below.\n"
            "Note: The test handset is a Vivo Y27 (model V2249) built around the MediaTek Helio G85 "
            "(mt6768) SoC with 6 Cortex-A55 cores at 1.80 GHz, 2 Cortex-A75 cores at 2.00 GHz, "
            "a shared 1 MB L3 cache, and dual-channel LPDDR4X memory peaking at 14.4 GB/s. "
            "The model checkpoint uses 16 blocks (10 ShortConv blocks and 6 GQA attention blocks) "
            "with hidden dimension 2048 and vocab size 65536.\n"
            "Questions:\n"
            "1. What is the exact SoC identifier, core split, and shared L3 cache size?\n"
            "2. What is the peak LPDDR4X bandwidth and how many ShortConv vs GQA blocks are in the model?"
        ),
    },
    {
        "id": "open_math_t1",
        "domain": "open_math",
        "turn": 1,
        "text": (
            "Solve step by step: A mobile CPU loads 420 MB of model weights per token and has an "
            "effective sustained DRAM bandwidth of 11.2 GB/s. Suppose speculative decoding proposes "
            "4 draft tokens per verify step and achieves an average acceptance length of tau = 2.6 "
            "tokens per verify step while the batch verification latency increases by 8% over single-token "
            "decode. Calculate the baseline tokens per second and the expected net speculative tokens per second."
        ),
    },
    {
        "id": "json_edit_t2",
        "domain": "json_edit",
        "turn": 2,
        "text": (
            "Create a second user JSON object matching the exact same keys and formatting rules as the "
            "previous user record turn, but with user id usr_90517, email rohan.kulkarni@example.org, "
            "role engineer, plan pro, active true, quota 4096 MB, region ap-south-1, and webhook URL "
            "https://api.example.org/hooks/v2/events. Return only the JSON object."
        ),
    },
    {
        "id": "code_refactor_t2",
        "domain": "code_refactor",
        "turn": 2,
        "text": (
            "Now write two concise pytest unit tests named test_is_ready_accepts_v2 and "
            "test_is_ready_rejects_expired for the is_ready(item) helper and dispatch call from the "
            "previous Python refactoring turn."
        ),
    },
]


def run_cmd(cmd: List[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def adb_shell(adb_bin: str, shell_cmd: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return run_cmd([adb_bin, "shell", shell_cmd], timeout=timeout)


def read_device_telemetry(adb_bin: str) -> Dict[str, Any]:
    res = adb_shell(
        adb_bin,
        "dumpsys battery | grep -E 'temperature|level|status'; "
        "echo '---FREQ---'; "
        "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq "
        "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq "
        "/sys/devices/system/cpu/cpu6/cpufreq/scaling_cur_freq "
        "/sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq 2>/dev/null; "
        "echo '---MEM---'; grep -E 'MemFree|MemAvailable' /proc/meminfo; "
        "echo '---TOP---'; top -b -n 1 | head -n 10",
        timeout=30,
    )
    out = res.stdout
    temp_match = re.search(r"temperature:\s*(\d+)", out)
    level_match = re.search(r"level:\s*(\d+)", out)
    idle_match = re.search(r"(\d+)%idle", out)
    mem_free_m = re.search(r"MemFree:\s*(\d+)\s*kB", out)
    mem_avail_m = re.search(r"MemAvailable:\s*(\d+)\s*kB", out)
    freq_sec = out.split("---FREQ---", 1)[-1].split("---MEM---", 1)[0] if "---FREQ---" in out else ""
    freqs = [int(x) for x in re.findall(r"\b(\d{6,7})\b", freq_sec)]
    battery_temp_c = int(temp_match.group(1)) / 10.0 if temp_match else None
    battery_pct = int(level_match.group(1)) if level_match else None
    cpu_idle_pct = int(idle_match.group(1)) if idle_match else None
    return {
        "battery_temp_c": battery_temp_c,
        "battery_pct": battery_pct,
        "cpu_idle_pct": cpu_idle_pct,
        "cpu_idle": f"{cpu_idle_pct}%idle" if cpu_idle_pct is not None else None,
        "cpu0_cur_khz": freqs[0] if len(freqs) > 0 else None,
        "cpu0_max_khz": freqs[1] if len(freqs) > 1 else None,
        "cpu6_cur_khz": freqs[2] if len(freqs) > 2 else None,
        "cpu6_max_khz": freqs[3] if len(freqs) > 3 else None,
        "mem_free_kb": int(mem_free_m.group(1)) if mem_free_m else None,
        "mem_avail_kb": int(mem_avail_m.group(1)) if mem_avail_m else None,
        "raw": out.strip(),
    }


def wait_for_clean_device(
    adb_bin: str,
    max_batt_c: float,
    min_idle_pct: int = 640,
    min_cpu0_max: int = 1625000,
    min_cpu6_max: int = 1850000,
    min_avail_kb: int = 1400000,
    max_wait_s: int = 90,
) -> Dict[str, Any]:
    t0 = time.time()
    time.sleep(8)
    tel = read_device_telemetry(adb_bin)
    while time.time() - t0 < max_wait_s:
        temp_ok = tel["battery_temp_c"] is None or tel["battery_temp_c"] <= max_batt_c
        idle_ok = tel["cpu_idle_pct"] is None or tel["cpu_idle_pct"] >= min_idle_pct
        c0_ok = tel["cpu0_max_khz"] is None or tel["cpu0_max_khz"] >= min_cpu0_max
        c6_ok = tel["cpu6_max_khz"] is None or tel["cpu6_max_khz"] >= min_cpu6_max
        mem_ok = tel["mem_avail_kb"] is None or tel["mem_avail_kb"] >= min_avail_kb
        if temp_ok and idle_ok and c0_ok and c6_ok and mem_ok:
            break
        print(
            f"    [wait clean] idle={tel['cpu_idle_pct']}% temp={tel['battery_temp_c']}C "
            f"cpu0max={tel['cpu0_max_khz']} cpu6max={tel['cpu6_max_khz']} avail={tel['mem_avail_kb']}kB",
            flush=True,
        )
        time.sleep(5)
        tel = read_device_telemetry(adb_bin)
    return tel


def push_prompts(adb_bin: str) -> List[str]:
    adb_shell(adb_bin, f"mkdir -p {DEVICE_PROMPT_DIR}", timeout=20)
    device_files: List[str] = []
    with tempfile.TemporaryDirectory() as td:
        for idx, p in enumerate(PROMPTS):
            local_p = os.path.join(td, f"p{idx}_{p['id']}.txt")
            with open(local_p, "w", encoding="utf-8", newline="\n") as f:
                f.write(p["text"])
            dev_p = f"{DEVICE_PROMPT_DIR}/p{idx}_{p['id']}.txt"
            cp = run_cmd([adb_bin, "push", local_p, dev_p], timeout=30)
            if cp.returncode != 0:
                raise RuntimeError(f"Failed pushing {dev_p}: {cp.stderr}")
            device_files.append(dev_p)
    return device_files


def run_single_config(
    adb_bin: str,
    model_id: str,
    model_path: str,
    prompt_files: List[str],
    cfg: Dict[str, Any],
    threads: int,
    n_ctx: int,
    n_predict: int,
    load_mode: str,
) -> Dict[str, Any]:
    prompt_flags = " ".join(f"--prompt-file {pf}" for pf in prompt_files)
    lm_flag = "--lm-none" if load_mode == "none" else ""
    extra = " ".join([f for f in ([lm_flag] + cfg["extra_args"]) if f])
    out_dev = f"{DEVICE_DIR}/tmp_path1a_{model_id}_{cfg['id']}.json"
    err_dev = f"{DEVICE_DIR}/tmp_path1a_{model_id}_{cfg['id']}.err"
    sh_script = (
        "#!/system/bin/sh\n"
        f"cd {DEVICE_DIR}\n"
        f"export LD_LIBRARY_PATH={DEVICE_DIR}\n"
        f"taskset ff {DEVICE_BIN} -m {model_path} -t {threads} -c {n_ctx} -n {n_predict} "
        f"-k {cfg['k_max']} {extra} {prompt_flags} > {out_dev} 2> {err_dev}\n"
        "rc=$?\n"
        "echo \"RC=$rc\"\n"
        f"cat {out_dev}\n"
        "exit $rc\n"
    )
    with tempfile.TemporaryDirectory() as td:
        local_sh = os.path.join(td, f"run_{model_id}_{cfg['id']}.sh")
        with open(local_sh, "w", encoding="utf-8", newline="\n") as f:
            f.write(sh_script)
        dev_sh = f"{DEVICE_DIR}/run_{model_id}_{cfg['id']}.sh"
        cp_push = run_cmd([adb_bin, "push", local_sh, dev_sh], timeout=30)
        if cp_push.returncode != 0:
            raise RuntimeError(f"Failed pushing script: {cp_push.stderr}")

    cp = adb_shell(adb_bin, f"chmod 755 {dev_sh} && {dev_sh}", timeout=300)
    if cp.returncode == 255:
        run_cmd([adb_bin, "wait-for-device"], timeout=30)
        cp = adb_shell(adb_bin, f"chmod 755 {dev_sh} && {dev_sh}", timeout=300)
    if cp.returncode != 0:
        err_cp = adb_shell(adb_bin, f"cat {err_dev}", timeout=20)
        raise RuntimeError(f"{cfg['id']} failed (rc={cp.returncode}): {err_cp.stdout}\n{cp.stdout}")

    lines = cp.stdout.splitlines()
    json_start = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith("{")), None)
    if json_start is None:
        raise RuntimeError(f"No JSON found in output for {cfg['id']}:\n{cp.stdout[:500]}")
    payload = json.loads("\n".join(lines[json_start:]))
    return payload


def summarize_and_verify(
    model_id: str,
    runs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    dense = next(r for r in runs if r["config_id"] == "dense_k0")
    dense_prompts = dense["result"]["prompts"]
    summary: Dict[str, Any] = {"model_id": model_id, "exact_match_all": True, "configs": []}

    for r in runs:
        res = r["result"]
        total_gen = sum(p["gen_tokens"] for p in res["prompts"])
        total_dec_ms = sum(p["decode_ms"] for p in res["prompts"])
        total_draft_ms = sum(p["draft_ms"] for p in res["prompts"])
        total_proposed = sum(p["draft_proposed"] for p in res["prompts"])
        total_accepted = sum(p["draft_accepted"] for p in res["prompts"])
        total_verify = sum(p["verify_calls"] for p in res["prompts"])
        total_rollbacks = sum(p["rollbacks"] for p in res["prompts"])
        total_rb_fail = sum(p["rollback_failures"] for p in res["prompts"])
        agg_decode_ts = (1000.0 * total_gen / total_dec_ms) if total_dec_ms > 0 else 0.0
        agg_tau = ((total_accepted + total_verify) / total_verify) if total_verify > 0 else 0.0

        dense_total_gen = sum(p["gen_tokens"] for p in dense_prompts)
        dense_total_dec_ms = sum(p["decode_ms"] for p in dense_prompts)
        dense_ts = (1000.0 * dense_total_gen / dense_total_dec_ms) if dense_total_dec_ms > 0 else 0.0
        speedup = (agg_decode_ts / dense_ts) if dense_ts > 0 else 0.0

        mismatches = []
        for idx, p in enumerate(res["prompts"]):
            ref_ids = dense_prompts[idx]["token_ids"]
            if p["token_ids"] != ref_ids:
                mismatches.append(PROMPTS[idx]["id"])
            p["prompt_id"] = PROMPTS[idx]["id"]
            p["domain"] = PROMPTS[idx]["domain"]
            p["turn"] = PROMPTS[idx]["turn"]
            d_ms = dense_prompts[idx]["decode_ms"]
            d_ts = dense_prompts[idx]["decode_ts"]
            p["speedup_vs_dense"] = round((p["decode_ts"] / d_ts) if d_ts > 0 else 0.0, 4)
            p["wall_ms_saved_vs_dense"] = round(d_ms - p["decode_ms"], 2)

        if mismatches or total_rb_fail > 0:
            summary["exact_match_all"] = False
        if r["k_max"] > 0 and res["actual_n_rs_seq"] != r["k_max"]:
            summary["exact_match_all"] = False

        summary["configs"].append(
            {
                "config_id": r["config_id"],
                "k_max": r["k_max"],
                "drafter": res["drafter"],
                "actual_n_rs_seq": res["actual_n_rs_seq"],
                "peak_rss_kb": res["peak_rss_kb"],
                "load_ms": res["load_ms"],
                "total_gen_tokens": total_gen,
                "total_decode_ms": round(total_dec_ms, 2),
                "agg_decode_ts": round(agg_decode_ts, 3),
                "speedup_vs_dense": round(speedup, 4),
                "total_draft_ms": round(total_draft_ms, 3),
                "total_verify_calls": total_verify,
                "total_draft_proposed": total_proposed,
                "total_draft_accepted": total_accepted,
                "agg_mean_tau": round(agg_tau, 3),
                "total_rollbacks": total_rollbacks,
                "total_rollback_failures": total_rb_fail,
                "token_id_mismatches": mismatches,
            }
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Path I-A on Vivo Y27 via ADB.")
    parser.add_argument("--adb", default=DEFAULT_ADB, help="Absolute path to adb.exe")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--n-predict", type=int, default=96)
    parser.add_argument("--load-mode", choices=["none", "auto"], default="none")
    parser.add_argument("--max-batt-c", type=float, default=40.0)
    parser.add_argument(
        "--out",
        default=None,
        help="Optional explicit output JSON path; defaults to results/path1a_markov_spec_<hash>.json",
    )
    args = parser.parse_args()

    dev_cp = run_cmd([args.adb, "get-state"], timeout=15)
    if dev_cp.returncode != 0 or "device" not in dev_cp.stdout:
        print(f"Device not ready: {dev_cp.stdout} {dev_cp.stderr}", file=sys.stderr)
        return 1

    prompt_files = push_prompts(args.adb)
    all_models_data: Dict[str, Any] = {
        "benchmark": "path1a_markov_spec",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device_props": {
            "threads": args.threads,
            "n_ctx": args.ctx,
            "n_predict": args.n_predict,
            "load_mode": args.load_mode,
        },
        "prompts_meta": PROMPTS,
        "models": [],
    }

    overall_ok = True
    for m in MODELS:
        model_runs = []
        print(f"\n=== Benchmarking {m['label']} ===", flush=True)
        for cfg in CONFIGS:
            pre_tel = wait_for_clean_device(args.adb, args.max_batt_c)
            t0 = time.time()
            res = run_single_config(
                args.adb,
                m["id"],
                m["device_path"],
                prompt_files,
                cfg,
                args.threads,
                args.ctx,
                args.n_predict,
                args.load_mode,
            )
            elapsed_s = time.time() - t0
            post_tel = read_device_telemetry(args.adb)
            dec_tot = sum(p["decode_ms"] for p in res["prompts"])
            gen_tot = sum(p["gen_tokens"] for p in res["prompts"])
            ts = (1000.0 * gen_tot / dec_tot) if dec_tot > 0 else 0.0
            print(
                f"  [{cfg['id']}] k={cfg['k_max']} rs={res['actual_n_rs_seq']} "
                f"gen={gen_tot} dec={dec_tot:.1f}ms ({ts:.2f} tok/s) "
                f"rss={res['peak_rss_kb']}KB temp={post_tel['battery_temp_c']}C "
                f"wall={elapsed_s:.1f}s",
                flush=True,
            )
            model_runs.append(
                {
                    "config_id": cfg["id"],
                    "k_max": cfg["k_max"],
                    "extra_args": cfg["extra_args"],
                    "pre_telemetry": pre_tel,
                    "post_telemetry": post_tel,
                    "wall_elapsed_s": round(elapsed_s, 2),
                    "result": res,
                }
            )

        summary = summarize_and_verify(m["id"], model_runs)
        if not summary["exact_match_all"]:
            overall_ok = False
        all_models_data["models"].append(
            {
                "id": m["id"],
                "label": m["label"],
                "device_path": m["device_path"],
                "summary": summary,
                "runs": model_runs,
            }
        )
        for c in summary["configs"]:
            print(
                f"  SUMMARY {m['id']} / {c['config_id']}: {c['agg_decode_ts']} tok/s "
                f"({c['speedup_vs_dense']}x), tau={c['agg_mean_tau']}, "
                f"accepted={c['total_draft_accepted']}/{c['total_draft_proposed']}, "
                f"rb_fail={c['total_rollback_failures']}, mismatches={c['token_id_mismatches']}",
                flush=True,
            )

    raw_bytes = json.dumps(all_models_data, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()[:10]
    out_path = args.out or os.path.join(
        r"d:\Strawberries\fastest_mobile_llm_inference\results",
        f"path1a_markov_spec_{digest}.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_models_data, f, indent=2)
    print(f"\nSaved full benchmark results to: {out_path}", flush=True)
    print(f"HARD_PASS_GATE={'PASS' if overall_ok else 'FAIL'}", flush=True)
    return 0 if overall_ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
