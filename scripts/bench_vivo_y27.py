"""On-device benchmark runner for LFM2.5-1.2B-Instruct on Vivo Y27 (Helio G85).

Uses ADB to deploy llama.cpp Android binaries and GGUF models to /data/local/tmp/llm_bench,
sweeps thread count, CPU core affinity (taskset), Flash Attention, mmap, and quantization
formats, and records structured JSON logs + Markdown summary reports.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(r"d:\Strawberries\fastest_mobile_llm_inference")
ADB_EXE = Path(r"C:\Users\Admin\AppData\Local\Android\Sdk\platform-tools\adb.exe")
BIN_DIR = BASE_DIR / "bin" / "llama-b12728-android-arm64" / "llama-b12728"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"

REMOTE_DIR = "/data/local/tmp/llm_bench"
Q4_0_MODEL = "LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf"
Q4_KM_MODEL = "LFM2.5-1.2B-Instruct-Q4_K_M.gguf"

# CPU bitmasks for Vivo Y27 (mt6768: cpu0-5 = Cortex-A55, cpu6-7 = Cortex-A75)
MASK_2X_A75 = "c0"       # cpu6,7 (2x Cortex-A75 @ 2.0 GHz)
MASK_2A75_2A55 = "f0"    # cpu4,5,6,7
MASK_ALL_8 = "ff"        # cpu0..7


@dataclass(frozen=True)
class BenchCase:
    """Single llama-bench configuration case."""

    case_id: str
    model_name: str
    taskset_mask: str
    threads: int
    prompt_tokens: int
    gen_tokens: int
    batch_size: int = 2048
    ubatch_size: int = 512
    flash_attn: str = "on"
    load_mode: str = "mmap"
    reps: int = 3


def setup_logger(correlation_id: str) -> logging.Logger:
    """Configure structured JSON-line logger."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"bench_{correlation_id}.jsonl"

    logger = logging.getLogger(f"vivo_bench_{correlation_id}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    stream_handler = logging.StreamHandler(sys.stdout)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def log_event(logger: logging.Logger, correlation_id: str, event: str, **fields: Any) -> None:
    """Emit a structured log record."""
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "correlation_id": correlation_id,
        "event": event,
        **fields,
    }
    logger.info(json.dumps(payload, ensure_ascii=False))


def run_adb(args: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    """Execute an ADB command using absolute path to adb.exe."""
    cmd = [str(ADB_EXE), *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def ensure_device_connected() -> str:
    """Verify at least one authorized ADB device is attached and return its model."""
    res = run_adb(["get-state"], timeout=10)
    if res.returncode != 0 or "device" not in res.stdout:
        raise RuntimeError(f"No authorized Android device attached: {res.stderr.strip()}")
    model = run_adb(["shell", "getprop ro.product.model"], timeout=10).stdout.strip()
    return model or "unknown"


def deploy_runtime_and_models(logger: logging.Logger, correlation_id: str) -> None:
    """Push required llama.cpp binaries, shared libs, and GGUF models if missing or outdated."""
    run_adb(["shell", f"mkdir -p {REMOTE_DIR}"])

    # Push executables + all shared libraries
    files_to_push: list[Path] = [
        BIN_DIR / "llama-bench",
        BIN_DIR / "llama-completion",
        BIN_DIR / "llama-cli",
        *sorted(BIN_DIR.glob("*.so")),
    ]
    existing_raw = run_adb(["shell", f"ls -l {REMOTE_DIR}"], timeout=15).stdout
    for local_file in files_to_push:
        if not local_file.exists():
            raise FileNotFoundError(f"Missing required binary/library: {local_file}")
        expected_size = str(local_file.stat().st_size)
        if f" {expected_size} " in existing_raw and local_file.name in existing_raw:
            continue
        res = run_adb(["push", str(local_file), f"{REMOTE_DIR}/{local_file.name}"], timeout=120)
        if res.returncode != 0:
            raise RuntimeError(f"Failed pushing {local_file.name}: {res.stderr}")

    run_adb(["shell", f"chmod +x {REMOTE_DIR}/llama-bench {REMOTE_DIR}/llama-completion {REMOTE_DIR}/llama-cli"])

    for model_name in (Q4_0_MODEL, Q4_KM_MODEL):
        local_model = MODEL_DIR / model_name
        if not local_model.exists():
            raise FileNotFoundError(f"Missing model file: {local_model}")
        expected_size = str(local_model.stat().st_size)
        if f" {expected_size} " in existing_raw and model_name in existing_raw:
            log_event(logger, correlation_id, "model_cached_on_device", model=model_name)
            continue
        log_event(logger, correlation_id, "pushing_model", model=model_name, size_bytes=local_model.stat().st_size)
        res = run_adb(["push", str(local_model), f"{REMOTE_DIR}/{model_name}"], timeout=300)
        if res.returncode != 0:
            raise RuntimeError(f"Failed pushing {model_name}: {res.stderr}")


def read_device_telemetry() -> dict[str, Any]:
    """Read MemAvailable (kB) and battery temperature (C) from device."""
    script = (
        "grep -E 'MemAvailable|SwapFree' /proc/meminfo; "
        "dumpsys battery | grep -E 'level:|temperature:'"
    )
    out = run_adb(["shell", script], timeout=15).stdout
    mem_avail_kb = None
    swap_free_kb = None
    battery_temp_c = None
    battery_level = None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("MemAvailable:"):
            mem_avail_kb = int(s.split()[1])
        elif s.startswith("SwapFree:"):
            swap_free_kb = int(s.split()[1])
        elif s.startswith("temperature:"):
            battery_temp_c = round(int(s.split(":")[1].strip()) / 10.0, 1)
        elif s.startswith("level:"):
            battery_level = int(s.split(":")[1].strip())
    return {
        "mem_available_mb": round(mem_avail_kb / 1024.0, 1) if mem_avail_kb else None,
        "swap_free_mb": round(swap_free_kb / 1024.0, 1) if swap_free_kb else None,
        "battery_temp_c": battery_temp_c,
        "battery_level_pct": battery_level,
    }


def run_bench_case(case: BenchCase, logger: logging.Logger, correlation_id: str) -> list[dict[str, Any]]:
    """Execute one llama-bench case and parse its JSON rows."""
    cmd_str = (
        f"cd {REMOTE_DIR} && "
        f"LD_LIBRARY_PATH={REMOTE_DIR} "
        f"taskset {case.taskset_mask} "
        f"./llama-bench "
        f"-m {REMOTE_DIR}/{case.model_name} "
        f"-t {case.threads} "
        f"-p {case.prompt_tokens} "
        f"-n {case.gen_tokens} "
        f"-b {case.batch_size} "
        f"-ub {case.ubatch_size} "
        f"-fa {case.flash_attn} "
        f"-lm {case.load_mode} "
        f"-r {case.reps} "
        f"-o json"
    )
    pre = read_device_telemetry()
    log_event(logger, correlation_id, "bench_start", case_id=case.case_id, pre_telemetry=pre)
    res = run_adb(["shell", cmd_str], timeout=300)
    post = read_device_telemetry()

    if res.returncode != 0:
        log_event(logger, correlation_id, "bench_error", case_id=case.case_id, rc=res.returncode, stderr=res.stderr[-500:])
        return []

    try:
        rows = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        log_event(logger, correlation_id, "bench_parse_error", case_id=case.case_id, error=str(exc), stdout=res.stdout[-500:])
        return []

    enriched: list[dict[str, Any]] = []
    for row in rows:
        row["case_id"] = case.case_id
        row["taskset_mask"] = case.taskset_mask
        row["load_mode"] = case.load_mode
        row["pre_mem_mb"] = pre["mem_available_mb"]
        row["post_mem_mb"] = post["mem_available_mb"]
        row["pre_battery_temp_c"] = pre["battery_temp_c"]
        row["post_battery_temp_c"] = post["battery_temp_c"]
        enriched.append(row)

    log_event(
        logger,
        correlation_id,
        "bench_done",
        case_id=case.case_id,
        rows=[{"n_prompt": r.get("n_prompt"), "n_gen": r.get("n_gen"), "avg_ts": r.get("avg_ts"), "stddev_ts": r.get("stddev_ts")} for r in enriched],
        post_telemetry=post,
    )
    return enriched


def run_quality_and_rss_check(model_name: str, taskset_mask: str, threads: int, flash_attn: str, ctx_size: int = 2048) -> dict[str, Any]:
    """Run deterministic prompt via llama-completion and capture output + Peak RSS (VmHWM)."""
    prompt = "What is 17 * 24? Show your short step-by-step calculation and final integer answer."
    shell_cmd = (
        f"cd {REMOTE_DIR} && "
        f"LD_LIBRARY_PATH={REMOTE_DIR} "
        f"taskset {taskset_mask} "
        f"./llama-completion -m {REMOTE_DIR}/{model_name} "
        f"-t {threads} -c {ctx_size} -fa {flash_attn} "
        f"-n 128 --temp 0 --seed 42 -no-cnv "
        f"-p \"{prompt}\" "
        f"> {REMOTE_DIR}/qual_out.txt 2> {REMOTE_DIR}/qual_err.txt & "
        f"WRAPPER_PID=$!; MAX_HWM=0; "
        f"while kill -0 $WRAPPER_PID 2>/dev/null; do "
        f"H=$(awk '/VmHWM:|VmRSS:/{{print $2}}' /proc/$WRAPPER_PID/status 2>/dev/null | sort -nr | head -n1); "
        f"[ -n \"$H\" ] && [ \"$H\" -gt \"$MAX_HWM\" ] && MAX_HWM=$H; "
        f"sleep 0.1; done; wait $WRAPPER_PID; RC=$?; "
        f"echo \"RC=$RC\"; echo \"PEAK_RSS_KB=$MAX_HWM\"; "
        f"echo \"---OUT---\"; cat {REMOTE_DIR}/qual_out.txt; "
        f"echo \"---ERR_TAIL---\"; tail -n 15 {REMOTE_DIR}/qual_err.txt"
    )
    res = run_adb(["shell", shell_cmd], timeout=180)
    return {"returncode": res.returncode, "raw_output": res.stdout}


def main() -> int:
    correlation_id = uuid.uuid4().hex[:12]
    logger = setup_logger(correlation_id)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device_model = ensure_device_connected()
    log_event(logger, correlation_id, "device_connected", model=device_model)
    deploy_runtime_and_models(logger, correlation_id)

    # Check which ggml CPU variant gets selected
    diag = run_adb(["shell", f"cd {REMOTE_DIR} && LD_LIBRARY_PATH={REMOTE_DIR} ./llama-bench --list-devices"], timeout=30)
    log_event(logger, correlation_id, "llama_bench_devices", stdout=diag.stdout.strip(), stderr=diag.stderr.strip())

    # Phase 1: Thread + core-affinity sweep on QAD-Q4_0 (128 prompt, 128 gen, 3 reps)
    sweep_cases = [
        BenchCase("q4_0_a75_t2", Q4_0_MODEL, MASK_2X_A75, threads=2, prompt_tokens=128, gen_tokens=128, reps=3),
        BenchCase("q4_0_a75_a55_t4", Q4_0_MODEL, MASK_2A75_2A55, threads=4, prompt_tokens=128, gen_tokens=128, reps=3),
        BenchCase("q4_0_all_t2", Q4_0_MODEL, MASK_ALL_8, threads=2, prompt_tokens=128, gen_tokens=128, reps=3),
        BenchCase("q4_0_all_t4", Q4_0_MODEL, MASK_ALL_8, threads=4, prompt_tokens=128, gen_tokens=128, reps=3),
        BenchCase("q4_0_all_t6", Q4_0_MODEL, MASK_ALL_8, threads=6, prompt_tokens=128, gen_tokens=128, reps=3),
        BenchCase("q4_0_all_t8", Q4_0_MODEL, MASK_ALL_8, threads=8, prompt_tokens=128, gen_tokens=128, reps=3),
    ]

    all_rows: list[dict[str, Any]] = []
    for case in sweep_cases:
        all_rows.extend(run_bench_case(case, logger, correlation_id))

    # Pick fastest decode (n_gen > 0) config from Phase 1
    tg_rows = [r for r in all_rows if r.get("n_gen", 0) > 0]
    best_tg = max(tg_rows, key=lambda r: r.get("avg_ts", 0.0)) if tg_rows else None
    best_threads = best_tg["n_threads"] if best_tg else 2
    best_mask = best_tg["taskset_mask"] if best_tg else MASK_2X_A75

    # Phase 2: Compare Flash Attention off, load modes (none / dio), microbatch, p=512 thermal test, and Q4_K_M
    followup_cases = [
        BenchCase("q4_0_best_fa_off", Q4_0_MODEL, best_mask, threads=best_threads, prompt_tokens=128, gen_tokens=128, flash_attn="off", reps=3),
        BenchCase("q4_0_best_lm_none", Q4_0_MODEL, best_mask, threads=best_threads, prompt_tokens=128, gen_tokens=128, load_mode="none", reps=3),
        BenchCase("q4_0_best_lm_dio", Q4_0_MODEL, best_mask, threads=best_threads, prompt_tokens=128, gen_tokens=128, load_mode="dio", reps=3),
        BenchCase("q4_0_best_ub256", Q4_0_MODEL, best_mask, threads=best_threads, prompt_tokens=128, gen_tokens=128, ubatch_size=256, reps=3),
        BenchCase("q4_0_best_p512_r5", Q4_0_MODEL, best_mask, threads=best_threads, prompt_tokens=512, gen_tokens=128, reps=5),
        BenchCase("q4_km_best_p128", Q4_KM_MODEL, best_mask, threads=best_threads, prompt_tokens=128, gen_tokens=128, reps=3),
        BenchCase("q4_km_best_p512", Q4_KM_MODEL, best_mask, threads=best_threads, prompt_tokens=512, gen_tokens=128, reps=3),
    ]
    for case in followup_cases:
        all_rows.extend(run_bench_case(case, logger, correlation_id))

    # Phase 3: Quality & Peak RSS verification on winning config
    qual = run_quality_and_rss_check(Q4_0_MODEL, best_mask, best_threads, flash_attn="on", ctx_size=2048)
    log_event(logger, correlation_id, "quality_rss_check", result=qual)

    out_json = RESULTS_DIR / f"vivo_y27_bench_{correlation_id}.json"
    out_json.write_text(
        json.dumps(
            {
                "correlation_id": correlation_id,
                "device_model": device_model,
                "best_phase1_config": {"mask": best_mask, "threads": best_threads},
                "rows": all_rows,
                "quality_check": qual,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"SAVED_RESULTS={out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
