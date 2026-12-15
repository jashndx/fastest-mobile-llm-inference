#!/usr/bin/env python3
"""
Path I-B Benchmark Runner (TinyDraft-1L Bottleneck EAGLE + Hybrid Suffix + O(1) LFM2 RS Rollback)

Reuses ADB transport, telemetry gating, prompt pushing, and greedy verification helpers
from `bench_path1a.py`. Runs an ABBA reversed-order interleaved protocol on
LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf (`--lm-none`) comparing:
  - dense_k0
  - path1a_suffix_k4 (Path I-A winner)
  - path1b_pure_k4   (TinyDraft-1L pure neural EAGLE)
  - path1b_hybrid_k4 (Suffix>=3 + TinyDraft-1L hybrid)
  - path1b_gated_k4  (Suffix>=3 + confidence-gated TinyDraft-1L)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(r"d:\Strawberries\fastest_mobile_llm_inference\scripts")
sys.path.insert(0, str(SCRIPTS_DIR))
import bench_path1a as p1a  # noqa: E402

DEVICE_DRAFTER = f"{p1a.DEVICE_DIR}/tinydraft_1l_d384_v16384.bin"
LOCAL_DRAFTER = Path(r"d:\Strawberries\fastest_mobile_llm_inference\models\tinydraft_1l_d384_v16384.bin")

PATH1B_CONFIGS = [
    {"id": "dense_k0", "k_max": 0, "extra_args": []},
    {"id": "path1a_suffix_k4", "k_max": 4, "extra_args": ["--no-session-cache"]},
    {"id": "path1a_k3_tile", "k_max": 3, "extra_args": ["--no-session-cache", "--tile-pad"]},
    {"id": "path1b_hybrid_k4", "k_max": 4, "extra_args": ["--drafter-model", DEVICE_DRAFTER, "--suffix-min", "2", "--draft-threads", "1"]},
    {"id": "path1b_tile_k3", "k_max": 3, "extra_args": ["--tile-pad", "--drafter-model", DEVICE_DRAFTER, "--suffix-min", "2", "--draft-thresh", "1.25", "--draft-threads", "1"]},
]


def run_config_taskset(
    adb_bin: str,
    model_id: str,
    model_path: str,
    prompt_files: list[str],
    cfg: dict[str, Any],
    threads: int,
    taskset_mask: str,
    n_ctx: int,
    n_predict: int,
    load_mode: str,
) -> dict[str, Any]:
    """Execute one benchmark config on-device under explicit CPU mask isolation."""
    prompt_flags = " ".join(f"--prompt-file {pf}" for pf in prompt_files)
    lm_flag = "--lm-none" if load_mode == "none" else ""
    extra = " ".join([f for f in ([lm_flag] + cfg["extra_args"]) if f])
    out_dev = f"{p1a.DEVICE_DIR}/tmp_path1b_{model_id}_{cfg['id']}.json"
    err_dev = f"{p1a.DEVICE_DIR}/tmp_path1b_{model_id}_{cfg['id']}.err"
    sh_script = (
        "#!/system/bin/sh\n"
        f"cd {p1a.DEVICE_DIR}\n"
        f"export LD_LIBRARY_PATH={p1a.DEVICE_DIR}\n"
        f"taskset {taskset_mask} {p1a.DEVICE_BIN} -m {model_path} -t {threads} -c {n_ctx} -n {n_predict} "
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
        dev_sh = f"{p1a.DEVICE_DIR}/run_{model_id}_{cfg['id']}.sh"
        cp_push = p1a.run_cmd([adb_bin, "push", local_sh, dev_sh], timeout=30)
        if cp_push.returncode != 0:
            raise RuntimeError(f"Failed pushing script: {cp_push.stderr}")

    cp = p1a.adb_shell(adb_bin, f"chmod 755 {dev_sh} && {dev_sh}", timeout=300)
    if cp.returncode == 255:
        p1a.run_cmd([adb_bin, "wait-for-device"], timeout=30)
        cp = p1a.adb_shell(adb_bin, f"chmod 755 {dev_sh} && {dev_sh}", timeout=300)
    if cp.returncode != 0:
        err_cp = p1a.adb_shell(adb_bin, f"cat {err_dev}", timeout=20)
        raise RuntimeError(f"{cfg['id']} failed (rc={cp.returncode}): {err_cp.stdout}\n{cp.stdout}")

    lines = cp.stdout.splitlines()
    json_start = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith("{")), None)
    if json_start is None:
        raise RuntimeError(f"No JSON found in output for {cfg['id']}:\n{cp.stdout[:500]}")
    return json.loads("\n".join(lines[json_start:]))


def wait_for_unthrottled(adb_bin: str, max_batt_c: float, min_idle: int) -> dict[str, Any]:
    """Wait until SoC clocks stabilize (>=1.625/1.85 GHz), RAM >=2.1 GB, and CPU is idle."""
    deadline = time.time() + 75.0
    while time.time() < deadline:
        t = p1a.read_device_telemetry(adb_bin)
        if (
            t.get("cpu0_max_khz", 0) >= 1625000
            and t.get("cpu6_max_khz", 0) >= 1850000
            and t.get("mem_avail_kb", 0) >= 2100000
            and t.get("cpu_idle_pct", 0) >= min_idle
            and t.get("battery_temp_c", 99.0) <= max_batt_c
        ):
            return t
        print(
            f"  [cool/mem gate] idle={t.get('cpu_idle_pct')}% c0max={t.get('cpu0_max_khz')} "
            f"c6max={t.get('cpu6_max_khz')} avail={t.get('mem_avail_kb')}KB batt={t.get('battery_temp_c')}C",
            flush=True,
        )
        time.sleep(6)
    return p1a.wait_for_clean_device(
        adb_bin, max_batt_c, min_idle_pct=min_idle, min_cpu0_max=1625000, min_cpu6_max=1850000
    )


def aggregate_passes(passes: list[dict[str, Any]], dense_ref: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_cfg: dict[str, list[dict[str, Any]]] = {}
    for run in passes:
        by_cfg.setdefault(run["config_id"], []).append(run)

    # Mean dense baseline per prompt across interleaved passes
    n_prompts = len(dense_ref[0]["result"]["prompts"])
    dense_prompt_ms = [
        sum(d["result"]["prompts"][i]["decode_ms"] for d in dense_ref) / len(dense_ref)
        for i in range(n_prompts)
    ]
    dense_prompt_gen = [dense_ref[0]["result"]["prompts"][i]["gen_tokens"] for i in range(n_prompts)]
    dense_tot_gen = sum(dense_prompt_gen)
    dense_tot_ms = sum(dense_prompt_ms)
    dense_ts = (1000.0 * dense_tot_gen / dense_tot_ms) if dense_tot_ms > 0 else 0.0

    summaries: list[dict[str, Any]] = []
    for cfg in PATH1B_CONFIGS:
        cid = cfg["id"]
        c_runs = by_cfg.get(cid, [])
        if not c_runs:
            continue
        mean_dec_ms = sum(sum(p["decode_ms"] for p in r["result"]["prompts"]) for r in c_runs) / len(c_runs)
        mean_draft_ms = sum(sum(p["draft_ms"] for p in r["result"]["prompts"]) for r in c_runs) / len(c_runs)
        tot_gen = sum(p["gen_tokens"] for p in c_runs[0]["result"]["prompts"])
        tot_verify = sum(p["verify_calls"] for p in c_runs[0]["result"]["prompts"])
        tot_prop = sum(p["draft_proposed"] for p in c_runs[0]["result"]["prompts"])
        tot_acc = sum(p["draft_accepted"] for p in c_runs[0]["result"]["prompts"])
        tot_rb_fail = sum(sum(p["rollback_failures"] for p in r["result"]["prompts"]) for r in c_runs)
        agg_ts = (1000.0 * tot_gen / mean_dec_ms) if mean_dec_ms > 0 else 0.0
        agg_tau = ((tot_acc + tot_verify) / tot_verify) if tot_verify > 0 else 0.0

        mismatches = []
        per_prompt = []
        for i in range(n_prompts):
            ref_ids = dense_ref[0]["result"]["prompts"][i]["token_ids"]
            for r in c_runs:
                if r["result"]["prompts"][i]["token_ids"] != ref_ids:
                    mismatches.append(f"{p1a.PROMPTS[i]['id']}@{r['pass']}")
            avg_p_ms = sum(r["result"]["prompts"][i]["decode_ms"] for r in c_runs) / len(c_runs)
            avg_p_draft = sum(r["result"]["prompts"][i]["draft_ms"] for r in c_runs) / len(c_runs)
            p0 = c_runs[0]["result"]["prompts"][i]
            p_ts = (1000.0 * p0["gen_tokens"] / avg_p_ms) if avg_p_ms > 0 else 0.0
            d_ts = (1000.0 * dense_prompt_gen[i] / dense_prompt_ms[i]) if dense_prompt_ms[i] > 0 else 0.0
            per_prompt.append(
                {
                    "prompt_id": p1a.PROMPTS[i]["id"],
                    "domain": p1a.PROMPTS[i]["domain"],
                    "turn": p1a.PROMPTS[i]["turn"],
                    "gen_tokens": p0["gen_tokens"],
                    "mean_decode_ms": round(avg_p_ms, 2),
                    "mean_decode_ts": round(p_ts, 2),
                    "mean_draft_ms": round(avg_p_draft, 3),
                    "speedup_vs_dense": round((p_ts / d_ts) if d_ts > 0 else 0.0, 4),
                    "mean_tau": p0["mean_tau"],
                    "draft_accepted": p0["draft_accepted"],
                    "draft_proposed": p0["draft_proposed"],
                }
            )

        summaries.append(
            {
                "config_id": cid,
                "k_max": cfg["k_max"],
                "drafter": c_runs[0]["result"]["drafter"],
                "actual_n_rs_seq": c_runs[0]["result"]["actual_n_rs_seq"],
                "peak_rss_kb": max(r["result"]["peak_rss_kb"] for r in c_runs),
                "total_gen_tokens": tot_gen,
                "mean_decode_ms": round(mean_dec_ms, 2),
                "mean_decode_ts": round(agg_ts, 3),
                "mean_draft_ms": round(mean_draft_ms, 3),
                "speedup_vs_dense": round((agg_ts / dense_ts) if dense_ts > 0 else 0.0, 4),
                "agg_mean_tau": round(agg_tau, 3),
                "draft_accepted": tot_acc,
                "draft_proposed": tot_prop,
                "total_rollback_failures": tot_rb_fail,
                "token_id_mismatches": mismatches,
                "per_prompt": per_prompt,
            }
        )
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Path I-B interleaved on Vivo Y27.")
    parser.add_argument("--adb", default=p1a.DEFAULT_ADB)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--taskset", default="fc", help="CPU affinity hex mask (fc isolates cores 2-7 from OS daemons on 0-1)")
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--n-predict", type=int, default=96)
    parser.add_argument("--max-batt-c", type=float, default=40.0)
    parser.add_argument("--min-idle", type=int, default=650)
    parser.add_argument("--reps", type=int, default=2, help="Number of interleaved passes (AB/BA when 2)")
    args = parser.parse_args()

    if not LOCAL_DRAFTER.exists():
        print(f"Missing trained drafter model: {LOCAL_DRAFTER}", file=sys.stderr)
        return 2

    cp_push = p1a.run_cmd([args.adb, "push", str(LOCAL_DRAFTER), DEVICE_DRAFTER], timeout=60)
    if cp_push.returncode != 0:
        print(f"Failed pushing drafter model: {cp_push.stderr}", file=sys.stderr)
        return 1

    prompt_files = p1a.push_prompts(args.adb)
    model = p1a.MODELS[1]  # QAD-Q4_0_emb4
    passes: list[dict[str, Any]] = []

    print(f"=== Benchmarking Path I-B on {model['label']} ({args.reps} interleaved passes, -t {args.threads}, taskset {args.taskset}) ===", flush=True)
    for rep in range(args.reps):
        order = PATH1B_CONFIGS if (rep % 2 == 0) else list(reversed(PATH1B_CONFIGS))
        print(f"\n--- Pass {rep + 1}/{args.reps} ---", flush=True)
        for cfg in order:
            pre_tel = wait_for_unthrottled(args.adb, args.max_batt_c, args.min_idle)
            t0 = time.time()
            res = run_config_taskset(
                args.adb,
                f"p1b_{model['id']}_r{rep}",
                model["device_path"],
                prompt_files,
                cfg,
                args.threads,
                args.taskset,
                args.ctx,
                args.n_predict,
                "none",
            )
            elapsed_s = time.time() - t0
            post_tel = p1a.read_device_telemetry(args.adb)
            dec_tot = sum(p["decode_ms"] for p in res["prompts"])
            gen_tot = sum(p["gen_tokens"] for p in res["prompts"])
            draft_tot = sum(p["draft_ms"] for p in res["prompts"])
            ts = (1000.0 * gen_tot / dec_tot) if dec_tot > 0 else 0.0
            print(
                f"  [r{rep} {cfg['id']}] dec={dec_tot:.1f}ms ({ts:.2f} tok/s) draft={draft_tot:.2f}ms "
                f"rss={res['peak_rss_kb']}KB idle={post_tel.get('cpu_idle_pct')}% wall={elapsed_s:.1f}s",
                flush=True,
            )
            passes.append(
                {
                    "pass": rep,
                    "config_id": cfg["id"],
                    "k_max": cfg["k_max"],
                    "pre_telemetry": pre_tel,
                    "post_telemetry": post_tel,
                    "wall_elapsed_s": round(elapsed_s, 2),
                    "result": res,
                }
            )

    dense_runs = [r for r in passes if r["config_id"] == "dense_k0"]
    summary = aggregate_passes(passes, dense_runs)
    overall_ok = all(
        (s["token_id_mismatches"] == [] and s["total_rollback_failures"] == 0 and (s["k_max"] == 0 or s["actual_n_rs_seq"] == s["k_max"]))
        for s in summary
    )

    out_payload = {
        "benchmark": "path1b_tinydraft_spec",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "drafter_model_bytes": LOCAL_DRAFTER.stat().st_size,
        "reps": args.reps,
        "threads": args.threads,
        "taskset": args.taskset,
        "load_mode": "none",
        "exact_match_all": overall_ok,
        "summary": summary,
        "passes": passes,
    }
    digest = hashlib.sha256(json.dumps(out_payload, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    out_path = Path(r"d:\Strawberries\fastest_mobile_llm_inference\results") / f"path1b_tinydraft_{digest}.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    print("\n=== PATH I-B SUMMARY ===", flush=True)
    for s in summary:
        print(
            f"  {s['config_id']:18s}: {s['mean_decode_ts']:6.2f} tok/s ({s['speedup_vs_dense']:.3f}x), "
            f"tau={s['agg_mean_tau']:.3f}, acc={s['draft_accepted']}/{s['draft_proposed']}, "
            f"draft={s['mean_draft_ms']:.2f}ms, rss={s['peak_rss_kb']}KB, mismatches={s['token_id_mismatches']}",
            flush=True,
        )
    print(f"Saved: {out_path}", flush=True)
    print(f"HARD_PASS_GATE={'PASS' if overall_ok else 'FAIL'}", flush=True)
    return 0 if overall_ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
