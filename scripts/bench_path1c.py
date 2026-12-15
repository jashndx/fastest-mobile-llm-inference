#!/usr/bin/env python3
"""
Path I-C Benchmark Runner: TinyDraft-1L vs TinyDraft-2L (with cross-turn session 3-gram cache).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(r"d:\Strawberries\fastest_mobile_llm_inference\scripts")
sys.path.insert(0, str(SCRIPTS_DIR))
import bench_path1a as p1a  # noqa: E402
import bench_path1b as p1b  # noqa: E402

DEVICE_DRAFTER_1L = f"{p1a.DEVICE_DIR}/tinydraft_1l_d384_v16384.bin"
DEVICE_DRAFTER_2L = f"{p1a.DEVICE_DIR}/tinydraft_2l_d384_v16384.bin"
LOCAL_DRAFTER_2L = Path(r"d:\Strawberries\fastest_mobile_llm_inference\models\tinydraft_2l_d384_v16384.bin")

PATH1C_CONFIGS = [
    {"id": "dense_k0", "k_max": 0, "extra_args": []},
    {"id": "path1b_tile_k3", "k_max": 3, "extra_args": ["--tile-pad", "--drafter-model", DEVICE_DRAFTER_1L, "--suffix-min", "2", "--draft-thresh", "1.25", "--draft-threads", "1"]},
    {"id": "path1c_2l_t125", "k_max": 3, "extra_args": ["--tile-pad", "--drafter-model", DEVICE_DRAFTER_2L, "--suffix-min", "2", "--draft-thresh", "1.25", "--draft-threads", "1"]},
    {"id": "path1c_2l_t105", "k_max": 3, "extra_args": ["--tile-pad", "--drafter-model", DEVICE_DRAFTER_2L, "--suffix-min", "2", "--draft-thresh", "1.05", "--draft-threads", "1"]},
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adb", default=p1a.DEFAULT_ADB)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--taskset", default="fc")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--n-predict", type=int, default=96)
    ap.add_argument("--max-batt-c", type=float, default=31.0)
    ap.add_argument("--min-idle", type=int, default=600)
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()

    model_path = f"{p1a.DEVICE_DIR}/LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf"
    prompt_files = p1a.push_prompts(args.adb)
    p1a.adb_shell(args.adb, f"chmod 755 {p1a.DEVICE_BIN}", timeout=20)

    print(f"=== Benchmarking Path I-C on QAD-Q4_0_emb4 ({args.reps} ABBA passes, -t {args.threads}, taskset {args.taskset}) ===", flush=True)
    all_runs: list[dict[str, Any]] = []
    for rep in range(args.reps):
        order = PATH1C_CONFIGS if (rep % 2 == 0) else list(reversed(PATH1C_CONFIGS))
        print(f"\n--- Pass {rep + 1}/{args.reps} ---", flush=True)
        for cfg in order:
            pre_t = p1b.wait_for_unthrottled(args.adb, args.max_batt_c, args.min_idle)
            t0 = time.time()
            res = p1b.run_config_taskset(
                args.adb, "p1c", model_path, prompt_files, cfg,
                args.threads, args.taskset, args.ctx, args.n_predict, "none",
            )
            wall = time.time() - t0
            post_t = p1a.read_device_telemetry(args.adb)
            tot_g = sum(p["gen_tokens"] for p in res["prompts"])
            dec_ms = sum(p["decode_ms"] for p in res["prompts"])
            draft_ms = sum(p["draft_ms"] for p in res["prompts"])
            dec_ts = (1000.0 * tot_g / dec_ms) if dec_ms > 0 else 0.0
            print(
                f"  [r{rep} {cfg['id']}] dec={dec_ms:.1f}ms ({dec_ts:.2f} tok/s) "
                f"draft={draft_ms:.2f}ms rss={res['peak_rss_kb']}KB idle={post_t['cpu_idle_pct']}% wall={wall:.1f}s",
                flush=True,
            )
            all_runs.append({"pass": rep, "config_id": cfg["id"], "pre_telemetry": pre_t, "post_telemetry": post_t, "wall_s": round(wall, 2), "result": res})

    dense_by_pass = {r["pass"]: r["result"] for r in all_runs if r["config_id"] == "dense_k0"}
    summary_rows: list[dict[str, Any]] = []
    exact_all = True
    for cfg in PATH1C_CONFIGS:
        cid = cfg["id"]
        runs = [r for r in all_runs if r["config_id"] == cid]
        tot_toks = sum(p["gen_tokens"] for p in runs[0]["result"]["prompts"])
        mean_dec_ms = sum(sum(p["decode_ms"] for p in r["result"]["prompts"]) for r in runs) / len(runs)
        mean_dec_ts = (1000.0 * tot_toks / mean_dec_ms) if mean_dec_ms > 0 else 0.0
        mean_draft_ms = sum(sum(p["draft_ms"] for p in r["result"]["prompts"]) for r in runs) / len(runs)
        tot_acc = sum(sum(p["draft_accepted"] for p in r["result"]["prompts"]) for r in runs)
        tot_prop = sum(sum(p["draft_proposed"] for p in r["result"]["prompts"]) for r in runs)
        tot_ver = sum(sum(p["verify_calls"] for p in r["result"]["prompts"]) for r in runs)
        mean_tau = (tot_toks * len(runs) / tot_ver) if tot_ver > 0 else 1.0
        max_rss = max(r["result"]["peak_rss_kb"] for r in runs)
        mismatches = []
        for r in runs:
            d_prompts = dense_by_pass[r["pass"]]["prompts"]
            for i, p in enumerate(r["result"]["prompts"]):
                if p["token_ids"] != d_prompts[i]["token_ids"]:
                    mismatches.append({"pass": r["pass"], "prompt_idx": i})
                    exact_all = False
        summary_rows.append({
            "config_id": cid, "k_max": cfg["k_max"], "peak_rss_kb": max_rss,
            "mean_decode_ms": round(mean_dec_ms, 2), "mean_decode_ts": round(mean_dec_ts, 3),
            "mean_draft_ms": round(mean_draft_ms, 3), "agg_mean_tau": round(mean_tau, 3),
            "draft_accepted": tot_acc // len(runs), "draft_proposed": tot_prop // len(runs),
            "token_id_mismatches": mismatches,
        })

    dense_ts = next(s["mean_decode_ts"] for s in summary_rows if s["config_id"] == "dense_k0")
    print("\n=== PATH I-C SUMMARY ===")
    for s in summary_rows:
        s["speedup_vs_dense"] = round(s["mean_decode_ts"] / dense_ts, 4) if dense_ts > 0 else 0.0
        print(f"  {s['config_id']:18s}: {s['mean_decode_ts']:6.2f} tok/s ({s['speedup_vs_dense']:.3f}x), tau={s['agg_mean_tau']:.3f}, acc={s['draft_accepted']}/{s['draft_proposed']}, draft={s['mean_draft_ms']:.2f}ms, rss={s['peak_rss_kb']}KB, mismatches={s['token_id_mismatches']}")

    out_dir = Path(r"d:\Strawberries\fastest_mobile_llm_inference\results")
    cid_hash = hashlib.sha256(datetime.now(timezone.utc).isoformat().encode()).hexdigest()[:10]
    out_path = out_dir / f"path1c_tinydraft2l_{cid_hash}.json"
    out_path.write_text(json.dumps({
        "benchmark": "path1c_tinydraft2l_spec",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "drafter_2l_bytes": LOCAL_DRAFTER_2L.stat().st_size,
        "exact_match_all": exact_all,
        "summary": summary_rows,
        "passes": all_runs,
    }, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}\nHARD_PASS_GATE={'PASS' if exact_all else 'FAIL'}")


if __name__ == "__main__":
    main()
