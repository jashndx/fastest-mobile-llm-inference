"""Offline unit tests for Vivo Y27 benchmark harness and saved results integrity."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

BASE_DIR = Path(r"d:\Strawberries\fastest_mobile_llm_inference")
sys.path.insert(0, str(BASE_DIR / "scripts"))
sys.path.insert(0, str(BASE_DIR / "research"))

import bench_vivo_y27  # noqa: E402
import roofline_proofs  # noqa: E402


class TestBenchHarness(unittest.TestCase):
    """Validate script invariants, recorded benchmark schema, and roofline math."""

    def test_absolute_paths_exist(self) -> None:
        self.assertTrue(bench_vivo_y27.BASE_DIR.is_absolute())
        self.assertTrue(bench_vivo_y27.ADB_EXE.is_absolute())
        self.assertTrue((bench_vivo_y27.MODEL_DIR / bench_vivo_y27.Q4_0_MODEL).exists())
        self.assertTrue((bench_vivo_y27.MODEL_DIR / bench_vivo_y27.Q4_KM_MODEL).exists())

    def test_saved_benchmark_results_valid(self) -> None:
        result_files = sorted((BASE_DIR / "results").glob("vivo_y27_bench_*.json"), key=lambda p: p.stat().st_mtime)
        self.assertTrue(result_files, "Expected at least one benchmark result JSON file")
        data = json.loads(result_files[-1].read_text(encoding="utf-8"))
        self.assertEqual(data["device_model"], "V2249")
        self.assertGreaterEqual(len(data["rows"]), 20)
        tg_rows = [r for r in data["rows"] if r.get("n_gen", 0) > 0]
        self.assertTrue(any(r["avg_ts"] > 11.0 for r in tg_rows))

    def test_phase2_profile_and_roofline_proofs(self) -> None:
        prof_files = sorted((BASE_DIR / "results").glob("lfm25_bottleneck_profile_*.json"), key=lambda p: p.stat().st_mtime)
        self.assertTrue(prof_files, "Expected Phase 2 bottleneck profile JSON")
        prof = json.loads(prof_files[-1].read_text(encoding="utf-8"))
        self.assertEqual(len(prof["activation_and_shortlist_profile"]["layer_residual"]), 16)
        hw = roofline_proofs.HelioG85Hardware()
        slow_tps = roofline_proofs.tps_speculative(hw, alpha=0.80, k=4, draft_bytes_mb=310.0)
        fast_tps = roofline_proofs.tps_speculative(hw, alpha=0.80, k=4, draft_bytes_mb=12.0, verify_bytes_mb=658.8, draft_compute_ms=0.5)
        self.assertLess(slow_tps, 12.0)
        self.assertGreater(fast_tps, 22.0)

    def test_path1a_markov_spec_results_and_exact_gate(self) -> None:
        p1a_files = sorted((BASE_DIR / "results").glob("path1a_markov_spec_*.json"), key=lambda p: p.stat().st_mtime)
        self.assertTrue(p1a_files, "Expected Path I-A benchmark result JSON")
        data = json.loads(p1a_files[-1].read_text(encoding="utf-8"))
        model_ids = {m["id"]: m for m in data["models"]}
        self.assertIn("qad_q4_0", model_ids)
        self.assertIn("qad_q4_0_emb4", model_ids)

        for mid, model_block in model_ids.items():
            summary = model_block["summary"]
            self.assertTrue(summary["exact_match_all"], f"Exact match failed for {mid}")
            runs_by_cfg = {r["config_id"]: r["result"] for r in model_block["runs"]}
            dense_prompts = runs_by_cfg["dense_k0"]["prompts"]
            for cfg_sum in summary["configs"]:
                self.assertEqual(cfg_sum["total_rollback_failures"], 0)
                self.assertEqual(cfg_sum["token_id_mismatches"], [])
                res = runs_by_cfg[cfg_sum["config_id"]]
                if cfg_sum["k_max"] > 0:
                    self.assertEqual(res["actual_n_rs_seq"], cfg_sum["k_max"])
                for idx, p in enumerate(res["prompts"]):
                    self.assertEqual(p["token_ids"], dense_prompts[idx]["token_ids"])

        emb4_cfgs = {c["config_id"]: c for c in model_ids["qad_q4_0_emb4"]["summary"]["configs"]}
        self.assertGreater(emb4_cfgs["suffix_only_k4"]["speedup_vs_dense"], 1.15)
        self.assertLess(emb4_cfgs["suffix_only_k4"]["peak_rss_kb"], 900_000)

    def test_path1b_tinydraft_model_train_and_abba_gate(self) -> None:
        import struct

        model_bin = Path(r"d:\Strawberries\fastest_mobile_llm_inference\models\tinydraft_1l_d384_v16384.bin")
        train_json = Path(r"d:\Strawberries\fastest_mobile_llm_inference\results\tinydraft_1l_train_summary.json")
        self.assertTrue(model_bin.exists(), f"Missing trained TinyDraft binary: {model_bin}")
        self.assertTrue(train_json.exists(), f"Missing training summary: {train_json}")
        self.assertLessEqual(model_bin.stat().st_size, 15 * 1024 * 1024)

        with open(model_bin, "rb") as f:
            magic, ver, v_full, v_hot, d_target, d_draft, d_tok, n_heads, n_kv, d_ffn = struct.unpack(
                "<IIIIIIIIII", f.read(40)
            )
        self.assertEqual(magic, 0x4454464C)
        self.assertEqual(ver, 1)
        self.assertEqual((v_full, v_hot, d_target, d_draft), (65536, 16384, 2048, 384))
        self.assertGreater(d_tok, 0)
        self.assertEqual((n_heads, n_kv, d_ffn), (6, 2, 1024))

        tr = json.loads(train_json.read_text(encoding="utf-8"))
        self.assertGreaterEqual(tr["int8_val"]["mean_tau"], 1.85)
        self.assertGreater(tr["int8_val"]["alpha_s0"], 0.40)

        results_dir = Path(r"d:\Strawberries\fastest_mobile_llm_inference\results")
        p1b_files = sorted(results_dir.glob("path1b_tinydraft_*.json"), key=lambda p: p.stat().st_mtime)
        self.assertGreater(len(p1b_files), 0, "Expected saved path1b_tinydraft_*.json")
        data = json.loads(p1b_files[-1].read_text(encoding="utf-8"))

        self.assertTrue(data["exact_match_all"], "Path I-B Hard Pass Gate failed")
        self.assertEqual(data["drafter_model_bytes"], model_bin.stat().st_size)
        self.assertGreaterEqual(data["reps"], 2)

        sum_by_cfg = {s["config_id"]: s for s in data["summary"]}
        for cid, cfg_sum in sum_by_cfg.items():
            self.assertEqual(cfg_sum["token_id_mismatches"], [], f"Token mismatch in {cid}")
            self.assertEqual(cfg_sum["total_rollback_failures"], 0, f"Rollback failures in {cid}")
            self.assertLess(cfg_sum["peak_rss_kb"], 900_000)
            if cfg_sum["k_max"] > 0:
                self.assertEqual(cfg_sum["actual_n_rs_seq"], cfg_sum["k_max"])

        dense_passes = {r["pass"]: r["result"]["prompts"] for r in data["passes"] if r["config_id"] == "dense_k0"}
        for r in data["passes"]:
            ref_prompts = dense_passes[r["pass"]]
            for idx, p in enumerate(r["result"]["prompts"]):
                self.assertEqual(p["token_ids"], ref_prompts[idx]["token_ids"])

        winner = sum_by_cfg["path1b_tile_k3"]
        self.assertGreater(winner["speedup_vs_dense"], 1.35)
        self.assertGreater(winner["mean_decode_ts"], sum_by_cfg["path1a_suffix_k4"]["mean_decode_ts"])

    def test_path2_sparsity_gate_summary(self) -> None:
        gate_json = Path(r"d:\Strawberries\fastest_mobile_llm_inference\results\path2_sparsity_gate_summary.json")
        self.assertTrue(gate_json.exists(), f"Missing Path II gate summary: {gate_json}")
        data = json.loads(gate_json.read_text(encoding="utf-8"))

        self.assertEqual(data["verdict"], "FALSIFIED_ZERO_SHOT_FFN_SPARSITY_AT_M4")
        self.assertEqual(data["extract_meta"]["layer0_saved"], data["extract_meta"]["layer15_saved"])
        self.assertGreaterEqual(data["extract_meta"]["n_tokens_saved"], 7000)

        clust = data["clustering_and_predictor"]
        self.assertGreater(clust["mean_ora_k64_elem"], clust["mean_ora_k64_blk32"])
        self.assertGreater(clust["mean_ora_k64_elem"], clust["mean_ora_k64_id"])

        ev = data["pc_eval_gate"]
        self.assertGreater(ev["oracle_elem_k64"]["val_ppl"], ev["dense_s40"]["val_ppl"])
        self.assertGreater(ev["pred_elem_k80_m4"]["batch_union_active_frac"], 0.80)
        self.assertGreater(ev["pred_elem_k96_m4"]["batch_union_active_frac"], 0.90)

        moe = data["device_probes_vivo_y27"]["lfm2moe_p1_p4_ms"]
        self.assertGreater(moe["moe_E8_k4"]["p4_ms"], moe["dense_q4_0_emb4"]["p4_ms"])
        neon = data["device_probes_vivo_y27"]["custom_neon_q4_0_4x4_ffn_16l_ms"]
        self.assertLess(neon["64_128_50pct"]["m4_ms"], neon["128_128_dense"]["m4_ms"] * 0.60)

    def test_chat_compare_app_helpers(self):
        app_dir = r"d:\Strawberries\fastest_mobile_llm_inference\app"
        if app_dir not in sys.path:
            sys.path.insert(0, app_dir)
        import chat_compare_app as app

        formatted = app.format_lfm2_multiturn([
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "Summarize"},
        ])
        self.assertIn("<|im_start|>user\nHello<|im_end|>", formatted)
        self.assertIn("<|im_start|>assistant\nHi there<|im_end|>", formatted)
        self.assertTrue(formatted.endswith("<|im_start|>assistant\n"))

        base_cmd = app.build_device_shell_cmd("baseline", n_predict=64, threads=6, taskset_mask="fc")
        self.assertIn("taskset fc", base_cmd)
        self.assertIn("-t 6", base_cmd)
        self.assertIn("--lm-none", base_cmd)
        self.assertIn("-k 0", base_cmd)
        self.assertIn("--raw-prompt", base_cmd)

        fw_cmd = app.build_device_shell_cmd("framework", n_predict=64, threads=6, taskset_mask="fc")
        self.assertIn("-k 3", fw_cmd)
        self.assertIn("--lm-none", fw_cmd)
        self.assertIn("--tile-pad", fw_cmd)
        self.assertIn("tinydraft_1l_d384_v16384.bin", fw_cmd)

        sample = (
            'noise\n'
            '{"peak_rss_kb": 822388, "prompts": [{"text": "ok", "token_ids": [1, 2], '
            '"prompt_tokens": 10, "gen_tokens": 2, "prefill_ms": 120.0, "prefill_ts": 83.3, '
            '"decode_ms": 135.0, "decode_ts": 14.81, "draft_ms": 12.0, "mean_tau": 1.9, '
            '"draft_accepted": 1, "draft_proposed": 2, "verify_calls": 1, "rollback_failures": 0}]}\n'
            'trailer'
        )
        parsed = app.parse_bench_json(sample)
        self.assertEqual(parsed["decode_ts"], 14.81)
        self.assertEqual(parsed["peak_rss_kb"], 822388)
        self.assertEqual(parsed["token_ids"], [1, 2])


if __name__ == "__main__":
    unittest.main()
