#!/usr/bin/env python3
"""
Side-by-Side Mobile LLM Chat & Benchmark App (Baseline LFM2.5 vs Our Path I-B Framework).

Runs live on connected Vivo Y27 (Helio G85, 6 GB RAM) over ADB using:
  - Baseline: LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf (`-k 0 --lm-none -t 6 --taskset fc`)
  - Our Framework (Path I-B): TinyDraft-1L (12.95 MiB int8) + Verbatim Suffix>=2 +
    p=4 NEON Tile Alignment (`--tile-pad -k 3`) + O(1) ShortConv Rollback + `--lm-none`
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

DEFAULT_ADB = r"C:\Users\Admin\AppData\Local\Android\Sdk\platform-tools\adb.exe"
DEVICE_DIR = "/data/local/tmp/llm_bench"
DEVICE_BIN = f"{DEVICE_DIR}/markov_spec_bench"
DEVICE_MODEL = f"{DEVICE_DIR}/LFM2.5-1.2B-Instruct-QAD-Q4_0_emb4.gguf"
DEVICE_DRAFTER = f"{DEVICE_DIR}/tinydraft_1l_d384_v16384.bin"
DEVICE_PROMPT = f"{DEVICE_DIR}/chat_ui_prompt.txt"

PRESET_PROMPTS = {
    "JSON Edit": (
        'Update the JSON record below by changing only "plan" to "pro" and "active" to true, '
        "keeping all other fields identical. Return only the updated JSON object.\n"
        '{"id":"usr_88412","email":"ananya.verma@example.org","role":"researcher",'
        '"plan":"free","active":false,"quota_mb":2048,"region":"ap-south-1",'
        '"webhook_url":"https://api.example.org/hooks/v2/events"}'
    ),
    "Python Refactor": (
        "Refactor the duplicated check below into a helper function `is_ready(item)` cleanly in Python:\n"
        "```python\n"
        'if req.get("status") == "ready" and req.get("retries", 0) < 3:\n'
        '    dispatch(req["payload"])\n'
        'if job.get("status") == "ready" and job.get("retries", 0) < 3:\n'
        '    dispatch(job["payload"])\n'
        "```"
    ),
    "Math Speedup": (
        "Solve step by step: A mobile CPU loads 420 MB of weights per token at 11.2 GB/s. "
        "Calculate baseline tok/s and speculative tok/s if tau=2.6 with 8% verify overhead."
    ),
}


def format_lfm2_multiturn(messages: list[dict[str, str]]) -> str:
    """Format multi-turn user/assistant messages using LFM2 ChatML markers."""
    parts: list[str] = []
    for m in messages:
        role = m["role"]
        content = m["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def build_device_shell_cmd(
    mode: str,
    prompt_dev_path: str = DEVICE_PROMPT,
    n_predict: int = 96,
    threads: int = 6,
    taskset_mask: str = "fc",
    n_ctx: int = 1024,
) -> str:
    """Build exact ADB shell command for either baseline (`dense_k0`) or our framework (`path1b`)."""
    base = (
        f"cd {DEVICE_DIR} && export LD_LIBRARY_PATH={DEVICE_DIR} && "
        f"taskset {taskset_mask} {DEVICE_BIN} -m {DEVICE_MODEL} "
        f"-t {threads} -c {n_ctx} -n {n_predict} --lm-none --raw-prompt --prompt-file {prompt_dev_path}"
    )
    if mode == "baseline":
        return f"{base} -k 0 2>/dev/null"
    if mode == "framework":
        return (
            f"{base} -k 3 --tile-pad --drafter-model {DEVICE_DRAFTER} "
            f"--suffix-min 2 --draft-thresh 1.25 --draft-threads 1 2>/dev/null"
        )
    raise ValueError(f"Unknown mode: {mode}")


def parse_bench_json(raw_stdout: str) -> dict[str, Any]:
    """Parse JSON result emitted by `markov_spec_bench` into normalized UI metrics."""
    lines = raw_stdout.splitlines()
    jstart = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith("{")), None)
    if jstart is None:
        raise RuntimeError(f"No JSON found in markov_spec_bench output:\n{raw_stdout[:400]}")
    data, _ = json.JSONDecoder().raw_decode("\n".join(lines[jstart:]))
    p0 = data["prompts"][0]
    return {
        "text": p0["text"],
        "token_ids": p0["token_ids"],
        "prompt_tokens": p0["prompt_tokens"],
        "gen_tokens": p0["gen_tokens"],
        "prefill_ms": p0["prefill_ms"],
        "prefill_ts": p0["prefill_ts"],
        "decode_ms": p0["decode_ms"],
        "decode_ts": p0["decode_ts"],
        "draft_ms": p0["draft_ms"],
        "mean_tau": p0["mean_tau"],
        "draft_accepted": p0["draft_accepted"],
        "draft_proposed": p0["draft_proposed"],
        "verify_calls": p0["verify_calls"],
        "rollback_failures": p0["rollback_failures"],
        "peak_rss_kb": data["peak_rss_kb"],
    }


def check_adb_device(adb_bin: str = DEFAULT_ADB) -> tuple[bool, str]:
    """Return (connected, device_label_or_error)."""
    try:
        cp = subprocess.run([adb_bin, "devices"], capture_output=True, text=True, timeout=10, check=False)
        for ln in cp.stdout.splitlines()[1:]:
            if "\tdevice" in ln:
                serial = ln.split("\t")[0].strip()
                return True, serial
        return False, "No ADB device in 'device' state"
    except Exception as exc:
        return False, str(exc)


def run_on_device(
    adb_bin: str,
    mode: str,
    formatted_prompt: str,
    n_predict: int = 96,
    threads: int = 6,
    taskset_mask: str = "fc",
) -> dict[str, Any]:
    """Push formatted prompt to Vivo Y27 and execute one inference pass."""
    with tempfile.TemporaryDirectory() as td:
        local_p = os.path.join(td, "chat_ui_prompt.txt")
        with open(local_p, "w", encoding="utf-8", newline="\n") as f:
            f.write(formatted_prompt)
        push = subprocess.run([adb_bin, "push", local_p, DEVICE_PROMPT], capture_output=True, text=True, timeout=20, check=False)
        if push.returncode != 0:
            raise RuntimeError(f"adb push failed: {push.stderr}")

    cmd = build_device_shell_cmd(mode, DEVICE_PROMPT, n_predict=n_predict, threads=threads, taskset_mask=taskset_mask)
    cp = subprocess.run([adb_bin, "shell", cmd], capture_output=True, text=True, timeout=240, check=False)
    if cp.returncode != 0:
        raise RuntimeError(f"markov_spec_bench ({mode}) failed rc={cp.returncode}: {cp.stderr}\n{cp.stdout[:300]}")
    return parse_bench_json(cp.stdout)


def main() -> None:
    st.set_page_config(page_title="LFM2.5 Vivo Y27: Baseline vs Accelerated", layout="wide")
    st.title("LFM2.5-1.2B on Vivo Y27: Baseline vs Hybrid Speculative Decoding")
    st.caption("100% lossless side-by-side comparison on MediaTek Helio G85 (6 GB RAM) via ADB")

    if "turns" not in st.session_state:
        st.session_state.turns = []

    with st.sidebar:
        st.subheader("Device & Run Controls")
        adb_bin = st.text_input("ADB Path", value=DEFAULT_ADB)
        connected, dev_info = check_adb_device(adb_bin)
        if connected:
            st.success(f"Connected: `{dev_info}`")
        else:
            st.error(f"Disconnected: {dev_info}")

        run_mode = st.radio(
            "Execution Mode",
            options=["Compare Both (Baseline vs Accelerated)", "Accelerated Only (TinyDraft-1L + NEON p=4)"],
            index=0,
        )
        n_predict = st.slider("Max New Tokens", min_value=32, max_value=192, value=96, step=16)
        if st.button("Clear Conversation", width="stretch"):
            st.session_state.turns = []
            st.rerun()

        st.divider()
        st.markdown("**Preset Prompts**")
        preset_choice = None
        for label in PRESET_PROMPTS:
            if st.button(label, width="stretch"):
                preset_choice = PRESET_PROMPTS[label]

    # Top latest-turn metrics summary
    if st.session_state.turns:
        last = st.session_state.turns[-1]
        fw = last.get("framework")
        bl = last.get("baseline")
        c1, c2, c3, c4 = st.columns(4)
        if fw and bl:
            spd = fw["decode_ts"] / bl["decode_ts"] if bl["decode_ts"] > 0 else 0.0
            exact = fw["token_ids"] == bl["token_ids"]
            c1.metric("Accelerated (TinyDraft-1L + p=4)", f"{fw['decode_ts']:.2f} tok/s", f"{spd:.2f}x vs Baseline")
            c2.metric("Baseline LFM2.5 (dense)", f"{bl['decode_ts']:.2f} tok/s")
            c3.metric("Mean Acceptance (tau)", f"{fw['mean_tau']:.2f}", f"{fw['draft_accepted']}/{fw['draft_proposed']} drafts")
            c4.metric("Output Parity & RSS", "100% Bit-Exact" if exact else "Mismatch!", f"{fw['peak_rss_kb'] // 1024} MiB RSS")
        elif fw:
            c1.metric("Accelerated (TinyDraft-1L + p=4)", f"{fw['decode_ts']:.2f} tok/s")
            c2.metric("Mean Acceptance (tau)", f"{fw['mean_tau']:.2f}", f"{fw['draft_accepted']}/{fw['draft_proposed']} drafts")
            c3.metric("Decode Time", f"{fw['decode_ms']:.0f} ms", f"{fw['gen_tokens']} tokens")
            c4.metric("Peak RSS", f"{fw['peak_rss_kb'] // 1024} MiB")

    # Side-by-side chat columns
    col_bl, col_fw = st.columns(2)
    with col_bl:
        st.subheader("Baseline LFM2.5 (`dense_k0`)")
        for t in st.session_state.turns:
            with st.chat_message("user"):
                st.write(t["user"])
            with st.chat_message("assistant"):
                if t.get("baseline"):
                    b = t["baseline"]
                    st.write(b["text"])
                    st.caption(f"{b['decode_ts']:.2f} tok/s | {b['gen_tokens']} tok in {b['decode_ms']:.0f} ms | RSS {b['peak_rss_kb']//1024} MiB")
                else:
                    st.info("Skipped (Our Framework Only mode)")

    with col_fw:
        st.subheader("Accelerated (`TinyDraft-1L` + `Suffix>=2` + `p=4`)")
        for t in st.session_state.turns:
            with st.chat_message("user"):
                st.write(t["user"])
            with st.chat_message("assistant"):
                f_res = t["framework"]
                st.write(f_res["text"])
                spd_txt = ""
                if t.get("baseline") and t["baseline"]["decode_ts"] > 0:
                    spd_txt = f" ({f_res['decode_ts'] / t['baseline']['decode_ts']:.2f}x)"
                st.caption(
                    f"{f_res['decode_ts']:.2f} tok/s{spd_txt} | tau={f_res['mean_tau']:.2f} | "
                    f"acc={f_res['draft_accepted']}/{f_res['draft_proposed']} | RSS {f_res['peak_rss_kb']//1024} MiB"
                )

    user_input = st.chat_input("Ask LFM2.5 anything on your Vivo Y27...")
    prompt_to_run = preset_choice or user_input
    if prompt_to_run:
        if not connected:
            st.error("Connect Vivo Y27 with USB debugging enabled before sending a message.")
            return
        history_msgs = []
        for t in st.session_state.turns:
            history_msgs.append({"role": "user", "content": t["user"]})
            history_msgs.append({"role": "assistant", "content": t["framework"]["text"]})
        history_msgs.append({"role": "user", "content": prompt_to_run})
        formatted = format_lfm2_multiturn(history_msgs)

        bl_res = None
        if run_mode.startswith("Compare"):
            with st.spinner("Running Baseline LFM2.5 (`dense_k0`) on Vivo Y27..."):
                bl_res = run_on_device(adb_bin, "baseline", formatted, n_predict=n_predict)
        with st.spinner("Running Accelerated (`TinyDraft-1L` + `p=4`) on Vivo Y27..."):
            fw_res = run_on_device(adb_bin, "framework", formatted, n_predict=n_predict)

        st.session_state.turns.append({"user": prompt_to_run, "baseline": bl_res, "framework": fw_res})
        st.rerun()


if __name__ == "__main__":
    main()
