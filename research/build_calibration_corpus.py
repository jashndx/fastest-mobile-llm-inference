#!/usr/bin/env python3
"""Build leakage-free multi-domain calibration corpus and V_hot=16384 shortlist for Path I-B.

Outputs binary datasets into `<scratch_dir>` for fast C++ (`llama.dll`) hidden-state
and target-logit extraction without duplicating large caches inside the git repo.
"""

from __future__ import annotations

import collections
import json
import random
import struct
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

SNAP_DIR = Path(
    r"C:\Users\Admin\.cache\huggingface\hub\models--LiquidAI--LFM2.5-1.2B-Instruct\snapshots\b9d816ab510f9a28dca37cb182e9da8b0226e13c"
)
OUT_DIR = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\df278ad7-7543-4735-ba90-0b16ddb7ba2f\scratch\path1b_cache"
)
V_HOT = 16384
MAX_SEQ_LEN = 256

# Guard strings from bench_path1a.py so zero benchmark prompts/entities leak into training
FORBIDDEN_SUBSTRINGS = (
    "usr_88412",
    "usr_90517",
    "ananya.verma",
    "rohan.kulkarni",
    "is_ready",
    "V2249",
    "mt6768",
    "Helio G85",
    "Vivo Y27",
)


def make_synthetic_json_and_code_examples(rng: random.Random, n_items: int) -> list[tuple[str, str, str]]:
    """Generate diverse JSON edit & Python refactor examples disjoint from eval prompts."""
    first_names = ["kavya", "arjun", "meera", "nikhil", "priya", "rahul", "tanya", "vikram", "divya", "sanjay"]
    last_names = ["nair", "sharma", "patel", "iyer", "gupta", "menon", "rao", "singh", "das", "kapoor"]
    roles = ["analyst", "operator", "reviewer", "maintainer", "admin", "auditor", "viewer"]
    plans = ["starter", "team", "enterprise", "basic", "growth"]
    regions = ["us-east-1", "eu-west-1", "ap-northeast-1", "us-west-2", "eu-central-1"]
    domains = ["acme-cloud.io", "northstar.dev", "bluewave.net", "cleargrid.ai"]

    examples: list[tuple[str, str, str]] = []
    for i in range(n_items):
        if i % 2 == 0:
            fn, ln = rng.choice(first_names), rng.choice(last_names)
            dom = rng.choice(domains)
            rec = {
                "account_id": f"acc_{10000 + rng.randint(0, 89999)}",
                "owner": f"{fn}.{ln}@{dom}",
                "role": rng.choice(roles),
                "tier": rng.choice(plans),
                "enabled": rng.choice([True, False]),
                "rate_limit": rng.choice([100, 500, 1000, 2500]),
                "zone": rng.choice(regions),
                "callback": f"https://hooks.{dom}/v1/notify",
            }
            new_tier = rng.choice([p for p in plans if p != rec["tier"]])
            new_enabled = not rec["enabled"]
            new_rate = rec["rate_limit"] * 2
            updated = dict(rec)
            updated["tier"] = new_tier
            updated["enabled"] = new_enabled
            updated["rate_limit"] = new_rate
            user_txt = (
                f'Update this JSON object by setting "tier" to "{new_tier}", '
                f'"enabled" to {str(new_enabled).lower()}, and "rate_limit" to {new_rate}. '
                f"Keep all other keys identical and return JSON only.\n{json.dumps(rec, separators=(',', ':'))}"
            )
            asst_txt = f"```json\n{json.dumps(updated, separators=(',', ':'))}\n```"
            examples.append(("json_edit", user_txt, asst_txt))
        else:
            helper_name = rng.choice(["can_process", "should_retry", "is_eligible", "has_access", "valid_event"])
            key1 = rng.choice(["state", "mode", "phase", "level"])
            val1 = rng.choice(["active", "queued", "pending", "open"])
            key2 = rng.choice(["version", "protocol", "format"])
            val2 = rng.choice(["v1", "v3", "beta"])
            limit = rng.choice([2, 4, 5, 10])
            action = rng.choice(["enqueue", "forward", "archive", "notify"])
            var_a, var_b = rng.choice([("pkt", "msg"), ("evt", "rec"), ("task", "item"), ("row", "entry")])
            user_txt = (
                f"Extract the repeated condition into `{helper_name}(obj)` and simplify both checks in Python:\n"
                f"```python\n"
                f'if {var_a}.get("{key1}") == "{val1}" and {var_a}.get("{key2}") == "{val2}" and {var_a}.get("attempts", 0) < {limit}:\n'
                f'    {action}({var_a}["data"], {var_a}["{key2}"])\n'
                f'if {var_b}.get("{key1}") == "{val1}" and {var_b}.get("{key2}") == "{val2}" and {var_b}.get("attempts", 0) < {limit}:\n'
                f'    {action}({var_b}["data"], {var_b}["{key2}"])\n'
                f"```"
            )
            asst_txt = (
                f"Here is the refactored code using `{helper_name}(obj)`:\n\n"
                f"```python\n"
                f"def {helper_name}(obj):\n"
                f"    return (\n"
                f'        obj.get("{key1}") == "{val1}"\n'
                f'        and obj.get("{key2}") == "{val2}"\n'
                f'        and obj.get("attempts", 0) < {limit}\n'
                f"    )\n\n"
                f"for obj in ({var_a}, {var_b}):\n"
                f"    if {helper_name}(obj):\n"
                f'        {action}(obj["data"], obj["{key2}"])\n'
                f"```"
            )
            examples.append(("code_syn", user_txt, asst_txt))
    return examples


def encode_pair(tok, user_txt: str, asst_txt: str) -> tuple[int, list[int]] | None:
    if any(bad in user_txt or bad in asst_txt for bad in FORBIDDEN_SUBSTRINGS):
        return None
    prompt_ids = tok.apply_chat_template([{"role": "user", "content": user_txt}], add_generation_prompt=True)
    resp_ids = tok.encode(asst_txt + "<|im_end|>", add_special_tokens=False)
    full = prompt_ids + resp_ids
    if len(full) > MAX_SEQ_LEN:
        # Preserve entire prompt if <= 192 tokens and fit assistant tokens cleanly
        if len(prompt_ids) >= MAX_SEQ_LEN - 24:
            return None
        full = full[:MAX_SEQ_LEN]
    if len(full) - len(prompt_ids) < 8:
        return None
    return len(prompt_ids), full


def write_seq_bin(path: Path, seqs: list[tuple[int, list[int]]]) -> int:
    """Write [n_seqs (u32), then per seq: len (u32), prompt_len (u32), tokens (u32[len])]."""
    total_toks = 0
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(seqs)))
        for p_len, ids in seqs:
            f.write(struct.pack("<II", len(ids), p_len))
            arr = np.asarray(ids, dtype=np.uint32)
            f.write(arr.tobytes())
            total_toks += len(ids)
    return total_toks


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261213)
    tok = AutoTokenizer.from_pretrained(SNAP_DIR)

    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    mbpp_tr = load_dataset("google-research-datasets/mbpp", "full", split="train")
    mbpp_va = load_dataset("google-research-datasets/mbpp", "full", split="validation")
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")

    gsm_te = load_dataset("openai/gsm8k", "main", split="test[:200]")
    mbpp_te = load_dataset("google-research-datasets/mbpp", "full", split="test[:150]")

    # 1. Rank Hot-Vocab across full training splits ONLY (zero val/test contamination)
    resp_counts: collections.Counter[int] = collections.Counter()
    train_pool_raw: list[tuple[str, str, str]] = []

    for x in gsm_tr:
        train_pool_raw.append(("gsm8k", x["question"], x["answer"]))
    for x in list(mbpp_tr) + list(mbpp_va):
        train_pool_raw.append(("mbpp", x["text"], f"```python\n{x['code']}\n```"))
    for i in range(14000):
        x = dolly[i]
        u = f"{x['instruction']}\n{x['context']}".strip() if x["context"] else x["instruction"]
        train_pool_raw.append(("dolly", u, x["response"]))
    train_pool_raw.extend(make_synthetic_json_and_code_examples(rng, 240))

    for _, _, a in train_pool_raw:
        resp_counts.update(tok.encode(a + "<|im_end|>", add_special_tokens=False))

    # Guarantee low special/byte tokens (< 600) + top frequent BPE tokens up to V_HOT
    ordered: list[int] = []
    seen: set[int] = set()
    for tid in list(range(min(600, tok.vocab_size))) + [t for t, _ in resp_counts.most_common()]:
        if tid not in seen:
            seen.add(tid)
            ordered.append(tid)
        if len(ordered) >= V_HOT:
            break
    assert len(ordered) == V_HOT
    hot_arr = np.asarray(ordered, dtype=np.int32)
    hot_set = set(ordered)
    hot_arr.tofile(OUT_DIR / f"vocab_hot_{V_HOT}.bin")

    # 2. Sample balanced training corpus (~65K tokens total across domains)
    by_dom: dict[str, list[tuple[int, list[int]]]] = collections.defaultdict(list)
    for dom, u, a in train_pool_raw:
        enc = encode_pair(tok, u, a)
        if enc is not None:
            by_dom[dom].append(enc)

    for dom in by_dom:
        rng.shuffle(by_dom[dom])

    # Target token budgets: ~18K gsm8k, ~16K mbpp, ~16K dolly, ~15K json/code_syn (~65K total)
    dom_budgets = {"gsm8k": 18000, "mbpp": 16000, "dolly": 18000, "json_edit": 7500, "code_syn": 7500}
    train_seqs: list[tuple[int, list[int]]] = []
    onpolicy_prompts: list[tuple[int, list[int]]] = []
    dom_summary: dict[str, dict[str, int]] = {}

    for dom, budget in dom_budgets.items():
        used = 0
        count = 0
        for p_len, ids in by_dom[dom]:
            if used >= budget:
                # Save extra prompts from unused gsm8k/mbpp/dolly slice for optional on-policy rollouts
                if len(onpolicy_prompts) < 160 and p_len <= 140:
                    onpolicy_prompts.append((p_len, ids[:p_len]))
                continue
            train_seqs.append((p_len, ids))
            used += len(ids)
            count += 1
        dom_summary[dom] = {"seqs": count, "tokens": used}
    rng.shuffle(train_seqs)

    # 3. Build held-out validation corpus (~9K tokens from gsm8k_test, mbpp_test, dolly[14000:], fresh synthetic)
    val_raw: list[tuple[str, str, str]] = []
    for x in list(gsm_te)[:40]:
        val_raw.append(("gsm8k_test", x["question"], x["answer"]))
    for x in list(mbpp_te)[:40]:
        val_raw.append(("mbpp_test", x["text"], f"```python\n{x['code']}\n```"))
    for i in range(14000, 14120):
        x = dolly[i]
        u = f"{x['instruction']}\n{x['context']}".strip() if x["context"] else x["instruction"]
        val_raw.append(("dolly_val", u, x["response"]))
    val_raw.extend(make_synthetic_json_and_code_examples(random.Random(99991), 24))

    val_seqs: list[tuple[int, list[int]]] = []
    val_asst_total = 0
    val_asst_hot = 0
    for _, u, a in val_raw:
        enc = encode_pair(tok, u, a)
        if enc is None:
            continue
        p_len, ids = enc
        val_seqs.append((p_len, ids))
        for tid in ids[p_len:]:
            val_asst_total += 1
            if tid in hot_set:
                val_asst_hot += 1

    tr_tot = write_seq_bin(OUT_DIR / "corpus_train.bin", train_seqs)
    va_tot = write_seq_bin(OUT_DIR / "corpus_val.bin", val_seqs)
    op_tot = write_seq_bin(OUT_DIR / "onpolicy_prompts.bin", onpolicy_prompts)

    meta = {
        "v_hot": V_HOT,
        "train_seqs": len(train_seqs),
        "train_tokens": tr_tot,
        "train_by_domain": dom_summary,
        "val_seqs": len(val_seqs),
        "val_tokens": va_tot,
        "val_hot_recall": round(val_asst_hot / max(val_asst_total, 1), 5),
        "onpolicy_prompts": len(onpolicy_prompts),
        "onpolicy_prompt_tokens": op_tot,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
