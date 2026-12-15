"""First-principles algorithmic bottleneck profiler for LiquidAI/LFM2.5-1.2B-Instruct.

Memory-safe for 8 GB host RAM: loads model in float16 (~2.34 GB) with low_cpu_mem_usage
and restores FFN layers directly from mmap'd safetensors (zero duplicate weight copies).

Measures on real prompts (math, code, QA, structured JSON):
1. Layer-wise ShortConv vs GQA residual contribution & early-exit top-1 agreement.
2. SwiGLU intermediate activation sparsity & 64-channel tile energy concentration.
3. Dynamic context-conditioned LM-head shortlist coverage (V_hot = 512..8192).
4. Draft approximations (Q4_0, skip-5/skip-8 FFNs, Q2, Q3, and SwiGLU tile pruning)
   measured via exact next-token agreement & tau(K).
"""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(r"d:\Strawberries\fastest_mobile_llm_inference")
RESULTS_DIR = BASE_DIR / "results"
MODEL_ID = "LiquidAI/LFM2.5-1.2B-Instruct"
LOCAL_SNAP = Path(
    r"C:\Users\Admin\.cache\huggingface\hub\models--LiquidAI--LFM2.5-1.2B-Instruct\snapshots\b9d816ab510f9a28dca37cb182e9da8b0226e13c"
)

EVAL_PROMPTS = [
    {
        "category": "math",
        "text": "What is 17 * 24 + 89? Show your step-by-step arithmetic and give the final integer.",
    },
    {
        "category": "code",
        "text": "Write a concise Python function `binary_search(arr, target)` with type hints.",
    },
    {
        "category": "qa_summary",
        "text": (
            "Summarize in three short bullets why memory bandwidth limits autoregressive LLM decoding "
            "on mobile ARM CPUs while prompt prefill scales better with batching."
        ),
    },
    {
        "category": "structured_json",
        "text": (
            "Extract name, CPU cores, and RAM GB from: 'Vivo Y27 has a Helio G85 with 8 cores and 6GB RAM.' "
            "Return valid JSON only."
        ),
    },
]


def block_quant_dequant(w: torch.Tensor, bits: int, group_size: int = 32) -> torch.Tensor:
    """Simulate group-wise quantization directly on a single 2D tensor."""
    orig_shape = w.shape
    flat = w.float().reshape(-1, group_size)
    if bits == 2:
        wmin = flat.min(dim=-1, keepdim=True).values
        wmax = flat.max(dim=-1, keepdim=True).values
        scale = (wmax - wmin).clamp(min=1e-8) / 3.0
        q = torch.round((flat - wmin) / scale).clamp(0, 3)
        dq = q * scale + wmin
    else:
        qmax = (1 << (bits - 1)) - 1
        qmin = -(1 << (bits - 1))
        max_abs = flat.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-8)
        scale = max_abs / float(max(qmax, 1))
        q = torch.round(flat / scale).clamp(qmin, qmax)
        dq = q * scale
    return dq.reshape(orig_shape).to(w.dtype)


def find_layers_container(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate the 16-block ModuleList in Lfm2ForCausalLM."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    for _, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == 16:
            return mod
    raise RuntimeError("Could not locate 16-block ModuleList")


@torch.no_grad()
def collect_reference_rollouts(
    model: torch.nn.Module, tokenizer: Any, max_new_tokens: int = 24
) -> list[dict[str, Any]]:
    """Generate greedy reference continuations in float16."""
    rollouts = []
    for item in EVAL_PROMPTS:
        t_p = time.time()
        messages = [{"role": "user", "content": item["text"]}]
        prompt_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        )
        out_ids = model.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        gen_ids = out_ids[0, prompt_ids.shape[1]:]
        decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
        print(
            f"  [{item['category']}] {len(gen_ids)} tok in {time.time() - t_p:.1f}s | {decoded[:65]!r}",
            flush=True,
        )
        rollouts.append(
            {
                "category": item["category"],
                "prompt_ids": prompt_ids[0].tolist(),
                "full_ids": out_ids[0].tolist(),
                "prompt_len": int(prompt_ids.shape[1]),
                "gen_len": int(gen_ids.shape[0]),
                "decoded": decoded,
            }
        )
    return rollouts


@torch.no_grad()
def profile_activations_and_shortlist(
    model: torch.nn.Module, rollouts: list[dict[str, Any]]
) -> dict[str, Any]:
    """Measure SwiGLU tile sparsity, block residual norms, early-exit agreement, and vocab shortlist recall."""
    layers = find_layers_container(model)
    embed_w = model.get_output_embeddings().weight.float()
    final_norm = model.model.embedding_norm

    layer_residual_cos: list[list[float]] = [[] for _ in range(len(layers))]
    layer_residual_rel: list[list[float]] = [[] for _ in range(len(layers))]
    layer_swiglu_zero_frac: list[list[float]] = [[] for _ in range(len(layers))]
    layer_tile_energy_50: list[list[float]] = [[] for _ in range(len(layers))]
    layer_tile_energy_25: list[list[float]] = [[] for _ in range(len(layers))]
    early_exit_top1: dict[int, list[float]] = {idx: [] for idx in (5, 7, 9, 11, 13)}

    captured_ffn_act: dict[int, torch.Tensor] = {}
    captured_block_io: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    hooks = []

    for idx, blk in enumerate(layers):
        def make_blk_hook(i: int):
            def fn(_mod, inp, out):
                x_in = inp[0]
                x_out = out[0] if isinstance(out, tuple) else out
                captured_block_io[i] = (x_in.detach(), x_out.detach())
            return fn
        hooks.append(blk.register_forward_hook(make_blk_hook(idx)))

        def make_ffn_hook(i: int):
            def fn(_mod, inp):
                captured_ffn_act[i] = inp[0].detach()
            return fn
        hooks.append(blk.feed_forward.w2.register_forward_pre_hook(make_ffn_hook(idx)))

    shortlist_hits: dict[int, list[float]] = {k: [] for k in (512, 1024, 2048, 4096, 8192)}

    try:
        for r in rollouts:
            full_t = torch.tensor([r["full_ids"]], dtype=torch.long)
            captured_ffn_act.clear()
            captured_block_io.clear()
            out = model(full_t, use_cache=False)
            logits = out.logits[0]
            p_len = r["prompt_len"]
            pred_slice = slice(p_len - 1, full_t.shape[1] - 1)
            ref_next = logits[pred_slice].argmax(dim=-1)

            for idx in range(len(layers)):
                x_in, x_out = captured_block_io[idx]
                xi = x_in[0, pred_slice].float()
                xo = x_out[0, pred_slice].float()
                delta = xo - xi
                cos = F.cosine_similarity(xi, xo, dim=-1).mean().item()
                rel = (delta.norm(dim=-1) / xi.norm(dim=-1).clamp(min=1e-6)).mean().item()
                layer_residual_cos[idx].append(cos)
                layer_residual_rel[idx].append(rel)

                if idx in early_exit_top1:
                    h_exit = final_norm(x_out[:, pred_slice])[0].float()
                    exit_pred = (h_exit @ embed_w.T).argmax(dim=-1)
                    early_exit_top1[idx].append((exit_pred == ref_next).float().mean().item())

                act = captured_ffn_act[idx][0, pred_slice].float()
                abs_act = act.abs()
                rel_thresh = abs_act.max(dim=-1, keepdim=True).values * 0.05
                layer_swiglu_zero_frac[idx].append((abs_act < rel_thresh).float().mean().item())
                tiles = abs_act.view(act.shape[0], 128, 64).sum(dim=-1)
                total_e = tiles.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                sorted_tiles, _ = torch.sort(tiles, dim=-1, descending=True)
                layer_tile_energy_50[idx].append((sorted_tiles[:, :64].sum(dim=-1) / total_e.squeeze(-1)).mean().item())
                layer_tile_energy_25[idx].append((sorted_tiles[:, :32].sum(dim=-1) / total_e.squeeze(-1)).mean().item())

            history_set = set(r["prompt_ids"])
            for k_size in shortlist_hits:
                hits = 0
                hset = set(history_set)
                for target_tok in ref_next.tolist():
                    if target_tok < k_size or target_tok in hset:
                        hits += 1
                    hset.add(target_tok)
                shortlist_hits[k_size].append(hits / max(len(ref_next), 1))
    finally:
        for h in hooks:
            h.remove()

    return {
        "layer_residual": [
            {
                "layer": i,
                "is_attn": bool(layers[i].is_attention_layer),
                "cos_in_out": round(float(np.mean(layer_residual_cos[i])), 4),
                "rel_delta_norm": round(float(np.mean(layer_residual_rel[i])), 4),
                "swiglu_lt5pct_frac": round(float(np.mean(layer_swiglu_zero_frac[i])), 4),
                "tile64_top50pct_energy": round(float(np.mean(layer_tile_energy_50[i])), 4),
                "tile64_top25pct_energy": round(float(np.mean(layer_tile_energy_25[i])), 4),
            }
            for i in range(len(layers))
        ],
        "early_exit_top1_agreement": {str(k): round(float(np.mean(v)), 4) for k, v in early_exit_top1.items()},
        "vocab_shortlist_recall": {str(k): round(float(np.mean(v)), 4) for k, v in shortlist_hits.items()},
    }


@torch.no_grad()
def evaluate_draft_variants(
    model: torch.nn.Module, rollouts: list[dict[str, Any]], safetensors_path: Path
) -> dict[str, Any]:
    """Measure exact teacher-forced top-1 agreement and implied tau(K=4) across draft variants."""
    layers = find_layers_container(model)

    ref_preds: list[torch.Tensor] = []
    for r in rollouts:
        full_t = torch.tensor([r["full_ids"]], dtype=torch.long)
        pred_slice = slice(r["prompt_len"] - 1, full_t.shape[1] - 1)
        ref_preds.append(model(full_t, use_cache=False).logits[0, pred_slice].argmax(dim=-1))

    def measure_agreement(label: str) -> dict[str, Any]:
        t_s = time.time()
        agrees = []
        per_cat = {}
        for r, ref_toks in zip(rollouts, ref_preds):
            full_t = torch.tensor([r["full_ids"]], dtype=torch.long)
            pred_slice = slice(r["prompt_len"] - 1, full_t.shape[1] - 1)
            draft_toks = model(full_t, use_cache=False).logits[0, pred_slice].argmax(dim=-1)
            acc = (draft_toks == ref_toks).float().mean().item()
            agrees.append(acc)
            per_cat[r["category"]] = round(acc, 4)
        alpha = float(np.mean(agrees))
        tau_4 = 5.0 if alpha > 0.999 else (1.0 - alpha**5) / (1.0 - alpha)
        tau_6 = 7.0 if alpha > 0.999 else (1.0 - alpha**7) / (1.0 - alpha)
        res = {
            "variant": label,
            "mean_alpha": round(alpha, 4),
            "expected_tau_k4": round(tau_4, 3),
            "expected_tau_k6": round(tau_6, 3),
            "per_category": per_cat,
        }
        print(f"  [variant] {label:28s} | alpha={alpha:.4f} | tau(4)={tau_4:.3f} | {time.time()-t_s:.1f}s", flush=True)
        return res

    results = []

    for keep_frac, tag in ((0.50, "swiglu_tile64_top50pct"), (0.25, "swiglu_tile64_top25pct")):
        keep_tiles = int(128 * keep_frac)
        hooks = []
        for blk in layers:
            def make_tile_mask_hook(kt: int):
                def fn(_mod, inp):
                    x = inp[0]
                    orig_shape = x.shape
                    tiles = x.view(*orig_shape[:-1], 128, 64)
                    scores = tiles.abs().sum(dim=-1, keepdim=True)
                    topk_idx = torch.topk(scores, k=kt, dim=-2).indices
                    mask = torch.zeros_like(scores)
                    mask.scatter_(-2, topk_idx, 1.0)
                    return ((tiles * mask).reshape(orig_shape),)
                return fn
            hooks.append(blk.feed_forward.w2.register_forward_pre_hook(make_tile_mask_hook(keep_tiles)))
        try:
            results.append(measure_agreement(tag))
        finally:
            for h in hooks:
                h.remove()

    with safe_open(str(safetensors_path), framework="pt", device="cpu") as sf:
        def restore_ffn(indices: Any = range(len(layers))) -> None:
            for idx in indices:
                ffn_mod = layers[idx].feed_forward
                for pname, param in ffn_mod.named_parameters():
                    key = f"model.layers.{idx}.feed_forward.{pname}"
                    param.copy_(sf.get_tensor(key).to(param.dtype))

        skip_5 = {1, 4, 7, 11, 13}
        for idx in skip_5:
            for p in layers[idx].feed_forward.parameters():
                p.zero_()
        results.append(measure_agreement("skip_5_conv_ffns"))
        restore_ffn(skip_5)

        skip_8 = {1, 3, 4, 6, 7, 9, 11, 13}
        for idx in skip_8:
            for p in layers[idx].feed_forward.parameters():
                p.zero_()
        results.append(measure_agreement("skip_8_conv_ffns"))
        restore_ffn(skip_8)

        for bits, tag in ((4, "ffn_q4_0_g32"), (2, "ffn_q2_g32"), (3, "ffn_q3_g32")):
            for blk in layers:
                for p in blk.feed_forward.parameters():
                    if p.ndim == 2:
                        p.copy_(block_quant_dequant(p, bits=bits, group_size=32))
            results.append(measure_agreement(tag))
            restore_ffn()

        for idx, blk in enumerate(layers):
            if idx in skip_5:
                for p in blk.feed_forward.parameters():
                    p.zero_()
            else:
                for p in blk.feed_forward.parameters():
                    if p.ndim == 2:
                        p.copy_(block_quant_dequant(p, bits=2, group_size=32))
        results.append(measure_agreement("ffn_q2_plus_skip5"))
        restore_ffn()

    return {"variants": results}


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:10]
    t0 = time.time()
    torch.set_num_threads(8)

    model_src = str(LOCAL_SNAP)
    print(f"Loading {model_src} in float16 (low_cpu_mem_usage=True)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_src, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_src, dtype=torch.float16, low_cpu_mem_usage=True, local_files_only=True
    )
    model.eval()
    print(f"Loaded in {time.time() - t0:.1f}s", flush=True)

    print("1/3 Collecting reference greedy rollouts (24 tok/prompt)...", flush=True)
    rollouts = collect_reference_rollouts(model, tokenizer, max_new_tokens=24)

    print("2/3 Profiling layer residuals, SwiGLU sparsity, early-exit & vocab shortlist...", flush=True)
    act_profile = profile_activations_and_shortlist(model, rollouts)

    print("3/3 Evaluating draft approximations...", flush=True)
    draft_eval = evaluate_draft_variants(model, rollouts, LOCAL_SNAP / "model.safetensors")

    out_path = RESULTS_DIR / f"lfm25_bottleneck_profile_{run_id}.json"
    payload = {
        "run_id": run_id,
        "model_id": MODEL_ID,
        "rollouts": [
            {"category": r["category"], "prompt_len": r["prompt_len"], "gen_len": r["gen_len"], "decoded": r["decoded"]}
            for r in rollouts
        ],
        "activation_and_shortlist_profile": act_profile,
        "draft_variants": draft_eval,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSAVED_PROFILE={out_path}", flush=True)
    print("\n=== Early Exit Top-1 Agreement ===", act_profile["early_exit_top1_agreement"], flush=True)
    print("=== Vocab Shortlist Recall ===", act_profile["vocab_shortlist_recall"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
