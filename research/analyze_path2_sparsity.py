#!/usr/bin/env python3
"""Path II Quantitative Sparsity Lab:
1. Co-activation clustering (P_elem & P_blk32) of 8192 SwiGLU channels into 128 x 64 tiles.
2. Per-layer low-rank tile predictor (2048 -> 64 -> 128, ~2.0 MB int8 across 16 layers).
3. Quantitative evaluation on held-out val sequences & end-to-end tasks:
   - Unclustered vs Clustered energy capture & Oracle alpha/PPL (50%, 62.5%, 75%)
   - Predicted Sparse alpha, val PPL, Batch-Union p=4 active tile inflation, and text fidelity.
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(r"d:\Strawberries\fastest_mobile_llm_inference")
SNAP_DIR = Path(
    r"C:\Users\Admin\.cache\huggingface\hub\models--LiquidAI--LFM2.5-1.2B-Instruct\snapshots\b9d816ab510f9a28dca37cb182e9da8b0226e13c"
)
CACHE_DIR = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\df278ad7-7543-4735-ba90-0b16ddb7ba2f\scratch\path1b_cache"
)
OUT_DIR = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\df278ad7-7543-4735-ba90-0b16ddb7ba2f\scratch\path2_cache"
)

EVAL_PROMPTS = [
    ("math", "What is 17 * 24 + 89? Show your step-by-step arithmetic and give the final integer."),
    ("code", "Write a concise Python function `binary_search(arr, target)` with type hints."),
    ("qa", "Summarize in three short bullets why memory bandwidth limits autoregressive LLM decoding on mobile ARM CPUs while prompt prefill scales better with batching."),
    ("json", "Extract name, CPU cores, and RAM GB from: 'Vivo Y27 has a Helio G85 with 8 cores and 6GB RAM.' Return valid JSON only."),
]


def load_seq_bin(path: Path, max_seqs: int) -> list[tuple[int, list[int]]]:
    seqs = []
    with open(path, "rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        for _ in range(min(n, max_seqs)):
            ln, plen = struct.unpack("<II", f.read(8))
            ids = np.frombuffer(f.read(ln * 4), dtype=np.uint32).astype(np.int64).tolist()
            seqs.append((plen, ids))
    return seqs


def find_layers(model: nn.Module) -> nn.ModuleList:
    for _, m in model.named_modules():
        if isinstance(m, nn.ModuleList) and len(m) == 16:
            return m
    raise RuntimeError("Missing 16 layers")


def balanced_kmeans(emb: torch.Tensor, n_clusters: int, cap: int, iters: int = 12, seed: int = 42) -> np.ndarray:
    """Assign `N = n_clusters * cap` normalized item vectors into exact `cap`-sized clusters."""
    torch.manual_seed(seed)
    n_items, dim = emb.shape
    assert n_items == n_clusters * cap
    emb = F.normalize(emb.float(), dim=-1)

    # Farthest-first deterministic seeding subset
    perm0 = torch.randperm(n_items)[:n_clusters]
    centroids = emb[perm0].clone()

    assign = torch.empty(n_items, dtype=torch.long)
    for _ in range(iters):
        sims = emb @ centroids.T  # [N, C]
        max_sim, _ = sims.max(dim=-1)
        order = torch.argsort(max_sim, descending=True)
        order_list = order.tolist()
        sorted_c = torch.argsort(sims, dim=-1, descending=True).numpy()

        counts = [0] * n_clusters
        # Two-pass greedy assignment honoring exact cluster capacity
        unassigned = []
        assign_np = np.empty(n_items, dtype=np.int64)
        for idx in order_list:
            placed = False
            for c in sorted_c[idx, :16]:
                ci = int(c)
                if counts[ci] < cap:
                    counts[ci] += 1
                    assign_np[idx] = ci
                    placed = True
                    break
            if not placed:
                unassigned.append(idx)
        rem_slots = []
        for ci in range(n_clusters):
            if counts[ci] < cap:
                rem_slots.extend([ci] * (cap - counts[ci]))
        for idx, ci in zip(unassigned, rem_slots):
            assign_np[idx] = ci

        assign = torch.from_numpy(assign_np)
        new_c = torch.zeros_like(centroids)
        new_c.index_add_(0, assign, emb)
        centroids = F.normalize(new_c, dim=-1)

    # Order channel indices grouped by cluster 0..n_clusters-1
    perm = []
    assign_np = assign.numpy()
    for c in range(n_clusters):
        perm.append(np.where(assign_np == c)[0])
    return np.concatenate(perm, axis=0)


class TilePredictor(nn.Module):
    def __init__(self, d_in: int = 2048, r: int = 64, n_tiles: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, r, bias=False)
        self.fc2 = nn.Linear(r, n_tiles, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def train_layer_predictor(
    x_tr: torch.Tensor, tile_energy_tr: torch.Tensor, r: int = 64, steps: int = 220
) -> TilePredictor:
    """Train lightweight [2048 -> r -> 128] predictor to rank active tiles (recall-aligned)."""
    pred = TilePredictor(x_tr.shape[1], r=r, n_tiles=tile_energy_tr.shape[1])
    opt = torch.optim.AdamW(pred.parameters(), lr=3e-3, weight_decay=1e-4)

    # Normalize per-token energy target into [0, 1] soft importance + top-50% binary labels
    n_tok = x_tr.shape[0]
    tgt_log = torch.log1p(tile_energy_tr / (tile_energy_tr.mean(dim=-1, keepdim=True) + 1e-6))
    med = tgt_log.median(dim=-1, keepdim=True).values
    is_top50 = (tgt_log >= med).float()

    bs = min(512, n_tok)
    for step in range(steps):
        idx = torch.randint(0, n_tok, (bs,))
        xb = x_tr[idx].float()
        yb_soft = tgt_log[idx]
        yb_bin = is_top50[idx]

        logits = pred(xb)
        bce = F.binary_cross_entropy_with_logits(logits, yb_bin)
        mse = F.mse_loss(logits, (yb_soft - yb_soft.mean(dim=-1, keepdim=True)) * 2.0)
        loss = 0.7 * bce + 0.3 * mse
        opt.zero_grad()
        loss.backward()
        opt.step()
    pred.eval()
    return pred


@torch.no_grad()
def eval_model_on_val(
    model: nn.Module,
    val_batches: list[tuple[torch.Tensor, list[tuple[int, int, int]]]],
    ref_logits_list: list[torch.Tensor],
    rollouts: list[dict[str, Any]],
    mode_fn,
    label: str,
) -> dict[str, Any]:
    layers = find_layers(model)
    hooks = mode_fn(layers)
    nll_sum = 0.0
    tok_cnt = 0
    agrees = []
    try:
        seq_ptr = 0
        for batch_t, meta in val_batches:
            out = model(batch_t, use_cache=False).logits  # [B, L, V]
            for b_i, (plen, raw_len, _) in enumerate(meta):
                s = max(0, plen - 1)
                e = raw_len - 1
                sl_lg = out[b_i, s:e].float()
                sl_tg = batch_t[b_i, s + 1 : e + 1]
                nll_sum += float(F.cross_entropy(sl_lg, sl_tg, reduction="sum").item())
                tok_cnt += int(sl_tg.numel())
                agrees.append(float((sl_lg.argmax(dim=-1) == ref_logits_list[seq_ptr]).float().mean().item()))
                seq_ptr += 1

        gen_matches = []
        gen_samples = {}
        for r in rollouts:
            p_ids = torch.tensor([r["prompt_ids"]], dtype=torch.long)
            out_ids = model.generate(p_ids, max_new_tokens=24, do_sample=False, use_cache=True)
            gen = out_ids[0, p_ids.shape[1] :].tolist()
            exact_prefix = sum(1 for a, b in zip(gen, r["gen_ids"]) if a == b)
            gen_matches.append(exact_prefix / max(len(r["gen_ids"]), 1))
            gen_samples[r["category"]] = r["tok"].decode(gen, skip_special_tokens=True)
    finally:
        for h in hooks:
            h.remove()

    ppl = math.exp(nll_sum / max(tok_cnt, 1))
    res = {
        "variant": label,
        "val_ppl": round(ppl, 4),
        "val_alpha": round(float(np.mean(agrees)), 4),
        "rollout_prefix_match": round(float(np.mean(gen_matches)), 4),
        "rollout_texts": gen_samples,
    }
    print(f"  [eval] {label:32s} | val_ppl={ppl:6.3f} | alpha={res['val_alpha']:.4f} | rollout_match={res['rollout_prefix_match']:.3f}", flush=True)
    return res


def make_right_padded_batches(
    seqs: list[tuple[int, list[int]]], bs: int = 8, max_seq: int = 192
) -> list[tuple[torch.Tensor, list[tuple[int, int, int]]]]:
    batches = []
    for i in range(0, len(seqs), bs):
        chunk = seqs[i : i + bs]
        trimmed = [(min(p, len(ids[:max_seq]) - 4), ids[:max_seq]) for p, ids in chunk if len(ids) > p + 4]
        if not trimmed:
            continue
        ml = max(len(ids) for _, ids in trimmed)
        buf = torch.zeros((len(trimmed), ml), dtype=torch.long)
        meta = []
        for bi, (plen, ids) in enumerate(trimmed):
            buf[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            meta.append((plen, len(ids), ml))
        batches.append((buf, meta))
    return batches


@torch.no_grad()
def main() -> int:
    torch.set_num_threads(12)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("Loading LFM2.5-1.2B-Instruct (float16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(SNAP_DIR)
    model = AutoModelForCausalLM.from_pretrained(SNAP_DIR, dtype=torch.float16, low_cpu_mem_usage=True)
    model.eval()
    layers = find_layers(model)

    train_seqs = load_seq_bin(CACHE_DIR / "corpus_train.bin", 32)
    val_seqs = load_seq_bin(CACHE_DIR / "corpus_val.bin", 16)
    train_batches = make_right_padded_batches(train_seqs, bs=8, max_seq=192)
    val_batches = make_right_padded_batches(val_seqs, bs=8, max_seq=192)
    print(f"Loaded {len(train_seqs)} train seqs ({len(train_batches)} batches), {len(val_seqs)} val seqs ({len(val_batches)} batches)", flush=True)

    # 1. Capture exact dense reference outputs on val_batches & rollouts
    ref_logits_list: list[torch.Tensor] = []
    ref_nll = 0.0
    ref_cnt = 0
    for batch_t, meta in val_batches:
        out = model(batch_t, use_cache=False).logits
        for b_i, (plen, raw_len, _) in enumerate(meta):
            s = max(0, plen - 1)
            e = raw_len - 1
            sl_lg = out[b_i, s:e].float()
            sl_tg = batch_t[b_i, s + 1 : e + 1]
            ref_nll += float(F.cross_entropy(sl_lg, sl_tg, reduction="sum").item())
            ref_cnt += int(sl_tg.numel())
            ref_logits_list.append(sl_lg.argmax(dim=-1))
    dense_ppl = math.exp(ref_nll / max(ref_cnt, 1))

    rollouts = []
    for cat, text in EVAL_PROMPTS:
        p_ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt")
        out_ids = model.generate(p_ids, max_new_tokens=24, do_sample=False, use_cache=True)
        g_ids = out_ids[0, p_ids.shape[1] :].tolist()
        rollouts.append({"category": cat, "prompt_ids": p_ids[0].tolist(), "gen_ids": g_ids, "tok": tok, "decoded": tok.decode(g_ids, skip_special_tokens=True)})
    print(f"Dense ref val_ppl={dense_ppl:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Collect FFN inputs across train_seqs (compact float16 [N, 2048] per layer)
    ffn_inputs: list[list[torch.Tensor]] = [[] for _ in range(16)]
    ffn_acts: list[list[torch.Tensor]] = [[] for _ in range(16)]
    cap_hooks = []
    for li, blk in enumerate(layers):
        def make_in_hk(idx: int):
            def fn(_m, inp):
                ffn_inputs[idx].append(inp[0].detach().cpu())
            return fn
        def make_act_hk(idx: int):
            def fn(_m, inp):
                ffn_acts[idx].append(inp[0].abs().detach().cpu())
            return fn
        cap_hooks.append(blk.feed_forward.register_forward_pre_hook(make_in_hk(li)))
        cap_hooks.append(blk.feed_forward.w2.register_forward_pre_hook(make_act_hk(li)))

    try:
        for batch_t, meta in train_batches:
            # Capture BEFORE layer loop appends new batch -> slice valid tokens afterward
            prev_counts = len(ffn_inputs[0])
            model(batch_t, use_cache=False)
            for li in range(16):
                x_b = ffn_inputs[li].pop()
                a_b = ffn_acts[li].pop()
                valid_x = [x_b[bi, : raw_len] for bi, (_, raw_len, _) in enumerate(meta)]
                valid_a = [a_b[bi, : raw_len] for bi, (_, raw_len, _) in enumerate(meta)]
                ffn_inputs[li].append(torch.cat(valid_x, dim=0))
                ffn_acts[li].append(torch.cat(valid_a, dim=0))
    finally:
        for h in cap_hooks:
            h.remove()

    # 3. Analyze co-activation clustering + train per-layer predictors
    perms_elem: list[np.ndarray] = []
    perms_blk32: list[np.ndarray] = []
    predictors: list[TilePredictor] = []
    layer_stats: list[dict[str, Any]] = []

    for li in range(16):
        x_l = torch.cat(ffn_inputs[li], dim=0)  # [N, 2048]
        a_l = torch.cat(ffn_acts[li], dim=0).float()  # [N, 8192]
        ffn_inputs[li].clear()
        ffn_acts[li].clear()

        # Unclustered 64-ch tile energies
        e_uncl = a_l.view(-1, 128, 64).sum(dim=-1)
        tot_e = e_uncl.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        top64_u = (torch.sort(e_uncl, dim=-1, descending=True).values[:, :64].sum(dim=-1) / tot_e.squeeze(-1)).mean().item()

        # Randomized SVD sketch of channel co-activation signatures [8192, 64]
        torch.manual_seed(100 + li)
        a_norm = F.normalize(a_l, dim=0)  # column-normalized across N tokens
        proj = torch.randn(a_l.shape[0], 64)
        ch_emb = a_norm.T @ proj  # [8192, 64]
        p_elem = balanced_kmeans(ch_emb, 128, 64, iters=12, seed=100 + li)

        # Also 32-channel Q4_0-aligned block clustering: 256 blocks -> 128 tiles of 2 blocks each
        a_blk = a_l.view(a_l.shape[0], 256, 32).sum(dim=-1)
        blk_emb = F.normalize(a_blk, dim=0).T @ proj  # [256, 64]
        p_blk = balanced_kmeans(blk_emb, 128, 2, iters=12, seed=200 + li)
        p_blk32 = np.concatenate([np.arange(b * 32, (b + 1) * 32) for b in p_blk])

        perms_elem.append(p_elem)
        perms_blk32.append(p_blk32)

        a_cl = a_l[:, torch.from_numpy(p_elem)]
        e_cl = a_cl.view(-1, 128, 64).sum(dim=-1)
        top64_cl = (torch.sort(e_cl, dim=-1, descending=True).values[:, :64].sum(dim=-1) / tot_e.squeeze(-1)).mean().item()
        top80_cl = (torch.sort(e_cl, dim=-1, descending=True).values[:, :80].sum(dim=-1) / tot_e.squeeze(-1)).mean().item()

        a_bcl = a_l[:, torch.from_numpy(p_blk32)]
        e_bcl = a_bcl.view(-1, 128, 64).sum(dim=-1)
        top64_bcl = (torch.sort(e_bcl, dim=-1, descending=True).values[:, :64].sum(dim=-1) / tot_e.squeeze(-1)).mean().item()

        # Train predictor with gradients temporarily enabled
        with torch.enable_grad():
            pred = train_layer_predictor(x_l, e_cl, r=64, steps=220)
        predictors.append(pred)

        # Measure predictor recall + Batch-Union p=4 overhead on tail slice
        x_val_slice = x_l[-512:].float()
        e_val_slice = e_cl[-512:]
        scores = pred(x_val_slice)
        for k_act, tag in ((64, "50%"), (80, "62.5%")):
            pk_idx = torch.topk(scores, k=k_act, dim=-1).indices
            pmask = torch.zeros_like(e_val_slice)
            pmask.scatter_(1, pk_idx, 1.0)
            rec_e = ((e_val_slice * pmask).sum(dim=-1) / e_val_slice.sum(dim=-1).clamp(min=1e-8)).mean().item()
            if k_act == 64:
                pred_e_50 = rec_e
                # Batch-union p=4 over consecutive 4 tokens
                pm4 = pmask.view(-1, 4, 128).amax(dim=1)
                union4_50 = float(pm4.sum(dim=-1).mean().item()) / 128.0
            else:
                pred_e_62 = rec_e
                pm4 = pmask.view(-1, 4, 128).amax(dim=1)
                union4_62 = float(pm4.sum(dim=-1).mean().item()) / 128.0

        stat = {
            "layer": li,
            "uncl_top50_e": round(top64_u, 4),
            "cl_elem_top50_e": round(top64_cl, 4),
            "cl_blk32_top50_e": round(top64_bcl, 4),
            "cl_elem_top62_e": round(top80_cl, 4),
            "pred_top50_e": round(pred_e_50, 4),
            "pred_top62_e": round(pred_e_62, 4),
            "union4_frac_at_50": round(union4_50, 4),
            "union4_frac_at_62": round(union4_62, 4),
        }
        layer_stats.append(stat)
        print(
            f"  L{li:2d}: uncl50={top64_u:.3f} -> cl_elem50={top64_cl:.3f} (blk32={top64_bcl:.3f}) | "
            f"pred50={pred_e_50:.3f} (u4={union4_50:.3f}) | pred62={pred_e_62:.3f} (u4={union4_62:.3f})",
            flush=True,
        )

    # 4. End-to-end validation runs
    def make_oracle_hooks(perms, keep_tiles: int, dense_lead: int):
        def setup(mlayers):
            hks = []
            for idx, blk in enumerate(mlayers):
                if idx < dense_lead:
                    continue
                p_t = torch.from_numpy(perms[idx]).long()
                inv_p = torch.argsort(p_t)
                def fn_factory(pt, ip, kt):
                    def fn(_m, inp):
                        x = inp[0]
                        orig = x.shape
                        x_p = x[..., pt].view(*orig[:-1], 128, 64)
                        sc = x_p.abs().sum(dim=-1, keepdim=True)
                        top = torch.topk(sc, k=kt, dim=-2).indices
                        msk = torch.zeros_like(sc).scatter_(-2, top, 1.0)
                        pruned_p = (x_p * msk).reshape(orig)
                        return (pruned_p[..., ip],)
                    return fn
                hks.append(blk.feed_forward.w2.register_forward_pre_hook(fn_factory(p_t, inv_p, keep_tiles)))
            return hks
        return setup

    def make_pred_hooks(perms, preds, keep_tiles: int, dense_lead: int):
        def setup(mlayers):
            hks = []
            cur_masks: dict[int, torch.Tensor] = {}
            for idx, blk in enumerate(mlayers):
                if idx < dense_lead:
                    continue
                p_t = torch.from_numpy(perms[idx]).long()
                inv_p = torch.argsort(p_t)
                pr = preds[idx]
                def in_fn_factory(li, pred_mod):
                    def fn(_m, inp):
                        logits = pred_mod(inp[0].float())
                        top = torch.topk(logits, k=keep_tiles, dim=-1).indices
                        msk = torch.zeros_like(logits).scatter_(-1, top, 1.0)
                        cur_masks[li] = msk.to(inp[0].dtype)
                    return fn
                def w2_fn_factory(li, pt, ip):
                    def fn(_m, inp):
                        x = inp[0]
                        orig = x.shape
                        x_p = x[..., pt].view(*orig[:-1], 128, 64)
                        msk = cur_masks[li].unsqueeze(-1)
                        pruned_p = (x_p * msk).reshape(orig)
                        return (pruned_p[..., ip],)
                    return fn
                hks.append(blk.feed_forward.register_forward_pre_hook(in_fn_factory(idx, pr)))
                hks.append(blk.feed_forward.w2.register_forward_pre_hook(w2_fn_factory(idx, p_t, inv_p)))
            return hks
        return setup

    ident_perms = [np.arange(8192, dtype=np.int64) for _ in range(16)]
    eval_results = []
    print("\n--- End-to-End Validation Quality (corpus_val + 4 rollouts) ---", flush=True)
    eval_results.append(eval_model_on_val(model, val_batches, ref_logits_list, rollouts, make_oracle_hooks(ident_perms, 64, 0), "oracle_uncl_50pct_dl0"))
    eval_results.append(eval_model_on_val(model, val_batches, ref_logits_list, rollouts, make_oracle_hooks(perms_elem, 64, 1), "oracle_cl_elem_50pct_dl1"))
    eval_results.append(eval_model_on_val(model, val_batches, ref_logits_list, rollouts, make_oracle_hooks(perms_elem, 80, 1), "oracle_cl_elem_62pct_dl1"))
    eval_results.append(eval_model_on_val(model, val_batches, ref_logits_list, rollouts, make_pred_hooks(perms_elem, predictors, 64, 1), "pred_cl_elem_50pct_dl1"))
    eval_results.append(eval_model_on_val(model, val_batches, ref_logits_list, rollouts, make_pred_hooks(perms_elem, predictors, 80, 1), "pred_cl_elem_62pct_dl1"))
    eval_results.append(eval_model_on_val(model, val_batches, ref_logits_list, rollouts, make_pred_hooks(perms_elem, predictors, 96, 1), "pred_cl_elem_75pct_dl1"))

    # Save permutations + predictors for fast follow-up
    torch.save({"perms_elem": perms_elem, "perms_blk32": perms_blk32, "predictors": [p.state_dict() for p in predictors]}, OUT_DIR / "path2_clusters_and_preds.pt")
    summary = {
        "dense_val_ppl": round(dense_ppl, 4),
        "layer_stats": layer_stats,
        "eval_results": eval_results,
        "dense_rollouts": {r["category"]: r["decoded"] for r in rollouts},
    }
    out_json = BASE_DIR / "results" / "path2_sparsity_lab.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_json} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
