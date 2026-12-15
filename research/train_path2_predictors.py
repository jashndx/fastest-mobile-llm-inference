#!/usr/bin/env python3
"""
Path II Co-Activation Clustering & Low-Rank Tile Predictor Trainer.

Reads layer-by-layer float16 FFN inputs & SwiGLU activations extracted by `path2_gguf_lab.exe`
(< 400 MB RAM peak), builds co-activation balanced clusters (P_id, P_blk32, P_elem) of
128 x 64-channel tiles, trains low-rank `2048 -> r -> 128` predictors, and exports binary
`spec.bin` files for exact Q4_0_4 GGUF evaluation via `path2_gguf_lab.exe eval`.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_LAYERS = 16
D_IN = 2048
D_FFN = 8192
TILE_SIZE = 64
N_TILES = D_FFN // TILE_SIZE  # 128
SPEC_MAGIC = 0x50325350


def balanced_kmeans(emb: torch.Tensor, n_clusters: int, cap: int, iters: int = 16, seed: int = 42) -> np.ndarray:
    """Cluster normalized item embeddings into exact capacity-`cap` clusters; return permutation."""
    torch.manual_seed(seed)
    n_items = emb.shape[0]
    assert n_items == n_clusters * cap
    emb = F.normalize(emb.float(), dim=-1)

    # Farthest-first-like diverse initialization: pick random first, iteratively pick min max-sim subset
    centroids = torch.empty((n_clusters, emb.shape[1]), dtype=torch.float32)
    idx0 = int(torch.randint(0, n_items, (1,)).item())
    centroids[0] = emb[idx0]
    max_sims = emb @ centroids[0]
    for c in range(1, n_clusters):
        next_idx = int(torch.argmin(max_sims).item())
        centroids[c] = emb[next_idx]
        cur_sim = emb @ centroids[c]
        max_sims = torch.maximum(max_sims, cur_sim)

    assign_np = np.empty(n_items, dtype=np.int64)
    for _ in range(iters):
        sims = emb @ centroids.T
        best_sim, _ = sims.max(dim=-1)
        order = torch.argsort(best_sim, descending=True).tolist()
        sorted_c = torch.argsort(sims, dim=-1, descending=True).numpy()

        counts = [0] * n_clusters
        unassigned = []
        for idx in order:
            placed = False
            for c in sorted_c[idx, :24]:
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

    groups = [np.where(assign_np == c)[0].astype(np.int32) for c in range(n_clusters)]
    return np.concatenate(groups, axis=0)


class TilePredictor(nn.Module):
    def __init__(self, d_in: int = D_IN, rank: int = 64, n_tiles: int = N_TILES) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, rank, bias=False)
        self.fc2 = nn.Linear(rank, n_tiles, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def compute_tile_energy_metrics(
    act_sq: torch.Tensor, perm: np.ndarray, k_list: tuple[int, ...] = (64, 80, 96)
) -> dict[int, float]:
    """Compute oracle mean L2-energy capture fraction across tokens for given permutation."""
    perm_t = torch.from_numpy(perm).long()
    p_sq = act_sq[:, perm_t].reshape(act_sq.shape[0], N_TILES, TILE_SIZE).sum(dim=-1)  # [N, 128]
    tot = p_sq.sum(dim=-1).clamp(min=1e-12)
    sorted_e, _ = torch.sort(p_sq, dim=-1, descending=True)
    out = {}
    for k in k_list:
        out[k] = float((sorted_e[:, :k].sum(dim=-1) / tot).mean().item())
    return out


def train_layer_predictor(
    x_tr: torch.Tensor,
    tile_l2_tr: torch.Tensor,
    x_va: torch.Tensor,
    tile_l2_va: torch.Tensor,
    rank: int = 64,
    steps: int = 450,
    seed: int = 42,
) -> tuple[TilePredictor, dict[str, float]]:
    """Train bottleneck predictor aligning top-k recall at 50%/62.5% and magnitude ranking."""
    torch.manual_seed(seed)
    pred = TilePredictor(D_IN, rank=rank, n_tiles=N_TILES)
    opt = torch.optim.AdamW(pred.parameters(), lr=3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)

    # Normalize L2 norms per token for smooth scale-invariant targets
    norm_tr = tile_l2_tr / (tile_l2_tr.mean(dim=-1, keepdim=True) + 1e-6)
    q50 = torch.quantile(norm_tr, 0.50, dim=-1, keepdim=True)
    q375 = torch.quantile(norm_tr, 0.375, dim=-1, keepdim=True)
    y_top50 = (norm_tr >= q50).float()
    y_top625 = (norm_tr >= q375).float()
    y_soft = torch.log1p(norm_tr)
    y_soft = y_soft - y_soft.mean(dim=-1, keepdim=True)

    n_tr = x_tr.shape[0]
    bs = min(512, n_tr)
    pred.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (bs,))
        xb = x_tr[idx]
        logits = pred(xb)
        bce50 = F.binary_cross_entropy_with_logits(logits, y_top50[idx])
        bce625 = F.binary_cross_entropy_with_logits(logits + 0.5, y_top625[idx])
        mse = F.mse_loss(logits, y_soft[idx] * 2.5)
        # Cosine ranking loss preserves relative order across tiles
        cos = 1.0 - F.cosine_similarity(logits - logits.mean(dim=-1, keepdim=True), y_soft[idx], dim=-1).mean()
        loss = 0.45 * bce50 + 0.25 * bce625 + 0.15 * mse + 0.15 * cos
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    pred.eval()
    with torch.no_grad():
        va_logits = pred(x_va)
        va_sq = tile_l2_va.square()
        tot_va = va_sq.sum(dim=-1).clamp(min=1e-12)
        metrics: dict[str, float] = {}
        for k in (64, 80, 96):
            pred_idx = torch.topk(va_logits, k, dim=-1).indices
            ora_idx = torch.topk(va_sq, k, dim=-1).indices
            pred_e = va_sq.gather(1, pred_idx).sum(dim=-1) / tot_va
            ora_e = va_sq.gather(1, ora_idx).sum(dim=-1) / tot_va
            # Exact set overlap recall
            hit = torch.zeros((va_logits.shape[0], N_TILES), dtype=torch.float32)
            hit.scatter_(1, ora_idx, 1.0)
            rec = hit.gather(1, pred_idx).sum(dim=-1) / float(k)
            metrics[f"k{k}_pred_energy"] = float(pred_e.mean().item())
            metrics[f"k{k}_ora_energy"] = float(ora_e.mean().item())
            metrics[f"k{k}_recall"] = float(rec.mean().item())
    return pred, metrics


def write_spec_bin(
    path: Path,
    layer_specs: list[dict[str, Any]],
) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<5I", SPEC_MAGIC, N_LAYERS, D_IN, D_FFN, TILE_SIZE))
        for sp in layer_specs:
            mode = int(sp["mode"])
            top_k = int(sp["top_k"])
            rank = int(sp.get("rank", 0))
            perm = np.asarray(sp["perm"], dtype=np.int32)
            assert perm.shape == (D_FFN,)
            f.write(struct.pack("<BII", mode, top_k, rank))
            f.write(perm.tobytes())
            if mode == 2 and rank > 0:
                w1 = np.asarray(sp["w1"], dtype=np.float32)
                w2 = np.asarray(sp["w2"], dtype=np.float32)
                b2 = np.asarray(sp["b2"], dtype=np.float32)
                assert w1.shape == (rank, D_IN)
                assert w2.shape == (N_TILES, rank)
                assert b2.shape == (N_TILES,)
                f.write(w1.tobytes())
                f.write(w2.tobytes())
                f.write(b2.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--dense-lead", type=int, default=1, help="Number of leading layers to keep dense (default: 1)")
    args = ap.parse_args()

    cdir = Path(args.cache_dir)
    meta = json.loads((cdir / "extract_meta.json").read_text(encoding="utf-8"))
    n_tok = int(meta["n_tokens_saved"])
    is_gen = np.fromfile(cdir / "is_gen.u8", dtype=np.uint8)
    assert is_gen.shape[0] == n_tok

    # Deterministic 85/15 token-level holdout by tail block (keeps trailing sequences held out)
    n_tr = int(n_tok * 0.85)
    t_start = time.time()

    perm_id = np.arange(D_FFN, dtype=np.int32)
    specs_oracle_elem_64 = []
    specs_oracle_blk_64 = []
    specs_pred_elem_64 = []
    specs_pred_elem_80 = []
    specs_pred_elem_96 = []
    specs_pred_blk_64 = []
    specs_pred_blk_80 = []

    report_layers: list[dict[str, Any]] = []

    for il in range(N_LAYERS):
        t_l = time.time()
        in_f16 = np.fromfile(cdir / f"layer_{il}_in.f16", dtype=np.float16).reshape(n_tok, D_IN)
        act_f16 = np.fromfile(cdir / f"layer_{il}_act.f16", dtype=np.float16).reshape(n_tok, D_FFN)

        x_all = torch.from_numpy(in_f16.astype(np.float32))
        act_all = torch.from_numpy(act_f16.astype(np.float32))
        act_sq_all = act_all.square()

        # Only cluster using training slice (zero data leakage!)
        act_abs_tr = act_all[:n_tr].abs()
        # Normalize columns of act_abs_tr to unit L2 co-activation signature per channel
        p_elem = balanced_kmeans(act_abs_tr.T, n_clusters=N_TILES, cap=TILE_SIZE, iters=16, seed=42 + il)

        # Block-32 permutation: average/pool pairs of 32 consecutive channels first -> zero w2 re-quant!
        blk_sig = act_sq_all[:n_tr].reshape(n_tr, D_FFN // 32, 32).sum(dim=-1).sqrt()  # [N_tr, 256]
        blk_order = balanced_kmeans(blk_sig.T, n_clusters=N_TILES, cap=2, iters=16, seed=142 + il)
        p_blk = np.concatenate([np.arange(b * 32, (b + 1) * 32, dtype=np.int32) for b in blk_order], axis=0)

        va_sq = act_sq_all[n_tr:]
        e_id = compute_tile_energy_metrics(va_sq, perm_id)
        e_blk = compute_tile_energy_metrics(va_sq, p_blk)
        e_elem = compute_tile_energy_metrics(va_sq, p_elem)

        # Train predictor for P_elem and P_blk
        def make_tile_l2(perm_arr: np.ndarray) -> torch.Tensor:
            pt = torch.from_numpy(perm_arr).long()
            return act_sq_all[:, pt].reshape(n_tok, N_TILES, TILE_SIZE).sum(dim=-1).clamp(min=1e-12).sqrt()

        tl2_elem = make_tile_l2(p_elem)
        pred_elem, m_elem = train_layer_predictor(
            x_all[:n_tr], tl2_elem[:n_tr], x_all[n_tr:], tl2_elem[n_tr:],
            rank=args.rank, steps=args.steps, seed=1000 + il
        )
        w1_e = pred_elem.fc1.weight.detach().cpu().numpy().astype(np.float32)
        w2_e = pred_elem.fc2.weight.detach().cpu().numpy().astype(np.float32)
        b2_e = pred_elem.fc2.bias.detach().cpu().numpy().astype(np.float32)

        tl2_blk = make_tile_l2(p_blk)
        pred_blk, m_blk = train_layer_predictor(
            x_all[:n_tr], tl2_blk[:n_tr], x_all[n_tr:], tl2_blk[n_tr:],
            rank=args.rank, steps=args.steps, seed=2000 + il
        )
        w1_b = pred_blk.fc1.weight.detach().cpu().numpy().astype(np.float32)
        w2_b = pred_blk.fc2.weight.detach().cpu().numpy().astype(np.float32)
        b2_b = pred_blk.fc2.bias.detach().cpu().numpy().astype(np.float32)

        is_dense = il < args.dense_lead
        specs_oracle_elem_64.append({"mode": 0 if is_dense else 1, "top_k": 64, "rank": 0, "perm": p_elem})
        specs_oracle_blk_64.append({"mode": 0 if is_dense else 1, "top_k": 64, "rank": 0, "perm": p_blk})
        specs_pred_elem_64.append({"mode": 0 if is_dense else 2, "top_k": 64, "rank": args.rank, "perm": p_elem, "w1": w1_e, "w2": w2_e, "b2": b2_e})
        specs_pred_elem_80.append({"mode": 0 if is_dense else 2, "top_k": 80, "rank": args.rank, "perm": p_elem, "w1": w1_e, "w2": w2_e, "b2": b2_e})
        specs_pred_elem_96.append({"mode": 0 if is_dense else 2, "top_k": 96, "rank": args.rank, "perm": p_elem, "w1": w1_e, "w2": w2_e, "b2": b2_e})
        specs_pred_blk_64.append({"mode": 0 if is_dense else 2, "top_k": 64, "rank": args.rank, "perm": p_blk, "w1": w1_b, "w2": w2_b, "b2": b2_b})
        specs_pred_blk_80.append({"mode": 0 if is_dense else 2, "top_k": 80, "rank": args.rank, "perm": p_blk, "w1": w1_b, "w2": w2_b, "b2": b2_b})

        row = {
            "layer": il,
            "dense_kept": is_dense,
            "ora_k64_id": round(e_id[64], 4),
            "ora_k64_blk32": round(e_blk[64], 4),
            "ora_k64_elem": round(e_elem[64], 4),
            "elem_k64_pred_e": round(m_elem["k64_pred_energy"], 4),
            "elem_k64_rec": round(m_elem["k64_recall"], 4),
            "elem_k80_pred_e": round(m_elem["k80_pred_energy"], 4),
            "blk_k64_pred_e": round(m_blk["k64_pred_energy"], 4),
            "blk_k80_pred_e": round(m_blk["k80_pred_energy"], 4),
        }
        report_layers.append(row)
        print(
            f"[L{il:02d}] id={e_id[64]:.3f} blk={e_blk[64]:.3f} elem={e_elem[64]:.3f} | "
            f"pred_elem@64={m_elem['k64_pred_energy']:.3f}(rec={m_elem['k64_recall']:.3f}) "
            f"@80={m_elem['k80_pred_energy']:.3f} | "
            f"pred_blk@64={m_blk['k64_pred_energy']:.3f} @80={m_blk['k80_pred_energy']:.3f} "
            f"({time.time()-t_l:.1f}s)"
        )

    write_spec_bin(cdir / "spec_oracle_elem_k64.bin", specs_oracle_elem_64)
    write_spec_bin(cdir / "spec_oracle_blk_k64.bin", specs_oracle_blk_64)
    write_spec_bin(cdir / "spec_pred_elem_k64.bin", specs_pred_elem_64)
    write_spec_bin(cdir / "spec_pred_elem_k80.bin", specs_pred_elem_80)
    write_spec_bin(cdir / "spec_pred_elem_k96.bin", specs_pred_elem_96)
    write_spec_bin(cdir / "spec_pred_blk_k64.bin", specs_pred_blk_64)
    write_spec_bin(cdir / "spec_pred_blk_k80.bin", specs_pred_blk_80)

    summary = {
        "n_tokens": n_tok,
        "n_train": n_tr,
        "n_val": n_tok - n_tr,
        "rank": args.rank,
        "dense_lead": args.dense_lead,
        "elapsed_s": round(time.time() - t_start, 2),
        "mean_ora_k64_id": round(float(np.mean([r["ora_k64_id"] for r in report_layers[args.dense_lead:]])), 4),
        "mean_ora_k64_blk32": round(float(np.mean([r["ora_k64_blk32"] for r in report_layers[args.dense_lead:]])), 4),
        "mean_ora_k64_elem": round(float(np.mean([r["ora_k64_elem"] for r in report_layers[args.dense_lead:]])), 4),
        "mean_elem_k64_pred_e": round(float(np.mean([r["elem_k64_pred_e"] for r in report_layers[args.dense_lead:]])), 4),
        "mean_elem_k80_pred_e": round(float(np.mean([r["elem_k80_pred_e"] for r in report_layers[args.dense_lead:]])), 4),
        "mean_blk_k64_pred_e": round(float(np.mean([r["blk_k64_pred_e"] for r in report_layers[args.dense_lead:]])), 4),
        "mean_blk_k80_pred_e": round(float(np.mean([r["blk_k80_pred_e"] for r in report_layers[args.dense_lead:]])), 4),
        "layers": report_layers,
    }
    (cdir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done in {summary['elapsed_s']}s. Summary -> {cdir / 'train_summary.json'}")


if __name__ == "__main__":
    main()
