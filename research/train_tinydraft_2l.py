#!/usr/bin/env python3
"""Train and int8-quantize LFM-TinyDraft-2L (Path I-C 2-layer EAGLE bottleneck drafter).

Reuses cached teacher features (`feats_train.bin`, `feats_val.bin`, `vocab_hot_16384_v2.bin`)
from `train_tinydraft_1l.py` to train a 2-layer causal GQA + SwiGLU drafter
(`d=384, n_heads=6, n_kv=2, ffn=1024, n_layers=2`, ~14.6 MiB int8 <= 15 MiB) and
exports `models/tinydraft_2l_d384_v16384.bin` (ver=2 header with `n_layers`).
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
from safetensors import safe_open

import train_tinydraft_1l as t1l


class DraftBlock(nn.Module):
    def __init__(self, d_draft: int, n_heads: int, n_kv: int, d_ffn: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = d_draft // n_heads
        self.attn_norm = t1l.RMSNorm(d_draft)
        self.wq = nn.Linear(d_draft, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_draft, n_kv * self.head_dim, bias=False)
        self.wv = nn.Linear(d_draft, n_kv * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_draft, bias=False)
        self.ffn_norm = t1l.RMSNorm(d_draft)
        self.w_gate = nn.Linear(d_draft, d_ffn, bias=False)
        self.w_up = nn.Linear(d_draft, d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_draft, bias=False)

    def forward(
        self,
        u: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        base_k: torch.Tensor | None = None,
        base_v: torch.Tensor | None = None,
        diag_offset: int = 0,
        spec_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = u.shape
        xn = self.attn_norm(u)
        q = self.wq(xn).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(xn).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.wv(xn).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)

        q = t1l.apply_rope(q, cos, sin)
        k = t1l.apply_rope(k, cos, sin)

        gqa_rep = self.n_heads // self.n_kv
        scale = 1.0 / math.sqrt(float(self.head_dim))

        if base_k is None:
            kr = k.repeat_interleave(gqa_rep, dim=1)
            vr = v.repeat_interleave(gqa_rep, dim=1)
            scores = torch.matmul(q, kr.transpose(-1, -2)) * scale
            mask = torch.triu(torch.ones(seq_len, seq_len, device=u.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), -1e9)
            attn_out = torch.matmul(F.softmax(scores, dim=-1), vr)
        else:
            bkr = base_k.repeat_interleave(gqa_rep, dim=1)
            bvr = base_v.repeat_interleave(gqa_rep, dim=1)
            base_scores = torch.matmul(q, bkr.transpose(-1, -2)) * scale
            base_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=u.device, dtype=torch.bool),
                diagonal=1 - diag_offset,
            )
            base_scores = base_scores.masked_fill(base_mask.unsqueeze(0).unsqueeze(0), -1e9)

            idx_range = torch.arange(seq_len, device=u.device)
            spec_scores: list[torch.Tensor] = []
            all_v_cols: list[torch.Tensor] = []
            for m_idx, (km, vm) in enumerate(spec_kv or [], start=1):
                shift = diag_offset - m_idx
                src_idx = (idx_range - shift).clamp(min=0)
                km_r = km.repeat_interleave(gqa_rep, dim=1)[:, :, src_idx, :]
                vm_r = vm.repeat_interleave(gqa_rep, dim=1)[:, :, src_idx, :]
                dot = (q * km_r).sum(dim=-1, keepdim=True) * scale
                dot = dot.masked_fill(((idx_range - shift) < 0).view(1, 1, seq_len, 1), -1e9)
                spec_scores.append(dot)
                all_v_cols.append(vm_r)

            k_r = k.repeat_interleave(gqa_rep, dim=1)
            v_r = v.repeat_interleave(gqa_rep, dim=1)
            spec_scores.append((q * k_r).sum(dim=-1, keepdim=True) * scale)
            all_v_cols.append(v_r)

            probs = F.softmax(torch.cat([base_scores] + spec_scores, dim=-1), dim=-1)
            attn_out = torch.matmul(probs[..., :seq_len], bvr)
            for idx_col, v_col in enumerate(all_v_cols):
                attn_out = attn_out + probs[..., seq_len + idx_col : seq_len + idx_col + 1] * v_col

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        h = u + self.wo(attn_out)
        fn = self.ffn_norm(h)
        z = h + self.w_down(F.silu(self.w_gate(fn)) * self.w_up(fn))
        return z, k, v


class TinyDraft2L(nn.Module):
    def __init__(
        self,
        v_full: int = t1l.V_FULL,
        v_hot: int = 16384,
        d_target: int = t1l.D_TARGET,
        d_draft: int = 384,
        d_tok: int = 64,
        n_heads: int = 6,
        n_kv: int = 2,
        d_ffn: int = 1024,
        n_layers: int = 2,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.v_full = v_full
        self.v_hot = v_hot
        self.d_target = d_target
        self.d_draft = d_draft
        self.d_tok = d_tok
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = d_draft // n_heads
        self.d_ffn = d_ffn
        self.n_layers = n_layers

        self.tok_emb = nn.Embedding(v_full, d_tok)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.tok_up = nn.Linear(d_tok, d_draft, bias=False)
        self.proj_h = nn.Linear(d_target, d_draft, bias=False)
        self.fuse = nn.Linear(2 * d_draft, d_draft, bias=False)
        self.blocks = nn.ModuleList([DraftBlock(d_draft, n_heads, n_kv, d_ffn) for _ in range(n_layers)])
        self.head_norm = t1l.RMSNorm(d_draft)
        self.lm_head = nn.Linear(d_draft, v_hot, bias=False)

        cos, sin = t1l.precompute_rope(max_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def embed_tok(self, tok_ids: torch.Tensor) -> torch.Tensor:
        return self.tok_up(self.tok_emb(tok_ids))

    def project_h15(self, h15: torch.Tensor) -> torch.Tensor:
        return self.proj_h(t1l.rms_norm_unit(h15.float()))

    def head_logits(self, z: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.head_norm(z))


def init_2l_svd(model: TinyDraft2L, hot_to_full: np.ndarray, train_seqs: list[dict[str, Any]]) -> None:
    if not t1l.SNAP_SAFETENSORS.exists():
        return
    t0 = time.time()
    h_chunks = [torch.from_numpy(s["h15"].astype(np.float32)) for s in train_seqs[:300]]
    H = t1l.rms_norm_unit(torch.cat(h_chunks, dim=0))
    cov_h = (H.T @ H) / float(H.shape[0])
    ev_h, evec_h = torch.linalg.eigh(cov_h)
    idx_h = torch.argsort(ev_h, descending=True)

    with safe_open(str(t1l.SNAP_SAFETENSORS), framework="pt", device="cpu") as f:
        w_emb = f.get_tensor("model.embed_tokens.weight").float()
        w_norm = f.get_tensor("model.embedding_norm.weight").float()
    w_hot_scaled = w_emb[torch.from_numpy(hot_to_full).long()] * w_norm.unsqueeze(0)

    svals = ev_h.clamp(min=1e-6).sqrt()
    c_half = evec_h @ torch.diag(svals) @ evec_h.T
    S = c_half @ (w_hot_scaled.T @ w_hot_scaled) @ c_half
    ev_s, evec_s = torch.linalg.eigh(S)
    U_s = evec_s[:, torch.argsort(ev_s, descending=True)[: model.d_draft]]
    Q, _ = torch.linalg.qr(c_half @ U_s)
    V_64 = evec_h[:, idx_h[: model.d_tok]]
    rms_ratio = float((H[:1024] @ Q).pow(2).mean().sqrt().item())

    with torch.no_grad():
        model.proj_h.weight.copy_(Q.T)
        model.lm_head.weight.copy_((w_hot_scaled @ Q) * rms_ratio)
        model.tok_emb.weight.copy_(w_emb @ V_64)
        model.tok_up.weight.copy_(Q.T @ V_64)
        for blk in model.blocks:
            nn.init.normal_(blk.wo.weight, std=0.01)
            nn.init.normal_(blk.w_down.weight, std=0.01)
        nn.init.normal_(model.fuse.weight, std=0.02)
        eye_d = torch.eye(model.d_draft)
        model.fuse.weight[:, : model.d_draft].copy_(0.75 * eye_d)
        model.fuse.weight[:, model.d_draft :].copy_(0.25 * eye_d)
    print(f"SVD warm-start 2L initialized in {time.time() - t0:.2f}s (rms_ratio={rms_ratio:.3f})", flush=True)


def run_epoch_2l(
    model: TinyDraft2L,
    train_seqs: list[dict[str, Any]],
    full_to_hot: np.ndarray,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    rng: np.random.Generator,
    batch_size: int,
    n_unroll: int,
) -> tuple[float, list[float]]:
    model.train()
    order = rng.permutation(len(train_seqs))
    total_loss = 0.0
    n_steps = 0
    step_hits = [0.0] * n_unroll
    step_cnts = [0.0] * n_unroll

    for start in range(0, len(order), batch_size):
        b_idx = order[start : start + batch_size]
        batch = [train_seqs[int(i)] for i in b_idx]
        max_len = max(x["len"] for x in batch)
        bt = t1l.build_batch_tensors(batch, full_to_hot, max_len)

        tokens = bt["tokens"]
        h15 = bt["h15"]
        tgt_hot = bt["tgt_hot"]
        top8_hot = bt["top8_hot"]
        top8_probs = bt["top8_probs"]
        mask_asst = bt["mask_asst"]

        L = tokens.shape[1]
        if L < n_unroll + 2:
            continue

        pos_base = torch.arange(L, dtype=torch.long)
        cos0, sin0 = model.rope_cos[pos_base], model.rope_sin[pos_base]

        h_proj = model.project_h15(h15)
        tok_next = torch.zeros_like(tokens)
        tok_next[:, :-1] = tokens[:, 1:]
        e0 = model.embed_tok(tok_next)
        u0 = model.fuse(torch.cat([h_proj, e0], dim=-1))

        # Layer 0 & Layer 1 base pass
        x = u0
        base_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for blk in model.blocks:
            x, bk, bv = blk(x, cos0, sin0)
            base_kvs.append((bk, bv))
        z0 = x

        loss_accum = torch.zeros((), dtype=torch.float32)
        weight_sum = 0.0
        z_prev = z0
        spec_kvs: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in range(model.n_layers)]

        for s in range(n_unroll):
            if s == 0:
                z_s = z0
                valid_mask = mask_asst & (tgt_hot >= 0)
                t_hot_s = tgt_hot
                t8_h_s = top8_hot
                t8_p_s = top8_probs
            else:
                e_s = model.embed_tok(tokens[:, s:])
                u_s = model.fuse(torch.cat([z_prev[:, :-1, :], e_s], dim=-1))
                L_s = u_s.shape[1]
                pos_s = torch.arange(s, L, dtype=torch.long)
                cos_s, sin_s = model.rope_cos[pos_s], model.rope_sin[pos_s]

                # Slice base_kv to match L_s and pass each layer
                cur = u_s
                for li, blk in enumerate(model.blocks):
                    bk, bv = base_kvs[li]
                    skv_sliced = [(km[:, :, :L_s, :], vm[:, :, :L_s, :]) for (km, vm) in spec_kvs[li]]
                    cur, ks, vs = blk(
                        cur, cos_s, sin_s,
                        base_k=bk[:, :, :L_s, :],
                        base_v=bv[:, :, :L_s, :],
                        diag_offset=s,
                        spec_kv=skv_sliced,
                    )
                    spec_kvs[li].append((ks, vs))
                z_s = cur
                valid_mask = mask_asst[:, :-s] & (tgt_hot[:, s:] >= 0)
                t_hot_s = tgt_hot[:, s:]
                t8_h_s = top8_hot[:, s:]
                t8_p_s = top8_probs[:, s:]

            if not bool(valid_mask.any()):
                break

            logits = model.head_logits(z_s)
            lg_v = logits[valid_mask]
            tg_v = t_hot_s[valid_mask]
            ce = F.cross_entropy(lg_v, tg_v)

            t8_h_v = t8_h_s[valid_mask]
            t8_p_v = t8_p_s[valid_mask]
            hot_t8_mask = t8_h_v >= 0
            if bool(hot_t8_mask.any()):
                log_p = F.log_softmax(lg_v, dim=-1)
                gathered_lp = log_p.gather(1, t8_h_v.clamp(min=0))
                p_clean = torch.where(hot_t8_mask, t8_p_v, torch.zeros_like(t8_p_v))
                p_sum = p_clean.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                p_norm = p_clean / p_sum
                kl = -(p_norm * torch.where(hot_t8_mask, gathered_lp, torch.zeros_like(gathered_lp))).sum(dim=-1).mean()
                step_loss = 0.65 * kl + 0.35 * ce
            else:
                step_loss = ce

            w_s = 0.75 ** s
            loss_accum = loss_accum + w_s * step_loss
            weight_sum += w_s

            with torch.no_grad():
                pred = lg_v.argmax(dim=-1)
                step_hits[s] += float((pred == tg_v).sum().item())
                step_cnts[s] += float(tg_v.numel())
                z_prev = z_s

        if weight_sum > 0.0:
            loss = loss_accum / weight_sum
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            n_steps += 1

    accs = [round(step_hits[i] / max(step_cnts[i], 1.0), 4) for i in range(n_unroll)]
    return total_loss / max(n_steps, 1), accs


@torch.no_grad()
def eval_2l(
    model: TinyDraft2L,
    val_seqs: list[dict[str, Any]],
    hot_to_full: np.ndarray,
    full_to_hot: np.ndarray,
    n_unroll: int = 4,
) -> dict[str, Any]:
    model.eval()
    n_eval = 0
    step_hits = [0] * n_unroll
    tau_sum = 0.0

    for item in val_seqs:
        L = item["len"]
        p_len = item["p_len"]
        start_a = max(0, p_len - 1)
        if L < start_a + n_unroll + 1:
            continue

        tokens = torch.from_numpy(item["tokens"].astype(np.int64)).unsqueeze(0)
        h15 = torch.from_numpy(item["h15"].astype(np.float32)).unsqueeze(0)
        pos_base = torch.arange(L, dtype=torch.long)
        cos0, sin0 = model.rope_cos[pos_base], model.rope_sin[pos_base]

        h_proj = model.project_h15(h15)
        tok_next = torch.zeros_like(tokens)
        tok_next[:, :-1] = tokens[:, 1:]
        u0 = model.fuse(torch.cat([h_proj, model.embed_tok(tok_next)], dim=-1))

        x = u0
        base_kvs = []
        for blk in model.blocks:
            x, bk, bv = blk(x, cos0, sin0)
            base_kvs.append((bk, bv))
        z0 = x

        argmax = item["argmax"]
        s_range = range(start_a, L - n_unroll)
        n_pos = len(s_range)
        n_eval += n_pos

        alive = torch.ones(n_pos, dtype=torch.bool)
        z_cur = z0[0, start_a : L - n_unroll, :]
        spec_k = [[] for _ in range(model.n_layers)]
        spec_v = [[] for _ in range(model.n_layers)]

        for s in range(n_unroll):
            logits_s = model.head_logits(z_cur)
            pred_hot = logits_s.argmax(dim=-1).numpy()
            pred_full = hot_to_full[pred_hot]
            tgt_full = argmax[start_a + s : L - n_unroll + s]
            match = torch.from_numpy(pred_full == tgt_full)
            alive = alive & match
            step_hits[s] += int(alive.sum().item())
            tau_sum += float(alive.sum().item())

            if s + 1 < n_unroll:
                e_next = model.embed_tok(torch.from_numpy(pred_full.astype(np.int64)))
                u_next = model.fuse(torch.cat([z_cur, e_next], dim=-1)).unsqueeze(0)
                pos_s = torch.arange(start_a + s + 1, L - n_unroll + s + 1, dtype=torch.long)
                cos_s, sin_s = model.rope_cos[pos_s], model.rope_sin[pos_s]

                cur = u_next
                for li, blk in enumerate(model.blocks):
                    bk, bv = base_kvs[li]
                    L_slice = L - n_unroll
                    skv = [(km[:, :, :L_slice, :], vm[:, :, :L_slice, :]) for km, vm in zip(spec_k[li], spec_v[li])]
                    # Run at offset s+1 using base_k[:L-1] (aligned by start_a)
                    cur, ks, vs = blk(
                        cur, cos_s, sin_s,
                        base_k=bk[:, :, start_a : L - n_unroll, :],
                        base_v=bv[:, :, start_a : L - n_unroll, :],
                        diag_offset=s + 1,
                        spec_kv=[(km, vm) for km, vm in zip(spec_k[li], spec_v[li])],
                    )
                    spec_k[li].append(ks)
                    spec_v[li].append(vs)
                z_cur = cur.squeeze(0)

    return {
        "n_eval_positions": n_eval,
        "mean_tau": round(1.0 + tau_sum / max(n_eval, 1), 4),
        "alpha_s0": round(step_hits[0] / max(n_eval, 1), 4),
        "step_exact": [round(h / max(n_eval, 1), 4) for h in step_hits],
    }


def quantize_2l(model: TinyDraft2L) -> None:
    def q_lin(lin: nn.Linear) -> None:
        w = lin.weight.data.float()
        mx = w.abs().max(dim=1, keepdim=True).values.clamp(min=1e-8)
        sc = mx / 127.0
        lin.weight.data.copy_(torch.round(w / sc).clamp(-127, 127) * sc)

    for m in [model.tok_up, model.proj_h, model.fuse, model.lm_head]:
        q_lin(m)
    for blk in model.blocks:
        for m in [blk.wq, blk.wk, blk.wv, blk.wo, blk.w_gate, blk.w_up, blk.w_down]:
            q_lin(m)
    # Also quantize tok_emb
    w = model.tok_emb.weight.data.float()
    mx = w.abs().max(dim=1, keepdim=True).values.clamp(min=1e-8)
    sc = mx / 127.0
    model.tok_emb.weight.data.copy_(torch.round(w / sc).clamp(-127, 127) * sc)


def export_2l_bin(model: TinyDraft2L, hot_to_full: np.ndarray, out_path: Path) -> int:
    def write_i8_mat(f, t: torch.Tensor) -> None:
        w = t.detach().cpu().float()
        sc = w.abs().max(dim=1).values.clamp(min=1e-8) / 127.0
        q = torch.round(w / sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8).numpy()
        f.write(q.tobytes())
        f.write(sc.numpy().astype(np.float32).tobytes())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        # ver = 2 adds n_layers right after d_ffn
        f.write(
            struct.pack(
                "<IIIIIIIIIII",
                0x4454464C,
                2,
                model.v_full,
                model.v_hot,
                model.d_target,
                model.d_draft,
                model.d_tok,
                model.n_heads,
                model.n_kv,
                model.d_ffn,
                model.n_layers,
            )
        )
        f.write(hot_to_full.astype(np.int32).tobytes())
        write_i8_mat(f, model.tok_emb.weight)
        write_i8_mat(f, model.tok_up.weight)
        write_i8_mat(f, model.proj_h.weight)
        write_i8_mat(f, model.fuse.weight)
        for blk in model.blocks:
            f.write(blk.attn_norm.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            write_i8_mat(f, blk.wq.weight)
            write_i8_mat(f, blk.wk.weight)
            write_i8_mat(f, blk.wv.weight)
            write_i8_mat(f, blk.wo.weight)
            f.write(blk.ffn_norm.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            write_i8_mat(f, blk.w_gate.weight)
            write_i8_mat(f, blk.w_up.weight)
            write_i8_mat(f, blk.w_down.weight)
        f.write(model.head_norm.weight.detach().cpu().numpy().astype(np.float32).tobytes())
        write_i8_mat(f, model.lm_head.weight)
    return out_path.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-epochs", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    args = ap.parse_args()

    train_seqs = t1l.load_feats_bin(t1l.CACHE_DIR / "feats_train.bin")
    val_seqs = t1l.load_feats_bin(t1l.CACHE_DIR / "feats_val.bin")
    hot_to_full = np.fromfile(t1l.CACHE_DIR / "vocab_hot_16384_v2.bin", dtype=np.int32)
    full_to_hot = np.full(t1l.V_FULL, -1, dtype=np.int32)
    full_to_hot[hot_to_full] = np.arange(len(hot_to_full), dtype=np.int32)

    model = TinyDraft2L(v_hot=len(hot_to_full), n_layers=2)
    init_2l_svd(model, hot_to_full, train_seqs)

    slow = list(model.tok_emb.parameters()) + list(model.lm_head.parameters())
    slow_ids = {id(p) for p in slow}
    fast = [p for p in model.parameters() if id(p) not in slow_ids]
    opt = torch.optim.AdamW([
        {"params": fast, "lr": args.lr, "weight_decay": 1e-2},
        {"params": slow, "lr": args.lr * 0.25, "weight_decay": 3e-2},
    ])
    bpe = (len(train_seqs) + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max((args.stage1_epochs + args.epochs) * bpe, 1), eta_min=1e-4)

    rng = np.random.default_rng(2026)
    best_tau = 0.0
    best_state = None
    ep_g = 0
    for n_unroll, n_eps, tag in [(1, args.stage1_epochs, "stage1"), (4, args.epochs, "stage2")]:
        for _ in range(n_eps):
            ep_g += 1
            t0 = time.time()
            loss, tr_acc = run_epoch_2l(model, train_seqs, full_to_hot, opt, sched, rng, args.batch_size, n_unroll)
            vm = eval_2l(model, val_seqs[:36], hot_to_full, full_to_hot, n_unroll=4)
            print(f"[{tag}] Ep {ep_g} ({time.time()-t0:.1f}s) loss={loss:.4f} tr={tr_acc} val_tau={vm['mean_tau']:.4f} s0={vm['alpha_s0']:.4f} steps={vm['step_exact']}", flush=True)
            if vm["mean_tau"] > best_tau:
                best_tau = vm["mean_tau"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    fp32_val = eval_2l(model, val_seqs, hot_to_full, full_to_hot, n_unroll=4)
    quantize_2l(model)
    int8_val = eval_2l(model, val_seqs, hot_to_full, full_to_hot, n_unroll=4)

    out_bin = t1l.MODELS_DIR / "tinydraft_2l_d384_v16384.bin"
    sz = export_2l_bin(model, hot_to_full, out_bin)
    summary = {
        "model_path": str(out_bin),
        "size_bytes": sz,
        "size_mb": round(sz / (1024 * 1024), 3),
        "fp32_val": fp32_val,
        "int8_val": int8_val,
    }
    (t1l.RESULTS_DIR / "tinydraft_2l_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
