#!/usr/bin/env python3
"""Train and int8-quantize LFM-TinyDraft-1L (Path I-B EAGLE bottleneck drafter).

Reads exact QAD-Q4_0_emb4 Layer-14 outputs (`h15`) and full-vocab top-8 teacher
distributions extracted by `extract_teacher_features.exe`, trains a 1-layer
causal GQA + SwiGLU bottleneck drafter (`d=384, n_heads=6, n_kv=2, ffn=1024`)
with a Hot-Vocab head (`V_hot=16,384`) using exact 4-step EAGLE rollout loss,
evaluates true out-of-sample greedy acceptance & simulated tau(4) (counting OOV
tokens honestly as misses), and exports a quantized `< 15 MB` `.bin` model for
ARMv8.2 `vdotq_s32` inference.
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

CACHE_DIR = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\df278ad7-7543-4735-ba90-0b16ddb7ba2f\scratch\path1b_cache"
)
SNAP_SAFETENSORS = Path(
    r"C:\Users\Admin\.cache\huggingface\hub\models--LiquidAI--LFM2.5-1.2B-Instruct\snapshots\b9d816ab510f9a28dca37cb182e9da8b0226e13c\model.safetensors"
)
MODELS_DIR = Path(r"d:\Strawberries\fastest_mobile_llm_inference\models")
RESULTS_DIR = Path(r"d:\Strawberries\fastest_mobile_llm_inference\results")

V_FULL = 65536
D_TARGET = 2048
ROPE_THETA = 1_000_000.0


def load_feats_bin(path: Path, max_seqs: int | None = None) -> list[dict[str, Any]]:
    seqs: list[dict[str, Any]] = []
    with open(path, "rb") as f:
        n_seqs = struct.unpack("<I", f.read(4))[0]
        limit = min(n_seqs, max_seqs) if max_seqs is not None else n_seqs
        for _ in range(limit):
            seq_len, p_len = struct.unpack("<II", f.read(8))
            toks = np.frombuffer(f.read(seq_len * 4), dtype=np.int32).copy()
            h15 = np.frombuffer(f.read(seq_len * D_TARGET * 2), dtype=np.float16).reshape(seq_len, D_TARGET).copy()
            argmax_ids = np.frombuffer(f.read(seq_len * 4), dtype=np.int32).copy()
            top8_ids = np.frombuffer(f.read(seq_len * 8 * 4), dtype=np.int32).reshape(seq_len, 8).copy()
            top8_probs = np.frombuffer(f.read(seq_len * 8 * 2), dtype=np.float16).reshape(seq_len, 8).copy()
            seqs.append(
                {
                    "len": int(seq_len),
                    "p_len": int(p_len),
                    "tokens": toks,
                    "h15": h15,
                    "argmax": argmax_ids,
                    "top8_ids": top8_ids,
                    "top8_probs": top8_probs,
                }
            )
    return seqs


def rms_norm_unit(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_unit(x.float(), self.eps).to(x.dtype) * self.weight


def precompute_rope(max_len: int, head_dim: int, theta: float = ROPE_THETA) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [max_len, half]
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, head_dim]; cos, sin: [L, half] (or broadcastable [B, 1, L, half])
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    c = cos.unsqueeze(0).unsqueeze(0) if cos.dim() == 2 else cos
    s = sin.unsqueeze(0).unsqueeze(0) if sin.dim() == 2 else sin
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class TinyDraft1L(nn.Module):
    def __init__(
        self,
        v_full: int = V_FULL,
        v_hot: int = 16384,
        d_target: int = D_TARGET,
        d_draft: int = 384,
        d_tok: int = 64,
        n_heads: int = 6,
        n_kv: int = 2,
        d_ffn: int = 1024,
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

        self.tok_emb = nn.Embedding(v_full, d_tok)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.tok_up = nn.Linear(d_tok, d_draft, bias=False)

        self.proj_h = nn.Linear(d_target, d_draft, bias=False)
        self.fuse = nn.Linear(2 * d_draft, d_draft, bias=False)

        self.attn_norm = RMSNorm(d_draft)
        self.wq = nn.Linear(d_draft, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_draft, n_kv * self.head_dim, bias=False)
        self.wv = nn.Linear(d_draft, n_kv * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_draft, bias=False)

        self.ffn_norm = RMSNorm(d_draft)
        self.w_gate = nn.Linear(d_draft, d_ffn, bias=False)
        self.w_up = nn.Linear(d_draft, d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_draft, bias=False)

        self.head_norm = RMSNorm(d_draft)
        self.lm_head = nn.Linear(d_draft, v_hot, bias=False)

        cos, sin = precompute_rope(max_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def embed_tok(self, tok_ids: torch.Tensor) -> torch.Tensor:
        return self.tok_up(self.tok_emb(tok_ids))

    def project_h15(self, h15: torch.Tensor) -> torch.Tensor:
        return self.proj_h(rms_norm_unit(h15.float()))

    def block_qkv_and_out(
        self,
        u: torch.Tensor,
        positions: torch.Tensor,
        base_k: torch.Tensor | None = None,
        base_v: torch.Tensor | None = None,
        diag_offset: int = 0,
        spec_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 1-layer causal GQA + SwiGLU supporting parallel EAGLE unroll.

        When `base_k` is None (`s == 0`), computes standard causal attention over `u [B, L, D]`
        and returns `(z, k_rope, v)`.
        When `s >= 1`, `u [B, L, D]` sits at positions `positions = [0..L-1]` (`i` predicts `i+1+...`),
        attending strictly to base keys `j <= i - s` plus exact diagonal keys from `spec_kv`.
        """
        bsz, seq_len, _ = u.shape
        x_norm = self.attn_norm(u)
        q = self.wq(x_norm).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x_norm).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.wv(x_norm).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)

        cos = self.rope_cos[positions]
        sin = self.rope_sin[positions]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        gqa_rep = self.n_heads // self.n_kv
        scale = 1.0 / math.sqrt(float(self.head_dim))

        if base_k is None:
            k_rep = k.repeat_interleave(gqa_rep, dim=1)
            v_rep = v.repeat_interleave(gqa_rep, dim=1)
            scores = torch.matmul(q, k_rep.transpose(-1, -2)) * scale
            mask = torch.triu(torch.ones(seq_len, seq_len, device=u.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), -1e9)
            probs = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v_rep)
        else:
            # Base keys allowed for row i: j <= i - diag_offset (`tril(-diag_offset)`)
            bk_rep = base_k.repeat_interleave(gqa_rep, dim=1)
            bv_rep = base_v.repeat_interleave(gqa_rep, dim=1)
            base_scores = torch.matmul(q, bk_rep.transpose(-1, -2)) * scale
            # Mask out j > i - diag_offset -> triu(..., diagonal=1 - diag_offset)
            base_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=u.device, dtype=torch.bool),
                diagonal=1 - diag_offset,
            )
            base_scores = base_scores.masked_fill(base_mask.unsqueeze(0).unsqueeze(0), -1e9)

            # Speculative columns: step m (1..diag_offset-1 from spec_kv) + self (m == diag_offset)
            all_k_cols: list[torch.Tensor] = []
            all_v_cols: list[torch.Tensor] = []
            spec_scores: list[torch.Tensor] = []
            valid_spec_masks: list[torch.Tensor] = []

            idx_range = torch.arange(seq_len, device=u.device)
            # `spec_kv` holds [(k_m, v_m) for m=1..s-1], where k_m at row i is aligned at pos i.
            # Note: step s's query at batch index `q_i` corresponds to trajectory shifted by `s`!
            # Wait: let's keep `u_m` aligned by *current token position* `i` (`i` holds draft step `m` anchored at `i - m`)!
            # Then for query at row `i` (step s, anchored at `i - s`), step m's key sits at column `col = i - (s - m)`!
            for m_idx, (km, vm) in enumerate(spec_kv or [], start=1):
                shift = diag_offset - m_idx
                src_idx = (idx_range - shift).clamp(min=0)
                km_rep = km.repeat_interleave(gqa_rep, dim=1)[:, :, src_idx, :]
                vm_rep = vm.repeat_interleave(gqa_rep, dim=1)[:, :, src_idx, :]
                dot = (q * km_rep).sum(dim=-1, keepdim=True) * scale
                invalid = (idx_range - shift) < 0
                dot = dot.masked_fill(invalid.view(1, 1, seq_len, 1), -1e9)
                spec_scores.append(dot)
                all_k_cols.append(km_rep)
                all_v_cols.append(vm_rep)
                valid_spec_masks.append(invalid)

            # Finally self-attention column (m == diag_offset, shift == 0)
            k_rep = k.repeat_interleave(gqa_rep, dim=1)
            v_rep = v.repeat_interleave(gqa_rep, dim=1)
            self_dot = (q * k_rep).sum(dim=-1, keepdim=True) * scale
            spec_scores.append(self_dot)
            all_v_cols.append(v_rep)

            cat_scores = torch.cat([base_scores] + spec_scores, dim=-1)
            probs = F.softmax(cat_scores, dim=-1)
            p_base = probs[..., :seq_len]
            attn_out = torch.matmul(p_base, bv_rep)
            for idx_col, v_col in enumerate(all_v_cols):
                p_col = probs[..., seq_len + idx_col : seq_len + idx_col + 1]
                attn_out = attn_out + p_col * v_col

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        h = u + self.wo(attn_out)
        fn = self.ffn_norm(h)
        ff = self.w_down(F.silu(self.w_gate(fn)) * self.w_up(fn))
        z = h + ff
        return z, k, v

    def head_logits(self, z: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.head_norm(z))


def build_batch_tensors(
    batch: list[dict[str, Any]],
    full_to_hot: np.ndarray,
    max_len: int,
) -> dict[str, torch.Tensor]:
    bsz = len(batch)
    tokens = torch.zeros((bsz, max_len), dtype=torch.long)
    h15 = torch.zeros((bsz, max_len, D_TARGET), dtype=torch.float32)
    tgt_hot = torch.full((bsz, max_len), -100, dtype=torch.long)
    top8_hot = torch.full((bsz, max_len, 8), -1, dtype=torch.long)
    top8_probs = torch.zeros((bsz, max_len, 8), dtype=torch.float32)
    mask_asst = torch.zeros((bsz, max_len), dtype=torch.bool)

    for b, item in enumerate(batch):
        L = item["len"]
        p_len = item["p_len"]
        tokens[b, :L] = torch.from_numpy(item["tokens"].astype(np.int64))
        h15[b, :L] = torch.from_numpy(item["h15"].astype(np.float32))

        ag = item["argmax"]
        ag_hot = np.where(ag >= 0, full_to_hot[np.clip(ag, 0, V_FULL - 1)], -100)
        tgt_hot[b, :L] = torch.from_numpy(ag_hot.astype(np.int64))

        t8 = item["top8_ids"]
        t8_hot = np.where(t8 >= 0, full_to_hot[np.clip(t8, 0, V_FULL - 1)], -1)
        top8_hot[b, :L] = torch.from_numpy(t8_hot.astype(np.int64))
        top8_probs[b, :L] = torch.from_numpy(item["top8_probs"].astype(np.float32))

        # Assistant targets start at position `t >= p_len - 1` (and stop at `L - 1`)
        start_a = max(0, p_len - 1)
        if start_a < L:
            mask_asst[b, start_a:L] = True

    return {
        "tokens": tokens,
        "h15": h15,
        "tgt_hot": tgt_hot,
        "top8_hot": top8_hot,
        "top8_probs": top8_probs,
        "mask_asst": mask_asst,
    }


def compute_step_loss(
    logits_flat: torch.Tensor,
    tgt_hot_flat: torch.Tensor,
    top8_hot_flat: torch.Tensor,
    top8_probs_flat: torch.Tensor,
) -> tuple[torch.Tensor, int, int]:
    """Cross-entropy + partial top-8 full-vocab KL on valid Hot-Vocab targets."""
    valid = tgt_hot_flat >= 0
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return logits_flat.sum() * 0.0, 0, 0

    lg = logits_flat[valid]
    tg = tgt_hot_flat[valid]
    log_q = F.log_softmax(lg, dim=-1)
    ce = F.nll_loss(log_q, tg)

    # Top-8 teacher probability distillation over mapped Hot-Vocab entries
    t8_id = top8_hot_flat[valid]  # [N, 8]
    t8_p = top8_probs_flat[valid]  # [N, 8]
    t8_valid = t8_id >= 0
    t8_safe_id = t8_id.clamp(min=0)
    gathered_log_q = log_q.gather(dim=-1, index=t8_safe_id)
    kl_loss = -(t8_p * t8_valid.float() * gathered_log_q).sum(dim=-1).mean()

    preds = lg.argmax(dim=-1)
    hits = int((preds == tg).sum().item())
    loss = 0.65 * kl_loss + 0.35 * ce
    return loss, hits, n_valid


def train_step(
    model: TinyDraft1L,
    batch_tensors: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    n_unroll: int = 4,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad()

    tokens = batch_tensors["tokens"]  # [B, L]
    h15 = batch_tensors["h15"]  # [B, L, 2048]
    tgt_hot = batch_tensors["tgt_hot"]  # [B, L]
    top8_hot = batch_tensors["top8_hot"]  # [B, L, 8]
    top8_probs = batch_tensors["top8_probs"]  # [B, L, 8]
    mask_asst = batch_tensors["mask_asst"]  # [B, L]

    bsz, seq_len = tokens.shape
    h_proj = model.project_h15(h15)  # [B, L, D]
    e_all = model.embed_tok(tokens)  # [B, L, D]

    # At row i (`0..L-2`): target h15[i] fuses with next token e_all[i+1] to predict position i+1 (`logits[i+1] -> tok[i+2]`)
    L_eff = seq_len - 1
    pos_eff = torch.arange(L_eff, device=tokens.device)

    u0 = model.fuse(torch.cat([rms_norm_unit(h_proj[:, :L_eff]), e_all[:, 1:]], dim=-1))
    z0, k0, v0 = model.block_qkv_and_out(u0, pos_eff)

    total_loss = torch.zeros((), dtype=torch.float32)
    step_hits = [0] * n_unroll
    step_tot = [0] * n_unroll

    # Step s=0: z0[:, i] predicts target at position i+1
    m0 = mask_asst[:, 1:]
    if m0.any():
        lg0 = model.head_logits(z0[m0])
        l0, h0, t0 = compute_step_loss(lg0, tgt_hot[:, 1:][m0], top8_hot[:, 1:][m0], top8_probs[:, 1:][m0])
        total_loss = total_loss + l0
        step_hits[0] += h0
        step_tot[0] += t0

    # Rollout s = 1 .. n_unroll-1
    # Alignment: at step s, vector index `j` (`0..L_eff-1-s`) corresponds to KV position `j + s`
    z_prev = z0
    spec_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
    for s in range(1, n_unroll):
        # Shift z_prev by 1 right (`z_prev[:, i-1]` fuses with `e_all[:, i+1]`, at KV position i = `j`)
        # Note: Keep length L_eff so positions stay directly aligned with base_k!
        z_shifted = torch.zeros_like(z_prev)
        z_shifted[:, 1:] = z_prev[:, :-1]
        u_s = model.fuse(torch.cat([rms_norm_unit(z_shifted), e_all[:, 1:]], dim=-1))
        z_s, ks, vs = model.block_qkv_and_out(
            u_s, pos_eff, base_k=k0, base_v=v0, diag_offset=s, spec_kv=spec_kv
        )
        spec_kv.append((ks, vs))

        # Target alignment: row i at step s (`>= s`, and `i+1` is valid assistant target)
        # Note: valid trajectory requires assistant target at ALL steps along [i-s+1 .. i+1]
        m_s = mask_asst[:, 1:].clone()
        m_s[:, :s] = False
        if m_s.any():
            # State alignment loss to keep z_s anchored to teacher hidden projection h_proj[:, 1:L_eff+1]
            # Wait: at row i, z_s approximates h_proj at position `i+1` (`h15[:, 1:]`! Target for `i+1`).
            h_tgt = rms_norm_unit(h_proj[:, 1:])[m_s].detach()
            z_cur_norm = rms_norm_unit(z_s[m_s])
            feat_loss = F.smooth_l1_loss(z_cur_norm, h_tgt)

            lg_s = model.head_logits(z_s[m_s])
            ls, hs, ts = compute_step_loss(lg_s, tgt_hot[:, 1:][m_s], top8_hot[:, 1:][m_s], top8_probs[:, 1:][m_s])
            # Decay higher unroll step weight gently (1.0, 0.85, 0.7, 0.55)
            w_s = max(0.4, 1.0 - 0.15 * s)
            total_loss = total_loss + w_s * (ls + 0.15 * feat_loss)
            step_hits[s] += hs
            step_tot[s] += ts
        z_prev = z_s

    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return {
        "loss": float(total_loss.item()),
        "step_hits": step_hits,
        "step_tot": step_tot,
    }


@torch.no_grad()
def evaluate_autoreg_val(
    model: TinyDraft1L,
    val_seqs: list[dict[str, Any]],
    hot_to_full: np.ndarray,
    full_to_hot: np.ndarray,
    n_unroll: int = 4,
    p_thresh: float = 0.0,
) -> dict[str, Any]:
    """Simulate true step-by-step greedy drafting (with OOV misses honestly counted!)."""
    model.eval()
    total_anchors = 0
    total_accepted = 0
    total_proposed = 0
    step_exact = [0] * n_unroll
    step_count = [0] * n_unroll
    oov_targets = 0

    for item in val_seqs:
        L = item["len"]
        p_len = item["p_len"]
        tokens = item["tokens"]
        ag = item["argmax"]
        h15 = torch.from_numpy(item["h15"].astype(np.float32)).unsqueeze(0)  # [1, L, 2048]
        tok_t = torch.from_numpy(tokens.astype(np.int64)).unsqueeze(0)  # [1, L]

        h_proj = model.project_h15(h15)  # [1, L, D]
        e_all = model.embed_tok(tok_t)  # [1, L, D]
        L_eff = L - 1
        if L_eff <= 2:
            continue
        pos_eff = torch.arange(L_eff)
        u0 = model.fuse(torch.cat([rms_norm_unit(h_proj[:, :L_eff]), e_all[:, 1:]], dim=-1))
        z0, k0, v0 = model.block_qkv_and_out(u0, pos_eff)

        # Anchor positions `anchor = p` in `[max(1, p_len - 1) .. L - 3]`
        # Wait: at anchor `p`: pending = tok[p+1] (target argmax[p]),
        # and drafts compare against actual next target greedy predictions ag[p+1], ag[p+2], ...
        # Here in prefill corpus, ground-truth continuation tokens are tokens[p+2 .. p+1+n_unroll]
        # while target argmax match at s=0 is ag[p+1] (only exact on on-policy/teacher greedy!).
        # For clean validation on prefill sequences: measure step-by-step teacher top-1 match (ag[p+1+s]) AND sequential tau!
        for p in range(max(0, p_len - 1), L_eff - n_unroll):
            total_anchors += 1
            if full_to_hot[ag[p + 1]] < 0:
                oov_targets += 1

            # Step 0 logits from z0[:, p]
            lg0 = model.head_logits(z0[:, p : p + 1])[0, 0]
            probs0 = F.softmax(lg0, dim=-1)
            p_max0, h_id0 = probs0.max(dim=-1)
            draft_tok = int(hot_to_full[int(h_id0.item())])

            # Sequential KV rollout for anchor `p` up to `n_unroll`
            k_hist = k0[:, :, : p + 1, :].clone()
            v_hist = v0[:, :, : p + 1, :].clone()
            z_cur = z0[:, p : p + 1, :]
            alive = True

            for s in range(n_unroll):
                if s == 0:
                    pred_prob = float(p_max0.item())
                    pred_full = draft_tok
                else:
                    e_prev = model.embed_tok(torch.tensor([[draft_tok]], dtype=torch.long))
                    u_s = model.fuse(torch.cat([rms_norm_unit(z_cur), e_prev], dim=-1))
                    xn = model.attn_norm(u_s)
                    bsz = 1
                    q = model.wq(xn).view(bsz, 1, model.n_heads, model.head_dim).transpose(1, 2)
                    ks = model.wk(xn).view(bsz, 1, model.n_kv, model.head_dim).transpose(1, 2)
                    vs = model.wv(xn).view(bsz, 1, model.n_kv, model.head_dim).transpose(1, 2)
                    pos_s = torch.tensor([p + s], dtype=torch.long)
                    q = apply_rope(q, model.rope_cos[pos_s], model.rope_sin[pos_s])
                    ks = apply_rope(ks, model.rope_cos[pos_s], model.rope_sin[pos_s])
                    k_hist = torch.cat([k_hist, ks], dim=2)
                    v_hist = torch.cat([v_hist, vs], dim=2)
                    gqa_rep = model.n_heads // model.n_kv
                    k_rep = k_hist.repeat_interleave(gqa_rep, dim=1)
                    v_rep = v_hist.repeat_interleave(gqa_rep, dim=1)
                    sc = torch.matmul(q, k_rep.transpose(-1, -2)) / math.sqrt(float(model.head_dim))
                    pr = F.softmax(sc, dim=-1)
                    ao = torch.matmul(pr, v_rep).transpose(1, 2).contiguous().view(1, 1, model.d_draft)
                    h_blk = u_s + model.wo(ao)
                    fn = model.ffn_norm(h_blk)
                    z_cur = h_blk + model.w_down(F.silu(model.w_gate(fn)) * model.w_up(fn))
                    lgs = model.head_logits(z_cur)[0, 0]
                    probs_s = F.softmax(lgs, dim=-1)
                    pmax_s, hid_s = probs_s.max(dim=-1)
                    pred_prob = float(pmax_s.item())
                    pred_full = int(hot_to_full[int(hid_s.item())])

                if pred_prob < p_thresh:
                    break
                total_proposed += 1
                draft_tok = pred_full
                target_tok = int(ag[p + 1 + s]) if (s == 0) else int(tokens[p + 1 + s])
                # Note: For true multi-step rollout on prefill text, comparing draft[0] to ag[p+1] measures target teacher agreement,
                # and draft[s] to tokens[p+1+s] (or ag[p+1+s] if trajectory stayed on-policy!).
                # Check strict exact match when true sequence matches ag:
                step_count[s] += 1
                if draft_tok == int(ag[p + 1 + s]):
                    step_exact[s] += 1
                    if alive:
                        total_accepted += 1
                else:
                    alive = False
                if not alive:
                    break

    mean_tau = 1.0 + (total_accepted / max(total_anchors, 1))
    alpha_step0 = step_exact[0] / max(step_count[0], 1)
    return {
        "anchors": total_anchors,
        "proposed": total_proposed,
        "accepted": total_accepted,
        "mean_tau": round(mean_tau, 4),
        "alpha_s0": round(alpha_step0, 4),
        "step_exact": [round(step_exact[i] / max(step_count[i], 1), 4) for i in range(n_unroll)],
        "oov_s0_frac": round(oov_targets / max(total_anchors, 1), 4),
    }


def quantize_linear_int8(w: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization (`W [R, K]`, K % 16 == 0)."""
    wf = w.detach().cpu().float()
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    q = torch.round(wf / scale).clamp(-127, 127).to(torch.int8).numpy()
    return q, scale.squeeze(-1).numpy().astype(np.float32)


def quantize_model_in_place(model: TinyDraft1L) -> None:
    """Fake-quantize Linear weights to exact int8 per-row to measure quantized val tau."""
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            q, sc = quantize_linear_int8(mod.weight)
            dq = torch.from_numpy(q.astype(np.float32) * sc[:, None])
            mod.weight.data.copy_(dq)
        elif isinstance(mod, nn.Embedding):
            q, sc = quantize_linear_int8(mod.weight)
            dq = torch.from_numpy(q.astype(np.float32) * sc[:, None])
            mod.weight.data.copy_(dq)


def export_tinydraft_bin(
    model: TinyDraft1L,
    hot_to_full: np.ndarray,
    out_path: Path,
) -> int:
    """Export compact binary checkpoint (`<= 15 MB`) with int8 rows + fp32 scales/norms."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Header magic 'LFTD' (0x4454464C), version=1, v_full, v_hot, d_target, d_draft, d_tok, n_heads, n_kv, d_ffn
    with open(out_path, "wb") as f:
        header = struct.pack(
            "<IIIIIIIIII",
            0x4454464C,
            1,
            model.v_full,
            model.v_hot,
            model.d_target,
            model.d_draft,
            model.d_tok,
            model.n_heads,
            model.n_kv,
            model.d_ffn,
        )
        f.write(header)
        f.write(hot_to_full.astype(np.int32).tobytes())

        # Embedding table [v_full, d_tok] int8 + scales [v_full] fp32
        eq, esc = quantize_linear_int8(model.tok_emb.weight)
        f.write(eq.tobytes())
        f.write(esc.tobytes())

        # Linear layers in fixed order
        linears = [
            model.tok_up,
            model.proj_h,
            model.fuse,
            model.wq,
            model.wk,
            model.wv,
            model.wo,
            model.w_gate,
            model.w_up,
            model.w_down,
            model.lm_head,
        ]
        for lin in linears:
            q, sc = quantize_linear_int8(lin.weight)
            f.write(q.tobytes())
            f.write(sc.tobytes())

        # RMSNorm weights [d_draft] fp32
        for norm in (model.attn_norm, model.ffn_norm, model.head_norm):
            f.write(norm.weight.detach().cpu().float().numpy().astype(np.float32).tobytes())

    return int(out_path.stat().st_size)


def init_from_lfm25_svd(
    model: TinyDraft1L,
    hot_to_full: np.ndarray,
    train_seqs: list[dict[str, Any]],
) -> None:
    """Warm-start proj_h, tok_emb, tok_up, and lm_head via H15-weighted logit SVD."""
    if not SNAP_SAFETENSORS.exists():
        print("Warning: snapshot safetensors not found; using random init.")
        return
    t0 = time.time()
    h_chunks = [torch.from_numpy(s["h15"].astype(np.float32)) for s in train_seqs[:300]]
    H = rms_norm_unit(torch.cat(h_chunks, dim=0))
    cov_h = (H.T @ H) / float(H.shape[0])
    ev_h, evec_h = torch.linalg.eigh(cov_h)
    idx_h = torch.argsort(ev_h, descending=True)

    with safe_open(str(SNAP_SAFETENSORS), framework="pt", device="cpu") as f:
        w_emb = f.get_tensor("model.embed_tokens.weight").float()
        w_norm = f.get_tensor("model.embedding_norm.weight").float()
    w_hot = w_emb[torch.from_numpy(hot_to_full).long()]
    w_hot_scaled = w_hot * w_norm.unsqueeze(0)

    # Logit-covariance optimal rank-d subspace: C_h^{1/2} (W_hot_scaled^T W_hot_scaled) C_h^{1/2}
    svals = ev_h.clamp(min=1e-6).sqrt()
    c_half = evec_h @ torch.diag(svals) @ evec_h.T
    S = c_half @ (w_hot_scaled.T @ w_hot_scaled) @ c_half
    ev_s, evec_s = torch.linalg.eigh(S)
    idx_s = torch.argsort(ev_s, descending=True)
    U_s = evec_s[:, idx_s[: model.d_draft]]  # [2048, d_draft]

    Q, _ = torch.linalg.qr(c_half @ U_s)  # [2048, d_draft], orthonormal
    V_64 = evec_h[:, idx_h[: model.d_tok]]  # [2048, d_tok], orthonormal

    # Empirically match RMSNorm rescale factor so initial logits keep natural std ~1.7
    proj_sample = H[:1024] @ Q
    rms_ratio = float(proj_sample.pow(2).mean().sqrt().item())

    with torch.no_grad():
        model.proj_h.weight.copy_(Q.T)
        model.lm_head.weight.copy_((w_hot_scaled @ Q) * rms_ratio)
        model.tok_emb.weight.copy_(w_emb @ V_64)
        model.tok_up.weight.copy_(Q.T @ V_64)

        nn.init.normal_(model.wo.weight, std=0.01)
        nn.init.normal_(model.w_down.weight, std=0.01)
        nn.init.normal_(model.fuse.weight, std=0.02)
        eye_d = torch.eye(model.d_draft)
        model.fuse.weight[:, : model.d_draft].copy_(0.75 * eye_d)
        model.fuse.weight[:, model.d_draft :].copy_(0.25 * eye_d)

    print(f"SVD warm-start initialized in {time.time() - t0:.2f}s (rms_ratio={rms_ratio:.3f})", flush=True)


def run_epoch(
    model: TinyDraft1L,
    train_seqs: list[dict[str, Any]],
    full_to_hot: np.ndarray,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rng: np.random.Generator,
    batch_size: int,
    n_unroll: int,
) -> tuple[float, list[float]]:
    order = np.argsort([s["len"] + int(rng.integers(-16, 17)) for s in train_seqs])
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)

    ep_loss = 0.0
    ep_hits = [0] * n_unroll
    ep_tot = [0] * n_unroll

    for b_idx in batches:
        b_items = [train_seqs[int(i)] for i in b_idx]
        b_max = max(s["len"] for s in b_items)
        bt = build_batch_tensors(b_items, full_to_hot, b_max)
        st = train_step(model, bt, optimizer, n_unroll=n_unroll)
        scheduler.step()
        ep_loss += st["loss"]
        for s in range(n_unroll):
            ep_hits[s] += st["step_hits"][s]
            ep_tot[s] += st["step_tot"][s]

    tr_acc = [round(ep_hits[s] / max(ep_tot[s], 1), 4) for s in range(n_unroll)]
    return ep_loss / max(len(batches), 1), tr_acc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-epochs", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--d-draft", type=int, default=384)
    parser.add_argument("--d-ffn", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--vocab-path", default=str(CACHE_DIR / "vocab_hot_16384.bin"))
    parser.add_argument("--warm-ckpt", default="")
    parser.add_argument("--onpolicy-oversample", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)

    hot_to_full = np.fromfile(args.vocab_path, dtype=np.int32)
    assert len(hot_to_full) == 16384
    full_to_hot = np.full(V_FULL, -1, dtype=np.int32)
    full_to_hot[hot_to_full] = np.arange(len(hot_to_full), dtype=np.int32)

    print("Loading extracted QAD-Q4_0_emb4 hidden-state datasets...", flush=True)
    train_seqs = load_feats_bin(CACHE_DIR / "feats_train.bin")
    val_seqs = load_feats_bin(CACHE_DIR / "feats_val.bin")
    if args.onpolicy_oversample > 1 and len(train_seqs) > 505:
        onp_slice = train_seqs[505:]
        train_seqs = train_seqs + onp_slice * (args.onpolicy_oversample - 1)
    print(f"Loaded {len(train_seqs)} train seqs (onp_os={args.onpolicy_oversample}), {len(val_seqs)} val seqs", flush=True)

    model = TinyDraft1L(d_draft=args.d_draft, d_ffn=args.d_ffn)
    if args.warm_ckpt:
        model.load_state_dict(torch.load(args.warm_ckpt, map_location="cpu", weights_only=True))
        print(f"Loaded warm-transfer checkpoint: {args.warm_ckpt}", flush=True)
    else:
        init_from_lfm25_svd(model, hot_to_full, train_seqs)

    slow_params = list(model.tok_emb.parameters()) + list(model.lm_head.parameters())
    slow_ids = {id(p) for p in slow_params}
    fast_params = [p for p in model.parameters() if id(p) not in slow_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": fast_params, "lr": args.lr, "weight_decay": 1e-2},
            {"params": slow_params, "lr": args.lr * 0.25, "weight_decay": 3e-2},
        ]
    )
    batches_per_ep = (len(train_seqs) + args.batch_size - 1) // args.batch_size
    total_steps = (args.stage1_epochs + args.epochs) * batches_per_ep
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=1e-4)

    rng = np.random.default_rng(2026)
    best_tau = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    schedule = [(1, args.stage1_epochs, "stage1"), (4, args.epochs, "stage2")]
    ep_global = 0
    for n_unroll, n_eps, tag in schedule:
        for _ in range(n_eps):
            ep_global += 1
            t0 = time.time()
            avg_loss, tr_acc = run_epoch(model, train_seqs, full_to_hot, optimizer, scheduler, rng, args.batch_size, n_unroll)
            val_metrics = evaluate_autoreg_val(model, val_seqs[:36], hot_to_full, full_to_hot, n_unroll=4)
            dt = time.time() - t0
            rec = {
                "epoch": ep_global,
                "stage": tag,
                "n_unroll": n_unroll,
                "sec": round(dt, 1),
                "loss": round(avg_loss, 4),
                "train_step_acc": tr_acc,
                "val": val_metrics,
            }
            history.append(rec)
            print(
                f"[{tag}] Ep {ep_global}/{args.stage1_epochs + args.epochs} ({dt:.1f}s) loss={rec['loss']:.4f} "
                f"tr_acc={tr_acc} val_tau={val_metrics['mean_tau']:.3f} "
                f"val_s0={val_metrics['alpha_s0']:.3f} steps={val_metrics['step_exact']}",
                flush=True,
            )
            if val_metrics["mean_tau"] > best_tau:
                best_tau = val_metrics["mean_tau"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    fp32_full_val = evaluate_autoreg_val(model, val_seqs, hot_to_full, full_to_hot, n_unroll=4)
    # Threshold sweep on full FP32 val before quantizing
    thresh_sweep = {}
    for pth in (0.0, 0.20, 0.30, 0.40):
        thresh_sweep[str(pth)] = evaluate_autoreg_val(model, val_seqs, hot_to_full, full_to_hot, n_unroll=4, p_thresh=pth)

    # Quantize to int8 and verify quantized val metrics
    quantize_model_in_place(model)
    int8_full_val = evaluate_autoreg_val(model, val_seqs, hot_to_full, full_to_hot, n_unroll=4)

    out_bin = MODELS_DIR / "tinydraft_1l_d384_v16384.bin"
    size_bytes = export_tinydraft_bin(model, hot_to_full, out_bin)

    summary = {
        "model_path": str(out_bin),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "fp32_val": fp32_full_val,
        "int8_val": int8_full_val,
        "thresh_sweep_fp32": thresh_sweep,
        "epochs": history,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "tinydraft_1l_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
