"""Formal roofline & speedup proofs parameterized by Vivo Y27 (Helio G85) telemetry.

Computes exact wall-clock decode throughput TPS(K) and break-even thresholds
from measured constants:
  - Baseline dense model bytes M_full = 693.37 MB (QAD-Q4_0)
  - Observed sustained DRAM bandwidth B_eff = 8.05 GB/s (11.61 tok/s dense)
  - Observed small-batch verification curve (inside 1 MB L3 for B <= 8):
      T_verify(B) = T_0 + c_tok * (B - 1), T_0 = 86.1..95.5 ms, c_tok = 10.8..12.0 ms
  - Component breakdown from GGUF tensor map:
      FFN = 453.12 MB (65.35%), LM-head = 110.10 MB (15.88%),
      ShortConv = 94.62 MB (13.65%), Attention = 35.53 MB (5.12%)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HelioG85Hardware:
    """Measured Vivo Y27 hardware parameters."""

    bw_gb_s: float = 8.05          # 693.37 MB * 11.61 tok/s
    t0_ms: float = 86.1            # dense batch-1 latency (1000 / 11.61)
    c_tok_l3_ms: float = 11.5      # marginal compute slope per extra token for K+1 <= 8
    c_tok_spill_ms: float = 18.5   # marginal compute slope when batch > 8 spills 1 MB L3
    m_full_mb: float = 693.37
    m_ffn_mb: float = 453.12
    m_lmhead_mb: float = 110.10
    m_conv_mb: float = 94.62
    m_attn_mb: float = 35.53


def expected_tau(alpha: float, k: int) -> float:
    """Expected accepted tokens + 1 bonus token under i.i.d. acceptance alpha."""
    if alpha >= 0.9999:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def verify_time_ms(hw: HelioG85Hardware, k: int, verify_bytes_mb: float) -> float:
    """Batched verification latency for K+1 tokens with verify_bytes_mb DRAM read."""
    batch = k + 1
    mem_ms = (verify_bytes_mb / hw.bw_gb_s)
    if batch <= 8:
        comp_ms = max(batch - 1, 0) * hw.c_tok_l3_ms
    else:
        comp_ms = 7 * hw.c_tok_l3_ms + (batch - 8) * hw.c_tok_spill_ms
    return mem_ms + comp_ms


def draft_time_ms(hw: HelioG85Hardware, draft_bytes_mb: float, compute_ms_per_draft: float = 4.0) -> float:
    """Single draft step latency reading draft_bytes_mb from DRAM."""
    return (draft_bytes_mb / hw.bw_gb_s) + compute_ms_per_draft


def tps_speculative(
    hw: HelioG85Hardware,
    alpha: float,
    k: int,
    draft_bytes_mb: float,
    verify_bytes_mb: float = 693.37,
    draft_compute_ms: float = 3.0,
) -> float:
    """Compute theoretical speculative decode throughput (tok/s)."""
    tau = expected_tau(alpha, k)
    t_draft = draft_time_ms(hw, draft_bytes_mb, draft_compute_ms) if draft_bytes_mb > 0 else 0.5
    t_ver = verify_time_ms(hw, k, verify_bytes_mb)
    total_ms = k * t_draft + t_ver
    return 1000.0 * tau / total_ms


def main() -> None:
    hw = HelioG85Hardware()
    baseline = 1000.0 / hw.t0_ms
    print(f"Baseline Dense Decode: {baseline:.2f} tok/s (T_0 = {hw.t0_ms:.1f} ms)")
    print("\n=== Roofline Sensitivity Sweep (K=4, L3-resident verify batch=5) ===")
    scenarios = [
        ("External 350M draft (~220MB)", 220.0, 4.0),
        ("BitPlane 2b full + HotVocab (~310MB)", 310.0, 4.0),
        ("BitPlane 2b + Skip-5 FFN + HotVocab (~200MB)", 200.0, 3.0),
        ("BitPlane 1.5b + Skip-5 FFN + HotVocab (~140MB)", 140.0, 2.5),
        ("Extreme 1b-RHT + Early-Exit-8 + HotVocab (~95MB)", 95.0, 2.0),
        ("Zero-Compute N-gram/Suffix Lookup (~0MB)", 0.0, 0.2),
    ]
    for label, d_mb, d_comp in scenarios:
        line = f"{label:52s} |"
        for alpha in (0.60, 0.70, 0.80, 0.90):
            tps = tps_speculative(hw, alpha, k=4, draft_bytes_mb=d_mb, draft_compute_ms=d_comp)
            line += f" a={alpha:.2f}: {tps:5.1f} ({tps/baseline:4.2f}x) |"
        print(line)


if __name__ == "__main__":
    main()
