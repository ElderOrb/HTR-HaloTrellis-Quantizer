"""HTR v0.2.1 single-layer BF16-swap delta-KL sensitivity screener.

Implements Q-Strata / NatScale / MoPEQ-style data-driven layer ranking: instead of
guessing K3->K4 promotion layers from local rel_proxy alone, scores each MoE layer by
true end-to-end KL divergence and NLL delta against the BF16 reference model per GiB
of added weight budget.
"""
from __future__ import annotations

import json
from typing import Any

import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_token_kl_metrics(ref_logits: torch.Tensor, cand_logits: torch.Tensor,
                             targets: torch.Tensor | None = None,
                             mask: torch.Tensor | None = None,
                             chunk_tokens: int = 1024) -> dict[str, float]:
    """Compute exact FP32 KL(P_ref || P_cand), top-1 match, and optional delta-NLL.

    Streams over the token dimension in chunks of `chunk_tokens` so large vocabularies
    (e.g., ERNIE-5.5 V=201,216 or OLMoE V=50,304) never OOM during FP32 softmax/KL.
    """
    r = ref_logits.reshape(-1, ref_logits.shape[-1])
    c = cand_logits.reshape(-1, cand_logits.shape[-1])
    t_flat = targets.reshape(-1) if targets is not None else None
    if mask is not None:
        m = mask.reshape(-1).bool()
        idx = torch.nonzero(m, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            out = {"n_tokens": 0, "kl_mean": 0.0, "kl_p95": 0.0, "top1": 0.0}
            if targets is not None:
                out.update({"ref_nll": 0.0, "cand_nll": 0.0, "delta_nll": 0.0})
            return out
        r = r.index_select(0, idx)
        c = c.index_select(0, idx)
        if t_flat is not None:
            t_flat = t_flat.index_select(0, idx)

    n_tok = int(r.shape[0])
    if n_tok == 0:
        out = {"n_tokens": 0, "kl_mean": 0.0, "kl_p95": 0.0, "top1": 0.0}
        if targets is not None:
            out.update({"ref_nll": 0.0, "cand_nll": 0.0, "delta_nll": 0.0})
        return out

    step = max(1, int(chunk_tokens))
    kl_parts = []
    top1_hits = 0
    ref_nll_sum = 0.0
    cand_nll_sum = 0.0
    for lo in range(0, n_tok, step):
        hi = min(lo + step, n_tok)
        rc = r[lo:hi].float()
        cc = c[lo:hi].float()
        log_p = F.log_softmax(rc, dim=-1)
        log_q = F.log_softmax(cc, dim=-1)
        kl_c = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
        kl_parts.append(kl_c)
        top1_hits += int((rc.argmax(dim=-1) == cc.argmax(dim=-1)).sum().item())
        if t_flat is not None:
            tc = t_flat[lo:hi].long()
            ref_nll_sum += float(F.nll_loss(log_p, tc, reduction="sum").item())
            cand_nll_sum += float(F.nll_loss(log_q, tc, reduction="sum").item())
        del rc, cc, log_p, log_q

    kl_tok = torch.cat(kl_parts, dim=0)
    out = {
        "n_tokens": n_tok,
        "kl_mean": float(kl_tok.mean().item()),
        "kl_p95": float(torch.quantile(kl_tok, 0.95).item()),
        "top1": float(top1_hits / n_tok),
    }
    if t_flat is not None:
        ref_nll = ref_nll_sum / n_tok
        cand_nll = cand_nll_sum / n_tok
        out["ref_nll"] = ref_nll
        out["cand_nll"] = cand_nll
        out["delta_nll"] = cand_nll - ref_nll
    return out


def rank_layers_for_promotion(layer_records: list[dict[str, Any]],
                              max_extra_gib: float = 1.50,
                              metric: str = "kl_mean") -> dict[str, Any]:
    """Rank layers by metric-reduction per GiB and select greedy budget-respecting top-K."""
    scored = []
    for rec in layer_records:
        cost = float(rec.get("extra_gib", 0.75))
        if cost <= 0:
            raise ValueError(f"extra_gib must be > 0, got {cost}")
        val = float(rec[metric])
        scored.append({
            **rec,
            "extra_gib": cost,
            "score_per_gib": val / cost,
        })
    scored.sort(key=lambda x: (-x["score_per_gib"], -float(x[metric]), int(x["layer"])))
    selected = []
    used_gib = 0.0
    for item in scored:
        if used_gib + item["extra_gib"] <= max_extra_gib + 1e-9:
            selected.append(item)
            used_gib += item["extra_gib"]
    return {
        "metric": metric,
        "max_extra_gib": float(max_extra_gib),
        "used_extra_gib": round(used_gib, 4),
        "selected_layers": [int(x["layer"]) for x in selected],
        "ranked": scored,
    }


def save_screen_report(path: str, report: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
