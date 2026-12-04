"""Text-recognition metrics: CER, WER, token Precision / Recall / F1.

* CER = char_edit_distance(ref, hyp) / len(ref)
* WER = word_edit_distance(ref, hyp) / n_ref_words
* P/R/F1 use a bag-of-tokens (multiset) match, so they ignore order. This matters
  because multi-column pages can be read in a different order than the GT.

Corpus scores are reported two ways:
  * micro: total edits / total reference length (long pages weigh more)
  * macro: mean of the per-page scores
"""
from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence

from rapidfuzz.distance import Levenshtein

_WS_RE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans({c: " " for c in string.punctuation})


# ------------------------------------------------------------------ normalisation
def normalize_text(
    text: Optional[str],
    nfkc: bool = True,
    lowercase: bool = False,
    remove_punctuation: bool = False,
    collapse_whitespace: bool = True,
) -> str:
    if not text:
        return ""
    if nfkc:
        text = unicodedata.normalize("NFKC", text)
    if lowercase:
        text = text.lower()
    if remove_punctuation:
        text = text.translate(_PUNCT_TABLE)
    if collapse_whitespace:
        text = _WS_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    return text.split()


# ----------------------------------------------------------------- edit distances
def char_edit_distance(ref: str, hyp: str) -> int:
    return Levenshtein.distance(ref, hyp)


def word_edit_distance(ref_words: Sequence[str], hyp_words: Sequence[str]) -> int:
    # rapidfuzz works on any sequence of hashable items
    return Levenshtein.distance(list(ref_words), list(hyp_words))


def _safe_div(a: float, b: float, empty_value: float = 0.0) -> float:
    return a / b if b else empty_value


def cer(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    return char_edit_distance(ref, hyp) / len(ref)


def wer(ref: str, hyp: str) -> float:
    r, h = tokenize(ref), tokenize(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return word_edit_distance(r, h) / len(r)


def token_prf(ref_tokens: Sequence[str], hyp_tokens: Sequence[str]) -> Dict[str, float]:
    """Multiset token matching: TP = |Counter(ref) & Counter(hyp)|."""
    tp = sum((Counter(ref_tokens) & Counter(hyp_tokens)).values())
    n_ref, n_hyp = len(ref_tokens), len(hyp_tokens)
    p = _safe_div(tp, n_hyp, empty_value=1.0 if n_ref == 0 else 0.0)
    r = _safe_div(tp, n_ref, empty_value=1.0)
    f1 = _safe_div(2 * p * r, p + r)
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "n_ref_tokens": n_ref, "n_hyp_tokens": n_hyp}


def occluded_token_recall(
    gt_tokens: Sequence[str], visible_tokens: Sequence[str], hyp_tokens: Sequence[str]
) -> Optional[Dict[str, float]]:
    """Approximate recall on *occluded* tokens.

    occluded = Counter(gt) - Counter(visible), where ``visible`` comes from the OPRB
    ``annots/`` file (tokens still readable after occlusion). Visible tokens use up
    matching predictions first; whatever is left is matched against the occluded tokens.
    """
    occluded = Counter(gt_tokens) - Counter(visible_tokens)
    n_occ = sum(occluded.values())
    if n_occ == 0:
        return None
    remaining = Counter(hyp_tokens) - Counter(visible_tokens)
    hit = sum((occluded & remaining).values())
    return {"occ_recall": hit / n_occ, "occ_hit": hit, "n_occ_tokens": n_occ}


def visible_and_occluded_recall(
    gt_tokens: Sequence[str], visible_tokens: Sequence[str], hyp_tokens: Sequence[str]
) -> Dict[str, Optional[float]]:
    """Compute within-page visible-token recall and occluded-token recall together."""
    vis_c = Counter(visible_tokens)
    hyp_c = Counter(hyp_tokens)
    n_vis = sum(vis_c.values())
    vis_hit = sum((vis_c & hyp_c).values())
    out: Dict[str, Optional[float]] = {
        "vis_hit": vis_hit,
        "n_vis_tokens": n_vis,
        "vis_recall": _safe_div(vis_hit, n_vis, empty_value=1.0) if n_vis else None,
        "occ_hit": 0,
        "n_occ_tokens": 0,
        "occ_recall": None,
    }
    occ = occluded_token_recall(gt_tokens, visible_tokens, hyp_tokens)
    if occ is not None:
        out.update(occ)
    return out


def has_repetition_loop(tokens: Sequence[str], n: int = 5, min_repeats: int = 5) -> bool:
    """Detect degenerate autoregressive loops (any n-gram repeated >= min_repeats times)."""
    if len(tokens) < n * min_repeats:
        return False
    counts: Counter = Counter()
    for i in range(len(tokens) - n + 1):
        ng = tuple(tokens[i : i + n])
        counts[ng] += 1
        if counts[ng] >= min_repeats:
            return True
    return False


# ---------------------------------------------------------------- per-sample / corpus
def compute_sample_metrics(ref: str, hyp: str, norm_cfg: Optional[Dict] = None) -> Dict[str, float]:
    norm_cfg = norm_cfg or {}
    ref_n = normalize_text(ref, **norm_cfg)
    hyp_n = normalize_text(hyp, **norm_cfg)
    ref_w, hyp_w = tokenize(ref_n), tokenize(hyp_n)

    c_edits = char_edit_distance(ref_n, hyp_n)
    w_edits = word_edit_distance(ref_w, hyp_w)
    out = {
        "cer": _safe_div(c_edits, len(ref_n), empty_value=float(bool(hyp_n))),
        "wer": _safe_div(w_edits, len(ref_w), empty_value=float(bool(hyp_w))),
        "char_edits": c_edits,
        "n_ref_chars": len(ref_n),
        "n_hyp_chars": len(hyp_n),
        "word_edits": w_edits,
        "n_ref_words": len(ref_w),
        "repetition_loop": int(has_repetition_loop(hyp_w)),
    }
    out.update(token_prf(ref_w, hyp_w))
    return out


def _is_error_row(r: Dict) -> bool:
    err = r.get("error")
    if err is None:
        return False
    if isinstance(err, float):
        return False  # pandas NaN
    return bool(str(err).strip())


def aggregate_metrics(rows: Iterable[Dict]) -> Dict[str, float]:
    """Aggregate per-sample metric dicts into micro and macro corpus scores.

    Runtime-errored rows (``error`` set) are counted in ``n_errors`` and excluded
    from accuracy means rather than silently scored as blank predictions.
    """
    all_rows = list(rows)
    n_total = len(all_rows)
    if n_total == 0:
        return {"n_samples": 0}

    ok_rows = [r for r in all_rows if not _is_error_row(r)]
    n_errors = n_total - len(ok_rows)
    if not ok_rows:
        return {"n_samples": 0, "n_total": n_total, "n_errors": n_errors}

    def s(k):
        return sum(r.get(k, 0) or 0 for r in ok_rows if r.get(k) == r.get(k))

    def mean(k):
        vals = [r[k] for r in ok_rows if r.get(k) is not None and r.get(k) == r.get(k)]
        return sum(vals) / len(vals) if vals else None

    tp, n_hyp, n_ref = s("tp"), s("n_hyp_tokens"), s("n_ref_tokens")
    p_micro = _safe_div(tp, n_hyp)
    r_micro = _safe_div(tp, n_ref)
    out: Dict[str, float] = {
        "n_samples": len(ok_rows),
        "n_errors": n_errors,
        # micro (corpus-level)
        "cer": _safe_div(s("char_edits"), s("n_ref_chars")),
        "wer": _safe_div(s("word_edits"), s("n_ref_words")),
        "precision": p_micro,
        "recall": r_micro,
        "f1": _safe_div(2 * p_micro * r_micro, p_micro + r_micro),
        # macro (page-level average)
        "cer_macro": mean("cer"),
        "wer_macro": mean("wer"),
        "precision_macro": mean("precision"),
        "recall_macro": mean("recall"),
        "f1_macro": mean("f1"),
        "cer_gt1_rate": sum(1 for r in ok_rows if (r.get("cer") or 0) > 1.0) / len(ok_rows),
    }
    if any("time_s" in r for r in ok_rows):
        times = sorted(
            r["time_s"] for r in ok_rows
            if r.get("time_s") is not None and r.get("time_s") == r.get("time_s")
        )
        if times:
            out["time_mean_s"] = sum(times) / len(times)
            out["time_median_s"] = times[len(times) // 2]
            out["throughput_img_per_s"] = _safe_div(len(times), sum(times))
    n_vis = s("n_vis_tokens")
    if n_vis:
        out["vis_recall"] = _safe_div(s("vis_hit"), n_vis)
    n_occ = s("n_occ_tokens")
    if n_occ:
        out["occ_recall"] = _safe_div(s("occ_hit"), n_occ)
        if "vis_recall" in out:
            out["robustness_gap"] = out["vis_recall"] - out["occ_recall"]
    if any(r.get("truncated") is not None and r.get("truncated") == r.get("truncated") for r in ok_rows):
        vals = [int(bool(r["truncated"])) for r in ok_rows
                if r.get("truncated") is not None and r.get("truncated") == r.get("truncated")]
        if vals:
            out["truncation_rate"] = sum(vals) / len(vals)
    if any("repetition_loop" in r for r in ok_rows):
        out["repetition_rate"] = sum(int(bool(r.get("repetition_loop"))) for r in ok_rows) / len(ok_rows)
    return out


def bootstrap_ci(
    rows: Sequence[Dict],
    metrics: Sequence[str] = ("cer", "wer", "f1", "occ_recall", "vis_recall"),
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, List[float]]:
    """Page-level percentile bootstrap 95% confidence intervals for micro corpus metrics."""
    import numpy as np

    ok = [r for r in rows if not _is_error_row(r)]
    n = len(ok)
    if n < 2:
        return {}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    def arr(k):
        return np.array([float(r.get(k) or 0.0) if r.get(k) == r.get(k) else 0.0 for r in ok], dtype=float)

    c_ed, c_ref = arr("char_edits"), arr("n_ref_chars")
    w_ed, w_ref = arr("word_edits"), arr("n_ref_words")
    tp, n_hyp, n_ref = arr("tp"), arr("n_hyp_tokens"), arr("n_ref_tokens")
    occ_h, occ_n = arr("occ_hit"), arr("n_occ_tokens")
    vis_h, vis_n = arr("vis_hit"), arr("n_vis_tokens")

    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    cis: Dict[str, List[float]] = {}
    for m in metrics:
        if m == "cer" and c_ref.sum() > 0:
            vals = c_ed[idx].sum(axis=1) / np.maximum(c_ref[idx].sum(axis=1), 1.0)
        elif m == "wer" and w_ref.sum() > 0:
            vals = w_ed[idx].sum(axis=1) / np.maximum(w_ref[idx].sum(axis=1), 1.0)
        elif m == "f1" and (n_hyp.sum() > 0 or n_ref.sum() > 0):
            tp_b = tp[idx].sum(axis=1)
            p_b = tp_b / np.maximum(n_hyp[idx].sum(axis=1), 1.0)
            r_b = tp_b / np.maximum(n_ref[idx].sum(axis=1), 1.0)
            vals = np.where((p_b + r_b) > 0, 2 * p_b * r_b / np.maximum(p_b + r_b, 1e-12), 0.0)
        elif m == "occ_recall" and occ_n.sum() > 0:
            denom = occ_n[idx].sum(axis=1)
            valid = denom > 0
            if not valid.any():
                continue
            vals = occ_h[idx].sum(axis=1)[valid] / denom[valid]
        elif m == "vis_recall" and vis_n.sum() > 0:
            denom = vis_n[idx].sum(axis=1)
            valid = denom > 0
            if not valid.any():
                continue
            vals = vis_h[idx].sum(axis=1)[valid] / denom[valid]
        else:
            continue
        cis[m] = [float(np.percentile(vals, lo_q)), float(np.percentile(vals, hi_q))]
    return cis
