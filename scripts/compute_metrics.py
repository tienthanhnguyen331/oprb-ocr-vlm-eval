"""Score saved predictions against the OPRB ground truth.

For every model in outputs/predictions/<model>/predictions.jsonl writes:
  outputs/metrics/<model>/per_sample.csv   one row per image
  outputs/metrics/<model>/summary.json     overall / per-subset / per-occlusion-type scores

  python scripts/compute_metrics.py                 # all models with predictions
  python scripts/compute_metrics.py --model got-ocr2
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import OPRBDataset  # noqa: E402
from src.metrics import (aggregate_metrics, bootstrap_ci, compute_sample_metrics,  # noqa: E402
                         normalize_text, tokenize, visible_and_occluded_recall)
from src.utils import load_config, load_json, resolve_path, save_json, setup_logging  # noqa: E402

logger = logging.getLogger("compute_metrics")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", default=None, help="Default: every model found")
    p.add_argument("--config", default=None)
    p.add_argument("--data_root", default=None)
    p.add_argument("--output_root", default=None)
    p.add_argument("--manifest", default=None, help="Optional manifest CSV to restrict scored IDs (e.g. tier1.csv)")
    p.add_argument("--n_boot", type=int, default=1000, help="Bootstrap resamples for 95% CI (0 to disable)")
    return p.parse_args()


def load_predictions(path: Path) -> dict:
    preds = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            # keep the latest successful record per sample
            if rec["sample_id"] not in preds or not rec.get("error"):
                preds[rec["sample_id"]] = rec
    return preds


def load_standardized_latency(lat_dir: Path) -> dict:
    pred_file = lat_dir / "predictions.jsonl"
    if not pred_file.exists():
        return {}
    preds = load_predictions(pred_file)
    times = sorted(
        r["time_s"] for r in preds.values()
        if not r.get("error") and r.get("time_s") is not None
    )
    meta_path = lat_dir / "meta.json"
    meta = load_json(meta_path) if meta_path.exists() else {}
    out = {
        "n_pages": len(times),
        "time_mean_s": sum(times) / len(times) if times else None,
        "time_median_s": times[len(times) // 2] if times else None,
        "peak_gpu_memory_mb": meta.get("peak_gpu_memory_mb"),
        "num_parameters": meta.get("num_parameters"),
        "hardware": meta.get("hardware", {}),
    }
    return out


def score_model(
    name: str,
    pred_dir: Path,
    dataset: OPRBDataset,
    norm_cfg: dict,
    gt_cache: dict,
    out_dir: Path,
    allowed_ids: set[str] | None = None,
    latency_dir: Path | None = None,
    n_boot: int = 1000,
) -> dict:
    preds = load_predictions(pred_dir / "predictions.jsonl")
    samples = dataset.by_id()
    rows = []
    for sid, rec in tqdm(preds.items(), desc=f"score {name}", unit="img"):
        if allowed_ids is not None and sid not in allowed_ids:
            continue
        s = samples.get(sid)
        if s is None or s.gt_path is None:
            continue
        if sid not in gt_cache:
            gt_cache[sid] = (dataset.load_gt_text(s), dataset.load_annots_tokens(s))
        ref, visible = gt_cache[sid]
        hyp = rec.get("prediction") or ""
        row = {
            "sample_id": sid,
            "subset": s.subset,
            "occlusion_type": s.occlusion_type,
            "occlusion_density": s.occlusion_density,
            "time_s": rec.get("time_s"),
            "n_gen_tokens": rec.get("n_gen_tokens"),
            "truncated": rec.get("truncated"),
            "error": rec.get("error"),
        }
        row.update(compute_sample_metrics(ref, hyp, norm_cfg))
        if visible is not None:
            vo = visible_and_occluded_recall(
                tokenize(normalize_text(ref, **norm_cfg)),
                tokenize(normalize_text(" ".join(visible), **norm_cfg)),
                tokenize(normalize_text(hyp, **norm_cfg)),
            )
            row.update(vo)
        rows.append(row)

    if not rows:
        logger.warning("[%s] no samples matched the ground truth", name)
        return {}
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_sample.csv", index=False)

    records = df.to_dict("records")
    meta_path = pred_dir / "meta.json"
    std_lat = load_standardized_latency(latency_dir) if latency_dir else {}
    summary = {
        "model": name,
        "meta": load_json(meta_path) if meta_path.exists() else {},
        "standardized_latency": std_lat,
        "normalization": norm_cfg,
        "overall": aggregate_metrics(records),
        "overall_ci95": bootstrap_ci(records, n_boot=n_boot) if n_boot > 0 else {},
        "by_subset": {k: aggregate_metrics(g.to_dict("records")) for k, g in df.groupby("subset")},
        "by_occlusion_type": {
            k: aggregate_metrics(g.to_dict("records"))
            for k, g in df.groupby("occlusion_type")
        },
        "by_subset_type": {
            f"{sub}|{typ}": aggregate_metrics(g.to_dict("records"))
            for (sub, typ), g in df.groupby(["subset", "occlusion_type"])
        },
        "by_density": {
            k: aggregate_metrics(g.to_dict("records"))
            for k, g in df[df["occlusion_density"] != "none"].groupby("occlusion_density")
        },
        "by_subset_type_density": {
            f"{sub}|{typ}|{den}": aggregate_metrics(g.to_dict("records"))
            for (sub, typ, den), g in df.groupby(["subset", "occlusion_type", "occlusion_density"])
        },
    }
    save_json(summary, out_dir / "summary.json")
    o = summary["overall"]
    logger.info(
        "[%s] n=%d err=%d CER=%.4f WER=%.4f F1=%.4f OccR=%s VisR=%s",
        name, o["n_samples"], o.get("n_errors", 0), o["cer"], o["wer"], o["f1"],
        f"{o['occ_recall']:.4f}" if "occ_recall" in o else "n/a",
        f"{o['vis_recall']:.4f}" if "vis_recall" in o else "n/a",
    )
    return summary


def main():
    setup_logging()
    args = parse_args()
    cfg = load_config(args.config)
    out_root = resolve_path(args.output_root or cfg["output"]["root"])
    pred_root = out_root / "predictions"
    lat_root = out_root / "latency"
    names = args.model or sorted(p.name for p in pred_root.iterdir()
                                 if (p / "predictions.jsonl").exists())
    if not names:
        raise SystemExit(f"No predictions found in {pred_root}")

    allowed_ids = None
    if args.manifest:
        import csv
        mpath = resolve_path(args.manifest)
        with open(mpath, "r", encoding="utf-8-sig", newline="") as f:
            allowed_ids = {row["sample_id"].strip() for row in csv.DictReader(f)}
        logger.info("Restricting scoring to %d IDs from %s", len(allowed_ids), mpath)

    dataset = OPRBDataset.from_config(cfg["data"], root_override=args.data_root)  # full test set
    gt_cache: dict = {}
    for name in names:
        score_model(
            name,
            pred_root / name,
            dataset,
            cfg.get("normalization", {}),
            gt_cache,
            out_root / "metrics" / name,
            allowed_ids=allowed_ids,
            latency_dir=(lat_root / name) if (lat_root / name).exists() else None,
            n_boot=args.n_boot,
        )


if __name__ == "__main__":
    main()
