"""Merge sharded prediction files into a single deduplicated predictions.jsonl per model.

Usage:
  python scripts/merge_shards.py [--model got-ocr2] [--manifest outputs/manifests/tier1.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import load_config, load_json, resolve_path, save_json, setup_logging  # noqa: E402


def load_manifest_ids(manifest: Path | None) -> set[str] | None:
    if manifest is None:
        return None
    with open(manifest, "r", encoding="utf-8-sig", newline="") as f:
        return {row["sample_id"].strip() for row in csv.DictReader(f)}


def merge_model_dir(model_dir: Path, expected_ids: set[str] | None = None) -> dict:
    shard_files = sorted(model_dir.glob("predictions.shard*of*.jsonl"))
    base_file = model_dir / "predictions.jsonl"
    sources = list(shard_files)
    if base_file.exists():
        sources.insert(0, base_file)
    if not sources:
        return {"model": model_dir.name, "merged": 0, "errors": 0, "missing": 0}

    records: dict[str, dict] = {}
    for src in sources:
        with open(src, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = rec.get("sample_id")
                if not sid:
                    continue
                prev = records.get(sid)
                # Prefer non-error over error, and newer non-error over older
                if prev is None or prev.get("error") or not rec.get("error"):
                    records[sid] = rec

    out_tmp = model_dir / ".predictions.merged.tmp"
    with open(out_tmp, "w", encoding="utf-8") as f:
        for sid in sorted(records):
            f.write(json.dumps(records[sid], ensure_ascii=False) + "\n")
    out_tmp.replace(base_file)

    # Merge shard meta files if base meta.json is absent
    meta_file = model_dir / "meta.json"
    if not meta_file.exists():
        shard_metas = sorted(model_dir.glob("meta.predictions.shard*.json"))
        if shard_metas:
            merged_meta = load_json(shard_metas[0])
            merged_meta["merged_from_shards"] = [p.name for p in shard_metas]
            merged_meta["n_samples_total"] = len(records)
            save_json(merged_meta, meta_file)

    n_ok = sum(1 for r in records.values() if not r.get("error"))
    n_err = sum(1 for r in records.values() if r.get("error"))
    missing = sorted(expected_ids - set(records)) if expected_ids is not None else []
    report = {
        "model": model_dir.name,
        "sources": len(sources),
        "total": len(records),
        "ok": n_ok,
        "errors": n_err,
        "missing_from_manifest": len(missing),
    }
    print(
        f"[{model_dir.name}] sources={len(sources)} total={len(records)} "
        f"ok={n_ok} err={n_err} missing={len(missing)}"
    )
    if missing:
        miss_path = model_dir / "missing_ids.txt"
        miss_path.write_text("\n".join(missing) + "\n", encoding="utf-8")
        print(f"  -> wrote {len(missing)} missing IDs to {miss_path}")
    return report


def main():
    setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", action="append", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--output_root", default=None)
    p.add_argument("--out_subdir", default="predictions")
    p.add_argument("--manifest", default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    pred_root = resolve_path(args.output_root or cfg["output"]["root"]) / args.out_subdir
    expected = load_manifest_ids(resolve_path(args.manifest)) if args.manifest else None
    dirs = (
        [pred_root / m for m in args.model]
        if args.model
        else sorted(d for d in pred_root.iterdir() if d.is_dir())
    )
    for d in dirs:
        if d.is_dir():
            merge_model_dir(d, expected)


if __name__ == "__main__":
    main()
