"""Run one or more models on the OPRB test set and save raw predictions + timing.

Examples
  python scripts/run_eval.py --model tesseract --limit 20            # quick smoke test
  python scripts/run_eval.py --model qwen2.5-vl-3b --model got-ocr2   # full test set
  python scripts/run_eval.py --model all --subsets text
"""
from __future__ import annotations

import argparse
import gc
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import OPRBDataset  # noqa: E402
from src.evaluator import Evaluator  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils import (load_config, load_models_config, resolve_path, set_seed,  # noqa: E402
                       setup_logging)

logger = logging.getLogger("run_eval")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True,
                   help="Model key from configs/models.yaml (repeatable) or 'all'")
    p.add_argument("--config", default=None, help="Path to default.yaml")
    p.add_argument("--models_config", default=None, help="Path to models.yaml")
    p.add_argument("--data_root", default=None, help="Override data.root")
    p.add_argument("--subsets", nargs="+", default=None, help="text nontext")
    p.add_argument("--manifest", default=None, help="Path to fixed manifest CSV (e.g. tier1.csv)")
    p.add_argument("--limit", type=int, default=None, help="Images per subset (or first N of manifest)")
    p.add_argument("--shard_id", type=int, default=0, help="Shard index (0-based)")
    p.add_argument("--num_shards", type=int, default=1, help="Total number of parallel shards")
    p.add_argument("--batch_size", type=int, default=1, help="Inference batch size (1 for exact latency)")
    p.add_argument("--warmup", type=int, default=None, help="Override warmup pages")
    p.add_argument("--device", default=None, help="auto | cuda | cpu")
    p.add_argument("--output_root", default=None)
    p.add_argument("--out_subdir", default="predictions", help="Subdir under output_root (predictions | latency)")
    p.add_argument("--sync_dir", default=None, help="Optional remote dir (e.g. Google Drive) to sync checkpoints")
    p.add_argument("--sync_every", type=int, default=50, help="Copy checkpoint to sync_dir every N images")
    p.add_argument("--no_resume", action="store_true", help="Overwrite existing predictions")
    return p.parse_args()


def main():
    setup_logging()
    args = parse_args()
    cfg = load_config(args.config)
    models_cfg = load_models_config(args.models_config)
    ecfg = cfg.get("eval", {})
    set_seed(ecfg.get("sample_seed", 42))

    names = list(models_cfg) if "all" in args.model else args.model
    unknown = [n for n in names if n not in models_cfg]
    if unknown:
        raise SystemExit(f"Unknown model(s): {unknown}. Available: {list(models_cfg)}")

    dataset = OPRBDataset.from_config(
        cfg["data"],
        root_override=args.data_root,
        subsets=args.subsets,
        limit=args.limit if args.limit is not None else ecfg.get("limit"),
        sample_seed=ecfg.get("sample_seed", 42),
        manifest=args.manifest,
    )
    if args.num_shards > 1:
        dataset = dataset.shard(args.shard_id, args.num_shards)
        pred_filename = f"predictions.shard{args.shard_id}of{args.num_shards}.jsonl"
        logger.info("Shard %d/%d -> %d samples", args.shard_id, args.num_shards, len(dataset))
    else:
        pred_filename = "predictions.jsonl"

    out_root = resolve_path(args.output_root or cfg["output"]["root"]) / args.out_subdir
    device = args.device or ecfg.get("device", "auto")
    warmup = args.warmup if args.warmup is not None else ecfg.get("warmup", 2)

    for name in names:
        logger.info("=== %s ===", name)
        model = build_model(name, models_cfg[name], device=device)
        sync_model_dir = (Path(args.sync_dir) / args.out_subdir / name) if args.sync_dir else None
        try:
            meta = Evaluator(
                model,
                dataset,
                out_root / name,
                warmup=warmup,
                resume=not args.no_resume and ecfg.get("resume", True),
                pred_filename=pred_filename,
                batch_size=args.batch_size,
                sync_dir=sync_model_dir,
                sync_every=args.sync_every,
            ).run()
            logger.info("[%s] done: %s", name, {k: meta[k] for k in
                        ("num_parameters", "load_time_s", "peak_gpu_memory_mb", "n_errors_this_session")})
        finally:  # free GPU memory before the next model
            del model
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except ImportError:
                pass


if __name__ == "__main__":
    main()
