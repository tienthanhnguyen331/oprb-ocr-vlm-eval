"""Generate deterministic, stratified evaluation manifests for OPRB test set.

Creates:
  outputs/manifests/tier1.csv       1,800 stratified pages (1,200 text + 600 nontext)
                                    balanced across occlusion_type x occlusion_density
  outputs/manifests/latency.csv     100 pages (50 text + 50 nontext), subset of tier1.csv
  outputs/manifests/manifest_meta.json  counts, seed, SHA256 hashes, post-strat weights

Usage:
  python scripts/make_manifest.py [--seed 42]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import OPRBDataset  # noqa: E402
from src.utils import load_config, resolve_path, save_json, setup_logging  # noqa: E402

FIELDS = ["sample_id", "subset", "occlusion_type", "occlusion_density"]


def _split_evenly(total: int, n_buckets: int) -> list[int]:
    q, r = divmod(total, n_buckets)
    return [q + (1 if i < r else 0) for i in range(n_buckets)]


def sample_stratified(samples, target_per_subset: dict[str, int], seed: int):
    rng = random.Random(seed)
    by_sub_type_dens = defaultdict(list)
    for s in samples:
        by_sub_type_dens[(s.subset, s.occlusion_type, s.occlusion_density)].append(s)

    selected = []
    for subset, sub_total in target_per_subset.items():
        types = sorted({s.occlusion_type for s in samples if s.subset == subset})
        per_type_counts = _split_evenly(sub_total, len(types))
        for occ_type, n_type in zip(types, per_type_counts):
            densities = sorted({
                s.occlusion_density
                for s in samples
                if s.subset == subset and s.occlusion_type == occ_type
            })
            per_dens_counts = _split_evenly(n_type, len(densities))
            for dens, n_take in zip(densities, per_dens_counts):
                pool = sorted(by_sub_type_dens[(subset, occ_type, dens)], key=lambda x: x.sample_id)
                if len(pool) < n_take:
                    raise RuntimeError(
                        f"Not enough samples in ({subset}, {occ_type}, {dens}): {len(pool)} < {n_take}"
                    )
                selected.extend(rng.sample(pool, n_take))
    return sorted(selected, key=lambda s: s.sample_id)


def write_manifest(samples, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for s in samples:
            w.writerow({
                "sample_id": s.sample_id,
                "subset": s.subset,
                "occlusion_type": s.occlusion_type,
                "occlusion_density": s.occlusion_density,
            })
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=None)
    p.add_argument("--data_root", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--text_n", type=int, default=1200)
    p.add_argument("--nontext_n", type=int, default=600)
    p.add_argument("--latency_per_subset", type=int, default=50)
    args = p.parse_args()

    cfg = load_config(args.config)
    dataset = OPRBDataset.from_config(cfg["data"], root_override=args.data_root)
    out_dir = resolve_path(cfg["output"]["root"]) / "manifests"

    tier1 = sample_stratified(
        dataset.samples,
        target_per_subset={"text": args.text_n, "nontext": args.nontext_n},
        seed=args.seed,
    )
    tier1_path = out_dir / "tier1.csv"
    tier1_sha = write_manifest(tier1, tier1_path)

    # Latency benchmark is a strict stratified subset of Tier 1
    latency = sample_stratified(
        tier1,
        target_per_subset={"text": args.latency_per_subset, "nontext": args.latency_per_subset},
        seed=args.seed + 1,
    )
    lat_path = out_dir / "latency.csv"
    lat_sha = write_manifest(latency, lat_path)

    full_counts = Counter((s.subset, s.occlusion_type, s.occlusion_density) for s in dataset.samples)
    tier1_counts = Counter((s.subset, s.occlusion_type, s.occlusion_density) for s in tier1)
    # Post-stratification weights so Tier 1 overall score estimates full-9,000 population
    post_strat_weights = {
        f"{sub}|{typ}|{den}": (full_counts[(sub, typ, den)] / len(dataset)) / (cnt / len(tier1))
        for (sub, typ, den), cnt in sorted(tier1_counts.items())
    }

    meta = {
        "seed": args.seed,
        "full_total": len(dataset),
        "tier1": {
            "path": str(tier1_path),
            "n": len(tier1),
            "sha256": tier1_sha,
            "by_subset": dict(Counter(s.subset for s in tier1)),
            "by_stratum": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(tier1_counts.items())},
        },
        "latency": {
            "path": str(lat_path),
            "n": len(latency),
            "sha256": lat_sha,
            "by_subset": dict(Counter(s.subset for s in latency)),
        },
        "post_strat_weights": post_strat_weights,
    }
    save_json(meta, out_dir / "manifest_meta.json")
    print(f"tier1.csv   : {len(tier1)} samples (sha256={tier1_sha[:12]}...)")
    print(f"latency.csv : {len(latency)} samples (sha256={lat_sha[:12]}...)")
    for sub in ("text", "nontext"):
        c = Counter((s.occlusion_type, s.occlusion_density) for s in tier1 if s.subset == sub)
        print(f"  [{sub}] {sum(c.values())} -> {dict(sorted(c.items()))}")


if __name__ == "__main__":
    main()
