"""Statistics of the OPRB test set for the "Dataset Statistics" section of the report.

  python scripts/dataset_stats.py [--data_root ...]

Outputs (outputs/stats/): dataset_stats.json, dataset_stats.md, tokens_per_page.png
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import OPRBDataset  # noqa: E402
from src.utils import load_config, resolve_path, save_json, setup_logging  # noqa: E402


def describe(values):
    if not values:
        return {}
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std()), "min": float(a.min()),
            "median": float(np.median(a)), "max": float(a.max()), "total": float(a.sum())}


def main():
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--data_root", default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    out_dir = resolve_path(cfg["output"]["root"]) / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = OPRBDataset.from_config(cfg["data"], root_override=args.data_root)
    per_subset = {}
    tokens_hist = {}
    for subset in dataset.subsets:
        samples = [s for s in dataset if s.subset == subset]
        n_tok, n_chr, widths, heights = [], [], [], []
        vocab, labels, occ, dens = Counter(), Counter(), Counter(), Counter()
        occ_tok_by_type = {}
        n_annots = 0
        for s in tqdm(samples, desc=f"stats {subset}"):
            with Image.open(s.image_path) as im:  # reads the header only
                widths.append(im.width)
                heights.append(im.height)
            occ[s.occlusion_type] += 1
            dens[s.occlusion_density] += 1
            n_annots += s.annots_path is not None
            recs = dataset.load_gt_records(s)
            toks = [r["token"] for r in recs]
            n_tok.append(len(toks))
            n_chr.append(sum(len(t) for t in toks))
            vocab.update(toks)
            for r in recs:  # DocBank keeps the layout label in the last column
                if r["extra"]:
                    labels[r["extra"][-1]] += 1
            an_toks = dataset.load_annots_tokens(s)
            if an_toks is not None:
                n_occ = sum((Counter(toks) - Counter(an_toks)).values())
                bucket = occ_tok_by_type.setdefault(s.occlusion_type, [0, 0])
                bucket[0] += n_occ
                bucket[1] += len(toks)
        tokens_hist[subset] = n_tok
        per_subset[subset] = {
            "n_images": len(samples),
            "n_with_gt": sum(s.gt_path is not None for s in samples),
            "n_with_annots": n_annots,
            "tokens_per_page": describe(n_tok),
            "chars_per_page": describe(n_chr),
            "image_width": describe(widths),
            "image_height": describe(heights),
            "vocab_size": len(vocab),
            "occlusion_types": dict(sorted(occ.items())),
            "occlusion_densities": dict(sorted(dens.items())),
            "occluded_token_pct_by_type": {
                k: round(100.0 * v[0] / max(v[1], 1), 3) for k, v in sorted(occ_tok_by_type.items())
            },
            "layout_labels_top": dict(labels.most_common(15)),
        }

    stats = {"root": str(dataset.root), "split": dataset.split, "n_images": len(dataset),
             "subsets": per_subset}
    save_json(stats, out_dir / "dataset_stats.json")

    # Markdown summary table
    rows = ["| Subset | #Images | Tokens/page (mean ± std) | Chars/page (mean) | Image size (median WxH) | Vocab |",
            "|---|---|---|---|---|---|"]
    for k, v in per_subset.items():
        t, c = v["tokens_per_page"], v["chars_per_page"]
        rows.append(f"| {k} | {v['n_images']} | {t.get('mean', 0):.1f} ± {t.get('std', 0):.1f} | "
                    f"{c.get('mean', 0):.0f} | {v['image_width'].get('median', 0):.0f}x"
                    f"{v['image_height'].get('median', 0):.0f} | {v['vocab_size']} |")
    (out_dir / "dataset_stats.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for k, v in tokens_hist.items():
        ax.hist(v, bins=50, alpha=0.6, label=k)
    ax.set_xlabel("GT tokens per page")
    ax.set_ylabel("#pages")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "tokens_per_page.png", dpi=200)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
