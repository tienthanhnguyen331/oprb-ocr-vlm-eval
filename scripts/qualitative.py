"""Pick qualitative examples (best / worst pages by CER) and write a markdown gallery
with the image, a word-level diff, and per-page metrics.

  python scripts/qualitative.py --model qwen2.5-vl-3b --k 3
  python scripts/qualitative.py --compare text/xxx nontext/yyy    # one page, all models

Output: outputs/qualitative/<model or compare>/README.md (+ resized images)
Diff legend: [-deleted reference word-] {+inserted predicted word+}
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import OPRBDataset  # noqa: E402
from src.metrics import normalize_text  # noqa: E402
from src.utils import load_config, resolve_path, setup_logging  # noqa: E402


def word_diff(ref: str, hyp: str, max_words: int = 120) -> str:
    r, h = ref.split()[:max_words], hyp.split()[:max_words]
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=r, b=h, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(" ".join(r[i1:i2]))
        if op in ("delete", "replace"):
            out.append("[-" + " ".join(r[i1:i2]) + "-]")
        if op in ("insert", "replace"):
            out.append("{+" + " ".join(h[j1:j2]) + "+}")
    return " ".join(out)


def load_preds(path: Path) -> dict:
    preds = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                preds[rec["sample_id"]] = rec.get("prediction") or ""
            except json.JSONDecodeError:
                continue
    return preds


def save_thumb(dataset, sample, out_dir: Path, max_side: int = 900) -> str:
    img = dataset.load_image(sample)
    img.thumbnail((max_side, max_side))
    name = sample.sample_id.replace("/", "__") + ".jpg"
    img.save(out_dir / name, quality=85)
    return name


def section(dataset, sample, title, ref, hyp, metrics_row, out_dir, norm_cfg) -> str:
    thumb = save_thumb(dataset, sample, out_dir)
    ref_n, hyp_n = normalize_text(ref, **norm_cfg), normalize_text(hyp, **norm_cfg)
    m = ""
    if metrics_row is not None:
        m = (f"CER={metrics_row['cer']:.3f} | WER={metrics_row['wer']:.3f} | "
             f"F1={metrics_row['f1']:.3f}")
    return (f"### {title}\n\n`{sample.sample_id}` (occlusion: {sample.occlusion_type}) {m}\n\n"
            f"![{sample.sample_id}]({thumb})\n\n**Diff (first 120 words):**\n\n"
            f"> {word_diff(ref_n, hyp_n)}\n\n"
            f"_Explanation:_ TODO (e.g. stamp hides a word -> deletion; scribble read as "
            f"characters -> insertion; wrong column order)\n\n---\n\n")


def main():
    setup_logging()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="Gallery of best/worst pages for one model")
    p.add_argument("--compare", nargs="+", help="Sample ids to compare across all models")
    p.add_argument("--k", type=int, default=3, help="Pages per (subset, best/worst)")
    p.add_argument("--config", default=None)
    p.add_argument("--data_root", default=None)
    args = p.parse_args()
    if not args.model and not args.compare:
        p.error("give --model or --compare")

    cfg = load_config(args.config)
    norm_cfg = cfg.get("normalization", {})
    out_root = resolve_path(cfg["output"]["root"])
    dataset = OPRBDataset.from_config(cfg["data"], root_override=args.data_root)
    samples = dataset.by_id()
    md = []

    if args.model:
        out_dir = out_root / "qualitative" / args.model
        out_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(out_root / "metrics" / args.model / "per_sample.csv")
        preds = load_preds(out_root / "predictions" / args.model / "predictions.jsonl")
        md.append(f"# Qualitative examples: {args.model}\n\n")
        for subset, g in df.groupby("subset"):
            g = g.sort_values("cer")
            for tag, part in (("Best", g.head(args.k)), ("Worst", g.tail(args.k).iloc[::-1])):
                for _, row in part.iterrows():
                    s = samples[row["sample_id"]]
                    md.append(section(dataset, s, f"{tag} [{subset}]", dataset.load_gt_text(s),
                                      preds.get(s.sample_id, ""), row, out_dir, norm_cfg))
    else:
        out_dir = out_root / "qualitative" / "compare"
        out_dir.mkdir(parents=True, exist_ok=True)
        md.append("# Cross-model comparison\n\n")
        model_dirs = sorted(d for d in (out_root / "predictions").iterdir()
                            if (d / "predictions.jsonl").exists())
        for sid in args.compare:
            s = samples[sid]
            ref = dataset.load_gt_text(s)
            for d in model_dirs:
                preds = load_preds(d / "predictions.jsonl")
                if sid not in preds:
                    continue
                row = None
                ps = out_root / "metrics" / d.name / "per_sample.csv"
                if ps.exists():
                    dfm = pd.read_csv(ps)
                    hit = dfm[dfm["sample_id"] == sid]
                    row = hit.iloc[0] if len(hit) else None
                md.append(section(dataset, s, d.name, ref, preds[sid], row, out_dir, norm_cfg))

    (out_dir / "README.md").write_text("".join(md), encoding="utf-8")
    print(f"Wrote {out_dir / 'README.md'}")


if __name__ == "__main__":
    main()
