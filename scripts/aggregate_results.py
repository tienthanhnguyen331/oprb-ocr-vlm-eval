"""Combine every model's summary.json into report-ready tables and figures.

Outputs (outputs/results/):
  results_overall.csv / .md / .tex     one row per model
  results_by_subset.csv / .md / .tex   text vs non-text occlusion
  results_by_occlusion.csv             per occlusion type (if the types are known)
  figures/cer_wer_by_subset.png        grouped bars
  figures/accuracy_vs_time.png         F1 vs time (bubble size = #params)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import load_config, load_json, resolve_path, setup_logging  # noqa: E402

METRIC_COLS = ["cer", "wer", "precision", "recall", "f1", "time_mean_s"]
PRETTY = {
    "cer": "CER$\\downarrow$",
    "wer": "WER$\\downarrow$",
    "cer_macro": "CER$_M$$\\downarrow$",
    "wer_macro": "WER$_M$$\\downarrow$",
    "precision": "P$\\uparrow$",
    "recall": "R$\\uparrow$",
    "f1": "F1$\\uparrow$",
    "time_mean_s": "Time (s)$\\downarrow$",
    "params_m": "Params (M)",
    "occ_recall": "Occ.R$\\uparrow$",
    "vis_recall": "Vis.R$\\uparrow$",
    "robustness_gap": "$\\Delta$R$\\downarrow$",
    "vram_mb": "VRAM (MB)",
    "n_samples": "$n$",
}


def _row(name, family, params_m, agg, **extra):
    r = {"model": name, "family": family, "params_m": params_m, **extra}
    for k in METRIC_COLS + [
        "cer_macro", "wer_macro", "occ_recall", "vis_recall", "robustness_gap",
        "truncation_rate", "repetition_rate", "n_samples", "n_errors",
    ]:
        r[k] = agg.get(k)
    return r


def collect(metrics_root: Path):
    overall, by_subset, by_occ, by_dens = [], [], [], []
    for summ_path in sorted(metrics_root.glob("*/summary.json")):
        s = load_json(summ_path)
        meta = s.get("meta", {})
        std_lat = s.get("standardized_latency", {})
        cfg = meta.get("config", {})
        n_params = std_lat.get("num_parameters") or meta.get("num_parameters")
        params_m = round(n_params / 1e6, 1) if n_params else cfg.get("params_m")
        family = cfg.get("family", "?")
        vram_mb = std_lat.get("peak_gpu_memory_mb") or meta.get("peak_gpu_memory_mb")

        ov_agg = dict(s["overall"])
        # Prefer standardized batch=1 latency on the common GPU when available
        if std_lat.get("time_mean_s") is not None:
            ov_agg["time_mean_s"] = std_lat["time_mean_s"]
        overall.append(_row(s["model"], family, params_m, ov_agg, vram_mb=vram_mb))
        for sub, agg in s.get("by_subset", {}).items():
            by_subset.append(_row(s["model"], family, params_m, agg, subset=sub))
        for occ, agg in s.get("by_occlusion_type", {}).items():
            by_occ.append(_row(s["model"], family, params_m, agg, occlusion_type=occ))
        for den, agg in s.get("by_density", {}).items():
            by_dens.append(_row(s["model"], family, params_m, agg, occlusion_density=den))
    return pd.DataFrame(overall), pd.DataFrame(by_subset), pd.DataFrame(by_occ), pd.DataFrame(by_dens)


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    def fmt(v):
        if isinstance(v, float):
            return "-" if pd.isna(v) else floatfmt.format(v)
        return "-" if v is None else str(v)

    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    """Small booktabs table (no jinja2 dependency). Best value per metric is bold."""
    cols = list(df.columns)
    best = {}
    for c in cols:
        if c in ("cer", "wer", "time_mean_s") and df[c].notna().any():
            best[c] = df[c].min()
        elif c in ("precision", "recall", "f1", "occ_recall") and df[c].notna().any():
            best[c] = df[c].max()

    def cell(c, v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "--"
        if isinstance(v, float):
            s = f"{v:.3f}" if c != "params_m" else f"{v:.0f}"
            return f"\\textbf{{{s}}}" if c in best and v == best[c] else s
        return str(v).replace("_", "\\_")

    head = " & ".join(PRETTY.get(c, c.replace("_", " ").title()) for c in cols)
    body = "\n".join(" & ".join(cell(c, v) for c, v in zip(cols, row)) + " \\\\"
                     for row in df.itertuples(index=False))
    return (f"\\begin{{table}}[t]\n\\centering\\small\n\\caption{{{caption}}}\\label{{{label}}}\n"
            f"\\begin{{tabular}}{{l{'c' * (len(cols) - 1)}}}\n\\toprule\n{head} \\\\\n\\midrule\n"
            f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")


def save_tables(df: pd.DataFrame, stem: Path, caption: str, label: str, cols):
    df.to_csv(stem.with_suffix(".csv"), index=False)
    view = df[[c for c in cols if c in df.columns]]
    stem.with_suffix(".md").write_text(to_markdown(view), encoding="utf-8")
    stem.with_suffix(".tex").write_text(to_latex(view, caption, label), encoding="utf-8")


def plot_subset_bars(by_subset: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric in zip(axes, ["cer", "wer"]):
        pv = by_subset.pivot(index="model", columns="subset", values=metric)
        pv.plot.bar(ax=ax, rot=30)
        ax.set_title(metric.upper() + " (lower is better)")
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_accuracy_vs_time(overall: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    colors = {"ocr": "tab:blue", "vlm": "tab:orange"}
    for _, r in overall.iterrows():
        params = r["params_m"] if pd.notna(r["params_m"]) else 50
        size = 40 + float(params) / 10
        ax.scatter(r["time_mean_s"], r["f1"], s=size, alpha=0.7,
                   color=colors.get(r["family"], "gray"), edgecolor="k")
        ax.annotate(r["model"], (r["time_mean_s"], r["f1"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Mean inference time per page (s, log scale)")
    ax.set_ylabel("Token F1")
    ax.set_title("Accuracy vs. efficiency (bubble = #params)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_robustness_panel(by_occ: pd.DataFrame, by_dens: pd.DataFrame, out: Path):
    """F2: Occlusion-type heatmap (robustness gap or WER) + density degradation curves."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    metric = "robustness_gap" if ("robustness_gap" in by_occ.columns and by_occ["robustness_gap"].notna().any()) else "wer"
    pv = by_occ.pivot(index="model", columns="occlusion_type", values=metric)
    im = axes[0].imshow(pv.fillna(0).values, aspect="auto", cmap="YlOrRd")
    axes[0].set_xticks(range(len(pv.columns)))
    axes[0].set_xticklabels(pv.columns, rotation=30, ha="right", fontsize=8)
    axes[0].set_yticks(range(len(pv.index)))
    axes[0].set_yticklabels(pv.index, fontsize=8)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.iloc[i, j]
            axes[0].text(j, i, "--" if pd.isna(v) else f"{v:.2f}", ha="center", va="center", fontsize=7)
    axes[0].set_title("Within-page gap (Vis.R - Occ.R)" if metric == "robustness_gap" else "WER by occlusion type")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    if not by_dens.empty and "occlusion_density" in by_dens.columns:
        order = ["0.5%", "1.0%", "2.0%"]
        y_col = "occ_recall" if by_dens["occ_recall"].notna().any() else "f1"
        for model, g in by_dens.groupby("model"):
            g = g.set_index("occlusion_density").reindex([d for d in order if d in set(g["occlusion_density"])])
            axes[1].plot(g.index, g[y_col], marker="o", label=model)
        axes[1].set_xlabel("Occlusion density")
        axes[1].set_ylabel("Occluded-token recall" if y_col == "occ_recall" else "Token F1")
        axes[1].set_title("Degradation across occlusion density")
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=7, loc="best")
    else:
        axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--output_root", default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    out_root = resolve_path(args.output_root or cfg["output"]["root"])
    res_dir, fig_dir = out_root / "results", out_root / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    overall, by_subset, by_occ, by_dens = collect(out_root / "metrics")
    if overall.empty:
        raise SystemExit("No summaries found. Run scripts/compute_metrics.py first.")
    overall = overall.sort_values(["family", "cer"])
    by_subset = by_subset.sort_values(["subset", "family", "cer"])

    base_cols = ["model", "params_m", "n_samples"] + METRIC_COLS
    if overall["vis_recall"].notna().any():
        base_cols.append("vis_recall")
    if overall["occ_recall"].notna().any():
        base_cols.append("occ_recall")
    save_tables(overall, res_dir / "results_overall",
                "Overall results on the OPRB test set.", "tab:overall", base_cols)
    save_tables(by_subset, res_dir / "results_by_subset",
                "Results on text-region vs. non-text-region occlusions.", "tab:subset",
                ["model", "subset", "cer", "wer", "precision", "recall", "f1"])
    if not by_occ.empty:
        by_occ.to_csv(res_dir / "results_by_occlusion.csv", index=False)
    if not by_dens.empty:
        by_dens.to_csv(res_dir / "results_by_density.csv", index=False)

    plot_subset_bars(by_subset, fig_dir / "cer_wer_by_subset.png")
    plot_accuracy_vs_time(overall, fig_dir / "accuracy_vs_time.png")
    if not by_occ.empty:
        plot_robustness_panel(by_occ, by_dens, fig_dir / "robustness_heatmap_density.png")
    print(to_markdown(overall[base_cols]))
    print(f"\nTables -> {res_dir}\nFigures -> {fig_dir}")


if __name__ == "__main__":
    main()
