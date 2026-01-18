#!/usr/bin/env python3
"""
Build LaTeX tables and PNG figures from run_experiments outputs.
"""

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # Use a non-interactive backend for headless runs.
import matplotlib.pyplot as plt


def _find_one(outdir: Path, prefix: str) -> Path:
    matches = sorted(outdir.glob(f"{prefix}*.csv"))
    if not matches:
        raise FileNotFoundError(f"No files starting with {prefix} in {outdir}")
    return matches[-1]


def _format_pm(mean: float, ci: float) -> str:
    if not np.isfinite(mean):
        return "NA"
    if not np.isfinite(ci):
        return f"{mean:.3f}"
    return f"{mean:.3f} $\\pm$ {ci:.3f}"


def _latex_escape(value: str) -> str:
    if not isinstance(value, str):
        return value
    repl = {
        "&": "\\&",
        "%": "\\%",
        "_": "\\_",
        "#": "\\#",
        "~": "\\textasciitilde{}",
        "^": "\\textasciicircum{}",
    }
    out = value
    for k, v in repl.items():
        out = out.replace(k, v)
    return out


def _write_latex_table(
    path: Path,
    header: List[str],
    rows: List[List[str]],
    caption: str,
    label: str,
    col_spec: str | None = None,
    tabular_width: str = "\\textwidth",
    use_adjustwidth: bool = False,
) -> None:
    lines = []
    lines.append("\\begin{table}[H]")
    lines.append("\\caption{" + _latex_escape(caption) + "}")
    lines.append(f"\\label{{{label}}}")
    # MDPI templates ship with booktabs + tabularx, so assume both are available.
    if col_spec is None:
        col_spec = "X" + "c" * (len(header) - 1)
    if use_adjustwidth:
        lines.append("\\begin{adjustwidth}{-\\extralength}{0cm}")
    lines.append(f"\\begin{{tabularx}}{{{tabular_width}}}{{{col_spec}}}")
    lines.append("\\toprule")
    lines.append(" & ".join(_latex_escape(h) for h in header) + " \\\\")
    lines.append("\\midrule")
    for row in rows:
        lines.append(" & ".join(_latex_escape(str(cell)) for cell in row) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabularx}")
    if use_adjustwidth:
        lines.append("\\end{adjustwidth}")
    lines.append("\\end{table}")
    path.write_text("\n".join(lines))


def _format_setting(benchmark: str, variant: str) -> str:
    if not variant or variant == "none":
        return benchmark
    return f"{benchmark} ({variant})"


def _prepare_settings(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["mnist_near_ood"] = out["mnist_near_ood"].fillna("none")
    out["setting"] = [
        _format_setting(bench, var)
        for bench, var in zip(out["benchmark"], out["mnist_near_ood"])
    ]
    return out


def make_tables(
    across: pd.DataFrame,
    feature_sep: pd.DataFrame,
    transfer_probe: pd.DataFrame,
    depth_summary: pd.DataFrame,
    outdir: Path,
) -> Dict[str, str]:
    outdir.mkdir(parents=True, exist_ok=True)
    across = _prepare_settings(across)
    feature_sep = _prepare_settings(feature_sep)
    transfer_probe = _prepare_settings(transfer_probe)
    depth_summary = _prepare_settings(depth_summary)

    ood_order = pd.CategoricalDtype(categories=["Far_OOD", "Near_OOD"], ordered=True)
    model_order = pd.CategoricalDtype(categories=["RF", "GBM"], ordered=True)

    # Table 1: Best AUROC method per setting with its FPR@95.
    group_cols = ["benchmark", "model", "mnist_near_ood", "ood_type"]
    best = (
        across.sort_values(["auroc_mean", "fpr95_mean"], ascending=[False, True])
        .groupby(group_cols, as_index=False, dropna=False)
        .first()
    )
    best["ood_type"] = best["ood_type"].astype(ood_order)
    best["model"] = best["model"].astype(model_order)
    best = best.sort_values(["benchmark", "mnist_near_ood", "model", "ood_type"])
    rows = []
    for _, row in best.iterrows():
        setting = row["setting"]
        rows.append(
            [
                setting,
                row["model"],
                row["ood_type"].replace("_", " "),
                row["method"],
                _format_pm(row["auroc_mean"], row.get("auroc_ci95", np.nan)),
                _format_pm(row["fpr95_mean"], row.get("fpr95_ci95", np.nan)),
            ]
        )
    t1_path = outdir / "table_best_methods.tex"
    _write_latex_table(
        t1_path,
        ["Benchmark", "Model", "OOD Type", "Method", "AUROC", "FPR@95"],
        rows,
        "Best method by AUROC (mean $\\pm$ 95\\% CI).",
        "tab:best_methods",
    )

    # Table 2: Strongest feature separation per setting (by KS statistic).
    sep_cols = ["benchmark", "model", "mnist_near_ood", "ood_type"]
    feature_best = (
        feature_sep.sort_values("ks_stat", ascending=False)
        .groupby(sep_cols, as_index=False, dropna=False)
        .first()
    )
    feature_best["ood_type"] = feature_best["ood_type"].astype(ood_order)
    feature_best["model"] = feature_best["model"].astype(model_order)
    feature_best = feature_best.sort_values(["benchmark", "mnist_near_ood", "model", "ood_type"])
    rows = []
    for _, row in feature_best.iterrows():
        setting = row["setting"]
        rows.append(
            [
                setting,
                row["model"],
                row["ood_type"].replace("_", " "),
                row["feature"],
                f"{row['ks_stat']:.3f}",
                f"{row['cohens_d(ood-id)']:.3f}",
            ]
        )
    t2_path = outdir / "table_feature_separation.tex"
    _write_latex_table(
        t2_path,
        ["Benchmark", "Model", "OOD Type", "Top Feature", "KS", "Cohen's d"],
        rows,
        "Top trajectory feature by KS statistic.",
        "tab:feature_sep",
    )

    # Table 3: Transfer probe performance (Far<->Near).
    transfer_probe["model"] = transfer_probe["model"].astype(model_order)
    transfer_probe = transfer_probe.sort_values(
        ["benchmark", "mnist_near_ood", "model", "train_ood", "test_ood"]
    )
    rows = []
    for _, row in transfer_probe.iterrows():
        setting = row["setting"]
        train_label = row["train_ood"].replace("_", " ")
        test_label = row["test_ood"].replace("_", " ")
        rows.append(
            [
                setting,
                row["model"],
                f"{train_label} $\\to$ {test_label}",
                _format_pm(row["auroc"], np.nan),
                _format_pm(row["fpr95"], np.nan),
                _format_pm(row["baseline_msp_auroc"], np.nan),
                _format_pm(row["maxprob_lazy_auroc"], np.nan),
            ]
        )
    t3_path = outdir / "table_transfer_probe.tex"
    _write_latex_table(
        t3_path,
        ["Benchmark", "Model", "Train->Test", "Probe AUROC", "Probe FPR@95", "MSP AUROC", "MaxProb AUROC"],
        rows,
        "Far<->Near transfer using a logistic regression probe over trajectory features.",
        "tab:transfer_probe",
        col_spec="llXcccc",
        tabular_width="0.9\\fulllength",
        use_adjustwidth=True,
    )

    # Table 4: Efficiency summary (depth + latency for MSP vs MaxProb(Lazy)).
    depth_pivot = (
        depth_summary.pivot_table(
            index=["benchmark", "mnist_near_ood", "model"],
            columns="data_type",
            values="depth_mean",
        )
        .reset_index()
        .rename(
            columns={
                "ID": "id_depth_mean",
                "Far_OOD": "far_depth_mean",
                "Near_OOD": "near_depth_mean",
            }
        )
    )

    lat = across[across["method"].isin(["MSP", "MaxProb(Lazy)"])].copy()
    lat = (
        lat.groupby(["benchmark", "mnist_near_ood", "model", "method"], as_index=False)
        .agg(latency_mean=("latency_mean", "mean"), latency_std=("latency_mean", "std"))
    )
    lat_pivot = lat.pivot_table(
        index=["benchmark", "mnist_near_ood", "model"],
        columns="method",
        values=["latency_mean", "latency_std"],
    ).reset_index()
    new_cols = []
    for col in lat_pivot.columns:
        if isinstance(col, tuple):
            if col[1] in ("", None):
                new_cols.append(col[0])
                continue
            metric, method = col
            suffix = "msp" if method == "MSP" else "maxprob" if method == "MaxProb(Lazy)" else method
            new_cols.append(f"{metric}_{suffix}")
        else:
            new_cols.append(col)
    lat_pivot.columns = new_cols

    eff = lat_pivot.merge(depth_pivot, on=["benchmark", "mnist_near_ood", "model"], how="left")
    eff["setting"] = [
        _format_setting(bench, var) for bench, var in zip(eff["benchmark"], eff["mnist_near_ood"])
    ]
    eff["ratio_lazy_over_msp"] = eff["latency_mean_maxprob"] / eff["latency_mean_msp"]
    eff["model"] = eff["model"].astype(model_order)
    eff = eff.sort_values(["benchmark", "mnist_near_ood", "model"])

    rows = []
    for _, row in eff.iterrows():
        msp = "NA" if not np.isfinite(row.get("latency_mean_msp", np.nan)) else f"{row['latency_mean_msp']:.3f}"
        lazy = "NA" if not np.isfinite(row.get("latency_mean_maxprob", np.nan)) else f"{row['latency_mean_maxprob']:.3f}"
        ratio = (
            "NA"
            if not np.isfinite(row.get("ratio_lazy_over_msp", np.nan))
            else f"{row['ratio_lazy_over_msp']:.2f}$\\times$"
        )
        depth_id = "NA" if not np.isfinite(row.get("id_depth_mean", np.nan)) else f"{row['id_depth_mean']:.3f}"
        depth_far = "NA" if not np.isfinite(row.get("far_depth_mean", np.nan)) else f"{row['far_depth_mean']:.3f}"
        depth_near = "NA" if not np.isfinite(row.get("near_depth_mean", np.nan)) else f"{row['near_depth_mean']:.3f}"
        rows.append([row["setting"], row["model"], depth_id, depth_far, depth_near, msp, lazy, ratio])

    t4_path = outdir / "table_efficiency_summary.tex"
    _write_latex_table(
        t4_path,
        [
            "Benchmark",
            "Model",
            "ID Depth Mean",
            "Far Depth Mean",
            "Near Depth Mean",
            "MSP Latency (ms)",
            "Lazy Latency (ms)",
            "Lazy/MSP",
        ],
        rows,
        "Efficiency summary: normalized stopping depth (ID/Far/Near) and average inference latency (MSP vs MaxProb(Lazy)).",
        "tab:efficiency_summary",
        col_spec="X" + "c" * 7,
    )

    return {
        "table_best_methods": str(t1_path),
        "table_feature_separation": str(t2_path),
        "table_transfer_probe": str(t3_path),
        "table_efficiency_summary": str(t4_path),
    }


def make_figures(
    across: pd.DataFrame,
    depth_summary: pd.DataFrame,
    sweep: pd.DataFrame,
    feature_sep: pd.DataFrame,
    transfer_probe: pd.DataFrame,
    outdir: Path,
    focus_benchmark: str,
    focus_model: str,
    focus_method: str,
) -> Dict[str, str]:
    outdir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Mean AUROC by method across all settings.
    method_stats = (
        across.groupby("method", as_index=False)["auroc_mean"]
        .agg(mean="mean", std="std")
        .sort_values("mean", ascending=True)
    )
    labels = [m.replace("_", " ") for m in method_stats["method"]]
    fig1, ax1 = plt.subplots(figsize=(9.0, 5.0))
    ax1.barh(labels, method_stats["mean"], xerr=method_stats["std"], color="#3a6ea5", alpha=0.9)
    ax1.set_xlabel("Mean AUROC (across settings)")
    ax1.set_title("Average OOD Detection Performance by Method")
    ax1.set_xlim(0.0, 1.0)
    ax1.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.6)
    ax1.tick_params(axis="y", labelsize=8)
    fig1.tight_layout()
    fig1_path = outdir / "fig_method_auroc.png"
    fig1.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # Figure 2: Normalized depth summary by data type (ID/Far/Near).
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.8))
    data = []
    labels = []
    for dtype in ["ID", "Far_OOD", "Near_OOD"]:
        vals = depth_summary.loc[depth_summary["data_type"] == dtype, "depth_mean"].dropna().to_numpy()
        if len(vals):
            data.append(vals)
            labels.append(dtype.replace("_", " "))
    ax2.boxplot(data, tick_labels=labels, showfliers=False)
    ax2.set_ylabel("Mean depth (normalized)")
    ax2.set_title("Depth Summary by Data Type")
    fig2.tight_layout()
    fig2_path = outdir / "fig_depth_summary.png"
    fig2.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # Figure 3: Trade-off curve for the selected setting (depth vs AUROC).
    filt = (
        (sweep["benchmark"] == focus_benchmark)
        & (sweep["model"] == focus_model)
        & (sweep["method"] == focus_method)
    )
    sweep_sel = sweep[filt].copy()
    if not sweep_sel.empty:
        sweep_sel = (
            sweep_sel.groupby(["sweep_param", "sweep_value"], as_index=False)
            .agg(auroc=("auroc", "mean"), mean_depth_id=("mean_depth_id", "mean"))
        )
    fig3, ax3 = plt.subplots(figsize=(5.8, 3.8))
    for param, g in sweep_sel.groupby("sweep_param"):
        g = g.sort_values("mean_depth_id")
        ax3.plot(g["mean_depth_id"], g["auroc"], marker="o", label=param)
    ax3.set_xlabel("Mean depth (ID)")
    ax3.set_ylabel("AUROC")
    ax3.set_title(f"Trade-off Curve: {focus_method}")
    ax3.set_ylim(0.4, 1.0)
    ax3.legend(fontsize=8)
    fig3.tight_layout()
    fig3_path = outdir / "fig_tradeoff_curve.png"
    fig3.savefig(fig3_path, dpi=300, bbox_inches="tight")
    plt.close(fig3)

    # Figure 4: Best-method heatmap by setting with AUROC annotations.
    across_hm = _prepare_settings(across)
    group_cols = ["benchmark", "mnist_near_ood", "model", "ood_type"]
    best = (
        across_hm.sort_values(["auroc_mean", "fpr95_mean"], ascending=[False, True])
        .groupby(group_cols, as_index=False, dropna=False)
        .first()
    )
    settings = (
        best[["benchmark", "mnist_near_ood", "setting"]]
        .drop_duplicates()
        .sort_values(["benchmark", "mnist_near_ood"])
    )
    row_labels = settings["setting"].tolist()
    col_keys = [
        ("RF", "Far_OOD"),
        ("RF", "Near_OOD"),
        ("GBM", "Far_OOD"),
        ("GBM", "Near_OOD"),
    ]
    col_labels = ["RF Far", "RF Near", "GBM Far", "GBM Near"]
    values = np.full((len(row_labels), len(col_keys)), np.nan)
    annotations = [["" for _ in col_keys] for _ in row_labels]

    # Short labels to keep heatmap annotations readable.
    method_short = {
        "DB_DepthNorm": "DB-Depth",
        "DB_Volatility": "DB-Vol",
        "DB_Flips": "DB-Flips",
        "DB_RhoStop": "DB-Rho",
        "MaxProb(Lazy)": "MaxProb",
        "DeepEnsEntropy": "DeepEnsEnt",
        "DeepEnsVar": "DeepEnsVar",
        "DeepEnsMI": "DeepEnsMI",
        "RF_EnsVar": "RF-EnsVar",
        "KNN_Dist": "kNN-Dist",
        "LeafKNN": "Leaf-kNN",
        "Mahalanobis": "Mahalanobis",
        "IsoForest": "IsoForest",
        "LOF": "LOF",
        "MSP": "MSP",
        "Entropy": "Entropy",
        "Margin": "Margin",
        "NLL-Max": "NLL-Max",
    }

    for i, setting in enumerate(row_labels):
        for j, (model, ood_type) in enumerate(col_keys):
            subset = best[
                (best["setting"] == setting)
                & (best["model"] == model)
                & (best["ood_type"] == ood_type)
            ]
            if subset.empty:
                annotations[i][j] = "NA"
                continue
            row = subset.iloc[0]
            values[i, j] = row["auroc_mean"]
            label = method_short.get(row["method"], row["method"])
            annotations[i][j] = f"{label}\n{row['auroc_mean']:.3f}"

    fig4, ax4 = plt.subplots(figsize=(9.0, 5.2))
    im = ax4.imshow(values, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
    ax4.set_xticks(np.arange(len(col_labels)))
    ax4.set_xticklabels(col_labels, fontsize=9)
    ax4.set_yticks(np.arange(len(row_labels)))
    ax4.set_yticklabels(row_labels, fontsize=8)
    ax4.set_title("Best AUROC by Setting (method label in cell)")
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            color = "white" if np.isfinite(values[i, j]) and values[i, j] > 0.7 else "black"
            ax4.text(j, i, annotations[i][j], ha="center", va="center", fontsize=7, color=color)
    cbar = fig4.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    cbar.set_label("AUROC", rotation=270, labelpad=12)
    fig4.tight_layout()
    fig4_path = outdir / "fig_best_method_heatmap.png"
    fig4.savefig(fig4_path, dpi=300, bbox_inches="tight")
    plt.close(fig4)

    # Figure 5: Method family performance (mean ± std across settings).
    family_map = {
        "DB_DepthNorm": "Early-stop",
        "DB_Volatility": "Early-stop",
        "DB_Flips": "Early-stop",
        "DB_RhoStop": "Early-stop",
        "MaxProb(Lazy)": "Confidence",
        "MSP": "Confidence",
        "Entropy": "Confidence",
        "Margin": "Confidence",
        "NLL-Max": "Confidence",
        "DeepEnsVar": "Ensemble",
        "DeepEnsEntropy": "Ensemble",
        "DeepEnsMI": "Ensemble",
        "RF_EnsVar": "Ensemble",
        "KNN_Dist": "Distance/Density",
        "LeafKNN": "Distance/Density",
        "Mahalanobis": "Distance/Density",
        "LOF": "Distance/Density",
        "IsoForest": "Distance/Density",
    }
    family_df = across.copy()
    family_df["family"] = family_df["method"].map(family_map).fillna("Other")
    family_df["setting"] = (
        family_df["benchmark"].astype(str)
        + "|"
        + family_df["mnist_near_ood"].fillna("none").astype(str)
        + "|"
        + family_df["model"].astype(str)
        + "|"
        + family_df["ood_type"].astype(str)
    )
    family_setting = (
        family_df.groupby(["family", "setting"], as_index=False)["auroc_mean"].mean()
    )
    family_stats = (
        family_setting.groupby("family", as_index=False)["auroc_mean"]
        .agg(mean="mean", std="std")
        .sort_values("mean", ascending=True)
    )
    fig5, ax5 = plt.subplots(figsize=(6.2, 3.6))
    ax5.errorbar(
        family_stats["mean"],
        family_stats["family"],
        xerr=family_stats["std"],
        fmt="o",
        color="#2a4d69",
        ecolor="#4f6d7a",
        capsize=3,
    )
    ax5.set_xlabel("Mean AUROC (across settings)")
    ax5.set_title("Method Family Performance")
    ax5.set_xlim(0.0, 1.0)
    ax5.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.6)
    fig5.tight_layout()
    fig5_path = outdir / "fig_method_family_rank.png"
    fig5.savefig(fig5_path, dpi=300, bbox_inches="tight")
    plt.close(fig5)

    # Figure 6: Feature separation scatter (KS vs |Cohen's d|).
    feat = _prepare_settings(feature_sep)
    feat["abs_d"] = feat["cohens_d(ood-id)"].abs()
    feat_best = (
        feat.sort_values("ks_stat", ascending=False)
        .groupby(["benchmark", "mnist_near_ood", "model", "ood_type"], as_index=False)
        .first()
    )
    fig6, ax6 = plt.subplots(figsize=(5.8, 4.2))
    features = sorted(feat_best["feature"].unique())
    colors = plt.cm.tab10.colors
    for i, feature in enumerate(features):
        sub = feat_best[feat_best["feature"] == feature]
        ax6.scatter(sub["ks_stat"], sub["abs_d"], label=feature, color=colors[i % len(colors)], alpha=0.85)
    ax6.set_xlabel("KS statistic (ID vs OOD)")
    ax6.set_ylabel("|Cohen's d|")
    ax6.set_title("Top Feature Separation per Setting")
    ax6.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    ax6.legend(fontsize=7, loc="upper left", frameon=False)
    fig6.tight_layout()
    fig6_path = outdir / "fig_feature_separation_scatter.png"
    fig6.savefig(fig6_path, dpi=300, bbox_inches="tight")
    plt.close(fig6)

    # Figure 7: Transfer probe delta vs MSP (per transfer pair).
    transfer = _prepare_settings(transfer_probe)
    transfer["delta_vs_msp"] = transfer["auroc"] - transfer["baseline_msp_auroc"]
    transfer["label"] = (
        transfer["setting"]
        + " | "
        + transfer["model"].astype(str)
        + " | "
        + transfer["train_ood"].str.replace("_", " ")
        + " -> "
        + transfer["test_ood"].str.replace("_", " ")
    )
    transfer = transfer.sort_values("delta_vs_msp", ascending=True)
    height = max(4.5, 0.25 * len(transfer))
    fig7, ax7 = plt.subplots(figsize=(9.0, height))
    colors = ["#b2182b" if v < 0 else "#2166ac" for v in transfer["delta_vs_msp"]]
    ax7.barh(transfer["label"], transfer["delta_vs_msp"], color=colors, alpha=0.85)
    ax7.axvline(0.0, color="black", linewidth=0.8)
    ax7.set_xlabel("ΔAUROC (probe − MSP)")
    ax7.set_title("Cross-Shift Transfer: Probe vs MSP")
    ax7.tick_params(axis="y", labelsize=7)
    fig7.tight_layout()
    fig7_path = outdir / "fig_transfer_delta.png"
    fig7.savefig(fig7_path, dpi=300, bbox_inches="tight")
    plt.close(fig7)

    # Figure 8: MSP vs Lazy latency ratio per setting.
    across_lat = _prepare_settings(across)
    lat = across_lat[across_lat["method"].isin(["MSP", "MaxProb(Lazy)"])].copy()
    lat = (
        lat.groupby(["benchmark", "mnist_near_ood", "model", "method"], as_index=False)
        .agg(latency_mean=("latency_mean", "mean"))
    )
    lat = lat.pivot_table(
        index=["benchmark", "mnist_near_ood", "model"],
        columns="method",
        values="latency_mean",
    ).reset_index()
    lat["setting"] = [
        _format_setting(bench, var) for bench, var in zip(lat["benchmark"], lat["mnist_near_ood"])
    ]
    lat["ratio_lazy_over_msp"] = lat["MaxProb(Lazy)"] / lat["MSP"]
    lat["label"] = lat["setting"] + " | " + lat["model"].astype(str)
    lat = lat.sort_values("ratio_lazy_over_msp", ascending=True)

    height = max(4.5, 0.22 * len(lat))
    fig8, ax8 = plt.subplots(figsize=(9.0, height))
    colors = ["#2166ac" if v <= 1.0 else "#b2182b" for v in lat["ratio_lazy_over_msp"]]
    ax8.barh(lat["label"], lat["ratio_lazy_over_msp"], color=colors, alpha=0.85)
    ax8.axvline(1.0, color="black", linewidth=0.8)
    ax8.set_xlabel("Latency ratio (MaxProb(Lazy) / MSP)")
    ax8.set_title("Lazy Inference Overhead by Setting (ratio > 1 indicates slowdown)")
    ax8.tick_params(axis="y", labelsize=7)
    fig8.tight_layout()
    fig8_path = outdir / "fig_latency_ratio_lazy_vs_msp.png"
    fig8.savefig(fig8_path, dpi=300, bbox_inches="tight")
    plt.close(fig8)

    # Figure 9: AUROC vs latency from threshold sweep (focus setting).
    sweep_focus = sweep[
        (sweep["benchmark"] == focus_benchmark)
        & (sweep["model"] == focus_model)
        & (sweep["method"] == focus_method)
    ].copy()
    if not sweep_focus.empty:
        sweep_focus = (
            sweep_focus.groupby(["ood_type", "sweep_param", "sweep_value"], as_index=False)
            .agg(
                auroc=("auroc", "mean"),
                latency_ms=("latency_ms_per_instance", "mean"),
                mean_depth_id=("mean_depth_id", "mean"),
            )
        )
    fig9, ax9 = plt.subplots(figsize=(6.2, 4.0))
    for (ood_type, sweep_param), g in sweep_focus.groupby(["ood_type", "sweep_param"]):
        g = g.sort_values("latency_ms")
        label = f"{ood_type.replace('_', ' ')} ({sweep_param})"
        ax9.plot(g["latency_ms"], g["auroc"], marker="o", linewidth=1.6, label=label)
    ax9.set_xlabel("Latency (ms per instance)")
    ax9.set_ylabel("AUROC")
    ax9.set_title(f"Sweep Trade-off: {focus_benchmark} {focus_model} {focus_method}")
    ax9.set_ylim(0.0, 1.0)
    ax9.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    if not sweep_focus.empty:
        ax9.legend(fontsize=8)
    fig9.tight_layout()
    fig9_path = outdir / "fig_sweep_auroc_vs_latency.png"
    fig9.savefig(fig9_path, dpi=300, bbox_inches="tight")
    plt.close(fig9)

    # Figure 10: Performance vs latency scatter (methods averaged over settings).
    perf = (
        across.groupby("method", as_index=False)
        .agg(auroc=("auroc_mean", "mean"), latency=("latency_mean", "mean"))
        .sort_values("auroc", ascending=False)
    )
    fig10, ax10 = plt.subplots(figsize=(7.2, 4.6))
    ax10.scatter(perf["latency"], perf["auroc"], alpha=0.75, color="#2a4d69", edgecolors="black", linewidths=0.4)
    key_methods = {
        "MSP",
        "MaxProb(Lazy)",
        "DB_DepthNorm",
        "DB_Volatility",
        "IsoForest",
        "Mahalanobis",
        "KNN_Dist",
        "LeafKNN",
        "RF_EnsVar",
        "DeepEnsVar",
    }
    for _, row in perf.iterrows():
        if row["method"] in key_methods:
            ax10.annotate(
                row["method"].replace("_", " "),
                (row["latency"], row["auroc"]),
                textcoords="offset points",
                xytext=(5, 3),
                fontsize=8,
            )
    ax10.set_xscale("log")
    ax10.set_xlabel("Latency (ms per instance, log scale)")
    ax10.set_ylabel("Mean AUROC (across settings)")
    ax10.set_title("Performance–Efficiency Overview")
    ax10.set_ylim(0.0, 1.0)
    ax10.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.5)
    fig10.tight_layout()
    fig10_path = outdir / "fig_auroc_vs_latency.png"
    fig10.savefig(fig10_path, dpi=300, bbox_inches="tight")
    plt.close(fig10)

    return {
        "fig_method_auroc": str(fig1_path),
        "fig_depth_summary": str(fig2_path),
        "fig_tradeoff_curve": str(fig3_path),
        "fig_best_method_heatmap": str(fig4_path),
        "fig_method_family_rank": str(fig5_path),
        "fig_feature_separation": str(fig6_path),
        "fig_transfer_delta": str(fig7_path),
        "fig_latency_ratio_lazy_vs_msp": str(fig8_path),
        "fig_sweep_auroc_vs_latency": str(fig9_path),
        "fig_auroc_vs_latency": str(fig10_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LaTeX tables and PNG figures.")
    parser.add_argument("--outdir", type=str, required=True, help="Output directory from run_experiments or generate_fake_outputs.")
    parser.add_argument("--focus-benchmark", type=str, default="covertype", help="Benchmark for trade-off plot.")
    parser.add_argument("--focus-model", type=str, default="RF", help="Model for trade-off plot.")
    parser.add_argument("--focus-method", type=str, default="DB_DepthNorm", help="Method for trade-off plot.")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    across_path = _find_one(outdir, "phase2_ood_metrics_across_runs_")
    feature_sep_path = _find_one(outdir, "phase2_diagnostics_feature_separation_")
    depth_path = _find_one(outdir, "phase2_diagnostics_depth_summary_")
    transfer_path = _find_one(outdir, "phase2_diagnostics_transfer_probe_")
    sweep_path = _find_one(outdir, "phase2_tradeoff_sweep_")

    across = pd.read_csv(across_path)
    feature_sep = pd.read_csv(feature_sep_path)
    depth_summary = pd.read_csv(depth_path)
    transfer_probe = pd.read_csv(transfer_path)
    sweep = pd.read_csv(sweep_path)

    assets_dir = outdir / "paper_assets"
    tables = make_tables(across, feature_sep, transfer_probe, depth_summary, assets_dir)
    figs = make_figures(
        across,
        depth_summary,
        sweep,
        feature_sep,
        transfer_probe,
        assets_dir,
        args.focus_benchmark,
        args.focus_model,
        args.focus_method,
    )

    print("Tables:", tables)
    print("Figures:", figs)


if __name__ == "__main__":
    main()
