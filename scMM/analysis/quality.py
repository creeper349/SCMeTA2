from pathlib import Path
import os

import numpy as np
import pandas as pd


def matrix_metrics(matrix, *, totals=True, counts=True):
    """Compute missing QC vectors without densifying the entire sparse matrix."""
    block = 256 if hasattr(matrix, "toarray") else max(1, matrix.shape[0])
    total, detected = [], []
    for start in range(0, max(1, matrix.shape[0]), block):
        part = matrix[start:start + block]
        values = part.toarray() if hasattr(part, "toarray") else np.asarray(part)
        if totals:
            total.append(np.nansum(values, axis=1))
        if counts:
            detected.append(np.count_nonzero(values > 0, axis=1))
    return (np.concatenate(total) if totals else None,
            np.concatenate(detected) if counts else None)


def cell_quality_metrics(data):
    """Reuse raw QC measurements and refresh the current selection."""
    required = {"raw_total_intensity", "detected_features"}
    if not required.issubset(data.obs.columns) and hasattr(data, "ensure_cell_quality_metrics"):
        data.ensure_cell_quality_metrics()
    cell = data.obs.copy()
    if "raw_total_intensity" in cell:
        cell["total_intensity"] = cell["raw_total_intensity"]
    if not required.issubset(cell.columns):
        total, detected = matrix_metrics(data.X, totals="raw_total_intensity" not in cell,
                                         counts="detected_features" not in cell)
        if total is not None:
            cell["total_intensity"] = total
        if detected is not None:
            cell["detected_features"] = detected
    if hasattr(data, "cell_keep_mask"):
        cell["cell_active"] = data.cell_keep_mask().astype(np.uint8)
    if "source_file" not in cell:
        cell["source_file"] = "unknown"
    return cell


def quality_metrics(data):
    """Return per-cell and per-file quality-control tables."""
    cell = cell_quality_metrics(data)
    numeric = [
        "total_intensity",
        "detected_features",
        *[name for name in ("cell_peak_fwhm_s", "cell_window_frames", "cell_window_duration_s") if name in cell],
        *[name for name in cell.columns if name.startswith("reference_intensity_")],
    ]
    per_file = cell.groupby("source_file", observed=True)[numeric].agg(
        ["count", "mean", "median", "std", "min", "max"]
    )
    return {"cell": cell, "file": per_file}


def render_quality_report(data, output_file):
    """Create a compact PDF report of core CyESI quality distributions."""
    import matplotlib
    if os.environ.get("SCMM_GUI_ACTIVE") != "1":
        matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from scMM.plot.ticks import tidy_numeric_ticks

    cell = cell_quality_metrics(data)
    target = Path(output_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    reference_columns = [
        name for name in cell.columns if name.startswith("reference_intensity_")
    ]

    with PdfPages(target) as pdf:
        fig = Figure(figsize=(11, 4), layout="constrained")
        axes = fig.subplots(1, 2)
        for source, group in cell.groupby("source_file", observed=True):
            axes[0].hist(group["total_intensity"], bins=40, alpha=0.5, label=source)
            axes[1].hist(group["detected_features"], bins=40, alpha=0.5, label=source)
        axes[0].set_title("Total intensity per cell")
        axes[1].set_title("Detected features per cell")
        for ax in axes:
            ax.set_ylabel("Cells")
            ax.legend(fontsize=8)
        if "reference_status" in cell:
            confirmed = int(cell["reference_status"].eq("confirmed").sum())
            fig.suptitle(f"Reference QC · {confirmed:,} confirmed · {len(cell) - confirmed:,} low-confidence candidates")
        tidy_numeric_ticks(fig)
        pdf.savefig(fig)
        fig.clear()

        for column in reference_columns:
            fig = Figure(figsize=(7, 4))
            ax = fig.subplots()
            values = [
                group[column].dropna().to_numpy()
                for _, group in cell.groupby("source_file", observed=True)
            ]
            labels = [
                source for source, _ in cell.groupby("source_file", observed=True)
            ]
            ax.boxplot(values, tick_labels=labels, showfliers=False)
            ax.set_title(column.replace("_", " "))
            ax.set_ylabel("Intensity")
            tidy_numeric_ticks(fig)
            fig.tight_layout()
            pdf.savefig(fig)
            fig.clear()
    return target
