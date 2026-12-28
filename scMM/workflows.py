from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from math import isfinite
import re
from pathlib import Path
from typing import Callable

from .util.constants import DEFAULT_REFERENCE_NOISE_FLOOR

ProgressCallback = Callable[[float, str], None]


def parse_reference_mz(text):
    values = [
        float(value.strip())
        for value in re.split(r"[,;，；、\s]+", str(text))
        if value.strip()
    ]
    if not values:
        raise ValueError("At least one reference m/z is required")
    if any(not isfinite(value) or value <= 0 for value in values):
        raise ValueError("Reference m/z values must be positive and finite")
    return values


def load_metadata_csv(path):
    if not path:
        return None
    import pandas as pd

    table = pd.read_csv(path)
    if "source_file" not in table:
        raise ValueError("Metadata CSV must contain source_file")
    return {
        str(row["source_file"]): {
            key: value
            for key, value in row.items()
            if key != "source_file" and pd.notna(value)
        }
        for _, row in table.iterrows()
    }


@dataclass
class ProcessingConfig:
    input_path: str | list[str]
    output_path: str
    reference_mz: list[float]
    reference_mode: str = "union"
    feature_strategy: str = "shared"
    feature_merge_ppm: float = 10.0
    ppm_tol: float = 10.0
    mz_min: float = 100.0
    mz_max: float = 1000.0
    resolution: float = 35000.0
    resample_points_per_fwhm: float = 5.0
    ms_peak_snr_threshold: float = 10.0
    prominence_ratio: float | None = None
    peak_distance: int = 3
    cell_threshold: float = 5.0
    feature_snr: float = 3.0
    baseline_window: int = 51
    noise_window: int = 51
    max_zero_fraction: float = 0.995
    feature_block_size: int = 256
    metadata_path: str = ""
    frame_metadata: tuple[str, ...] = ()
    create_qc: bool = True
    msconvert_path: str = ""
    rt_range: tuple[float, float] | None = None
    frame_range: tuple[int, int] | None = None
    file_ranges: dict | None = None
    mass_axis: tuple | None = None
    lockmass: dict | None = None
    reference_snr_threshold: float | None = None
    reference_noise_floor: float = DEFAULT_REFERENCE_NOISE_FLOOR
    exclude_ms2: bool = True
    parallel_workers: int | None = None
    centroid_profile: dict | None = None
    backend: str = "auto"
    serial_steps: tuple[str, ...] = ()
    trim_half_height: bool = True
    reference_height: dict | None = None
    feature_enrichment_min: float = 0.1


def run_processing(
    config: ProcessingConfig,
    *,
    progress_callback: ProgressCallback | None = None,
    workflow: dict | None = None,
    workflow_assets: dict[str, bytes] | None = None,
):
    """Extract a CyESI dataset and report GUI-friendly progress."""
    from .file._acceleration import native_kernels
    from .file.compute import thread_limit
    from .util.parallel import worker_count

    if config.parallel_workers is None:
        workers = 1 if workflow is not None else thread_limit(0, 1)
    else:
        workers = worker_count(config.parallel_workers)
    backend = "native" if native_kernels(config.backend) is not None else "python"

    def report(fraction, message):
        if progress_callback is not None:
            progress_callback(float(fraction), str(message))

    inputs = config.input_path
    source = Path(inputs).expanduser() if isinstance(inputs, (str, Path)) else None
    if source is not None and not source.exists():
        raise FileNotFoundError(source)
    mz_min = float(config.mz_min)
    mz_max = float(config.mz_max)
    if not (0 < mz_min < mz_max):
        raise ValueError("m/z range must satisfy 0 < mz_min < mz_max")
    outside = [] if workflow is not None else [
        float(value)
        for value in config.reference_mz
        if not mz_min < float(value) < mz_max
    ]
    if outside:
        raise ValueError(
            "Reference m/z must lie strictly inside the processing range "
            f"({mz_min:g}, {mz_max:g}); outside/boundary values: {outside}"
        )
    report(0.01, f"检查输入路径: {inputs}")
    report(0.02, "谱图叠加与 EIC · " + ("C/Cython" if backend == "native" else "Python"))
    batch = source is None or (source.is_dir() and source.suffix.lower() != ".raw")
    metadata = load_metadata_csv(config.metadata_path)
    extract_progress = lambda value, message: report(0.05 + 0.8 * value, message)
    if workflow is not None:
        from .file.graph_job import graph_output

        task = graph_output(config, workflow, workflow_assets or {}, metadata, extract_progress, batch=batch)
    else:
        task = nullcontext(_run_legacy_processing(config, batch, source, metadata, extract_progress))
    with task as data:
        getattr(data, "uns", {}).setdefault("processing", {}).update(parallel_workers=workers, spectrum_backend=backend)
        if config.rt_range is not None or config.frame_range is not None:
            data.uns.setdefault("processing", {}).update(
                frame_rt_range_seconds=list(config.rt_range or []),
                original_frame_range=list(config.frame_range or []))
        if config.file_ranges:
            import pandas as pd

            rows = []
            for path, bounds in config.file_ranges.items():
                rt = bounds.get("rt_range", (None, None))
                frame = bounds.get("frame_range", (None, None))
                rows.append(dict(source_file=path, rt_start=rt[0], rt_end=rt[1], frame_start=frame[0], frame_end=frame[1]))
            data.uns.setdefault("processing", {})["file_frame_ranges"] = pd.DataFrame(rows).fillna(float("nan"))
        report(0.88, f"写入 H5AD 结果 · {config.output_path}")
        output = data.save(config.output_path)
    qc_output = None
    create_qc = config.create_qc
    if workflow is not None:
        output_node = next(node for node in workflow["nodes"] if node["kind"] == "quantify")
        create_qc = output_node.get("parameters", {}).get("create_qc", workflow.get("parameters", {}).get("create_qc", create_qc))
    if create_qc:
        from .analysis import render_quality_report

        qc_output = output.with_name(f"{output.stem}_quality.pdf")
        report(0.94, f"生成质量控制 PDF · {qc_output}")
        render_quality_report(data, qc_output)
    confirmed = getattr(data, "uns", {}).get("processing", {}).get("n_reference_confirmed", data.n_obs)
    report(1.0, f"处理完成: {confirmed}/{data.n_obs} 个候选事件通过参考离子判定 · {data.n_vars} 个特征")
    return data, output, qc_output


def _run_legacy_processing(config, batch, source, metadata, progress_callback):
    from .file.data import CyESIData

    kwargs = {
        "reference_mz": config.reference_mz,
        "reference_mode": config.reference_mode,
        "frame_metadata": list(config.frame_metadata),
        "metadata_by_file": metadata,
        "ppm_tol": config.ppm_tol,
        "mz_range": (float(config.mz_min), float(config.mz_max)),
        "resolution": config.resolution,
        "resample_points_per_fwhm": config.resample_points_per_fwhm,
        "ms_peak_snr_threshold": config.ms_peak_snr_threshold,
        "prominence_ratio": config.prominence_ratio,
        "distance": config.peak_distance,
        "cell_signal_threshold": config.cell_threshold,
        "trim_half_height": config.trim_half_height,
        "feature_snr_threshold": config.feature_snr,
        "reference_snr_threshold": config.reference_snr_threshold,
        "reference_noise_floor": config.reference_noise_floor,
        "exclude_ms2": config.exclude_ms2,
        "baseline_window": config.baseline_window,
        "noise_window": config.noise_window,
        "max_zero_fraction": config.max_zero_fraction,
        "feature_enrichment_min": config.feature_enrichment_min,
        "feature_block_size": config.feature_block_size,
        "parallel_workers": config.parallel_workers,
        "serial_steps": config.serial_steps,
        "backend": config.backend,
        "msconvert_path": config.msconvert_path or None,
        "rt_range": config.rt_range,
        "frame_range": config.frame_range,
        "file_ranges": config.file_ranges,
        "progress_callback": progress_callback,
    }
    if config.reference_height:
        kwargs["reference_height"] = config.reference_height
    if config.mass_axis is not None:
        kwargs["mass_axis"] = config.mass_axis
    if config.lockmass is not None:
        kwargs["lockmass"] = config.lockmass
    if config.centroid_profile is not None:
        kwargs["centroid_profile"] = config.centroid_profile
    if batch:
        return CyESIData.load_from_directory(
            config.input_path,
            feature_strategy=config.feature_strategy,
            feature_merge_ppm=config.feature_merge_ppm,
            **kwargs,
        )
    return CyESIData.load_from_file(source, **kwargs)
