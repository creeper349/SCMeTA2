"""Plan an extraction before loading numerical libraries in the coordinator."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from .acquisition import resolve_ms_files
from .file_workers import FileWorkers
from ..overlap_settings import validate_fit_settings
from ..processing_graph import (
    COMMON_PARAMETERS, NODE_DEFAULTS, config_json, execution_order, graph_parameters, read_workflow,
    uses_compute_threads,
)


def frame_files(files, selected, *, batch):
    if batch and selected is not None:
        wanted = {Path(path).resolve() for path in selected}
        if missing := wanted - set(files):
            raise ValueError(f"Reselect the files for this node. Unavailable: {', '.join(map(str, sorted(missing)))}")
        files = [path for path in files if path in wanted]
        if not files:
            raise ValueError("Select at least one file for this frame node.")
    return files


def _start_workers(workers, plan, files, common, *, batch):
    if not batch or len(files) < 2:
        return
    nodes = {node["id"]: node for node, _ in plan}
    for node, wires in plan:
        if node["kind"] not in {"eic", "reference_signal", "sum_spectra", "sum_file_spectra"}:
            continue
        params = {**NODE_DEFAULTS, **common, **node.get("parameters", {})}
        if params["file_workers"] != 1:
            source = nodes[wires["frames"]]
            selected = source.get("parameters", {}).get("files", common.get("files"))
            subset = frame_files(files, selected, batch=batch)
            count = workers.limit(params["file_workers"], subset)
            if count > 1:
                workers.resize(count)
        break


def _warm_libraries():
    from importlib import import_module

    import_module("scipy.signal")
    import_module("scMM.file.data")


@contextmanager
def graph_output(config, graph, assets, metadata, report, *, batch):
    from ..workflow.registry import describe, packages, verify

    graph = read_workflow(graph, reference_mz=config.reference_mz)
    plan = execution_order(graph)
    verify(plan, graph)
    graph = describe(graph)
    for node, _ in plan:
        params = node.get("parameters", {})
        if node["kind"] in {"eic", "reference_signal"} and params.get("signal_kind", "single_mz") == "single_mz" and params.get("overlap_deconvolution"):
            try:
                validate_fit_settings(params)
            except ValueError as exc:
                raise ValueError(f"EIC ({node['id']}) · {exc}") from exc
    files = resolve_ms_files(config.input_path)
    if not files:
        raise FileNotFoundError("No mzML, mzXML or RAW files were found.")
    imported = {node["id"] for node, _ in plan if node["kind"] in {"import_spectrum", "import_mz"}}
    if missing := imported - assets.keys():
        raise ValueError(f"Select a file for each active import node: {', '.join(sorted(missing))}.")
    common = graph_parameters(config, graph)
    if config.parallel_workers is not None:
        common["compute_threads"] = config.parallel_workers
    with TemporaryDirectory(prefix="scmm-workflow-") as directory, ExitStack() as tasks:
        workers = FileWorkers(config, Path(directory))
        if batch and any(n.get("parameters", {}).get("file_workers", 1) != 1 for n, _ in plan):
            workers.archives = packages(n for n, _ in plan)
        try:
            _start_workers(workers, plan, files, common, batch=batch)
            from .graph_processing import ProcessingRun, _execute_plan

            if uses_compute_threads((n for n, _ in plan), config.parallel_workers):
                from concurrent.futures import ThreadPoolExecutor

                tasks.enter_context(ThreadPoolExecutor(1, thread_name_prefix="scmeta-import")).submit(_warm_libraries)
            context = ProcessingRun(config, assets, Path(directory), save_preview=True, metadata=metadata, workers=workers)
            try:
                data, preview, effective = _execute_plan(plan, context, files, common, batch=batch, report=report)
            finally:
                context.release_source()
            data.uns.setdefault("processing", {})["file_workers"] = context.worker_counts
            data.uns["processing"]["compute_threads"] = context.thread_counts
            data.uns["processing_workflow"] = config_json({
                **graph, "parameters": {key: common[key] for key in COMMON_PARAMETERS},
                "effective_node_parameters": effective,
            })
            data.uns["workflow_preview"] = preview
            yield data
        except BaseException:
            workers.close(abort=True)
            raise
        else:
            workers.close()


def run_processing_graph(config, graph, assets, metadata, report, *, batch):
    with graph_output(config, graph, assets, metadata, report, batch=batch) as data:
        return data
