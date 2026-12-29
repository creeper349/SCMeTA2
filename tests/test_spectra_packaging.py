import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import zipfile
from unittest.mock import Mock

import pytest

from scripts import build_denoise, build_release, build_spectra


ROOT = Path(__file__).parents[1]
BINARY = "_spectra" + sysconfig.get_config_var("EXT_SUFFIX")


def test_release_only_includes_current_windows_kernel(tmp_path, monkeypatch):
    source = tmp_path / "scMM/file"
    source.mkdir(parents=True)
    monkeypatch.setattr(build_release, "ROOT", tmp_path)
    for name in ("_spectra.pyx", "_centroids.pxi", "_overlap.pxi", "_spectrum_mad.pxi", "_sum_profile.h"):
        (source / name).touch()
    (source / "unused.pyd").touch()
    kernel = source / "_spectra.cp311-win_amd64.pyd"
    kernel.touch()
    files = build_release.release_files()
    assert "setup.py" in files
    assert [file for file in files.values() if file.suffix == ".pyd"] == [kernel]
    os.utime(kernel, (1, 1))
    assert kernel not in build_release.release_files().values()


@pytest.mark.parametrize("version", ["current", "stale", "legacy", "broken"])
def test_spectrum_ensure_checks_source_and_batch_api(tmp_path, monkeypatch, version):
    for name in build_spectra.SOURCES:
        (tmp_path / name).touch()
    # Use a Python stub for the old and new extension APIs, and a corrupt native file.
    suffix = sysconfig.get_config_var("EXT_SUFFIX") if version == "broken" else ".py"
    binary = tmp_path / ("_spectra" + suffix)
    binary.write_text("pass" if version == "legacy" else
                      "legacy_max = pulse_boundaries = prepare_centroid = centroid_eic = spectrum_mad = object()\nclass ScanBatch:\n    eic = prepare_sum = add_tile = object()\n")
    if version == "stale":
        os.utime(binary, (1, 1))
    monkeypatch.setattr(build_spectra, "ROOT", tmp_path)
    monkeypatch.setattr(build_spectra, "SRC", tmp_path)
    monkeypatch.setattr(sysconfig, "get_platform", lambda: "win-amd64")
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: suffix)
    monkeypatch.setattr(sys, "argv", ["build_spectra.py", "--ensure"])
    tools = Mock(side_effect=RuntimeError("build requested"))
    monkeypatch.setattr(build_spectra, "windows_tools", tools)
    if version == "current":
        build_spectra.main()
        tools.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="build requested"):
            build_spectra.main()
        assert binary.is_file()


@pytest.mark.parametrize("loadable", [True, False])
def test_denoise_ensure_checks_binary(tmp_path, monkeypatch, loadable):
    monkeypatch.setattr(build_denoise, "ROOT", tmp_path)
    monkeypatch.setattr(build_denoise, "SRC", tmp_path)
    monkeypatch.setattr(sysconfig, "get_platform", lambda: "win-amd64")
    for name in ("_denoise_native.c", "_denoise_step.S", "_denoise_median.h", "_denoise_native.dll"):
        (tmp_path / name).touch()
    monkeypatch.setattr(sys, "argv", ["build_denoise.py", "--ensure", "--zig", str(tmp_path / "missing.exe")])
    if loadable:
        probe = Mock(return_value=True)
        monkeypatch.setattr(build_denoise, "_probe", probe)
        build_denoise.main()
        probe.assert_called_once_with(tmp_path / "_denoise_native.dll")
    else:
        with pytest.raises(SystemExit) as exc:
            build_denoise.main()
        assert exc.value.code == 2


@pytest.mark.parametrize("stale", ["_spectra.pyx", "_denoise_step.S"])
def test_gui_check_rejects_outdated_kernels_without_rebuilding(tmp_path, monkeypatch, stale):
    for name in (*build_spectra.SOURCES, *build_denoise.SOURCES):
        (tmp_path / name).touch()
    for name in (BINARY, "_denoise_native.dll"):
        (tmp_path / name).touch()
    os.utime(tmp_path / stale, (2_000_000_000, 2_000_000_000))
    monkeypatch.setattr(build_spectra, "SRC", tmp_path)
    monkeypatch.setattr(build_denoise, "SRC", tmp_path)
    monkeypatch.setattr(sys, "argv", ["build_spectra.py", "--check"])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("unexpected build or install"))
    with pytest.raises(SystemExit, match=r"outdated.*setup_scmm\.cmd"):
        build_spectra.main()


def test_windows_build_reuses_cached_tools(tmp_path, monkeypatch):
    cache = tmp_path / ".setup-cache/spectra"
    (cache / "Cython").mkdir(parents=True)
    (cache / "ziglang").mkdir()
    zig = cache / "ziglang/zig.exe"
    zig.touch()
    monkeypatch.setattr(build_spectra, "ROOT", tmp_path)
    monkeypatch.setattr(build_spectra, "find_spec", lambda name: None)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("PYTHONPATH", "other")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("unexpected download"))
    assert build_spectra.windows_tools() == zig
    assert os.environ["PYTHONPATH"].split(os.pathsep) == [str(cache), "other"]


@pytest.mark.skipif(not (ROOT / "scMM/file" / BINARY).is_file(), reason="requires matching native kernel")
def test_prebuilt_wheel_is_platform_tagged_and_loads(tmp_path):
    pytest.importorskip("pip")
    package = tmp_path / "scMM"
    (package / "file").mkdir(parents=True)
    (package / "__init__.py").touch()
    for name in ("pyproject.toml", "setup.py"):
        shutil.copy2(ROOT / name, tmp_path)
    for name in ("__init__.py", "_acceleration.py", BINARY):
        shutil.copy2(ROOT / "scMM/file" / name, package / "file")
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
                    "--no-build-isolation", "."], cwd=tmp_path, check=True, timeout=90)
    wheel, = tmp_path.glob("*.whl")
    assert not wheel.name.endswith("-any.whl")
    with zipfile.ZipFile(wheel) as archive:
        assert "scMM/file/" + BINARY in archive.namelist()
        archive.extractall(tmp_path / "wheel")
    subprocess.run([sys.executable, "-c",
                    "from scMM.file._acceleration import native_kernels; from pathlib import Path; "
                    "assert Path(native_kernels('native').__file__).is_relative_to(Path.cwd())"],
                   cwd=tmp_path / "wheel", check=True, timeout=30)
