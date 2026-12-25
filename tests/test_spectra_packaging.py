import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import zipfile

import pytest

from scripts import build_release, build_spectra


ROOT = Path(__file__).parents[1]
BINARY = "_spectra" + sysconfig.get_config_var("EXT_SUFFIX")


def test_release_only_includes_current_windows_kernel(tmp_path, monkeypatch):
    source = tmp_path / "scMM/file"
    source.mkdir(parents=True)
    monkeypatch.setattr(build_release, "ROOT", tmp_path)
    for name in ("_spectra.pyx", "_centroids.pxi", "_overlap.pxi", "_sum_profile.h"):
        (source / name).touch()
    (source / "unused.pyd").touch()
    kernel = source / "_spectra.cp311-win_amd64.pyd"
    kernel.touch()
    files = build_release.release_files()
    assert "setup.py" in files
    assert [file for file in files.values() if file.suffix == ".pyd"] == [kernel]
    os.utime(kernel, (1, 1))
    assert kernel not in build_release.release_files().values()


def test_ensure_skips_tool_install_and_build_when_kernel_present(tmp_path, monkeypatch):
    (tmp_path / BINARY).touch()
    monkeypatch.setattr(build_spectra, "SRC", tmp_path)
    monkeypatch.setattr(sys, "argv", ["build_spectra.py", "--ensure"])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("unexpected setup"))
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
