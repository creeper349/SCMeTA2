import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scMM.file import _build_thermo as builder
from scripts import build_release


def test_thermo_source_and_builder_are_distributed():
    files = build_release.release_files()
    assert files["scMM/file/ThermoBatch.cs"].is_file()
    assert files["scMM/file/ThermoBatchV12.cs"].is_file()
    assert files["scMM/file/_build_thermo.py"].is_file()
    manifest = files["pyproject.toml"].read_text(encoding="utf-8")
    assert "file/ThermoBatch*.cs" in manifest or ("file/ThermoBatch.cs" in manifest and "file/ThermoBatchV12.cs" in manifest)


def test_current_thermo_binary_does_not_require_a_compiler(tmp_path, monkeypatch):
    source = tmp_path / "ThermoBatch.cs"
    monkeypatch.setattr(builder, "SOURCE", source)
    monkeypatch.setattr(builder, "COMPILER", tmp_path / "missing.exe")
    source.touch()
    for name in builder.REFERENCES:
        (tmp_path / name).touch()
    binary = tmp_path / "Scmeta.Raw.dll"
    binary.touch()
    assert builder.build_reader(tmp_path) == binary
    os.utime(binary, (1, 1))
    with pytest.raises(FileNotFoundError, match="compiler"):
        builder.build_reader(tmp_path)


@pytest.mark.skipif(not builder.COMPILER.exists(), reason="requires the Windows .NET compiler")
def test_concurrent_thermo_build_and_failed_refresh(tmp_path, monkeypatch):
    sdk = Path(sys.prefix) / "Library/bin/ThermoRawFileReader"
    if not all((sdk / dll).is_file() for dll in builder.REFERENCES):
        pytest.skip("optional Thermo SDK is not installed")
    directory = tmp_path / "测试 & space"
    directory.mkdir()
    for dll in builder.REFERENCES:
        shutil.copy2(sdk / dll, directory)
    command = [sys.executable, "-B", builder.__file__, directory]
    jobs = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) for _ in range(3)]
    for job in jobs:
        message, _ = job.communicate(timeout=30)
        assert job.returncode == 0, message
    binary = directory / "Scmeta.Raw.dll"
    previous = binary.read_bytes()
    assert previous[:2] == b"MZ"
    accelerated = builder.build_reader(directory, v12=True)
    assert accelerated.name == "Scmeta.V12.Raw.dll" and accelerated.read_bytes()[:2] == b"MZ"
    assert binary.read_bytes() == previous
    broken = tmp_path / "ThermoBatch.cs"
    broken.write_text("invalid source")
    monkeypatch.setattr(builder, "SOURCE", broken)
    os.utime(binary, (1, 1))
    with pytest.raises(RuntimeError, match="build failed"):
        builder.build_reader(directory)
    assert binary.read_bytes() == previous
    assert not list(directory.glob(".scmeta-raw-*"))
