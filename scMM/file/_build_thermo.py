"""Build the optional Thermo RAW batch reader with the Windows .NET compiler."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


SOURCE = Path(__file__).with_name("ThermoBatch.cs")
V12_SOURCE = Path(__file__).with_name("ThermoBatchV12.cs")
REFERENCES = ("ThermoFisher.CommonCore.Data.dll", "ThermoFisher.CommonCore.RawFileReader.dll")
COMPILER = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"


def build_reader(assembly_dir: Path, *, v12=False) -> Path:
    directory = Path(assembly_dir).resolve()
    source = V12_SOURCE if v12 else SOURCE
    target = directory / ("Scmeta.V12.Raw.dll" if v12 else "Scmeta.Raw.dll")
    references = [directory / name for name in REFERENCES]
    latest = max(path.stat().st_mtime_ns for path in [source, *references])

    def current():
        return target.is_file() and target.stat().st_mtime_ns >= latest

    if current():
        return target
    if not COMPILER.is_file():
        raise FileNotFoundError(f"Windows .NET compiler unavailable: {COMPILER}")

    # Several file workers may start together. Closing the handle releases the lock.
    import msvcrt
    with (directory / ".scmeta-raw.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        if current():
            return target
        with TemporaryDirectory(dir=directory, prefix=".scmeta-raw-") as work:
            staged = Path(work) / target.name
            result = subprocess.run(
                [str(COMPILER), "/nologo", "/utf8output", "/target:library", "/optimize+", "/platform:x64",
                 f"/out:{staged}", *(f"/reference:{dll}" for dll in references), str(source)],
                capture_output=True, encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if result.returncode:
                raise RuntimeError(f"Thermo RAW build failed. {(result.stdout + result.stderr).strip()}")
            staged.replace(target)
    return target


if __name__ == "__main__":
    try:
        print(f"[SCMeTA] Thermo C# reader ready: {build_reader(Path(sys.argv[1]))}")
        if os.getenv("SCMM_V12", "1").lower() not in {"0", "false", "off"}:
            print(f"[SCMeTA] Thermo V12 reader ready: {build_reader(Path(sys.argv[1]), v12=True)}")
    except (OSError, RuntimeError) as error:
        print(f"[SCMeTA] {error}")
        sys.exit(1)
