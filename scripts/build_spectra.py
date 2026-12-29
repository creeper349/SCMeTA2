"""Build spectrum kernels or check the native Windows GUI components."""
from pathlib import Path
import argparse
from importlib.util import find_spec
import os
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scMM" / "file"
SOURCES = ("_spectra.pyx", "_centroids.pxi", "_overlap.pxi", "_spectrum_mad.pxi", "_sum_profile.h")


def _probe(binary, *, check=False):
    # Windows locks imported extensions until their process exits.
    code = """import importlib.util, sys
spec = importlib.util.spec_from_file_location('_spectra', sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.ScanBatch.eic, mod.ScanBatch.prepare_sum, mod.ScanBatch.add_tile, mod.legacy_max, mod.pulse_boundaries
mod.prepare_centroid, mod.centroid_eic, mod.spectrum_mad
"""
    return subprocess.run([sys.executable, "-I", "-B", "-c", code, binary], check=check,
                          stderr=None if check else subprocess.DEVNULL).returncode == 0


def check_gui(destination):
    """Check prepared files without installing packages or compiling anything."""
    sys.path.insert(0, str(ROOT))
    from scripts import build_denoise
    from scMM.file._acceleration import native_kernels
    from scMM.util._denoise_fast import status

    denoise = build_denoise.SRC / "_denoise_native.dll"
    for binary, sources in ((destination, SOURCES), (denoise, build_denoise.SOURCES)):
        if not binary.is_file() or any((binary.parent / name).stat().st_mtime_ns > binary.stat().st_mtime_ns
                                       for name in sources):
            sys.exit(f"[SCMeTA] {binary.name} is missing or outdated. Close SCMeTA and run setup_scmm.cmd.")
    native_kernels("native")
    info = status(backend="native")
    if not info["enabled"]:
        sys.exit("[SCMeTA] Native denoising is unavailable. Close SCMeTA and run setup_scmm.cmd.")
    print("[SCMeTA] Spectrum backend: C/Cython")
    print("[SCMeTA] Threaded scan kernels: ready")
    print("[SCMeTA] Denoising:", "C + AVX2" if info["avx2"] and info["mode"] == "asm" else "C")


def windows_tools():
    """Use installed tools first. Keep any missing build tools outside the runtime."""
    cache = ROOT / ".setup-cache" / "spectra"
    zig = shutil.which("zig")
    if not zig and not shutil.which("cl"):
        package = find_spec("ziglang")
        zig = (Path(package.origin).parent if package else cache / "ziglang") / "zig.exe"
    missing = []
    if not find_spec("Cython") and not (cache / "Cython").is_dir():
        missing.append("Cython>=3,<4")
    if zig and not Path(zig).is_file():
        missing.append("ziglang==0.14.1")
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(cache),
                        "--only-binary=:all:", "--no-deps", *missing], check=True)
    if cache.exists():
        os.environ["PYTHONPATH"] = os.pathsep.join([str(cache), os.environ.get("PYTHONPATH", "")])
    return zig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zig", type=Path, help="Path to zig.exe for Windows x64 without Visual Studio")
    parser.add_argument("--ensure", action="store_true", help="Skip a current extension with threaded scan kernels")
    parser.add_argument("--check", action="store_true", help="Check GUI kernels without making changes")
    args = parser.parse_args()
    destination = SRC / ("_spectra" + sysconfig.get_config_var("EXT_SUFFIX"))
    if args.check:
        return check_gui(destination)
    if args.ensure:
        if destination.is_file():
            built = destination.stat().st_mtime_ns
            if all((SRC / name).stat().st_mtime_ns <= built for name in SOURCES) and _probe(destination):
                return
            print("Updating the spectrum extension for threaded scan processing.", flush=True)
        if not args.zig and sysconfig.get_platform() == "win-amd64":
            args.zig = windows_tools()
    build = ROOT / "build" / "spectra"
    build.mkdir(parents=True, exist_ok=True)
    c = build / "_spectra.c"
    subprocess.run([sys.executable, "-m", "cython", "-3", str(SRC / "_spectra.pyx"), "-o", str(c)], check=True)
    binary = build / destination.name
    if args.zig:
        if sysconfig.get_platform() != "win-amd64":
            parser.error("--zig is for 64-bit Windows. Use the system compiler on this platform.")
        lib = Path(sys.base_prefix) / "libs" / f"python{sys.version_info.major}{sys.version_info.minor}.lib"
        subprocess.run([str(args.zig), "cc", "-shared", "-O3", "-mcpu=baseline", "-ffp-contract=off",
                        "-DNDEBUG", "-DMS_WIN64", "-I" + sysconfig.get_path("include"), "-I" + str(SRC),
                        str(c), str(lib), "-o", str(binary)], check=True, cwd=build)
    else:
        from setuptools import Extension
        from setuptools.dist import Distribution

        flags = ["/O2", "/fp:precise"] if os.name == "nt" else ["-O3", "-ffp-contract=off"]
        ext = Extension("_spectra", [str(c)], include_dirs=[str(SRC)], extra_compile_args=flags)
        cmd = Distribution({"ext_modules": [ext]}).get_command_obj("build_ext")
        cmd.build_temp = str(build / "temp")
        cmd.build_lib = str(build)
        cmd.force = True
        cmd.ensure_finalized()
        cmd.run()
    _probe(binary, check=True)
    binary.replace(destination)
    print(f"Installed {destination}")


if __name__ == "__main__":
    main()
