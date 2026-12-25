"""Build the optional in-place spectrum extension with Cython and a C compiler."""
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
    parser.add_argument("--ensure", action="store_true", help="Build only when the matching extension is missing")
    args = parser.parse_args()
    destination = SRC / ("_spectra" + sysconfig.get_config_var("EXT_SUFFIX"))
    if args.ensure:
        if destination.is_file():
            return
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
    subprocess.run([sys.executable, "-c", "import _spectra; print(_spectra.__file__)"], cwd=build, check=True)
    binary.replace(destination)
    print(f"Installed {destination}")


if __name__ == "__main__":
    main()
