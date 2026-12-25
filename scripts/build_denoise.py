"""Build the optional Windows x64 denoising DLL from C and AVX2 assembly."""
from argparse import ArgumentParser
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scMM" / "util"


def zig_path():
    if path := shutil.which("zig"):
        return Path(path)
    package = find_spec("ziglang")
    cache = ROOT / ".setup-cache" / "spectra"
    return (Path(package.origin).parent if package else cache / "ziglang") / "zig.exe"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--zig", type=Path, help="Path to zig.exe")
    parser.add_argument("--ensure", action="store_true", help="Skip a current DLL")
    args = parser.parse_args()
    if sysconfig.get_platform() != "win-amd64":
        parser.error("Native denoising requires 64-bit Windows on x86.")
    sources = [SRC / "_denoise_native.c", SRC / "_denoise_step.S"]
    inputs = [*sources, SRC / "_denoise_median.h", Path(__file__)]
    destination = SRC / "_denoise_native.dll"
    if args.ensure and destination.exists() and all(
            path.stat().st_mtime <= destination.stat().st_mtime for path in inputs):
        return
    zig = (args.zig or zig_path()).resolve()
    if args.ensure and not args.zig and not zig.is_file():
        cache = ROOT / ".setup-cache" / "spectra"
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(cache),
                        "--only-binary=:all:", "--no-deps", "ziglang==0.14.1"], check=True)
        zig = cache / "ziglang" / "zig.exe"
    if not zig.is_file():
        parser.error("Install ziglang==0.14.1 or supply --zig <path to zig.exe>.")
    build = ROOT / "build" / "denoise"
    build.mkdir(parents=True, exist_ok=True)
    binary = build / destination.name
    subprocess.run([zig, "cc", "-shared", "-O3", "-mcpu=baseline", "-fno-fast-math",
                    "-ffp-contract=off", "-DNDEBUG", *sources, "-o", binary],
                   check=True, cwd=build)
    binary.replace(destination)
    print(f"Installed {destination}")


if __name__ == "__main__":
    main()
