"""Compile the Collective-Influence executable (CI.exe) that CI_L1/L2/L3 call.

``CI.exe`` is git-ignored (``*.exe``), so a fresh clone cannot run the CI methods
until it is built. ``CI_HEAP.c`` and its Makefile ship with the repository, so any
C compiler works; on Windows this is the MinGW gcc that also builds the classic
``CI.exe`` referenced in the papers.

    python scripts/build_ci.py
    python scripts/build_ci.py --cc "D:/msys64/mingw64/bin/gcc.exe"
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "network_dismantling" / "CI" / "CI_HEAP.c"
TARGET = ROOT / "network_dismantling" / "CI" / "CI.exe"


def find_cc(explicit):
    for candidate in filter(None, (explicit, shutil.which("gcc"), shutil.which("cc"),
                                   r"D:\Program Files (x86)\mingw64\bin\gcc.exe",
                                   r"C:\msys64\mingw64\bin\gcc.exe")):
        if Path(candidate).exists():
            return str(candidate)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default=None, help="C compiler to use")
    parser.add_argument("--force", action="store_true", help="rebuild even if present")
    args = parser.parse_args()

    if TARGET.exists() and not args.force:
        print(f"already built: {TARGET} ({TARGET.stat().st_size} bytes); use --force to rebuild")
        return

    compiler = find_cc(args.cc)
    if compiler is None:
        raise SystemExit("no C compiler found; install gcc/MinGW or pass --cc")

    command = [compiler, str(SOURCE), "-O3", "-std=c11", "-lm", "-o", str(TARGET)]
    print("building:", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("compile failed:\n" + (result.stderr or result.stdout)[-1500:])
    print(f"built {TARGET} ({TARGET.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
