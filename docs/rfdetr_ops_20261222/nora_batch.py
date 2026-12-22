"""Carry the original FIT109 ROH calibrations to a closed DEV705 capture.

Use the same Python runtime as the detector with --root INPUTS --archive HRSID.zip
--old PREVIOUS_EXPERIMENT --capture EXPORT --folder NEW_OUTPUT. For the original
5202 screening run alone, also specify --patch HISTORICAL_PROBABILITY_RECEIPT.
Each invocation preserves its own native, edited and point-level predictions.
"""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "old", "capture", "folder"):
        p.add_argument("--"+key, required=True)
    p.add_argument("--patch")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--cuda-repair", action="store_true")
    a = p.parse_args()
    if a.workers < 1:
        p.error("Use one or more workers")

    def run(stage, args):
        command = [sys.executable, "-I", "-B", "-X", "utf8",
                   str(Path(__file__).with_name(stage+".py")), "--workers", str(a.workers)]
        subprocess.run(command + args, check=True)

    extraction = ["--root", a.root, "--archive", a.archive, "--capture", a.capture,
                  "--out", a.folder, "--old", a.old]
    grid = ["--old", a.old, "--folder", a.folder]
    if a.patch:
        extraction.extend(["--patch", a.patch])
    else:
        grid.extend(["--names", "raw", "su5217", "su5218", "su5219", "mean8", "meanF", "free45"])
        if a.cuda_repair:
            extraction.append("--cuda-repair")
    run("nora_points", extraction)
    run("nora_grid", grid)
    run("nora_score", ["--root", a.root, "--folder", a.folder])


if __name__ == "__main__":
    main()
