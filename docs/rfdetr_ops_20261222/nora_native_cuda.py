"""Extract ROH point scores from joint detector captures rendered in default CUDA mode.

Use the nora_points CLI and its full joint-rank and confidence checks. If a
CPU raster differs, rerender that single plane with the original default
CUDA settings and accept it only after exact binary equality.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nora_points
from nora_tta_cuda import fused_posterior

# This hook is installed in the parent and each Windows spawn worker.
nora_points.nora.posterior = fused_posterior
if __name__ == "__main__":
    nora_points.main()
