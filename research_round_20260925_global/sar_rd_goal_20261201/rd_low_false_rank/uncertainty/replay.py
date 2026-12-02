"""Check every threshold of the new scores under optimistic reference identities."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "rd_label_uncertainty_frontier"))
import frontier

BANKS = {
    "ordinary": ("rd_low_false_rank/{date}_calls.npz", "ordinary"),
    "pointwise": ("rd_low_false_rank/{date}_calls.npz", "pointwise"),
    "all_pairs": ("rd_low_false_rank/{date}_calls.npz", "all_pairs"),
    "hard_tail": ("rd_low_false_rank/{date}_calls.npz", "hard_tail"),
    "half": ("blend/{date}_calls.npz", "half"),
    "three_quarters": ("blend/{date}_calls.npz", "three_quarters"),
    "dualpol_center": ("rd_masked_patch_rank/{date}_calls.npz", "center"),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    frontier.HERE = HERE
    frontier.BANKS = BANKS
    frontier.audit(args.data)
