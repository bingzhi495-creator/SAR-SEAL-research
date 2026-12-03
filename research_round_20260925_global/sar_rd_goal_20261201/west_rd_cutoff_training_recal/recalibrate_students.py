"""Re-use cutoff student training with a July-only common-threshold calibration."""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_rd_cutoff_training_300"))
import train_cutoff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    names = ("lock.json", "results.json")
    if not args.verify and any((HERE / name).exists() for name in names):
        raise FileExistsError("Existing cutoff-training recalibration receipt")
    define = runpy.run_path(str(PUBLIC / "west_rd_nonship_recalibration/recalibrate.py"))["study"]
    calibration = partial(define, methods=train_cutoff.ARMS, widths=train_cutoff.WIDTHS,
                          protocol=HERE / "PROTOCOL_ZH.md")
    with TemporaryDirectory(prefix="west_cutoff_recal_", dir=args.data) as work:
        temp = Path(work)
        train_cutoff.run(args.project, args.data, temp, followup=calibration)
        if args.verify:
            digests = {}
            for name in names:
                data = (temp / name).read_bytes()
                if data != (HERE / name).read_bytes():
                    raise ValueError(f"Independent recall recalibration differs in {name}")
                digests[name] = sha256(data).hexdigest()
            (HERE / "verification.json").write_text(
                json.dumps(dict(byte_exact=digests, formal_confirmation_scored=False), indent=2) + "\n",
                encoding="utf8",
            )
        else:
            for name in names:
                (temp / name).replace(HERE / name)


if __name__ == "__main__":
    main()
