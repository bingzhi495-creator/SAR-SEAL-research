"""Replay the West three-seed residuals with equal-energy reweighting."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from spread import WEIGHT_READOUTS


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
CENTER = PUBLIC / "west_rd_residual_centering"
FILES = ("lock.json", "results.json")


def dependencies():
    sys.path.insert(0, str(CENTER))
    try:
        spec = spec_from_file_location("west_center_for_spread", CENTER / "study.py")
        center = module_from_spec(spec)
        spec.loader.exec_module(center)
    finally:
        sys.path.remove(str(CENTER))
    return center


def verify_fixed(signed, run, model):
    previous_lock = signed.base.read(CENTER / f"{model}_fixed_lock.json")
    previous = signed.base.read(CENTER / f"{model}_fixed_results.json")
    lock = signed.base.read(run / "lock.json")
    result = signed.base.read(run / "results.json")
    assert lock["calibration"]["fixed_quarter"] == previous_lock["calibration"]["times_one_quarter"]
    assert result["report"]["fixed_quarter"] == previous["report"]["times_one_quarter"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", choices=("point", "both_tails"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    paths = {name: HERE / f"{args.model}_{name}" for name in FILES}
    if not args.verify and any(path.exists() for path in paths.values()):
        raise FileExistsError("Use --verify to preserve previously evaluated readouts.")
    center = dependencies()
    signed = center.import_file("west_signed_spread", center.SIGNED / "study.py")
    signed.configure_cpu()
    loss_fn = signed.point_loss
    if args.model == "both_tails":
        objective = center.import_file("west_losses_for_seed_spread", center.TAIL / "objectives.py")

        def loss_fn(final_margin, _inherited_margin, labels):
            return objective.mixed_loss(final_margin, labels, "both_tails")

    with TemporaryDirectory(prefix=f"{args.model}_", dir=HERE) as scratch:
        stage = Path(scratch)
        signed.run(args.project, args.data, stage, loss_fn=loss_fn, objective=f"{args.model}_spread",
                   protocol=HERE / "PROTOCOL_ZH.md", fit_arms=("union_physical",), union_readouts=WEIGHT_READOUTS)
        center.checked_original(signed, stage, args.model, WEIGHT_READOUTS)
        verify_fixed(signed, stage, args.model)
        if args.verify:
            hashes = {}
            for name, path in paths.items():
                data = (stage / name).read_bytes()
                assert data == path.read_bytes(), name
                hashes[path.name] = sha256(data).hexdigest()
            signed.shared.write(HERE / f"{args.model}_verification.json",
                                dict(byte_exact=hashes, formal_confirmation_scored=False, fixed_reference_verified=True))
        else:
            for name, path in paths.items():
                (stage / name).replace(path)


if __name__ == "__main__":
    main()

