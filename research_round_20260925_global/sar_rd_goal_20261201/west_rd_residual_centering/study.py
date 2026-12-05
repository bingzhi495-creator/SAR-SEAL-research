"""Replay identical West RD weights with unlabeled scene-wise residual centering."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

from centering import READOUTS
from fixed_shrink import FIXED_READOUTS, choose_early


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SIGNED = PUBLIC / "west_rd_signed_union"
TAIL = PUBLIC / "west_rd_tail_objective"
FILES = ("lock.json", "results.json")


def import_file(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checked_original(signed, output, model, added):
    prior = SIGNED if model == "point" else TAIL
    prefix = "" if model == "point" else "both_tails_"
    frozen = signed.base.read(prior / f"{prefix}lock.json")
    results = signed.base.read(prior / f"{prefix}results.json")

    lock = signed.base.read(output / "lock.json")
    scored = signed.base.read(output / "results.json")
    fit = lock["training"]
    old_fit = frozen["training"]
    for key in fit.keys() - {"fitted_arms", "last_batch_losses"}:
        assert fit[key] == old_fit[key], key
    assert fit["last_batch_losses"]["union_physical"] == old_fit["last_batch_losses"]["union_physical"]
    for name in lock["arms"]:
        if name not in added:
            assert lock["calibration"][name] == frozen["calibration"][name], name
            assert scored["report"][name] == results["report"][name], name
    for day, counts in scored["coverage"].items():
        assert {k: v for k, v in counts.items() if k != "union_readouts"} == results["coverage"][day], day
    print(f"{model}: original fit, surveillance coverage and all unmodified scores reproduced.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", choices=("point", "both_tails"))
    parser.add_argument("--fixed", action="store_true", help="compare fixed factors with an early-only selection")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    label = f"{args.model}_fixed" if args.fixed else args.model
    artifacts = {name: HERE / f"{label}_{name}" for name in FILES}
    if not args.verify and any(path.exists() for path in artifacts.values()):
        raise FileExistsError("Use --verify for a previously completed model replay.")
    signed = import_file("west_signed_centered_base", SIGNED / "study.py")
    signed.configure_cpu()
    loss_fn = signed.point_loss
    if args.model == "both_tails":
        objectives = import_file("west_rank_losses_for_centering", TAIL / "objectives.py")

        def loss_fn(final_margin, _inherited_margin, target):
            return objectives.mixed_loss(final_margin, target, "both_tails")
    readouts = FIXED_READOUTS if args.fixed else READOUTS
    protocol = HERE / ("FIXED_PROTOCOL_ZH.md" if args.fixed else "PROTOCOL_ZH.md")
    with TemporaryDirectory(prefix=f"{label}_", dir=HERE) as scratch:
        output = Path(scratch)
        signed.run(args.project, args.data, output, loss_fn=loss_fn,
                   objective=label if args.fixed else f"{args.model}_centering", protocol=protocol,
                   fit_arms=("union_physical",), union_readouts=readouts,
                   select_early=choose_early if args.fixed else None)
        checked_original(signed, output, args.model, readouts)
        if args.verify:
            fingerprints = {}
            for name, existing in artifacts.items():
                body = (output / name).read_bytes()
                if body != existing.read_bytes():
                    raise ValueError(f"{args.model} replay differs at {existing.name}.")
                fingerprints[existing.name] = sha256(body).hexdigest()
            signed.shared.write(HERE / f"{label}_verification.json",
                                dict(byte_exact=fingerprints, original_readouts_reproduced=True,
                                     formal_confirmation_scored=False))
        else:
            for name, existing in artifacts.items():
                (output / name).replace(existing)


if __name__ == "__main__":
    main()

