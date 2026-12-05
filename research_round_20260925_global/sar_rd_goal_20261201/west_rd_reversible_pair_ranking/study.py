"""Train and replay one preregistered RD ranking arm, using the existing physical union."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from objective import PairObjective, RESIDUAL_HALF_WIDTH


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "west_rd_signed_union" / "study.py"
MODES = ("all_pairs", "reversible_pairs")
FILES = ("lock.json", "results.json")


def quarter_readout(values, _margin, _supports):
    return 0.25 * values, {"scale": 0.25}


def run(project, data, mode, verify):
    artifacts = {name: HERE / f"{mode}_{name}" for name in FILES}
    if not verify and any(path.exists() for path in artifacts.values()):
        raise FileExistsError("Use --verify to preserve the original replay.")

    spec = spec_from_file_location("west_signed_union_base", ORIGINAL)
    signed = module_from_spec(spec)
    spec.loader.exec_module(signed)
    signed.configure_cpu()
    if signed.WIDTH != RESIDUAL_HALF_WIDTH:
        raise ValueError("The registered residual width has changed")

    objective = PairObjective(reversible=mode == "reversible_pairs")
    fit = signed.fit

    def fit_and_record(*args, **kwargs):
        models, receipt = fit(*args, **kwargs)
        if len(receipt["exposure"]) * receipt["updates"] != objective.batches:
            raise ValueError("Pair accounting must cover each fitted update")
        receipt["pair_accounting"] = objective.receipt()
        return models, receipt

    with TemporaryDirectory(prefix=f"{mode}_", dir=HERE) as work:
        output = Path(work)
        with patch.object(signed, "fit", fit_and_record):
            signed.run(project, data, output, loss_fn=objective, objective=mode,
                       protocol=HERE / "PROTOCOL_ZH.md", fit_arms=("union_physical",),
                       union_readouts={"physical_quarter": quarter_readout})
        if verify:
            digests = {}
            for name, artifact in artifacts.items():
                payload = (output / name).read_bytes()
                if payload != artifact.read_bytes():
                    raise ValueError(f"{mode} verification changed {name}")
                digests[artifact.name] = sha256(payload).hexdigest()
            signed.shared.write(HERE / f"{mode}_verification.json",
                                dict(byte_exact=digests, formal_confirmation_scored=False))
        else:
            for name, artifact in artifacts.items():
                (output / name).replace(artifact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.project, args.data, args.mode, args.verify)
