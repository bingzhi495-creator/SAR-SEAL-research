"""Replay one low-false-alarm ranking loss on the same West physical union."""

import argparse
from functools import partial
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

from objectives import RANKED_OBJECTIVES, mixed_loss


HERE = Path(__file__).resolve().parent
SIGNED_STUDY = HERE.parent / "west_rd_signed_union" / "study.py"
FILES = ("lock.json", "results.json")


def objective_loss(final_margin, _inherited_margin, labels, *, name):
    return mixed_loss(final_margin, labels, name)


def read_signed_study():
    spec = spec_from_file_location("west_signed_union_base", SIGNED_STUDY)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("arm", choices=RANKED_OBJECTIVES)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    artifacts = {name: HERE / f"{args.arm}_{name}" for name in FILES}
    if not args.verify and any(path.exists() for path in artifacts.values()):
        raise FileExistsError("Use --verify to preserve an existing objective run.")

    signed = read_signed_study()
    signed.configure_cpu()
    with TemporaryDirectory(prefix=f"{args.arm}_", dir=HERE) as work:
        output = Path(work)
        signed.run(args.project, args.data, output, loss_fn=partial(objective_loss, name=args.arm),
                   objective=args.arm, protocol=HERE / "PROTOCOL_ZH.md", fit_arms=("union_physical",))
        if args.verify:
            digests = {}
            for name, old_path in artifacts.items():
                verified = (output / name).read_bytes()
                if verified != old_path.read_bytes():
                    raise ValueError(f"{args.arm} replay differs in {old_path.name}.")
                digests[old_path.name] = sha256(verified).hexdigest()
            signed.shared.write(HERE / f"{args.arm}_verification.json", dict(
                byte_exact=digests, formal_confirmation_scored=False))
        else:
            for name, path in artifacts.items():
                (output / name).replace(path)


if __name__ == "__main__":
    main()

