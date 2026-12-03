"""Test an explicit nominal optimizer-update count on the existing RD head."""
import argparse
from fractions import Fraction
from functools import cache, partial
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
for folder in ("west_rd_cutoff_training_300", "west_rd_nonship_recalibration"):
    sys.path.insert(0, str(PUBLIC / folder))

import recalibrate
import train_cutoff

FITTING_OBJECTS = 167
REFERENCES = {
    "fm-detr": (13_689, 32, 100, "", "PROTOCOL_ZH.md"),
    "esa": (405, 16, 300, "esa_", "ESA_PROTOCOL_ZH.md"),
}


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


def study(r, cfar, early, late, cut, support, training, output, *, reference):
    images, batch_size, epochs, _, protocol = reference
    updates = ceil(images / batch_size) * epochs
    details = training["details"]
    if (details["updates"] != updates
            or details["sample_slots"] != updates * train_cutoff.BATCH
            or details["equivalent_exposures"] != updates * train_cutoff.BATCH / FITTING_OBJECTS
            or details["parameters"] != 337):
        raise ValueError("The update-count study did not use the predeclared budget.")
    cached_late = cache(late)
    recalibrate.study(
        r, cfar, early, cached_late, cut, support, training, output,
        methods=train_cutoff.ARMS, widths=train_cutoff.WIDTHS,
        protocol=HERE / protocol,
    )

    report_file = output / "results.json"
    report = json.loads(report_file.read_text(encoding="utf8"))
    area, ships = r.engine.SCOPES["full"]
    engine = r.engine.earlier_score
    report["common_half"] = {}
    for method in train_cutoff.ARMS:
        ranking, _ = recalibrate.confirm.ranked(
            r, cached_late(), "stacked", method, .5, cut,
        )
        target = cfar.prefix_metrics(ranking, ceil(.8 * ships))[1]
        report["common_half"][method] = {
            "at_inherited_threshold": engine.snapshot(ranking, cut, ships, area),
            "retrospective_same_recall": engine.snapshot(ranking, target, ships, area),
        }
    report["reference_update_assumption"] = {
        "fit_images": images,
        "effective_batch_size": batch_size,
        "maximum_epochs": epochs,
        "each_epoch_partial_update": True,
        "nominal_updates": updates,
        "actual_updates_verified": False,
    }
    save_json(report_file, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--reference", choices=REFERENCES, default="fm-detr")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    reference = REFERENCES[args.reference]
    images, batch_size, epochs, prefix, _ = reference
    updates = ceil(images / batch_size) * epochs
    names = ("lock.json", "results.json")
    if not args.verify and any((HERE / (prefix + name)).exists() for name in names):
        raise FileExistsError("Existing update-count study results")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    exposure_rounds = Fraction(updates * train_cutoff.BATCH, FITTING_OBJECTS)
    with TemporaryDirectory(prefix="west_rd_update_count_", dir=args.data) as scratch:
        work = Path(scratch)
        train_cutoff.run(
            args.project, args.data, work, followup=partial(study, reference=reference),
            exposure_rounds=exposure_rounds,
        )
        if args.verify:
            digests = {}
            for name in names:
                payload = (work / name).read_bytes()
                if payload != (HERE / (prefix + name)).read_bytes():
                    raise ValueError(f"Independent repeat differs in {name}")
                digests[name] = sha256(payload).hexdigest()
            save_json(HERE / (prefix + "verification.json"), {
                "byte_exact": digests, "formal_confirmation_scored": False,
            })
        else:
            for name in names:
                (work / name).replace(HERE / (prefix + name))


if __name__ == "__main__":
    main()
