"""Apply unchanged nine-track aperture fits to the labelled OpenSAR TEST objects."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ARM_DIR = PUBLIC/"west_mixed_aperture_phase_transport"
SOURCE_DIR = PUBLIC/"opensar_test_frozen_spectral_readout"


def run(project, data):
    trial = runpy.run_path(str(ARM_DIR/"study.py"))
    source = runpy.run_path(str(SOURCE_DIR/"study.py"))
    library = runpy.run_path(str(PUBLIC/"opensar_test_vh_prefix_rd/study.py"))
    spectra = runpy.run_path(str(PUBLIC/"rd_disjoint_spectral_rank/study.py"))
    read = source["read_json"]
    models, fit = trial["fit_models"](project, data, read)
    published = read(ARM_DIR/"fit.json")
    if fit != published:
        raise ValueError("Published fixed models and operating points did not reproduce")
    raw, labels, initial, waveform = source["public_inputs"](library)
    product = initial["mother_product"]
    assert all(product not in cohort["products"] for cohort in fit["training_catalogue"].values())
    assert all("20200126" not in key for key in fit["training_catalogue"])
    upstream, origin = source["published_roles"](project, product)
    groups, census, overlap = source["examples"](raw, labels, initial, library, upstream)
    table = {}
    for name, rows in groups.items():
        known = np.array([r[1] for r in rows], dtype=int)
        if name == "all_45_arrays":
            assert (sum(known), len(known)-sum(known)) == (11,16)
        per_center = {}
        for shift in (0,1):
            source_waves = [r[3][shift:shift+128,12:21] for r in rows]
            by_width = {}
            for width in trial["LENGTHS"]:
                signals = [trial["feature_sets"](trial["central"](w, width)) for w in source_waves]
                if any(x is None for x in signals):
                    raise ValueError("Noncommon physical support between the frozen branches")
                decisions, outcome = {}, {}
                for arm in trial["ARMS"]:
                    predict, cut, _ = models[width][arm]
                    z = predict(np.stack([x[arm] for x in signals])) if signals else np.array([])
                    decisions[arm] = z>=cut
                    rank = spectra["rank_counts"](known,z)
                    rank["auc"] = (rank["wins"]+.5*rank["ties"])/rank["pairs"] if rank["pairs"] else None
                    outcome[arm] = dict(point=source["threshold_counts"](known,z,cut), ranks=rank)
                for arm in ("closure","rolled"):
                    a, b = decisions[arm], decisions["power"]
                    outcome[arm]["vs_power"] = {
                        str(label): dict(gained=int(((known==label)&a&~b).sum()),
                                         lost=int(((known==label)&~a&b).sum())) for label in (0,1)}
                by_width[str(width)] = outcome
            per_center[str(shift)] = by_width
        table[name] = per_center
    return dict(source_product=product, searched_sea_km2=0, test_crops=45, tests_acquisitions=1,
                scorer_cohort=fit["common_population"], fit_sha256=sha256((ARM_DIR/"fit.json").read_bytes()).hexdigest(),
                origin=origin, waveform=waveform, label_receipt=initial["labels"],
                labels_checked=census, overlapping_prefix_identities=overlap, tests=table,
                new_fit_updates_on_test=0, formal_confirmation_scored=False)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for label in ("project","data","output"):
        parser.add_argument(label,type=Path)
    args = parser.parse_args()
    result = run(args.project.resolve(),args.data.resolve())
    args.output.write_bytes((json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf8"))
