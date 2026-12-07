"""Test the previously locked adjacent-range rules at a distinct public OpenSAR mother scene."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
COMP = runpy.run_path(str(PUBLIC / "opensar_crossfit_range_competition/study.py"))
BASE = COMP["BASE"]
GEO = BASE["GEO"]
FRONTIER = PUBLIC / "opensar_iw3_score_pair_frontier"
PREVIOUS = PUBLIC / "opensar_test_frozen_spectral_readout"
PREFIX = PUBLIC / "opensar_test_vh_prefix_rd"
PINNED_CUTOFFS = "1e57c0a5e6950ff01d8f853cdcaef6bd6c3979d40e2e1358a759e9f5cbeefea6"


def run(project, data):
    cal_file = PUBLIC / "opensar_crossfit_range_competition/calibration.json"
    cal_bytes = cal_file.read_bytes()
    if sha256(cal_bytes).hexdigest() != PINNED_CUTOFFS:
        raise ValueError("Original working-point archive does not match")
    calibration = json.loads(cal_bytes)
    cutoffs = calibration["rules"]
    parent = BASE["read_lock"]("opensar_iw3_exposure_weighting", BASE["PARENT_SHA"])
    original = BASE["read_lock"]("opensar_iw3_score_pair_frontier",
                   "54f515dae7d356bd10a418b68a9ac1f23460c086d3ccffddbb5f93bfbd8d6ced")["original_5pct_single_cut"]
    original = {key: original[key] for key in (COMP["CNN"], COMP["CONCENTRATION"])}
    train = GEO["INTAKE"]["cohort"](project, data)
    model, weights = BASE["model_state"](train, parent)
    if weights != calibration["originating_cnn_fit_sha256"]:
        raise ValueError("Original three CNN model fingerprints do not match")
    source = runpy.run_path(str(PREVIOUS / "study.py"))
    library = runpy.run_path(str(PREFIX / "study.py"))
    raw, labels, native, wave_receipt = source["public_inputs"](library)
    mother = native["mother_product"]
    if not mother.endswith("_4681") or mother in {r.product for r in train.original + train.added}:
        raise ValueError("Expected the disjoint public author test mother")
    upstream, identity_receipt = source["published_roles"](project, mother)
    examples, audit, overlap = source["examples"](raw, labels, native, library, upstream)
    rows = examples["all_45_arrays"]
    roles = np.array([r[1] == 1 for r in rows])
    if (int(roles.sum()), len(roles)) != (11, 27):
        raise ValueError("The 11 vessel / 16 explicit nonship denominators do not match")
    results = {}
    for shift in (0, 1):
        # Legacy spectra require the same local deramp scalar convention as the author-test path.
        processed = [(mother, "1", row[1], COMP["features"](row[3][shift:shift+128], 0.)) for row in rows]
        scores = COMP["score"](processed, model)
        fixed = BASE["report_lock"](scores, roles, cutoffs, original)
        baseline = scores[COMP["CNN"]] >= original[COMP["CNN"]]
        changes = {key: GEO["changes"](roles, baseline, COMP["decision"](scores, rule)) for key, rule in cutoffs.items()}
        results[str(shift)] = {"fixed": fixed, "changes_vs_original_cnn": changes}
    return {"formal_scoreable_water_km2": 0, "source_mother": mother, "test_crops": 45,
            "pre-existing_cuts_sha256": PINNED_CUTOFFS, "three_baseline_weight_sha256": weights,
            "protocol_sha256": sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "read_receipt": wave_receipt, "label_receipt": native["labels"], "public_label_identity_receipt": identity_receipt,
            "selection_audit": audit, "overlapping_positions_in_partial_prefixes": overlap,
            "evaluated": results, "retuned_cutoffs": 0, "object_scores_written": 0}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(f"Results: {BASE['dump'](args.output, run(args.project, args.data))}", flush=True)
