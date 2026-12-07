"""Replay frozen public power scores on two known-object historical acquisitions."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SCALAR = PUBLIC / "opensar_range_doppler_dependence_readout"
INTAKE = PUBLIC / "opensar_2228_targeted_intake"
sys.path.insert(0, str(INTAKE))
import frozen_study as source
from geojoin import load_join

METHOD = runpy.run_path(str(SCALAR / "study.py"))
OLDER = runpy.run_path(str(PUBLIC / "opensar_swath_false_budget/study.py"))
PROTOCOL = "7a4cd8a476ecf445da1b23f37e961b5be8962dfa1c42feb75a9b0fe7aaf2c08c"
SCALAR_LOCK = "589307028fc6689508fb5f645f22f4a5489f914a6cb066556c10737ab633bb3a"


def archive():
    prior = json.loads((INTAKE / "frozen_receipt.json").read_bytes())
    common = source.study.COMMON
    data, label_proof = common["fetch"]("test_labels.tar.zst", common["LABEL_BYTES"])
    if label_proof != prior["source_labels"]:
        raise ValueError("Public label archive does not reproduce")
    labels = common["read_labels"](data)
    join = load_join(source.study.input_csv(), test_labels=labels)
    incoming = runpy.run_path(str(PUBLIC / "opensar_test_frozen_spectral_readout/study.py"))
    transport = source.RangedDownload(prior["source_url"], source.study.LIMIT)
    transport.deadline = time.monotonic() + 840
    prefix = source.study.CheckedPrefix(transport, source.study.LIMIT)
    prefix.deadline = transport.deadline
    try:
        picked, _, raw_counts, n, expected, stop = source.collect(incoming, prefix, labels, join)
    finally:
        transport.close()
    proof = prefix.proof()
    decoded = {m: {str(k): v for k,v in t.items()} for m,t in raw_counts.items()}
    if (n != expected or n != 220 or decoded != prior["decoded"]
            or proof["prefix_sha256"] != prior["prefix_sha256"]
            or proof["actual_compressed_bytes"] != prior["actual_compressed_bytes"]):
        raise ValueError(f"Public archive {stop}: {n}/{expected}, "
                         f"{proof['actual_compressed_bytes']} bytes, {transport.retries} retries")
    return picked, proof | {"decoded": decoded, "transport_requests": transport.ranges_opened,
                            "transport_retries": transport.retries, "stop": stop}


def report(rows, cuts):
    results = {}
    for name in METHOD["MODES"]:
        data = METHOD["result"](rows, name, cuts[name])
        scores, y = METHOD["numeric"](rows, name)
        curve = OLDER["staircase"](scores, y.astype(int))
        data["retrospective_joint_limits"] = OLDER["budget_record"](
            curve, int(y.sum()), int((~y).sum()))
        results[name] = data
    return results


def execute(out):
    if sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest() != PROTOCOL:
        raise ValueError("Registered protocol differs")
    locked = (SCALAR / "calibration.json").read_bytes()
    if sha256(locked).hexdigest() != SCALAR_LOCK:
        raise ValueError("Frozen scalar threshold differs")
    cuts = json.loads(locked)["thresholds"]
    print("Scalar thresholds verified. Reading complete public archive.", flush=True)
    picked, quality = archive()
    prior = json.loads((PUBLIC / "opensar_swath_false_budget/receipt.json").read_bytes())
    result = {}
    for scene, groups in picked.items():
        entries = list(groups["all"].values())
        result[scene] = {}
        for center in (0, 1):
            rows = [(scene, row[2].split("/")[0], row[1],
                     METHOD["measure"](row[3][center:center + 128], 0.0)) for row in entries]
            scopes = {"all": rows} | {k: [r for r in rows if r[1] == k] for k in ("1","2","3")}
            results = {tag: report(batch, cuts) for tag, batch in scopes.items()}
            earlier = prior["scenes"][scene][str(center)]["threshold_comparisons"]
            counts = (results["all"]["old_brightness"]["ships"], results["all"]["old_brightness"]["explicit_nonships"])
            known = prior["scenes"][scene][str(center)]
            if counts != (known["ships"], known["explicit_nonships"]):
                raise ValueError("Old unique-object population did not reproduce")
            references = {arm: {"locked5": item["global"]["locked"]["5"],
                                "selected_swaths5": item["global"]["by_selected_swath_5pct"]}
                          for arm, item in earlier.items()}
            result[scene][str(center)] = {"scalar": results, "previous_learned": references}
    package = quality | {"scalar_validation_lock_sha256": SCALAR_LOCK, "protocol_sha256": PROTOCOL,
                         "training_updates": 0, "formal_scored_water_km2": 0,
                         "historical_results": result}
    out.write_text(json.dumps(package, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf8", newline="\n")
    print("Confirmed all 220 waveforms and frozen three-score replay.", flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    execute(p.parse_args().receipt)
