"""Replay a location-reserved OpenSAR IW3 comparison with a common VAL lock."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys
import tarfile
from xml.etree import ElementTree

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
import zstandard


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
INTAKE = runpy.run_path(str(PUBLIC / "opensar_train_iw3_nonship_intake/intake.py"))
REFERENCE = runpy.run_path(str(PUBLIC / "rd_disjoint_spectral_rank/study.py"))
VAL_SHA = "5abe968a54ad6fc863ab39ef7e7acfa1e2a11cfb9563e9f02d616a15ec64b3fe"
HOLD = {"7727", "ABAE"}
MODES = ("zero", "average", "brightness")
BUDGETS = (1, 5, 10)


def val_labels(project):
    body = INTAKE["verified_bytes"](project / "engineering_local/val_labels.tar.zst", VAL_SHA)
    labels = {}
    with zstandard.ZstdDecompressor().stream_reader(BytesIO(body)) as payload:
        with tarfile.open(fileobj=payload, mode="r|") as archive:
            for member in archive:
                if member.isfile():
                    match = INTAKE["MEMBER"].fullmatch(member.name)
                    if match is None or match[1] in labels or member.size > 70_000:
                        raise ValueError("Unexpected author validation archive member")
                    labels[match[1]] = ElementTree.parse(archive.extractfile(member)).getroot()
    if len(labels) != 311 or {INTAKE["product"](label)[-4:] for label in labels.values()} != {"CD9E", "710B"}:
        raise ValueError("Unexpected author validation release")
    return labels


def geometry_union(labels):
    polys = []
    for label in labels:
        corners = label.find("ProcessingData/Corner_Coord")
        lon, lat = [list(map(float, corners.findtext(p).split())) for p in ("Longitude", "Latitude")]
        poly = Polygon(zip(lon, lat))
        if not poly.is_valid or poly.is_empty:
            raise ValueError("Invalid published footprint")
        polys.append(poly)
    return unary_union(polys)


def spatial(project, validation):
    training = INTAKE["label_map"](project).values()
    train = geometry_union(label for label in training if INTAKE["product"](label)[-4:] not in HOLD)
    calibration = geometry_union(validation.values())
    held = {mother: geometry_union(label for label in training if INTAKE["product"](label).endswith(mother))
            for mother in sorted(HOLD)}
    signature = {key: {"fit_footprint_intersects": value.intersects(train),
                       "author_val_footprint_intersects": value.intersects(calibration)} for key, value in held.items()}
    if any(any(fields.values()) for fields in signature.values()) or held["7727"].intersects(held["ABAE"]):
        raise ValueError("An internal test footprint touches another test, fit or threshold footprint")
    return signature


def calibration_rows(project, labels):
    products = {INTAKE["product"](label) for label in labels.values()}
    catalog = INTAKE["reference_catalog"](project, products)
    files = {INTAKE["NATIVE"].fullmatch(f.name)[7]: f
             for f in (project / "weak_ranking/val_private").glob("*-vh-*-VD_*_rescaled.npy")}
    if set(files) != set(labels):
        raise ValueError("Expected the 311 ordinary author validation VH arrays")
    sys.path.insert(0, str(project))
    from rc_geolocation import ChipGeometry

    groups = {}
    for chip, label in sorted(labels.items(), key=lambda value: int(value[0])):
        mother, swath = INTAKE["product"](label), label.findtext("SARData/SLCSwath")
        objects = [obj for obj in label.findall(".//List_of_ships/Ship")
                   if obj.findtext("Is_Vessel", "").upper() in {"TRUE", "FALSE"}
                   and obj.findtext("Confidence", "").upper() in INTAKE["HIGH_MEDIUM"]]
        if not objects:
            continue
        raw, geometry = INTAKE["native_input"](files[chip], chip, label, ChipGeometry.from_metadata,
                                               project / "engineering_local/safe_annotations")
        for obj in objects:
            point = obj.find("Centroid_Position")
            source_key = INTAKE["label_key"](mother, swath, point.findtext("Latitude"), point.findtext("Longitude"))
            if source_key not in catalog or catalog[source_key][1] not in {"TRUE", "FALSE"}:
                continue
            identity, role, _ = INTAKE["identify"](catalog, mother, swath, obj)
            key = mother, identity
            if key not in groups:
                center = INTAKE["center_of"](obj)
                signal, _, _ = INTAKE["extract"](raw, geometry, *center)
                if signal is not None:
                    rate, prf = REFERENCE["azimuth_rate"](geometry, label, center[1])
                    dwell = 40 / prf
                    features = REFERENCE["feature_sets"](signal[:128], rate * dwell * dwell)
                    groups[key] = mother, swath, int(role == "TRUE"), features
    rows = list(groups.values())
    if Counter(row[2] for row in rows) != {0: 111, 1: 87} or any(row[1:3] == ("3", 0) for row in rows):
        raise ValueError("Nominal validation reference or IW3 blind condition did not reproduce")
    return rows


def summarize(y, score, cutoff):
    keep = score >= cutoff
    return {"ships": int(y.sum()), "nonships": int((~y).sum()),
            "tp": int(np.sum(y & keep)), "fp": int(np.sum(~y & keep))}


def ranking(y, score):
    return REFERENCE["rank_counts"](y, score)


def lock(y, score, mother, budget):
    limits = []
    for key in sorted(set(mother)):
        negative = np.sort(score[~y & (mother == key)])[::-1]
        count = len(negative) * budget // 100
        limits.append(np.nextafter(negative[count], np.inf))
    return float(max(limits))


def changes(y, before, after):
    return {name: {"gain": int(np.sum(role & ~before & after)),
                   "loss": int(np.sum(role & before & ~after))}
            for name, role in (("ship", y), ("nonship", ~y))}


def study(project, data):
    validation = val_labels(project)
    areas = spatial(project, validation)
    selected = INTAKE["cohort"](project, data)
    old = [r for r in selected.original if r.product[-4:] not in HOLD]
    extra = [r for r in selected.added if r.product[-4:] not in HOLD]
    held = [r for r in selected.original + selected.added if r.product[-4:] in HOLD and r.both_centers_observed]
    if len({r.product for r in old}) != 8 or len(extra) != 71 or len({r.product for r in held}) != 2:
        raise ValueError("Unexpected parent reservation or additional IW3 training cohort")
    make_features = REFERENCE["feature_sets"]
    cohorts = {"original": [r.features(make_features) for r in old],
               "expanded": [r.features(make_features) for r in old + extra]}
    val = calibration_rows(project, validation)
    yv = np.array([r[2] == 1 for r in val])
    mv = np.array([r[0][-4:] for r in val])
    svar = np.array([r[1] for r in val])
    output = {}
    for mode in MODES:
        predictors, fitting = {}, {}
        for treatment, rows in cohorts.items():
            weights, predictor = REFERENCE["fit"](rows, mode)
            vals = REFERENCE["score"](val, mode, predictor)
            cuts = {str(b): lock(yv, vals, mv, b) for b in BUDGETS}
            calibration = {p: {b: summarize(yv[mv == p], vals[mv == p], cut) for b, cut in cuts.items()}
                           for p in sorted(set(mv))}
            predictors[treatment] = predictor, cuts
            fitting[treatment] = {"sha256": sha256(weights.astype("<f8").tobytes()).hexdigest(),
                                  "thresholds": cuts, "calibration": calibration}
        test = {}
        for mother in sorted(HOLD):
            local = [r for r in held if r.product.endswith(mother)]
            test[mother] = {}
            for band in ("all", "IW3"):
                take = [r for r in local if band == "all" or r.swath == "3"]
                y = np.array([r.role == 1 for r in take])
                test[mother][band] = {}
                for center in (0, 1):
                    rows = [row.features(make_features, center) for row in take]
                    scores = {name: REFERENCE["score"](rows, mode, pred) for name, (pred, _) in predictors.items()}
                    data = {}
                    for budget in BUDGETS:
                        key = str(budget)
                        cut_old, cut_new = [predictors[k][1][key] for k in ("original", "expanded")]
                        data[key] = {"original": summarize(y, scores["original"], cut_old),
                                     "expanded": summarize(y, scores["expanded"], cut_new),
                                     "paired_change": changes(y, scores["original"] >= cut_old, scores["expanded"] >= cut_new)}
                    test[mother][band][str(center)] = {"locked": data, "ranking": {name: ranking(y, score) for name, score in scores.items()}}
        output[mode] = {"fitting": fitting, "test": test}
    return {"protocol_sha256": sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "training_mothers": sorted({row.product[-4:] for row in old}),
            "training_counts": {name: {"ships": sum(row[2] for row in rows), "nonships": sum(1-row[2] for row in rows)}
                                for name, rows in cohorts.items()},
            "internal_spatial_separation": areas, "author_validation_labels_sha256": VAL_SHA,
            "validation_mother_swath": {p: {s: {"ships": int(sum(yv & (mv == p) & (svar == s))),
                                              "nonships": int(sum(~yv & (mv == p) & (svar == s)))} for s in ("1", "2", "3")}
                                        for p in sorted(set(mv))},
            "read_test_archive": False, "network_bytes": 0, "formal_scored_water_km2": 0,
            "arms": output}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    outcome = study(args.project, args.data)
    args.receipt.write_text(json.dumps(outcome, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
