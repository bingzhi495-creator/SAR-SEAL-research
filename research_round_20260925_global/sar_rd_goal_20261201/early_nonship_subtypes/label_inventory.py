"""Check which reference attributes are present for the admitted early RD labels."""

import argparse
from collections import Counter, defaultdict
import csv
import math
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "early_native_date_weighting"))
from geometry_difficulty import admitted_references

EXPECTED = {
    "20200511": (48, 14), "20200514": (79, 37),
    "20200706": (15, 3), "20200719": (18, 0),
}
SHORE_FIELDS = {
    "xview": "xView3_shoreline_distance_from_shore_km",
    "global_vector": "global_shoreline_vector_distance_from_shore_km",
}
BOUND_FIELDS = ("top", "left", "bottom", "right")
DOCUMENTS = {
    "sarfish_fields": "https://huggingface.co/datasets/ConnorLuckettDSTG/SARFishSample/blob/main/README.md#labels",
    "xview3_maritime_object_and_vessel_tasks": "https://papers.nips.cc/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Paper-Datasets_and_Benchmarks.pdf#page=8",
    "xview3_manual_protocol": "https://papers.nips.cc/paper_files/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Supplemental-Datasets_and_Benchmarks.pdf#page=10",
    "xview3_wind_and_bathymetry_ancillary_layers": "https://papers.nips.cc/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Paper-Datasets_and_Benchmarks.pdf#page=6",
}


def parse_number(value):
    value = float(value) if value.strip() else math.nan
    return value if math.isfinite(value) else None


def valid_box(row):
    values = [parse_number(row[field]) for field in BOUND_FIELDS]
    if any(value is None for value in values):
        return False
    top, left, bottom, right = values
    return top < bottom and left < right


def shore_state(distance):
    if distance is None:
        return "missing"
    return "at_most_2_km" if distance <= 2.0 else "over_2_km"


def row_attributes(event, rows, nominal):
    fishing = {row["is_fishing"].strip().lower() or "missing" for row in rows}
    assert fishing <= {"missing", "true", "false"}
    lengths = {parse_number(row["vessel_length_m"]) for row in rows}
    return dict(
        ship=event["is_vessel"],
        source=event["source"] or "missing_or_inconsistent",
        confidence=event["confidence"],
        nominal=bool(nominal),
        is_fishing=next(iter(fishing)) if len(fishing) == 1 else "inconsistent",
        consistent_positive_length=(len(lengths) == 1 and None not in lengths and next(iter(lengths)) > 0),
        any_valid_extent=any(valid_box(row) for row in rows),
        **{name: shore_state(event[field]) for name, field in SHORE_FIELDS.items()},
    )


def day_records(data, project, day):
    import build

    base, _, _, _ = build.scan.setup(project)
    geom, _ = build.folders(project, day)
    product = build.scan.read(geom / "private/selection.json")["product"]
    _, _, water, _, grid, _, _, inverse = build.location(project, day, base)
    affine = grid * base.scan.geolibs()[0].scale(2)
    bank = data / "early_native_candidate_pool" / f"{day}_train.npz"
    with np.load(bank, allow_pickle=False) as archive:
        calls, ships, nominal = [archive[field] for field in ("calls", "is_ship", "nominal")]
    column, row = calls[:, 1:].astype(int)[:, ::-1].T
    lon, lat = inverse.transform(*(affine * (column + .5, row + .5)))
    source = geom / "private/source.csv"
    matches = admitted_references(source, product, water, lon, lat, ships)
    admitted = {event["detect_id"] for event in matches}
    groups = defaultdict(list)
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        schema = tuple(reader.fieldnames)
        for record in reader:
            if record["SLC_product_identifier"] == product and record["detect_id"] in admitted:
                groups[record["detect_id"]].append(record)
    assert set(groups) == admitted and len(admitted) == len(matches)
    records = [row_attributes(item, groups[item["detect_id"]], nominal[i]) for i, item in enumerate(matches)]
    assert (sum(r["ship"] for r in records), sum(not r["ship"] for r in records)) == EXPECTED[day]
    return records, schema


def counts(records):
    return {field: dict(sorted(Counter(record[field] for record in records).items()))
            for field in ("source", "confidence", "is_fishing", "xview", "global_vector")}


def summarize(records):
    summary = {}
    for ship, name in ((True, "ship"), (False, "explicit_nonship")):
        rows = [row for row in records if row["ship"] == ship]
        summary[name] = dict(
            count=len(rows),
            annotation_field_counts=counts(rows),
            in_nominal_support=sum(row["nominal"] for row in rows),
            consistently_recorded_positive_length=sum(row["consistent_positive_length"] for row in rows),
            at_least_one_valid_extent=sum(row["any_valid_extent"] for row in rows),
            positive_length_by_source=dict(sorted(Counter(
                row["source"] for row in rows if row["consistent_positive_length"]
            ).items())),
            shore_2_km_bin_disagreement=sum(
                row["xview"] != row["global_vector"] and "missing" not in (row["xview"], row["global_vector"])
                for row in rows
            ),
        )
    return summary


def exact_strata_overlap(first, second, fields):
    data = {}
    for ship, name in ((True, "ship"), (False, "explicit_nonship")):
        left, right = (Counter(tuple(row[field] for field in fields) for row in bank if row["ship"] == ship)
                       for bank in (first, second))
        intersection = left & right
        data[name] = dict(pairs=sum(intersection.values()), common_cells=len(intersection))
    return data


def audit(data, project):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path.insert(0, str(project))
    dates = {}
    schemas = []
    for day in EXPECTED:
        dates[day], schema = day_records(data, project, day)
        schemas.append(schema)
    assert all(schema == schemas[0] for schema in schemas)
    may11, may14 = (dates[day] for day in ("20200511", "20200514"))
    possible_strata = (
        ("source",),
        ("source", "confidence"),
        ("source", "confidence", "nominal"),
        ("source", "confidence", "nominal", "xview"),
        ("source", "confidence", "nominal", "global_vector"),
    )
    return dict(
        scope="unique recorded references for admitted, measured early RD candidates",
        source_columns=list(schemas[0]),
        exported_identity_fields=["is_vessel", "is_fishing"],
        fixed_facility_fine_type_field_present=False,
        sea_clutter_field_present=False,
        hls_terrain_or_physical_environment_field_present=False,
        distinction="source and confidence describe the record; the two shoreline fields describe environment",
        annotation_design_sources=DOCUMENTS,
        by_day={day: summarize(rows) for day, rows in dates.items()},
        pooled=summarize([row for rows in dates.values() for row in rows]),
        may11_may14_common_strata={
            "+".join(fields): exact_strata_overlap(may11, may14, fields)
            for fields in possible_strata
        },
        formal_confirmation_scored=False,
    )


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "label_inventory.json")
    args = parser.parse_args()
    result = audit(args.data.resolve(), args.project.resolve())
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
