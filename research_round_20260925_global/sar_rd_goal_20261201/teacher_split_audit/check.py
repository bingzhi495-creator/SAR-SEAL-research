"""Compare public scene rosters without opening target imagery, positions, labels, or predictions."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from acquire_positive import PublicSession
from acquisition_extension.probe_public_raw import check as probe_raw

FOLDS = "https://raw.githubusercontent.com/selimsef/xview3_solution/558c15a979f889851b86a797518268944866e820/folds.csv"
MAPPING = "https://raw.githubusercontent.com/DIUx-xView/SARFish/bfef9694946d192ce7f66c5c5f97d5be364de02c/reference/labels/xView3_SLC_GRD_correspondences.csv"
BASELINES = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree?recursive=false&limit=1000"


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def table(public, url):
    r = public.get(url, timeout=30)
    r.raise_for_status()
    return list(csv.DictReader(io.StringIO(r.content.decode("utf-8-sig"))))


def match():
    with PublicSession() as session:
        folds = {r["scene_id"]: int(r["fold"]) for r in table(session, FOLDS)}
        mapping = {r["scene_id"]: r["SLC_product_identifier"] for r in table(session, MAPPING)
                   if r["DATA_PARTITION"] == "validation"}
        resp = session.get(BASELINES, timeout=30)
        resp.raise_for_status()
        arrays = [r["path"].removesuffix(".zarr").split("-") for r in resp.json() if r["path"].endswith(".zarr")]
    if len(folds) != 50 or not set(folds).issubset(mapping) or sum(v == 77 for v in folds.values()) != 5:
        raise ValueError("Changed or inconsistent author scene rosters")
    source = json_file(ROOT / "source_event_map_summary.json")["scenes"]
    audit = json_file(ROOT / "source_coverage_summary.json")["scenes"]
    splits = {r["scene_id"]: r["split"] for r in source}
    for r in audit:
        sid = r["scene_id"]
        split = r["opensar_split"]
        if sid in splits and splits[sid] != split:
            raise ValueError("Publisher partition conflict")
        splits[sid] = split
    if Counter(splits.values()) != {"train": 10, "val": 2, "test": 3}:
        raise ValueError("Incomplete published scene inventory")
    for r in source + audit:
        if mapping[r["scene_id"]] != r["product"]:
            raise ValueError("Scene/product identity conflict")
    out = {}
    for sid in sorted(set(splits) | {k for k,v in folds.items() if v == 77}):
        prod = mapping[sid]
        parts = prod.split("_")
        matches = [a for a in arrays if a[0].upper() == parts[0] and a[7] == parts[7] and a[8].upper() == parts[8]
                   and a[5].upper() < parts[6] and a[6].upper() > parts[5]]
        out[sid] = dict(slc_product=prod, utc_day=parts[5][:8], published_rd_split=splits.get(sid),
                        author_fold=folds[sid], author_fit_roster=folds[sid] != 77,
                        rf_catalogue_same_pass_arrays=len(matches))
    return dict(author_training_rule="fold != 77", public_fold_count=len(folds), public_baseline_arrays=len(arrays),
                publication_partition_counts=dict(Counter(splits.values())), scenes=out,
                predictions_or_reference_objects_opened=0)


def probes():
    rows = json_file(HERE / "overlap.json")["scenes"].values()
    missing = [r["slc_product"] for r in rows if r["author_fold"] == 77 and r["published_rd_split"] is None]
    if len(missing) != 3:
        raise ValueError("Unexpected number of additional author-held-out scenes")
    with ThreadPoolExecutor(3) as pool:
        reports = list(pool.map(probe_raw, missing))
    return dict(additional_author_holdout_products=reports)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=["overlap", "access"])
    stage = arg.parse_args().stage
    write(HERE / (stage + ".json"), match() if stage == "overlap" else probes())
