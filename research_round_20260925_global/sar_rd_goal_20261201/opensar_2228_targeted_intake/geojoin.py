"""Join public OpenSAR held-out boxes in memory. Expose only aggregate counts for reporting."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from typing import NamedTuple
from xml.etree.ElementTree import Element


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "opensar_region_heldout_nonship_intake" / "study.py"
TARGETS = ("1D44", "2228")
MIN_DISTANCE_M = 25_000


class Target(NamedTuple):
    source_id: str
    box: tuple[int, int, int, int]
    pulse: int
    column: int


class Crop(NamedTuple):
    scene: str
    swath: int
    distance_m: float
    ship: tuple[Target, ...]
    nonship: tuple[Target, ...]


class Join(NamedTuple):
    crops: dict[str, Crop]
    summary: dict


class InMemorySource(NamedTuple):
    data: bytes

    def read_bytes(self) -> bytes:
        return self.data


def bounds(node):
    return tuple(int(node.findtext(key)) for key in ("Top", "Bottom", "Left", "Right"))


def targets_for_crop(xml, product, swath, source_rows, label_key, exclusions):
    known = {"TRUE": set(), "FALSE": set()}
    if not all(xml.findtext(f".//{key}", "").isdigit() for key in ("L0_burst_id", "L1_burst_id")):
        return (), ()
    for obj in xml.findall(".//List_of_ships/Ship"):
        role = obj.findtext("Is_Vessel", "").upper()
        confidence = obj.findtext("Confidence", "").upper()
        if role not in known or confidence not in {"HIGH", "MEDIUM"}:
            continue
        distance_box = obj.find("BoundingBox_RC_Local")
        slc_box = obj.find("BoundingBox")
        if distance_box is None or slc_box is None:
            exclusions["high_medium_records_without_box_pair"] += 1
            continue
        point = obj.find("Centroid_Position")
        key = label_key(swath, point.findtext("Latitude"), point.findtext("Longitude"))
        source = source_rows.get(key)
        if source is None or not source[0] or source[1:] != (role, confidence):
            exclusions["high_medium_box_records_without_exact_source_match"] += 1
            continue
        top, bottom, left, right = bounds(distance_box)
        _, _, slc_left, slc_right = bounds(slc_box)
        if not (top <= bottom and 0 <= left <= right < 512 and (left, right) == (slc_left - 1, slc_right - 1)):
            exclusions["high_medium_box_records_with_invalid_axes"] += 1
            continue
        identity = sha256(f"{product}\0{source[0]}".encode()).hexdigest()
        known[role].add(Target(identity, (top, bottom, left, right), (top + bottom) // 2 - 1, (left + right) // 2))
    return tuple(sorted(known["TRUE"])), tuple(sorted(known["FALSE"]))


def load_join(upstream_csv: Path | bytes, *, test_labels: dict[str, Element] | None = None) -> Join:
    """Return eligible test chips and aggregate counts. Test XML, when supplied, must be the pinned archive."""
    prior = runpy.run_path(str(PREVIOUS))
    author = prior["AUDIT"]
    receipt = prior["ORIGINAL"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        folds = {fold: pool.submit(prior["cache_labels"], fold) for fold in ("train", "val")}
        if test_labels is None:
            folds["test"] = pool.submit(prior["cache_labels"], "test")
        labels = {fold: task.result() for fold, task in folds.items()}
    if test_labels is not None:
        labels["test"] = test_labels
    for name, contents in labels.items():
        source = receipt["fold_statistics"][name]
        products = {xml.findtext(".//SARProduct") for xml in contents.values()}
        if len(contents) != source["xml_count"] or len(products) != source["exact_products"]:
            raise ValueError(f"Unexpected author split: {name}")
    fit = [xml for name in ("train", "val") for xml in labels[name].values()]
    fit_products = {xml.findtext(".//SARProduct") for xml in fit}
    fit_geometry = [author["sample_geometry"](xml) for xml in fit]
    test = defaultdict(list)
    for chip, xml in labels["test"].items():
        product = xml.findtext(".//SARProduct")
        if product[-4:] in TARGETS:
            test[product].append((chip, xml, author["sample_geometry"](xml)))
    if not test.keys() <= receipt["test_source_readings"].keys() or {product[-4:] for product in test} != set(TARGETS):
        raise ValueError("Unexpected test mother products")
    fit_acquisitions = [author["identifier"](product) for product in fit_products]
    source_csv = InMemorySource(upstream_csv) if isinstance(upstream_csv, bytes) else Path(upstream_csv)
    upstream = prior["test_identities"](source_csv, test)
    crops = {}
    summary = {"revision": receipt["revision"], "strictly_outside_m": MIN_DISTANCE_M, "scenes": {}}
    for product, entries in sorted(test.items()):
        scene = product[-4:]
        acquisition = author["identifier"](product)
        if any(author["fold_overlap"](training, acquisition) for training in fit_acquisitions):
            raise ValueError("Test mother product shares an acquisition with fitting data")
        distances, _ = prior["coverage"](fit_geometry, entries)
        geography_crops = 0
        exclusions = Counter()
        within = []
        for (chip, xml, _), distance in zip(entries, distances, strict=True):
            if distance <= MIN_DISTANCE_M:
                continue
            geography_crops += 1
            swath = xml.findtext(".//SLCSwath").upper().removeprefix("IW")
            ship, nonship = targets_for_crop(xml, product, swath, upstream[product], prior["label_key"], exclusions)
            if not ship and not nonship:
                continue
            if swath not in {"1", "2", "3"}:
                raise ValueError("Unexpected test swath")
            crop = Crop(scene, int(swath), float(distance), ship, nonship)
            crops[chip] = crop
            within.append(crop)
        ships = {target.source_id for crop in within for target in crop.ship}
        nonships = {target.source_id for crop in within for target in crop.nonship}
        if ships & nonships:
            raise ValueError("A test source ID has conflicting roles")
        summary["scenes"][scene] = {
            "geographically_eligible_crops": geography_crops,
            "crops_with_matched_box": len(within),
            "crops_with_ship": sum(bool(crop.ship) for crop in within),
            "crops_with_nonship": sum(bool(crop.nonship) for crop in within),
            "matched_source_ship_IDs": len(ships),
            "matched_source_nonship_IDs": len(nonships),
            "excluded_records": dict(sorted(exclusions.items())),
        }
    return Join(crops, summary)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("upstream_csv", type=Path)
    print(json.dumps(load_join(parser.parse_args().upstream_csv).summary, indent=2, sort_keys=True))
