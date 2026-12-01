"""Restore the SARFish vessel field for annotated OpenSAR train and validation events."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_source_coverage import SOURCES, fetch_verified, parse_csv, parse_patches


def geographic_key(latitude, longitude):
    return f"{float(latitude):.7f},{float(longitude):.7f}"


def collapse(rows):
    values = {"": None, "true": True, "false": False}
    labels = {values[row["is_vessel"].strip().lower()] for row in rows}
    confidences = {row["confidence"].strip().upper() or None for row in rows}
    sources = {row["source"].strip() or None for row in rows}
    ids = {row["detect_id"] for row in rows}
    swaths = sorted({row["swath_index"] for row in rows})
    ambiguous = len(labels) != 1 or len(ids) != 1 or len(confidences) != 1
    event = {
        "is_vessel": None if ambiguous else next(iter(labels)),
        "confidence": next(iter(confidences)) if len(confidences) == 1 else None,
        "source": next(iter(sources)) if len(sources) == 1 else None,
        "detect_id": next(iter(ids)) if len(ids) == 1 else None,
        "swath_indices": swaths,
    }
    for field in ("xView3_shoreline_distance_from_shore_km", "global_shoreline_vector_distance_from_shore_km"):
        distances = {float(row[field]) if row[field].strip() else None for row in rows}
        event[field] = next(iter(distances)) if len(distances) == 1 else None
    return event, ambiguous


def collect(patches, rows):
    upstream = defaultdict(list)
    for row in rows:
        upstream[geographic_key(row["detect_lat"], row["detect_lon"])].append(row)
    events = {}
    counts = Counter()
    for patch in patches:
        swath = patch.findtext("SARData/SLCSwath")
        for ship in patch.findall(".//List_of_ships/Ship"):
            counts["xml_rows"] += 1
            center = ship.find("Centroid_Position")
            key = geographic_key(center.findtext("Latitude"), center.findtext("Longitude"))
            candidates = upstream.get(key, [])
            if not any(row["swath_index"] == swath for row in candidates):
                raise ValueError("Published object lacks a matching source at the annotated swath")
            event, ambiguous = collapse(candidates)
            counts["ambiguous_source_xml_rows"] += ambiguous
            if event["is_vessel"] is None and ship.findtext("Is_Vessel", "").lower() == "false":
                counts["xml_false_with_source_unknown_rows"] += 1
            if key in events and event != events[key]:
                raise ValueError("Multiple object identities at one event key")
            events[key] = event
    for event in events.values():
        label = {True:"true",False:"false",None:"unknown"}[event["is_vessel"]]
        counts["distinct_" + label] += 1
        if event["confidence"] in ("HIGH", "MEDIUM"):
            counts["distinct_high_medium_" + label] += 1
    counts["distinct_events"] = len(events)
    counts["patches"] = len(patches)
    return events, counts


def write_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-local", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    args.cache_local.mkdir(parents=True, exist_ok=True)
    original = defaultdict(list)
    upstream = fetch_verified(args.cache_local, "SLCvalidation.csv")
    if upstream != fetch_verified(args.cache_local, "Tanner_SLC_validation.csv"):
        raise ValueError("Independent SARFish reference table differs")
    for row in parse_csv(upstream):
        original[row["SLC_product_identifier"]].append(row)
    mapping = {row["SLC_product_identifier"]: row for row in parse_csv(fetch_verified(args.cache_local, "mapping.csv"))}
    by_product = {}
    totals = {}
    scenes = []
    for split in ("train", "val"):
        patches = parse_patches(fetch_verified(args.cache_local, split + "_labels.tar.zst"))
        total = Counter()
        for product, records in sorted(patches.items()):
            scene = mapping[product]
            if (product in by_product or scene["DATA_PARTITION"] != "validation"
                or not original[product] or any(r["scene_id"] != scene["scene_id"] for r in original[product])):
                raise ValueError("Unexpected upstream scene split or identity")
            by_product[product], counts = collect(records, original[product])
            scenes.append({"product": product, "scene_id": scene["scene_id"], "split": split, **counts})
            total.update(counts)
        totals[split] = dict(total)
    write_json(args.cache_local / "train_val_event_map.json", {"events_by_product": by_product})
    sources = {k: {"url": u, "sha256": s} for k, (u, s) in SOURCES.items() if not k.startswith("test_")}
    write_json(args.summary, {"splits": totals, "scenes": scenes, "sources": sources,
                             "independent_research_copy_byte_identical": True})


if __name__ == "__main__":
    main()
