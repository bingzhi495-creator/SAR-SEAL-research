"""Extract exact public October group clocks from the released instrument audit."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import stat

GROUPS = (1, 4, 7, 10, 13, 16, 19)
PRODUCT = "S1A_IW_RAW__0SDV_20241026T050838_20241026T050910_056269_06E3F0_44A7"
STORED_FIELDS = ("index", "swath", "first_utc", "last_utc", "end_basis",
                 "pulse_count", "relative_burst_id", "slc_parent")


def timing(source):
    for part in (source, *source.parents):
        if (part.name.casefold() in {"private", "frozen", "new"} or part.is_symlink()
                or getattr(part.stat(), "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
            raise ValueError("Supply the ordinary released instrument audit")
    payload = source.read_bytes()
    meta = json.loads(payload.decode("utf-8-sig"))
    if meta["raw_product"] != PRODUCT or meta["exact_raw_ends_checked"] != 36:
        raise ValueError("Wrong source acquisition or incomplete instrument timestamp audit")
    by_id = {item["index"]: item for item in meta["groups"]}
    if set(by_id) != set(range(36)) or len(meta["groups"]) != 36:
        raise ValueError("Every published instrument group is needed exactly once")
    keep = []
    for index in GROUPS:
        item = by_id[index]
        first, last = (datetime.fromisoformat(item[k]) for k in ("first_utc", "last_utc"))
        if (item["swath"] != "IW3" or item["end_basis"] != "last_measured_packet"
                or first.utcoffset().total_seconds() != 0 or last.utcoffset().total_seconds() != 0
                or not first < last or item["pulse_count"] <= 0):
            raise ValueError(f"Missing exact instrument timing for group {index}")
        keep.append({k: item[k] for k in STORED_FIELDS} | {
            "midpoint_utc": (first + (last - first) / 2).isoformat(),
            "span_seconds": (last - first).total_seconds(),
        })
    return {
        "raw_product": PRODUCT,
        "polarization": "VV",
        "source": "october_focus_reference/burst_audit.json",
        "ordinary_source_sha256": sha256(payload).hexdigest(),
        "groups": keep,
        "clock_scope": "Published receive-packet interval, not SLC burst time or search-mask support",
        "raw_signal_bytes_read": 0,
        "ais_data_read": False,
        "formal_confirmation_scored": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_released_audit", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("timing_20241026.json"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(timing(args.ordinary_released_audit), indent=2) + "\n",
                           encoding="utf-8")
