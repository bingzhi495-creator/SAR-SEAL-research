"""Validate both completed reviewer files offline without loading either into the other."""
import argparse
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path

FORMAT = "44a7-review-v1"
SOURCE_NAMES = {"103D", "E717"}
VISIBLE = {"clear", "partial", "poor"}
KINDS = {"vessel_like", "unclassified", "likely_infrastructure_or_artifact"}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return sha256(data).hexdigest()


def read_unique(pairs):
    record = {}
    for name, value in pairs:
        check(name not in record, f"Repeated JSON key {name!r}")
        record[name] = value
    return record


def read_json(data):
    return json.loads(data, object_pairs_hook=read_unique)


def kit(folder):
    path = folder / "corpus.js"
    line = path.read_text(encoding="utf8")
    prefix, suffix = "const CORPUS = ", ";\n"
    check(line.startswith(prefix) and line.endswith(suffix), "Invalid kit manifest")
    data = read_json(line[len(prefix):-len(suffix)])
    corpus_hash = data.pop("corpus_sha256")
    check(digest(canon(data)) == corpus_hash and data["format"] == FORMAT,
          "Kit manifest fingerprint differs")
    check((data["width"], data["height"]) == (320, 320), "Invalid dimensions")
    check(set(data["sources"]) == SOURCE_NAMES, "Unexpected source slices")
    masks = {}
    for source, tiles in sorted(data["sources"].items()):
        check(set(tiles) == {f"tile-{i:03d}" for i in range(1, 114)}, "Source tile inventory differs")
        for tile, fields in tiles.items():
            expected_image = source + "/" + tile + ".png"
            check(fields["image"] == expected_image, f"Invalid kit file location for {source}/{tile}")
            check(digest((folder / expected_image).read_bytes()) == fields["image_sha256"],
                  f"Image file differs for {source}/{tile}")
            mask = b64decode(fields["mask"], validate=True)
            check(len(mask) == 12_800 and sum(n.bit_count() for n in mask) == fields["valid_pixels"],
                  f"Kit mask differs for {source}/{tile}")
            masks[source + "/" + tile] = (mask, fields["valid_pixels"])
    return corpus_hash, masks


def inside(x, y, mask):
    if type(x) is not int or type(y) is not int or not (0 <= x < 320 and 0 <= y < 320):
        return False
    pixel = y * 320 + x
    return bool(mask[pixel >> 3] & (1 << (pixel & 7)))


def readable(value, nonempty=False):
    return isinstance(value, str) and len(value) <= 300 and (not nonempty or bool(value.strip()))


def record(path, role, corpus_hash, masks):
    check(path.stat().st_size <= 4_000_000, "Reader record size is over limit")
    raw = path.read_bytes()
    data = read_json(raw)
    check(data["format"] == FORMAT and data["role"] == role and data["corpus_sha256"] == corpus_hash,
          f"Reader {role} did not use their own kit slot/version")
    check(data["exported_as"] == "complete", f"Reader {role} has not exported a complete review")
    check(set(data["records"]) == set(masks), f"Reader {role} is missing source records")
    by_source = {name: {"valid_tiles_reviewed": 0, "valid_pixels_reviewed": 0, "mark_count": 0}
                 for name in SOURCE_NAMES}
    for key, tile in data["records"].items():
        mask, size = masks[key]
        tally = by_source[key.split("/", 1)[0]]
        check(readable(tile["note"]) and isinstance(tile["marks"], list), f"Invalid record for {key}")
        if not size:
            check(tile["status"] == "no_data" and not tile["marks"] and tile["visibility"] == "",
                  f"No-data tile altered for {key}")
            continue
        check(tile["status"] == "complete" and tile["visibility"] in VISIBLE,
              f"Reader {role} has not completed {key}")
        tally["valid_tiles_reviewed"] += 1
        tally["valid_pixels_reviewed"] += size
        seen = set()
        for mark in tile["marks"]:
            point = (mark["x"], mark["y"])
            check(inside(*point, mask) and point not in seen, f"Outside-mask or repeated mark in {key}")
            seen.add(point)
            check(mark["kind"] in KINDS and mark["confidence"] in {"high", "medium", "low"}
                  and mark["pol"] in {"VV", "VH", "both"} and readable(mark["evidence"], nonempty=True),
                  f"Invalid mark category or evidence in {key}")
            link = mark["duplicate"]
            check(link == "" or (link != key and link in masks and masks[link][1] > 0),
                  f"Invalid duplicate pointer in {key}")
        tally["mark_count"] += len(seen)
    return {"reader_sha256": digest(raw), "by_source": by_source}


def validate(folder, a, b):
    corpus_hash, masks = kit(folder)
    check(a.resolve() != b.resolve(), "Provide two separately exported reader files")
    return {
        "corpus_sha256": corpus_hash, "A": record(a, "A", corpus_hash, masks),
        "B": record(b, "B", corpus_hash, masks), "both_complete": True,
        "reviewer_identity_attested_by_coordinator": False, "formal_confirmation_scored": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("offline_kit", type=Path)
    parser.add_argument("reader_a", type=Path)
    parser.add_argument("reader_b", type=Path)
    parser.add_argument("new_local_receipt", type=Path)
    args = parser.parse_args()
    try:
        result = validate(args.offline_kit, args.reader_a, args.reader_b)
        with args.new_local_receipt.open("x", encoding="utf8") as out:
            json.dump(result, out, indent=2, sort_keys=True)
            out.write("\n")
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Validation failed: {error}\n")
    print("Both reviews complete; local structural receipt saved.")
