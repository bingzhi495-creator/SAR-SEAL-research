"""Exact same-PRI support from the public 0C85 co-polarized SAFE member."""

from bisect import bisect_left
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import accumulate, pairwise
from pathlib import Path
import json
import runpy
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NATIVE = runpy.run_path(str(ROOT / "horten_moss_exact_native_focus_access" / "native.py"))
SPAN = NATIVE["SPAN"]
PATH, PRODUCT, _, _, SWATH, BURST = NATIVE["PRODUCTS"]["0C85"]
URL = f"{NATIVE['ROOT']}fileServer/nbsArchive/{PATH}/{PRODUCT}.zip"
EXPECTED_PACKETS = 239
VH_SCIENCE_BYTES = 3_697_000
VH_SCIENCE_SHA256 = "346a97a1c1046036a1fc9f4f35cd26757512be26a37b19e80f12c70fef89091b"
TAIL = range(1309, 1341)
ECHO_LENGTH = 1409
ECHO_FIRST = datetime(2026, 12, 6, 16, 53, 46, 466957, tzinfo=timezone.utc)
ECHO_LAST = datetime(2026, 12, 6, 16, 53, 47, 286934, tzinfo=timezone.utc)
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)
SCIENCE_CAP = 12 * 1024**2
ARCHIVE_CAP = 21 * 1024**2


def member_lookup(archive, pol, echo_reference):
    with ZipFile(archive) as package:
        member, = [row for row in package.infolist()
                   if f"-s-{pol}-" in Path(row.filename).name and row.filename.endswith(".dat")
                   and not row.filename.endswith(("-annot.dat", "-index.dat"))]
        ann = package.read(member.filename.removesuffix(".dat") + "-annot.dat")
        offset = NATIVE["member_start"](archive, member)
    tags, sizes, missing = SPAN["read_annotations"](ann)
    offsets = list(accumulate(sizes, initial=0))
    if offsets[-1] != member.file_size or len(tags) != len(sizes):
        raise ValueError("Annotation does not span the public measurement member")
    epoch = SPAN["EPOCH_ANNOTATION"]
    key = SPAN["microseconds"](echo_reference - epoch)
    nearest = bisect_left(tags, key)
    first = min(range(max(0, nearest - 1), min(len(tags), nearest + 1)), key=lambda i: abs(tags[i] - key))
    clocks = [epoch + timedelta(microseconds=t) for t in tags[first:first + ECHO_LENGTH]]
    if len(clocks) != ECHO_LENGTH or abs((clocks[0] - echo_reference).total_seconds()) > 20e-6:
        raise ValueError("Expected common echo start not found on the original receiver clock")
    lookup = offset, offsets, sizes, missing, clocks, first
    return lookup, {"member": member.filename, "member_size": member.file_size,
                    "archive_offset": offset, "echo_annotation_first_utc": clocks[0].isoformat(),
                    "echo_annotation_last_utc": clocks[-1].isoformat(), "echo_first_record_zero_based": first}


def sections(indices):
    regions = []
    for i in indices:
        if regions and i == regions[-1][1]:
            regions[-1] = (regions[-1][0], i + 1)
        else:
            regions.append((i, i + 1))
    return regions


def read_sections(archive, lookup, ranges, max_science=SCIENCE_CAP):
    base, offsets, sizes, missing, _, echo_first = lookup
    intervals = [(echo_first + a, echo_first + b) for a, b in ranges]
    planned = sum(offsets[b] - offsets[a] for a, b in intervals)
    if not 0 < planned <= max_science or archive.transferred + planned > archive.cap:
        raise ValueError("Requested science bytes exceed the predeclared limits")
    frames = {}
    for a, b in intervals:
        if any(missing[a:b]) or min(sizes[a:b]) <= 68:
            raise ValueError("Public annotation flags a missing or truncated packet")
        data = archive.get(base + offsets[a], offsets[b] - offsets[a])
        for i in range(a, b):
            frames[i - echo_first] = data[offsets[i] - offsets[a]:offsets[i + 1] - offsets[a]]
    return frames, planned


def u(data):
    return int.from_bytes(data, "big")


def metadata(frame):
    if (len(frame) <= 68 or frame[12:16] != NATIVE["ISP_SYNC"] or u(frame[4:6]) + 7 != len(frame)
            or u(frame[16:20]) != 23356000 or frame[37] >> 7 or frame[37] & 31 not in (12, 13, 14)
            or frame[63] >> 4 or frame[64] != SWATH):
        raise ValueError("An input packet is not a valid 0C85 IW1 echo")
    return {
        "channel": frame[21] & 15,
        "ticks": (u(frame[6:10]), u(frame[10:12])),
        "counter": u(frame[33:37]),
        "geometry": (frame[40], u(frame[42:44]), u(frame[44:46]), u(frame[46:49]),
                     frame[49] & 31, u(frame[50:53]), u(frame[53:56]), u(frame[56:59]),
                     (frame[59] >> 4) & 7, u(frame[65:67])),
        "steering": (frame[59] >> 7, frame[60] >> 4, u(frame[60:62]) & 1023),
        "gain_db": -0.5 * frame[41],
        "baq": frame[37] & 31,
    }


def clock_us(header, annotated):
    coarse, fine = header["ticks"]
    tag = GPS_EPOCH + timedelta(seconds=coarse - 18 + (fine + 0.5) * 2**-16)
    return abs((tag - annotated).total_seconds()) * 1e6


def verify_vh(raw, lookup):
    indices = sorted(raw)
    size = sum(map(len, raw.values()))
    digest = sha256(b"".join(raw[i] for i in indices)).hexdigest()
    if (len(indices) != EXPECTED_PACKETS or not set(TAIL).issubset(raw)
            or size != VH_SCIENCE_BYTES or digest != VH_SCIENCE_SHA256):
        raise ValueError("VH ordered science bytes do not equal the previously locked paired-support plan")
    if len(lookup[-2]) != ECHO_LENGTH or lookup[-2][0] != ECHO_FIRST or lookup[-2][-1] != ECHO_LAST:
        raise ValueError("VH input must use the previously verified echo annotation")
    return indices, size, digest


def pair(raw_vh, vh_lookup, archive):
    indices, vh_size, vh_sha = verify_vh(raw_vh, vh_lookup)
    vv_lookup, source = member_lookup(archive, "vv", vh_lookup[-2][0])
    ann_delta = [(right - left).total_seconds() * 1e6 for left, right in zip(vh_lookup[-2], vv_lookup[-2], strict=True)]
    if max(map(abs, ann_delta)) > 20:
        raise ValueError("The complete VV annotation burst does not coincide with VH")
    read_start = len(archive.reads)
    regions = sections(indices)
    raw_vv, size = read_sections(archive, vv_lookup, regions, SCIENCE_CAP - vh_size)
    by_pol = {"vh": [metadata(raw_vh[i]) for i in indices], "vv": [metadata(raw_vv[i]) for i in indices]}
    errors = {"vh": [], "vv": []}
    for i, vh, vv in zip(indices, by_pol["vh"], by_pol["vv"], strict=True):
        if (vh["channel"], vv["channel"]) != (1, 0):
            raise ValueError("The two measured packets lack the documented distinct H/V receive channels")
        if any(vh[key] != vv[key] for key in ("ticks", "counter", "geometry", "steering")):
            raise ValueError("Co- and cross-polar measurement headers are missing a shared physical PRI or sampling geometry")
        errors["vh"].append(clock_us(vh, vh_lookup[-2][i]))
        errors["vv"].append(clock_us(vv, vv_lookup[-2][i]))
    if max(map(max, errors.values())) > 20:
        raise ValueError("The real PDU clocks do not agree with one or both original annotations")
    counters = [row["counter"] for row in by_pol["vh"]]
    if any(b - a != stop - start for (a, b), (start, stop) in zip(pairwise(counters), pairwise(indices), strict=True)):
        raise ValueError("The received packet counters do not follow the independently locked physical PRI indices")
    geometry = {row["geometry"] for row in by_pol["vh"]}
    if len(geometry) != 1 or next(iter(geometry))[-2] != 7:
        raise ValueError("The fixed cross-channel chirp and range geometry are not common across all selected packets")
    readings = list(archive.reads[read_start:])
    assert sum(entry["bytes"] for entry in readings) == size
    report = {
        "product": PRODUCT, "swath": "IW1", "burst": BURST, "archive": URL, "vv_source": source,
        "paired_physical_pri_count": len(indices), "include_original_tail": True,
        "sections": len(regions), "vh_science_bytes_confirmed": vh_size, "vh_ordered_sha256": vh_sha,
        "vv_science_bytes_read": size, "vv_ordered_sha256": sha256(b"".join(raw_vv[i] for i in indices)).hexdigest(),
        "vv_archive_science_reads": readings, "science_cap_bytes": SCIENCE_CAP,
        "archive_bytes_read": archive.transferred, "archive_cap_bytes": archive.cap,
        "minimum_and_maximum_dual_annotation_shift_us": [min(ann_delta), max(ann_delta)],
        "pdu_to_annotation_max_error_us": {pol: max(values) for pol, values in errors.items()},
        "same_pdu_times_and_counters_and_steering": True,
        "rx_channel": {pol: rows[0]["channel"] for pol, rows in by_pol.items()},
        "recorded_receive_gain_db": {pol: sorted({row["gain_db"] for row in rows}) for pol, rows in by_pol.items()},
        "recorded_FDBAQ_modes": {pol: sorted({row["baq"] for row in rows}) for pol, rows in by_pol.items()},
        "shared_raw_format": dict(zip(("range_decimation_code", "tx_ramp_word", "tx_start_frequency_word",
             "tx_length_ticks", "rank", "pri_ticks", "swst_ticks", "swl_ticks", "polarization_code", "quads"),
             next(iter(geometry)), strict=True)),
        "saved_raw_or_decoded_samples": 0, "AIS_or_ranking_inputs": 0, "formal_scored_water_km2": 0,
    }
    return raw_vv, vv_lookup, report


def load_paired(raw_vh, vh_lookup):
    """Use the exact in-memory previous VH package; return in-memory VV and receipt."""
    verify_vh(raw_vh, vh_lookup)
    return pair(raw_vh, vh_lookup, NATIVE["Archive"](URL, cap=ARCHIVE_CAP))


def apply_dualpol(consumer):
    """Independently reconstruct the published geometry union, then read both channels."""
    geometry = runpy.run_path(str(ROOT / "horten_311802_dense_blind_grid" / "geometry.py"))
    indices = set(TAIL)

    def collect(rows, context):
        indices.update(i for row in rows for i in range(row.start_pri, row.stop_pri + 1))

    fixed = geometry["apply_to_grid"](collect)
    if (len(indices) != EXPECTED_PACKETS or fixed["physical_plan_sha256"] !=
            "8fe56ffd22f4aedec7f20b7a1d686af8437324129c560c0b31fb72ba8be50416"):
        raise ValueError("Independent geometry does not reproduce the committed 100 m experiment")
    archive = NATIVE["Archive"](URL, cap=ARCHIVE_CAP)
    vh_lookup, source = member_lookup(archive, "vh", ECHO_FIRST)
    read_start = len(archive.reads)
    raw_vh, _ = read_sections(archive, vh_lookup, sections(sorted(indices)))
    vh_reads = archive.reads[read_start:]
    raw_vv, vv_lookup, receipt = pair(raw_vh, vh_lookup, archive)
    receipt.update({"vh_archive_science_reads": vh_reads, "vh_source": source,
                    "physical_plan_sha256": fixed["physical_plan_sha256"]})
    return consumer(raw_vh, raw_vv, {"vh_lookup": vh_lookup, "vv_lookup": vv_lookup, "receipt": receipt})


def smoke_decode(raw_vh, raw_vv, context):
    """Decode both channels over 239 pulses at a common pre-existing range interval."""
    import numpy as np

    # The comparison uses only anonymous packets and the already published instrument receipt.
    blind = runpy.run_path(str(ROOT / "horten_311802_blind_water_rd" / "study.py"))
    prior = json.loads((ROOT / "horten_311802_range_clock_audit" / "results.json").read_bytes())
    timing = prior["calculation"]["matched_iw1"]
    instrument = {"pri_s": timing["pri_s"], "swst_s": timing["swst_s"],
                  "pulse_width": timing["nominal_chirp_n"], "rank": 9}
    columns = (11779, 12291)
    summary = {}
    for pol, frames in (("vh", raw_vh), ("vv", raw_vv)):
        measured, clocks, info = blind["decode"](frames, context[f"{pol}_lookup"], instrument, columns)
        finite = [bool(np.isfinite(v).all()) for v in measured.values()]
        if len(finite) != EXPECTED_PACKETS or not all(finite) or set(clocks) != set(frames):
            raise ValueError("One shared range-compressed science readout is incomplete")
        summary[pol] = info | {"finite_pulses": len(finite), "columns": list(columns)}
    return context["receipt"] | {"science_decode": summary}


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    outcome = apply_dualpol(smoke_decode)
    content = (json.dumps(outcome, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with args.output.open("xb") as handle:
        handle.write(content)
    print(json.dumps({"pairs": outcome["paired_physical_pri_count"],
                      "vv_science_bytes": outcome["vv_science_bytes_read"],
                      "archive_bytes": outcome["archive_bytes_read"], "science_decode": outcome["science_decode"]}))


if __name__ == "__main__":
    main()

