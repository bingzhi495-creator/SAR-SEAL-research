"""Bounded read-only audit of the EarthView Aegean DD75 candidate and CLS header sample."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import re
from pathlib import Path
import tarfile

import requests

AWS = "https://satellogic-earthview.s3.us-west-2.amazonaws.com/"
DAY = AWS + "stac/2022/2022-10/2022-10-25/catalog.json"
CLS = "https://zenodo.org/api/records/10418786/files/S2_Ship_Data_v21.tar.gz/content"
DAY_BYTES = 15_325_105
LOCAL_CAP = 1_300_000
CLS_BYTES = 3_500_000
LINK = re.compile(
    rb'"href": "([^"]+/zone=(\d+[NS])/region=[^/]+/date=2022-10-25/(\d{8}_\d{6})_[^"]+_metadata\.json)"'
)
OCT = ("%Y%m%d_%H%M%S", "20221025_161527", "20221025_161559")
HTTP = requests.Session()


def grab(url, a, b, *, etag=None):
    headers = {"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"}
    if etag:
        headers["If-Match"] = etag
    for attempt in range(2):
        try:
            with HTTP.get(url, headers=headers, auth=lambda r: r, stream=True,
                              timeout=(7, 17)) as r:
                r.raise_for_status()
                if r.status_code != 206:
                    raise ValueError("Expected a Range response")
                part = r.raw.read(b - a + 1)
                final = (r.history[0] if r.history else r).request.url
                result = {
                    "source": final,
                    "range": r.headers["Content-Range"],
                    "etag": r.headers.get("ETag"),
                    "status": r.status_code,
                    "bytes_read": len(part),
                    "sha256": sha256(part).hexdigest(),
                }
            break
        except (requests.Timeout, requests.ConnectionError):
            if attempt:
                raise
    if len(part) != b - a + 1 or not result["range"].startswith(f"bytes {a}-{b}/"):
        raise ValueError("Mismatched byte interval")
    return part, result


def read_zone():
    first, first_meta = grab(DAY, 0, 4095)
    last, last_meta = grab(DAY, DAY_BYTES - 4096, DAY_BYTES - 1, etag=first_meta["etag"])
    probe = [first_meta, last_meta]
    if not first_meta["range"].endswith(f"/{DAY_BYTES}") or first_meta["etag"] != last_meta["etag"]:
        raise ValueError("Catalog identity changed")
    left_zone = LINK.search(first)[2]
    right_zone = list(LINK.finditer(last))[-1][2]
    if not left_zone < b"35N" < right_zone:
        raise ValueError("Unexpected sampled zone order, no bounded bracket")

    def bracket(target):
        lo, hi = 0, DAY_BYTES - 4097
        while hi - lo > 4096:
            offset = (lo + hi) // 2
            body, meta = grab(DAY, offset, offset + 4095, etag=first_meta["etag"])
            probe.append(meta)
            zone = LINK.search(body)[2]
            if zone < target:
                lo = offset
            else:
                hi = offset
        return lo, hi

    lo = max(0, bracket(b"35N")[0] - 8192)
    hi = min(DAY_BYTES - 1, bracket(b"35O")[1] + 8192)
    if hi - lo + 1 + (len(probe) * 4096) > LOCAL_CAP:
        raise ValueError("Bracket exceeds available byte cap")
    body, zone_read = grab(DAY, lo, hi, etag=first_meta["etag"])
    matches = list(LINK.finditer(body))
    zones = [m[2] for m in matches]
    if zones != sorted(zones) or not zones[0] < b"35N" < zones[-1]:
        raise ValueError("Complete zone with neighboring sentinels was not demonstrated in retrieved chunk")
    records = [(m[1].decode(), m[3].decode()) for m in matches if m[2] == b"35N"]
    fmt, a, b = OCT
    start, stop = [datetime.strptime(s, fmt).replace(tzinfo=timezone.utc) for s in (a, b)]
    unique_times = sorted({datetime.strptime(s, fmt).replace(tzinfo=timezone.utc) for _, s in records})
    filtered = [t for t in unique_times if min(abs((t - start).total_seconds()), abs((t - stop).total_seconds())) <= 180
                or start <= t <= stop]
    return {
        "catalog": DAY,
        "radar_nominal_utc": [start.isoformat(), stop.isoformat()],
        "range_basis": "Lexically grouped UTM zone link names, ordered inside selected byte interval",
        "sampled_zone_before": zones[0].decode(),
        "sampled_zone_after": zones[-1].decode(),
        "local_zone_link_count": len(records),
        "local_zone_distinct_filename_timestamps": len(unique_times),
        "acquisitions_declared_by_link_names_inside_or_nearest_180s": len(filtered),
        "nearest_filename_seconds_from_radar_interval": min([
            max((start-t).total_seconds(), (t-stop).total_seconds(), 0) for t in unique_times
        ], default=None),
        "selected_local_zone_bytes": zone_read,
        "ordering_probe_receipts": probe,
        "all_other_UTM_zones_and_unsampled_catalogue_bytes": "not asserted",
        "transient_pixel_or_raster_content_read": False,
    }


def sample_cls(cache):
    sample, proof = grab(CLS, 0, CLS_BYTES - 1)
    root = re.compile(r"S2[A-B]_MUL_ORT_\d+_(\d{8}T\d{6})_(\d{8}T\d{6})_\d+$")
    times = []
    with tarfile.open(fileobj=io.BytesIO(sample), mode="r|gz") as archive:
        try:
            for entry in archive:
                match = root.fullmatch(entry.name.split("/")[-1])
                if entry.isdir() and match:
                    times.append(match.groups())
        except (EOFError, tarfile.ReadError):
            pass
    known = set()
    for i in range(15):
        sources = json.loads((cache / f"cmr{i}.json").read_bytes())
        known.update(key.split("_")[5][:8] for key in sources)
    return {
        "source": "https://zenodo.org/records/10418786",
        "published_scene_count": 60,
        "first_range_tar_scene_directory_timestamps": times,
        "same_utc_date_as_cmr_parent_counts": sum(t[0][:8] in known for t in times),
        "tar_payload_rows_read": 0,
        "entire_archive_read": False,
        "prefix_receipt": proof,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_cmr_cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", choices=("earthview", "cls"), required=True)
    args = parser.parse_args()
    data = ({"earthview_zone_sample": read_zone()} if args.source == "earthview"
            else {"cls_archive_prefix": sample_cls(args.public_cmr_cache)})
    args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
