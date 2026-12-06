"""NIVA source time-coordinate screening over a bounded Doppler reference date."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import numpy as np
import requests

from ferry import DAY, HERE, PROFILE, sender_geometry, summarize

THREDDS = "https://thredds.niva.no/thredds/"
ROOT = THREDDS + "dodsC/datasets/nrt/"
CHUNK = 12_000
TOTAL_CAP = 12_000_000
CASE = "norbjoern.nc"


def fetch(url, maximum):
    error = None
    for proxied in (True, False, True):
        try:
            with requests.Session() as client:
                client.trust_env = proxied
                client.auth = lambda request: request
                with client.get(url, stream=True, timeout=(7, 14), headers={"Accept-Encoding": "identity"}) as reply:
                    reply.raise_for_status()
                    data = reply.raw.read(maximum + 1)
            if not 0 < len(data) <= maximum:
                raise ValueError("Anonymous recipient data exceeded a bounded size")
            return data.decode("utf-8"), {"http": 200, "bytes": len(data), "sha256": sha256(data).hexdigest()}
        except (requests.RequestException, OSError) as exc:
            error = type(exc).__name__
            time.sleep(.2)
    raise RuntimeError(f"Bounded NIVA endpoint failed: {error}")


def declarations(path):
    schema, status = fetch(ROOT + path + ".dds", 32_000)
    meta, quality = fetch(ROOT + path + ".das", 32_000)
    size, = re.findall(r"\bInt32 time\[time = (\d+)\]", schema)
    assert re.search(r"seconds since 1970-01-01", meta)
    published = dict(re.findall(r'String (time_coverage_\w+|geospatial_\w+|featureType) "([^"\n]+)";', meta))
    return int(size), {"schema": status, "attributes": quality, "published": published}


def index_ranges(total):
    return [(start, min(start + CHUNK - 1, total - 1)) for start in range(0, total, CHUNK)]


def get_values(path, columns, extent):
    start, stop = extent
    term = ",".join(f"{field}[{start}:1:{stop}]" for field in columns)
    document, receipt = fetch(ROOT + path + ".ascii?" + term, min(610_000, 5_000 + 18 * len(columns) * (stop - start + 1)))
    _, _, body = document.partition("---------------------------------------------")
    assert body
    answer = {}
    for field in columns:
        line = re.search(rf"(?m)^{field}\[\d+\]\s*\n([^\n]+)", body)
        assert line
        values = np.fromstring(line[1].strip(), sep=",", dtype=np.int64 if field=="time" else np.float64)
        assert len(values) == stop - start + 1
        answer[field] = values
    return extent, answer, receipt


def account(time_values, targets):
    matched = []
    for (a, b), data, receipt in time_values:
        selected = np.flatnonzero(targets(data["time"]))
        if selected.size:
            cuts = np.r_[0, np.nonzero(np.diff(selected) != 1)[0] + 1, len(selected)]
            matched.extend((int(a + selected[l]), int(a + selected[r-1])) for l,r in zip(cuts[:-1],cuts[1:]))
    return matched


def run():
    size, schema = declarations(CASE)
    near_start = int(DAY)
    target = lambda value: (value >= near_start) & (value < near_start + 86_400)
    full_time_bytes = 0
    sample, sample_receipts = {}, {}
    with ThreadPoolExecutor(5) as workers:
        for (a,b), data, receipt in workers.map(lambda extent: get_values(CASE, ("time",), extent), index_ranges(size)):
            sample[(a,b)] = data["time"]
            sample_receipts[(a,b)] = receipt
            full_time_bytes += receipt["bytes"]
            assert full_time_bytes <= TOTAL_CAP
        spans = account([(ext, {"time":values}, sample_receipts[ext]) for ext,values in sample.items()], target)
        measured = list(workers.map(lambda extent: get_values(CASE,("time","latitude","longitude"),extent), spans))
    final_size, final_schema = declarations(CASE)
    if final_size < size or final_size < max(b for _,b in sample):
        raise ValueError("Provider's time coordinate contracted during retrieval")
    if final_size > size:
        _, append, extra = get_values(CASE, ("time",), (size, final_size-1))
        assert not target(append["time"]).any()
    clock_values = np.concatenate(list(sample.values()))
    assert len(clock_values) == size
    all_times = np.concatenate([data["time"] for _,data,_ in measured]) if spans else np.empty(0,np.int64)
    all_lon = np.concatenate([data["longitude"] for _,data,_ in measured]) if spans else np.empty(0)
    all_lat = np.concatenate([data["latitude"] for _,data,_ in measured]) if spans else np.empty(0)
    assert len(all_times) == int(target(clock_values).sum()) and target(all_times).all()
    finite = np.isfinite(all_lat) & np.isfinite(all_lon) & (abs(all_lat)<=90) & (abs(all_lon)<=180)
    fixed = json.loads(PROFILE.read_bytes())["per_group"]
    geo = dict(map(sender_geometry, [(int(g), item["focus"]["concept"]) for g,item in fixed.items()]))
    groups = {str(g): summarize([(all_times[finite],all_lon[finite],all_lat[finite])], geometry, fixed[str(g)])
              for g,geometry in geo.items()}
    for record in groups.values():
        record["day_unique_finite_positions_inside_catalogue_outline"] = record.pop(
            "day_unique_good_qc_positions_inside_catalogue_outline")
        record["nearest_finite_point_within_180_s_to_catalogue_outline_m"] = record.pop(
            "nearest_good_point_within_180_s_to_catalogue_outline_m")
    out = {"source": ROOT+CASE, "schema_and_attributes": schema,
           "public_time_coordinate_rows": size, "time_slices": len(sample), "full_time_coordinate_bytes": full_time_bytes,
           "decoded_time_min_max_utc": [datetime.fromtimestamp(int(x), timezone.utc).isoformat() for x in (clock_values.min(),clock_values.max())],
           "nonmonotonic_time_steps": int((np.diff(clock_values)<0).sum()), "target_day_record_count": int(len(all_times)),
           "target_day_finite_positions": int(finite.sum()), "target_day_source_position_qc_field": False,
           "target_day_positions_transfer_bytes": sum(r["bytes"] for _,_,r in measured),
           "source_length_after_query": final_size, "source_final_schema": final_schema["schema"], "groups": groups,
           "raw_positions_persisted": False, "waveform_bytes": 0, "formal_detector_metrics": None}
    return out


if __name__ == "__main__":
    result = json.dumps(run(), allow_nan=False, indent=2, sort_keys=True) + "\n"
    (HERE / "niva_result.json").write_text(result, encoding="utf8", newline="\n")
    print(result, flush=True)
