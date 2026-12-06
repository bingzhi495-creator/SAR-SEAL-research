"""Read and test entire official West ICOADS day arrays for independent reference support."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import struct

import numpy as np
from pyproj import Transformer
from shapely.geometry import shape
import shapely

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
WELSH = PUBLIC / "wales_icoads_reference/evaluate.py"
DAYS = {"20200824": "S1A_IW_SLC__1SDV_20200824T052155_20200824T052225_034044_03F3B6_EA99",
        "20200910": "S1A_IW_SLC__1SDV_20200910T053004_20200910T053034_034292_03FC65_1F7A"}
UCAR = ("https://thredds.rda.ucar.edu/thredds/dodsC/files/d548003/"
        "netcdf_r3.0.2_2020/IMMA1_R3.0.2_")
ASF = "https://api.daac.asf.alaska.edu/services/search/param"
CAP = 4_500_000


def obstime(row):
    return datetime.fromisoformat(row.replace("Z", "+00:00")).astimezone(timezone.utc)


def publisher_window(fetch, product):
    raw = fetch(ASF, 250_000, {"granule_list": product, "output": "geojson"})
    features = json.loads(raw)["features"]
    selected = [x for x in features if x["properties"]["fileID"] == product + "-SLC"]
    if len(selected) != 1:
        raise ValueError("One original authoritative SLC footprint is required")
    row = selected[0]
    info, poly = row["properties"], shape(row["geometry"])
    if not poly.is_valid or poly.is_empty:
        raise ValueError("Unexpected public nominal footprint")
    dates = product.split("_")
    a, b = [obstime(info[k]) for k in ("startTime", "stopTime")]
    minute = [datetime.strptime(dates[i], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for i in (5, 6)]
    if not all(abs((seen-labelled).total_seconds()) < 2 for seen, labelled in zip((a, b), minute, strict=True)):
        raise ValueError("Sensing clocks do not agree with original SLC stamp")
    return a, b, poly, sha256(raw).hexdigest()


def read_fields(fetch, types, url, rows):
    query = ",".join(f"{name}[0:1:{rows-1}]" for name in types)
    raw = fetch(url + ".dods?" + query, CAP)
    report, sep, packet = raw.partition(b"\nData:\n")
    if not sep:
        raise ValueError("Missing DAP2 binary marker")
    current, out = 0, {}
    for name, datatype in types.items():
        if f"{name}[obs = {rows}];".encode("ascii") not in report:
            raise ValueError(f"Unexpected DAP2 declared observation count for {name}")
        if struct.unpack_from(">II", packet, current) != (rows, rows):
            raise ValueError(f"Wrong XDR vector length for {name}")
        current += 8
        out[name] = np.frombuffer(packet, dtype=datatype, count=rows, offset=current)
        current += rows * np.dtype(datatype).itemsize
    if current != len(packet):
        raise ValueError("Incomplete or unexpected DAP response payload")
    return out, dict(transfer_bytes=len(raw), dap_sha256=sha256(raw).hexdigest(), entire_declared_day_read=True)


def archived_mask(audit, data, day):
    ordinary = audit["ordinary"]
    with np.load(ordinary(data / "paired_dense_teacher" / f"{day}_calls.npz"), allow_pickle=False) as source:
        origin = audit["origin"](data, day, source["ordinary"])
    return audit["mask_query"](data, day, origin)


def summarize(api, data, audit, day, region, begin, finish, fields):
    midnight = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp()
    lo, hi = begin.timestamp(), finish.timestamp()
    mid = (lo+hi)/2
    time = np.asarray(fields["time"], dtype=float) * 86400. + api["EPOCH"].timestamp()
    h = np.asarray(fields["HR"], dtype=float)
    x = (np.asarray(fields["lon"], dtype=float)+180.) % 360. - 180.
    y = np.asarray(fields["lat"], dtype=float)
    pt = fields["PT"]
    good = (np.isfinite(h) & (0 <= h) & (h < 24) & (abs(time-midnight-h*3600.) <= 1.)
            & np.isfinite(x) & np.isfinite(y) & (-90 <= y) & (y <= 90))
    ids = np.flatnonzero(good)
    polygon = np.zeros(len(good), dtype=bool)
    polygon[ids] = shapely.intersects_xy(region, x[ids], y[ids])
    inside = np.flatnonzero(polygon)
    reached = np.zeros(len(good), dtype=bool)
    if len(inside):
        forward = Transformer.from_crs(4326, 32631, always_xy=True)
        reached[inside] = archived_mask(audit, data, day)(np.column_stack(forward.transform(x[inside], y[inside])))
    cut = {"whole_utc_day": good, "during_capture": (time >= lo) & (time <= hi)}
    cut.update({f"within_{s}s": abs(time-mid) <= s for s in api["GATES"]})
    nearest = {name: (float(abs(time[mask & (pt==5)]-mid).min()) if np.any(mask & (pt==5)) else None)
               for name, mask in (("nominal", polygon), ("old_actual_mask", reached))}
    return dict(valid_clock_position=int(good.sum()), nearest_ship_s=nearest,
                nominal={name: api["counts"](polygon & window, pt) for name, window in cut.items()},
                old_actual_mask={name: api["counts"](reached & window, pt) for name, window in cut.items()})


def run(data, project):
    api = runpy.run_path(str(WELSH))
    audit = runpy.run_path(str(PUBLIC / "west_dated_fixed_catalog/catalog_audit.py"))
    fetch, types = api["requested"], api["TYPES"]

    def prelock(day):
        own = json.loads((project / "later_acquisitions" / day / "reference.json").read_bytes())["product"]
        if own != DAYS[day]:
            raise ValueError("Ordinary product changed")
        a, b, region, metadata = publisher_window(fetch, own)
        pretty = datetime.strptime(day, "%Y%m%d").date().isoformat()
        url = UCAR + pretty + ".nc"
        dds = fetch(url + ".dds", 25_000)
        size = re.search(rb"Float64 time\[obs = (\d+)\];", dds)
        if size is None:
            raise ValueError("Official DDS observation dimension unavailable")
        rows = int(size[1])
        if len(types) == 0 or not 0 < rows * sum(np.dtype(t).itemsize for t in types.values()) < CAP:
            raise ValueError("Declared contemporary day exceeds bounded field budget")
        return a, b, region, url, rows, dict(product=own, start=a.isoformat(), end=b.isoformat(),
                                           footprint_sha256=sha256(region.wkb).hexdigest(), public_dds=url+".dds",
                                           asf_metadata_sha256=metadata, dds_sha256=sha256(dds).hexdigest(), rows=rows)

    with ThreadPoolExecutor(2) as pool:
        states = dict(zip(DAYS, pool.map(prelock, DAYS), strict=True))
    lock = HERE / "lock.json"
    cfg = dict(days={day: state[-1] for day, state in states.items()},
               protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
               windows_s=api["GATES"], exact_after_nominal_and_old_water=True, platform_ship_PT=5,
               max_daily_response_bytes=CAP)
    lock.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    def observe(day):
        begin, finish, region, url, rows, _ = states[day]
        readings, transport = read_fields(fetch, types, url, rows)
        return dict(samples=summarize(api, data, audit, day, region, begin, finish, readings), **transport)

    with ThreadPoolExecutor(2) as pool:
        receipts = dict(zip(DAYS, pool.map(observe, DAYS), strict=True))
    result = dict(by_day=receipts, lock_sha256=sha256(lock.read_bytes()).hexdigest(), individual_data_persisted=False,
                  raw_radar_read=False, formal_confirmation_scored=False)
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for day, row in receipts.items():
        sample = row["samples"]
        print(day, row["transfer_bytes"], sample["valid_clock_position"], sample["nearest_ship_s"],
              {k: {window: v["explicit_ship_PT5"] for window, v in sample[k].items()}
               for k in ("nominal", "old_actual_mask")}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    run(args.data, args.project)
