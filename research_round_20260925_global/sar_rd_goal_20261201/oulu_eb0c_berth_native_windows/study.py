"""Read two standard Oulu native windows using preacquisition quay geometry."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SENTINEL = BASE / "finland_eb0c_fixed_positive_blind" / "study.py"
WAVE = BASE / "wales_82c1_wavenet_native_control" / "measure.py"
W = runpy.run_path(str(WAVE))
F = runpy.run_path(str(SENTINEL))
R = W["reference"]
R.BASE = F["REMOTE"] + "/"
R.EPOCH = F["EPOCH"]
R.GPS_AT_EPOCH = (R.EPOCH - datetime(1980, 1, 6, tzinfo=timezone.utc)).total_seconds() + 18
GEO_CLOCK = ("2021-09-22T15:49:40.246432Z", "2021-09-22T15:49:43.358544Z")
KEYS = ("OR102", "NS201")
LIMIT = 5_000_000


def sha(raw):
    return sha256(raw).hexdigest()


def stage(out, name, values):
    text = (json.dumps(values, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path = out / name
    path.write_bytes(text)
    return sha(text)


def footprint(concept, sub_swath):
    raw, proof = R.read(R.CMR, 36_000, params={"concept_id": concept, "page_size": 1})
    entry, = json.loads(raw)["feed"]["entry"]
    if entry["id"] != concept or f"_{sub_swath}_" not in entry["title"] or "185108" not in entry["title"]:
        raise ValueError("The published IW2 association changed")
    if entry["orbit_calculated_spatial_domains"] != [{"orbit_number":"28813"}]:
        raise ValueError("Unexpected absolute orbit")
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    polygon = unary_union([Polygon(np.fromstring(line,sep=" ").reshape(-1,2)[:,::-1])
                            for record in entry["polygons"] for line in record])
    assert polygon.is_valid and not polygon.is_empty
    umm, subproof = R.read("https://cmr.earthdata.nasa.gov/search/concepts/"+concept+".umm_json", 45_000)
    obj = json.loads(umm)
    temporal = obj.get("umm", obj)["TemporalExtent"]["RangeDateTime"]
    times = temporal["BeginningDateTime"], temporal["EndingDateTime"]
    assert all(abs(R.sec(a)-R.sec(b)) < 1.e-6 for a,b in zip(times,GEO_CLOCK,strict=True))
    entry["time_start"], entry["time_end"] = times
    selected = {k:entry[k] for k in ("id","title","time_start","time_end","polygons")}
    return entry, polygon, dict(geometry_receipt=proof, precise_clock_receipt=subproof,
        scientific_fields_sha256=sha(json.dumps(selected,sort_keys=True).encode()))


def setup(data):
    ap = runpy.run_path(str(F["APRIL"]))
    _, _, _, _, _, _, _, _, dan = ap["modules"]()
    geo = dan["geo"]
    R.EPOCH = F["EPOCH"]
    R.GPS_AT_EPOCH = (R.EPOCH - datetime(1980, 1, 6, tzinfo=timezone.utc)).total_seconds() + 18
    config = runpy.run_path(str(F["FIN"] / "partial_static_rd.py"))
    W["radio_metadata"].__globals__["footprint"] = footprint
    base = {"native_group":1, "swath":"IW2", "asf_focused_concept":"G2988786797-ASF",
            "range_decimation":11, "range_sample_ratio": [4,11]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(F["production"], data, R, geo, config),
                 pool.submit(W["radio_metadata"], base, {"limits":{"header_prefix_each_bytes": 3_300_000}}),
                 pool.submit(W["read_public_grid"])]
        (prod, receipt), radio, (grid, grid_proof) = [job.result() for job in tasks]
    expected = F["read"](SENTINEL.parent / "prelock.json")["production"]
    fields = ("source_GRD","source_lineage_L0","ins_sha256","cal_archive_md5","orbit_sha256")
    assert all(receipt[key] == expected[key] for key in fields)
    assert 0 < radio["clocks"][0] < radio["clocks"][-1] < 33
    assert abs(radio["clock_offset"]) < 1.e-5
    first = radio["first"]
    assert first["rank"] == prod["rank"] and abs(first["pri"]-prod["pri"]) < 1.e-12
    calibration = {"orbit":prod["orbit"],"carrier":prod["carrier"],"sweep":prod["sweep"],
                   "delays":{"IW2":prod["suppression"]-prod["replica"]-prod["bias"]},
                   "angles":{"IW2":(prod["cal_angle"],prod["cal_gain"])}}
    assert sha(grid) == W["GEOID_SHA"]
    return base, radio, calibration, receipt, grid, grid_proof


def wet_points(row, waterward=35.):
    xy = np.asarray(row["position_lonlat_deg"], float)
    azimuth = float(row["water_bearing_deg"])
    length = float(row["indicated_quay_axis_deg"])
    centre = W["GEOD"].fwd(*xy, azimuth, waterward)[:2]
    controls = [W["GEOD"].fwd(*centre, heading, radius)[:2] for heading,radius in (
        (length, 40), (azimuth, 40), (length+180, 40), (azimuth+180, 20))]
    return np.array([centre, *controls])


def elevations(all_points, grid, temporary):
    path = temporary / "geoid.tif"
    with path.open("xb") as out:
        out.write(grid)
    converter = Transformer.from_pipeline(f"+proj=vgridshift +grids={path.as_posix()} +multiplier=1")
    outputs = {}
    for name, points in all_points.items():
        lon,lat = points.T
        _, _, z = converter.transform(lon,lat,np.zeros(len(points)),errcheck=True)
        outputs[name] = np.column_stack(W["TO_ECEF"].transform(lon,lat,z,errcheck=True))
    del converter
    path.unlink()
    return outputs


def summarize(names, values):
    tags = dict(zip(("site","water_north","water_east","water_south","water_west"),
                    ("berth_side","along_1","offshore","along_2","inshore"),strict=True))
    for r in values["fixed_power_checks"]:
        r["point"] = tags[r["point"]]
    nominal = [r["local_same_frequency_background_db"] for r in values["fixed_power_checks"] if r["point"] == "berth_side"
                and r["origin_offset_m"] == 0]
    measures = names["site_nominal_gain_ranges_db"]
    supported = [limits is not None and limits[0] >= -6. for limits in measures.values()]
    return dict(values, berth_side_db=nominal, all_pointing_clock_models_above_minus6db=all(supported))


def execute(data, out, suffix):
    filename = HERE / f"prelock{suffix}.json"
    record = filename.read_bytes()
    locked = json.loads(record)
    assert set(locked["quays"]) == set(KEYS)
    base, radio, cal, prior, grid, grid_proof = setup(data)
    points = {key:wet_points(locked["quays"][key],float(locked.get("waterward_centre_m",35.))) for key in KEYS}
    assert all(radio["ear"].covers(Point(*coordinate)) for values in points.values() for coordinate in values)
    earth = elevations(points, grid, out)
    control = locked["controls"]
    lock = {"selection":{"pulses":64},"limits":{"max_echo_objects_per_site":8},"controls":control}
    geometry, plans = {}, {}
    for key in KEYS:
        geometry[key], plans[key] = W["gate"](base, lock, radio, cal, earth[key], control)
    planned = set(job for one in plans.values() for job in one["jobs"])
    # A 400 kB per-object bound also caps total attempted bytes when a source fails.
    assert sum(len(one["jobs"]) for one in plans.values()) * 400_000 <= LIMIT
    geometry_proof = stage(out,f"geometry{suffix}.json",dict(protocol_sha256=sha(record), source_sha256=sha(Path(__file__).read_bytes()),
        public_input=radio["receipts"], production=prior, geoid=grid_proof, windows=geometry,
        planned_echo_objects=len(planned), formal_scored_area_km2=0,
        identical_to_frozen_250m_domain=False, locked_before_echo=True))
    signals = {}
    for key in KEYS:
        signal = W["signal"](base, lock, plans[key], geometry[key], radio, cal["carrier"], 400_000)
        signals[key] = summarize(geometry[key],signal)
        print(key, signals[key]["berth_side_db"], flush=True)
    spent = sum(obj["bytes"] for s in signals.values() for obj in s["echo_proofs"])
    assert 0 < spent <= LIMIT
    stage(out, f"readout{suffix}.json", dict(geometry_sha256=geometry_proof, windows=signals,
          echo_bytes=spent, independent_vessel_positions_known=0, formal_scored_area_km2=0,
          raw_waveforms_saved=False, new_training_updates=0))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--refined",action="store_true")
    args = parser.parse_args()
    suffix = "_refined" if args.refined else ""
    files = (f"geometry{suffix}.json",f"readout{suffix}.json")
    if any((HERE/f).exists()!=args.verify for f in files):
        parser.error("Existing results must use --verify")
    with TemporaryDirectory(prefix="oulu_eb0c_berth_", dir=args.data) as tmp:
        out = Path(tmp)
        execute(args.data,out,suffix)
        for f in files:
            if args.verify:
                observed = json.loads((out/f).read_bytes())
                expected = json.loads((HERE/f).read_bytes())
                for key in ("source_sha256", "geometry_sha256"):
                    observed.pop(key,None)
                    expected.pop(key,None)
                if f.startswith("geometry"):
                    assert observed["public_input"][0]["precise_clock_receipt"] == expected["public_input"][0]["precise_clock_receipt"]
                    left = observed["public_input"][0].pop("geometry_receipt")
                    right = expected["public_input"][0].pop("geometry_receipt")
                    left.pop("sha256")
                    right.pop("sha256")
                    assert left == right
                    # Existing receipts were sealed before the separate scientific-fields hash.
                    if "scientific_fields_sha256" not in expected["public_input"][0]:
                        observed["public_input"][0].pop("scientific_fields_sha256")
                assert observed==expected, f
            else:
                (out/f).replace(HERE/f)


if __name__ == "__main__":
    main()
