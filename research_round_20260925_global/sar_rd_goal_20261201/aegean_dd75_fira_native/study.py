"""Measure a prelocked Fira wet point with physically addressed DD75 raw VV pulses."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import transform, unary_union


HERE = Path(__file__).resolve().parent
BASE_FILE = HERE.parent / "wales_82c1_wavenet_native_control" / "measure.py"
B = runpy.run_path(str(BASE_FILE))
R = B["reference"]
R.BASE = (
    "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
    "s1a-iw-raw-s-vv-20221025t161527-20221025t161559-045601-0573d8.zarr/"
)
R.RAW = "S1A_IW_RAW__0SDV_20221025T161527_20221025T161559_045601_0573D8_DD75.SAFE"
GRD_ROOT = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2022/10/25/IW/DV/"
R.GRD = GRD_ROOT + "S1A_IW_GRDH_1SDV_20221025T161531_20221025T161556_045601_0573D8_C50D/"
EARLY = GRD_ROOT + "S1A_IW_GRDH_1SDV_20221025T161506_20221025T161531_045601_0573D8_26CF/"
EARLY_RAW = "S1A_IW_RAW__0SDV_20221025T161502_20221025T161534_045601_0573D8_1FB9.SAFE"
R.EPOCH = datetime(2022, 10, 25, 16, 15, tzinfo=timezone.utc)
R.GPS_AT_EPOCH = (R.EPOCH - datetime(1980, 1, 6, tzinfo=timezone.utc)).total_seconds() + 18
R.ORBIT_FILE = "S1A_OPER_AUX_POEORB_OPOD_20221114T081821_V20221024T225942_20221026T005942.EOF"
R.ORBIT = "https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1A/2022/10/" + R.ORBIT_FILE + ".zip"
R.AUX = {
    "AUX_INS": ("S1A_AUX_INS_V20190228T092500_G20211103T111906", "2828035c-792f-4ded-be74-a4caecb63169",
                222773, "d778165287291801e242ab0f04abd923"),
    "AUX_CAL": ("S1A_AUX_CAL_V20190228T092500_G20210104T141310", "55282da1-679d-4ecf-aeef-d06b024451cf",
                625768, "a6d9649370820c4852602fa58147e846"),
}


def local_footprint(concept, swath):
    raw, proof = R.read(R.CMR, 36_000, params={"concept_id": concept, "page_size": 1})
    item, = json.loads(raw)["feed"]["entry"]
    if item["id"] != concept or item["orbit_calculated_spatial_domains"] != [{"orbit_number": "45601"}]:
        raise ValueError("Wrong CMR object or absolute orbit")
    if swath == "IW":
        if item["producer_granule_id"].removesuffix(".SAFE") != R.RAW.removesuffix(".SAFE"):
            raise ValueError("Wrong public native product")
    elif "_IW1_" not in item["title"] or "_VV_3289-" not in item["title"]:
        raise ValueError("Wrong focused catalogue burst")
    polygon = unary_union([Polygon(np.fromstring(ring, sep=" ").reshape(-1, 2)[:, ::-1])
                           for block in item["polygons"] for ring in block])
    stable = {key: item[key] for key in ("id", "title", "time_start", "time_end", "polygons")}
    return item, polygon, proof | {"science_sha256": sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()}


def calibration():
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(R.read, R.GRD + "manifest.safe", 30000),
                pool.submit(R.read, EARLY + "manifest.safe", 30000),
                pool.submit(R.read, R.GRD + "annotation/iw-vv.xml", 2100000),
                pool.submit(R.orbit),
                *(pool.submit(R.open_aux, item) for item in R.AUX.items())]
        (manifest, mp), (earlier, ep), (annotation, ap), (orbit, op), (_, ins, ip), (_, cal, cp) = [
            job.result() for job in jobs]
    def lineage(data):
        return {node.get("role"): node.get("name").rsplit("/", 1)[-1]
                for node in R.xml_bytes(data).findall(".//resource")}
    actual = lineage(manifest)
    preceding = lineage(earlier)
    if actual["Level-0 Product"] != R.RAW or preceding["Level-0 Product"] != EARLY_RAW:
        raise ValueError("Unexpected GRD input ancestry")
    if any(actual[name] != obj[0] + ".SAFE" for name, obj in R.AUX.items()):
        raise ValueError("Wrong instrument auxiliary records")
    grd = R.xml_bytes(annotation)
    header = grd.find("adsHeader")
    fields = ("missionId", "absoluteOrbitNumber", "missionDataTakeId", "polarisation")
    if tuple(header.findtext(key) for key in fields) != ("S1A", "45601", str(int("0573D8", 16)), "VV"):
        raise ValueError("Annotation does not match orbit, data take and polarization")
    replica, = (part.find("referenceReplica") for part in grd.iter("replicaInformation")
                if part.findtext("swath") == "IW1")
    if (replica.findtext("chirpSource"), replica.findtext("pgSource")) != ("Nominal", "Extracted"):
        raise ValueError("Wrong production replica source")
    timing, = (part for part in ins.iter("internalCalibrationParams")
               if part.findtext("swath") == "IW1" and part.findtext("polarisation") == "VV")
    pattern, = (part.find("azimuthAntennaPattern") for part in cal.iter("calibrationParams")
                if part.findtext("swath") == "IW1" and part.findtext("polarisation") == "VV")
    gain = np.fromstring(pattern.findtext("values"), sep=" ")
    offsets = (np.arange(len(gain)) - len(gain)//2) * float(pattern.findtext("azimuthAngleIncrement"))
    delay = (float(ins.findtext(".//deltaTSuppr")) - float(replica.findtext("timeDelay"))
             - float(timing.findtext("swstBias")))
    public = dict(production_level0=actual["Level-0 Product"],
                  earlier_production_level0=preceding["Level-0 Product"],
                  replica_seconds=float(replica.findtext("timeDelay")),
                  nominal_delta_tx_latch_s=float(ins.findtext(".//deltaTXLatch")))
    return dict(orbit=orbit, carrier=float(grd.findtext(".//radarFrequency")),
                sweep=float(grd.findtext(".//azimuthSteeringRate")),
                delays={"IW1": delay}, angles={"IW1": (offsets, gain)}, public=public,
                receipts=[mp, ep, ap, op, ip, cp])


def heights_and_water(lock):
    lon, lat = lock["site_wgs84"]
    settings = lock["controls"]
    points = np.array([(lon, lat), *(B["GEOD"].fwd(lon, lat, az,
                       settings["cardinal_geodesic_offset_metres"])[:2] for az in settings["bearings_degrees"])])
    coastline_source = f"https://api.openstreetmap.org/api/0.6/way/{lock['coastline_way']}/full"
    with ThreadPoolExecutor(max_workers=2) as pool:
        geoid = pool.submit(B["read_public_grid"])
        coast = pool.submit(R.read, coastline_source, 131072)
        coast_wire, coast_proof = coast.result()
        grid_wire, grid_proof = geoid.result()
    doc = ET.fromstring(coast_wire)
    nodes = {element.get("id"): (float(element.get("lon")), float(element.get("lat")))
             for element in doc.findall("node")}
    way, = doc.findall("way")
    if not any(tag.get("k") == "natural" and tag.get("v") == "coastline" for tag in way.findall("tag")):
        raise ValueError("Unexpected mapping feature")
    project = Transformer.from_crs(4326, 32635, always_xy=True).transform
    coast = transform(project, LineString([nodes[n.get("ref")] for n in way.findall("nd")]))
    margins = []
    for q in points:
        node = Point(*project(*q))
        s = coast.project(node)
        near = np.array(coast.interpolate(s).coords[0])
        tangent = np.array(coast.interpolate(s + 1).coords[0]) - np.array(coast.interpolate(s - 1).coords[0])
        offset = np.array(node.coords[0]) - near
        left = tangent[0]*offset[1] - tangent[1]*offset[0]
        if left >= 0 or coast.distance(node) < lock["minimum_map_distance_m"]:
            raise ValueError("Fixed point/controls must be right (wet) of OSM directed shoreline")
        margins.append(coast.distance(node))
    if sha256(grid_wire).hexdigest() != B["GEOID_SHA"]:
        raise ValueError("EGM96 input differs")
    with TemporaryDirectory(prefix="dd75_egm96_") as tmp:
        path = Path(tmp, "grid.tif")
        path.write_bytes(grid_wire)
        converter = Transformer.from_pipeline(f"+proj=vgridshift +grids={path.as_posix()} +multiplier=1")
        _, _, z = converter.transform(*points.T, np.zeros(len(points)), errcheck=True)
        del converter
    earth = np.column_stack(B["TO_ECEF"].transform(*points.T, z, errcheck=True))
    return points, earth, dict(shoreline_distances_m=margins, site_geoid_height_ellipsoid_m=float(z[0])), [
        coast_proof, grid_proof]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=HERE / "geometry.json")
    parser.add_argument("--signal", type=Path)
    args = parser.parse_args()
    prelocked = (HERE / "prelock.json").read_bytes()
    lock = json.loads(prelocked)
    read_radio = B["radio_metadata"]
    read_radio.__globals__["footprint"] = local_footprint
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(calibration), pool.submit(heights_and_water, lock),
                pool.submit(read_radio, lock, lock), pool.submit(local_footprint, lock["raw_concept"], "IW")]
        cal, (coords, earth, coast_meta, coast_proofs), radio, (_, parent, parent_proof) = (
            task.result() for task in jobs)
    if not all(parent.covers(Point(*point)) and radio["ear"].covers(Point(*point)) for point in coords):
        raise ValueError("Control exceeds exact CMR footprint")
    local, plan = B["gate"](lock, lock, radio, cal, earth, lock["controls"])
    start_col = local["start_echo_column"]
    minimums = [float(t.min()) for t in plan["indices"][:, 0, 1]]
    maximums = [float(t.max()) for t in plan["indices"][:, 0, 1]]
    proofs = cal["receipts"] + coast_proofs + radio["receipts"] + [parent_proof]
    wire_metadata = sum(proof["bytes"] for proof in proofs)
    if wire_metadata > lock["limits"]["max_total_metadata_bytes"]:
        raise ValueError("Aggregate public metadata exceeded the registered bound")
    report = dict(prelock_sha256=sha256(prelocked).hexdigest(),
                  inherited_method_sha256=sha256(BASE_FILE.read_bytes()).hexdigest(),
                  geometry=local | coast_meta, production=cal["public"], receipts=proofs,
                  selected_centre_range_indices=[list(v) for v in zip(minimums, maximums)],
                  prior_random_chunk_overlaps_this_window=[0, 0] in [list(job) for job in plan["jobs"]],
                  actual_metadata_bytes=wire_metadata, scoreable_ships=0, scoreable_water_km2=0)
    B["dump"](args.geometry, report)
    if args.signal:
        block_cap = min(700000, lock["limits"]["max_total_wire_echo_bytes"]//len(plan["jobs"]))
        m = B["signal"](lock, lock, plan, local, radio, cal["carrier"], block_cap)
        B["dump"](args.signal, report | {"measurements": m,
                                         "actual_echo_bytes": sum(x["bytes"] for x in m["echo_proofs"])})


if __name__ == "__main__":
    main()

