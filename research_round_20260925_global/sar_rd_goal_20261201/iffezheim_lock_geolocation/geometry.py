"""Project Iffezheim chamber gates to the two fixed native radar windows."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import requests
from scipy.interpolate import CubicHermiteSpline


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "independent_anonymous_raw_routes"))
from check_baltic_echo import BoundedReader, headers_from_prefix, time_utc

BASE = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
ORB = "https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/"
OSM = "https://api.openstreetmap.org/api/0.6/way/"
LIGHT = 299792458.0
GROUPS = {
    "40DA": (7, "s1a-iw-raw-s-vv-20231109t054317-20231109t054349-051136-062aca.zarr",
             "S1A_OPER_AUX_POEORB_OPOD_20231129T070713_V20231108T225942_20231110T005942.EOF"),
    "79BF": (0, "s1a-iw-raw-s-vv-20240603t171630-20240603t171702-054162-06962d.zarr",
             "S1A_OPER_AUX_POEORB_OPOD_20240623T070809_V20240602T225942_20240604T005942.EOF"),
}
GATES = {"west": (416363899, 416363906), "east": (416363904, 416363918)}


def read(url, cap):
    with requests.get(url, stream=True, auth=lambda z:z, timeout=(6, 16)) as response:
        response.raise_for_status()
        body = response.raw.read(cap+1, decode_content=True)
        assert len(body) <= cap
        return body, dict(url=url, status=response.status_code, bytes=len(body), sha256=sha256(body).hexdigest())


def chamber(gates):
    from math import cos, hypot, radians

    banks, proofs = [], []
    for way in gates:
        body, evidence = read(f"{OSM}{way}/full.json", 5000)
        refs = json.loads(body)["elements"]
        nodes = {o["id"]: (o["lon"], o["lat"]) for o in refs if o["type"] == "node"}
        link, = [o for o in refs if o["type"] == "way" and o["id"] == way]
        assert link["tags"]["waterway"] == "lock_gate" and len(link["nodes"]) == 3
        banks.extend(sorted([nodes[link["nodes"][0]], nodes[link["nodes"][-1]]]))
        proofs.append(evidence)
    corners = [banks[i] for i in (0, 1, 3, 2)]
    coords = np.asarray(corners)
    local = (coords-coords[0]) * [111560*cos(radians(float(coords[:, 1].mean()))), 111212]
    shifted = np.roll(local,-1,axis=0)
    area = np.sum(local[:,0]*shifted[:,1]-local[:,1]*shifted[:,0])/2
    perimeter = sum(hypot(*row) for row in shifted-local)
    return corners, dict(gates=proofs, geodesic_gate_polygon_area_m2=abs(area), perimeter_m=perimeter)


def orbit(body, start):
    states = []
    for osv in ET.fromstring(body).findall(".//OSV"):
        utc = datetime.fromisoformat(osv.findtext("UTC")[4:]).replace(tzinfo=timezone.utc)
        dt = (utc-start).total_seconds()
        if -30 < dt < 30:
            states.append([dt, *[float(osv.findtext(k)) for k in ("X", "Y", "Z", "VX", "VY", "VZ")]])
    s = np.asarray(states)
    assert len(s) >= 5 and s[0,0] < -15 < 15 < s[-1,0]
    return CubicHermiteSpline(s[:,0], s[:,1:4], s[:,4:7], extrapolate=False), len(states)


def projection(key, polygons):
    group, source, filename = GROUPS[key]
    old = json.loads((HERE.parent/"iffezheim_rhine_closed_reach_native"/"native_echo.json").read_text())[key]
    url = f"{BASE}{source}/burst_{group}/zarr.json"
    reader = BoundedReader()
    blob, status = reader.read(url, size=210000)
    assert sha256(blob).hexdigest() == old["header"]["sha256"]
    array, _ = reader.read(f"{BASE}{source}/burst_{group}/echo/zarr.json", max_bytes=4096)
    assert sha256(array).hexdigest() == old["array_metadata"]["sha256"]
    chunk_width = json.loads(array)["chunk_grid"]["configuration"]["chunk_shape"][1]
    packets = headers_from_prefix(blob)
    start = time_utc(packets[0])
    orbital, ore = read(ORB+filename, 5_000_000)
    path, n_states = orbit(orbital, start)
    q = packets[0]
    pri_delay = q["rank"]*q["pri"]
    origin = LIGHT/2*(pri_delay+q["swst"])
    rate = old["range_sample_rate_hz"]
    spacing = LIGHT/(2*rate)
    first_chunk = int(old["echo_chunks"][0]["source"].rsplit("/", 1)[-1])
    original_columns = (first_chunk*chunk_width, first_chunk*chunk_width+511)
    assert old["native_shape"][1] > original_columns[1]
    output = {}
    ticks = np.asarray([(time_utc(x)-start).total_seconds() for x in packets])
    for name, vertices in polygons.items():
        values_range, values_doppler = [], []
        for height in (100, 165, 230):
            for lon, lat in vertices:
                angular_lon, angular_lat = np.radians([lon,lat])
                eccentricity_squared = 6.69437999014e-3
                normal = 6378137.0/np.sqrt(1-eccentricity_squared*np.sin(angular_lat)**2)
                ground = np.asarray(((normal+height)*np.cos(angular_lat)*np.cos(angular_lon),
                                     (normal+height)*np.cos(angular_lat)*np.sin(angular_lon),
                                     (normal*(1-eccentricity_squared)+height)*np.sin(angular_lat)))
                for shift in (pri_delay, pri_delay+q["swst"]):
                    emit = ticks-shift
                    d = np.linalg.norm(path(emit)-ground, axis=1)
                    recv = emit+2*d/LIGHT
                    for _ in range(3):
                        recv = emit+(d+np.linalg.norm(path(recv)-ground, axis=1))/LIGHT
                    r = (recv-emit)*LIGHT/2
                    values_range.extend((r-origin)/spacing)
                    values_doppler.extend(-2*5.405e9/LIGHT*np.gradient(r, ticks))
        lo, hi = min(values_range), max(values_range)
        output[name] = dict(nominal_chamber_columns=[lo,hi], stationary_doppler_hz=[min(values_doppler),max(values_doppler)],
                            overlaps_previous_512_columns=bool(lo<=original_columns[1] and hi>=original_columns[0]),
                            minimum_range_distance_from_previous_m=max(original_columns[0]-hi,lo-original_columns[1],0)*spacing)
    return dict(orbit_receipt=ore, local_orbit_states=n_states, header_status=status, header_sha256=sha256(blob).hexdigest(),
                range_chunk_width=chunk_width,
                old_distance_columns=original_columns, spacing_m=spacing, estimates=output)


def run():
    with ThreadPoolExecutor(6) as pool:
        west = pool.submit(chamber, GATES["west"])
        east = pool.submit(chamber, GATES["east"])
        pairs = dict(west=west.result(), east=east.result())
        polygons = {name:p[0] for name,p in pairs.items()}
        sources = {name:p[1] for name,p in pairs.items()}
        jobs = {key:pool.submit(projection, key, polygons) for key in GROUPS}
        radar = {key:job.result() for key,job in jobs.items()}
    return dict(chamber_sources=sources, radar=radar, height_sensitivity_ellipsoidal_m=[100,165,230],
                raw_clock_hypotheses=2, production_range_offset_applied=False, scored_area_km2=0)


if __name__ == "__main__":
    (HERE / "geometry.json").write_text(json.dumps(run(), indent=2, allow_nan=False)+"\n", encoding="utf-8")
