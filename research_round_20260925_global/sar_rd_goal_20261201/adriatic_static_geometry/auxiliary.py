"""Verify historical sensor geometry from the radar packet, auxiliary files and GRD tie grid."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import requests
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SAR_RD_DATA_ROOT", "D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
CACHE = DATA / HERE.name / "private"
GPS = datetime(1980, 1, 6, tzinfo=timezone.utc)
EPOCH = datetime(2022, 10, 6, 5, 19, 43, tzinfo=timezone.utc)
ORBIT = "S1A_OPER_AUX_POEORB_OPOD_20221026T082034_V20221005T225942_20221007T005942.EOF"
ORBIT_URL = "https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/" + ORBIT
INS = "S1A_AUX_INS_V20190228T092500_G20211103T111906"
INS_URL = "https://sar-mpc.eu/api/v1/?product_name=" + INS + "&format=json"
SOURCE = "s1a-iw-raw-s-vh-20221006t051943-20221006t052016-045317-056af5.zarr"
C = 299792458.


def get(url):
    response = requests.get(url, timeout=(15, 40), auth=lambda request:request)
    response.raise_for_status()
    assert len(response.content) < 5_000_000
    return response


def install(path, data):
    if path.is_file():
        assert path.read_bytes() == data
        return
    temp = path.with_suffix(".aux-partial")
    temp.write_bytes(data)
    temp.replace(path)


def utc(value):
    return datetime.fromisoformat(value.removeprefix("UTC=")).replace(tzinfo=timezone.utc)


def seconds(value):
    return (utc(value) - EPOCH).total_seconds()


def stats(values):
    values = np.asarray(values, dtype=float)
    assert values.size and np.isfinite(values).all()
    return {"n":len(values), "median":float(np.median(values)),
            "abs_p95":float(np.percentile(abs(values), 95)), "abs_max":float(max(abs(values)))}


def orbit():
    response = get(ORBIT_URL)
    content = response.content
    assert hashlib.md5(content).hexdigest() == response.headers["ETag"].strip('"')
    tree = ET.fromstring(content)
    assert tree.findtext(".//Mission") == "Sentinel-1A" and tree.findtext(".//File_Type") == "AUX_POEORB"
    assert tree.findtext(".//Ref_Frame") == "EARTH_FIXED" and tree.findtext(".//Time_Reference") == "UTC"
    start, end = [tree.findtext(".//Validity_"+field) for field in ("Start", "Stop")]
    assert seconds(start) < -180 and seconds(end) > 180
    install(CACHE / ORBIT, content)
    states = [(seconds(node.findtext("UTC")), node) for node in tree.findall(".//OSV")]
    states = [(t,n) for t,n in states if abs(t) <= 180]
    times = np.asarray([t for t,_ in states])
    assert np.all(np.diff(times) == 10) and times.min() < -160 and times.max() > 160
    assert all(n.findtext("Quality") == "NOMINAL" and int(n.findtext("Absolute_Orbit")) == 45317
               for t,n in states if 0 <= t <= 34)
    state = np.asarray([[float(n.findtext(k)) for k in ("X","Y","Z","VX","VY","VZ")] for _,n in states])
    spline = CubicHermiteSpline(times, state[:,:3], state[:,3:], extrapolate=False)
    return spline, dict(url=ORBIT_URL, file=ORBIT, sha256=hashlib.sha256(content).hexdigest(),
                        validity_utc=[start, end], interpolation="Earth-fixed 10 s POE states, cubic Hermite using velocities")


def instrument():
    row, = [r for r in get(INS_URL).json()["results"] if r["product_name"] == INS]
    zipped = get(row["remote_url"]).content
    assert len(zipped) == row["size"] and "md5:"+hashlib.md5(zipped).hexdigest() == row["hash"]
    with ZipFile(BytesIO(zipped)) as archive:
        name, = [n for n in archive.namelist() if "/data/" in n and n.endswith(".xml")]
        content = archive.read(name)
    tree = ET.fromstring(content)
    install(CACHE/(INS+"_instrument.xml"), content)
    return tree, dict(archive_url=row["remote_url"], authority_query=INS_URL, member=name,
                      archive_bytes=len(zipped), archive_md5=row["hash"], member_sha256=hashlib.sha256(content).hexdigest())


def xyz(lon_deg, lat_deg, h):
    # ECEF on WGS84, ellipsoidal heights as declared by the Level-1 grid.
    lon, lat = np.deg2rad([lon_deg,lat_deg])
    e2 = (1/298.257223563)*(2-1/298.257223563)
    n = 6378137 / np.sqrt(1-e2*np.sin(lat)**2)
    return np.array([(n+h)*np.cos(lat)*np.cos(lon), (n+h)*np.cos(lat)*np.sin(lon), (n*(1-e2)+h)*np.sin(lat)])


def tie_grid(tree, spline, interval):
    residual, dt = [], []
    total = 0
    for gp in tree.findall(".//geolocationGridPoint"):
        total += 1
        t = seconds(gp.findtext("azimuthTime"))
        if not interval[0] <= t <= interval[1]:
            continue
        position = xyz(*(float(gp.findtext(k)) for k in ("longitude","latitude","height")))
        ground = np.linalg.norm(spline(t)-position)
        residual.append(ground-C/2*float(gp.findtext("slantRangeTime")))
        zero = brentq(lambda u:np.dot(spline(u)-position,spline(u,1)), t-1, t+1)
        dt.append(1000*(zero-t))
    states = []
    for node in tree.findall(".//orbitList/orbit"):
        t = seconds(node.findtext("time"))
        if abs(t)<=120:
            assert node.findtext("frame") == "Earth Fixed"
            states.append(np.linalg.norm(spline(t)-[float(node.findtext("position/"+k)) for k in "xyz"]))
    return dict(total_grid_rows=total, eligible_grid_rows=len(residual),
                grd_vs_precise_state_distance_m=stats(states),
                slant_minus_annotation_m=stats(residual), zd_minus_annotation_ms=stats(dt))


def embedded(spline):
    attrs=json.loads((DATA/"adriatic_reference_intake"/SOURCE/"root.json").read_bytes())["attributes"]
    rows = attrs["ephemeris"]
    unique = {}
    for row in rows:
        stamp = int(row["time_stamp"])
        value = tuple(float(row[k]) for k in ("x","y","z","vx","vy","vz"))
        assert stamp not in unique or unique[stamp] == value
        unique[stamp] = value
    values = np.asarray([v for _,v in sorted(unique.items())])
    times = np.array([s/2**24-18-(EPOCH-GPS).total_seconds() for s in sorted(unique)])
    assert np.all(np.diff(times)==1) and min(times)>-3 and max(times)<36
    offset_check={}
    for delta in (-0.125, 0.125):
        offset_check[str(delta)]=dict(position_norm_m=stats(np.linalg.norm(values[:,:3]-spline(times+delta),axis=1)),
                                      velocity_norm_mps=stats(np.linalg.norm(values[:,3:]-spline(times+delta,1),axis=1)))
    return dict(total_repeated_rows=len(rows),unique_epochs=len(unique), cadence_s=1,
                stamp_encoding_tested="2^-24 GPS seconds since GPS epoch, GPS-UTC=18 s in 2022",
                utc_bounds=[(EPOCH+timedelta(seconds=t)).isoformat() for t in (times.min(),times.max())],
                position_norm_m=stats(np.linalg.norm(values[:,:3]-spline(times),axis=1)),
                velocity_norm_mps=stats(np.linalg.norm(values[:,3:]-spline(times,1),axis=1)),
                diagnostic_offsets_seconds=offset_check,
                clock_note="Post hoc time-offset sensitivity only. The publisher root carries a single time_stamp with PVT and attitude; original packet words 19-22 and 37-40 independently time-tag PVT and attitude. Provenance of the single derived stamp remains unverified. Use the independently validated POE orbit without fitting a time shift.",
                source_packet_specification="https://sentinels.copernicus.eu/documents/247904/2142675/Sentinel-1-SAR-Space-Packet-Protocol-Data-Unit.pdf")


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        orbit_result=pool.submit(orbit)
        instrument_result=pool.submit(instrument)
        spline,orb=orbit_result.result()
        ins,aux=instrument_result.result()
    scope = {}
    models = {}
    inventory=json.loads((HERE.parent/"adriatic_reference_intake"/"catalogue.json").read_bytes())
    interval=[seconds(s) for s in inventory["header_time_support_utc"]]
    for manifest in sorted(CACHE.glob("S1A_IW_GRDH_*/manifest.safe")):
        ids=set(re.findall(r"S1A_AUX_INS_V\d{8}T\d{6}_G\d{8}T\d{6}",manifest.read_text(encoding="utf8")))
        assert ids=={INS}
        product=manifest.parent.name
        tree=ET.parse(manifest.parent/"annotation_vh.xml")
        header=tree.find(".//adsHeader")
        assert header.findtext("missionId")=="S1A" and header.findtext("polarisation")=="VH"
        assert int(header.findtext("absoluteOrbitNumber"))==45317 and "_045317_056AF5_" in product
        scope[product]=tie_grid(tree,spline,interval)
        for swath in ("IW1","IW2","IW3"):
            cal,=[n for n in ins.iter("internalCalibrationParams") if n.findtext("swath")==swath and n.findtext("polarisation")=="VH"]
            steering,=[n for n in ins.iter("swathParams") if n.findtext("swath")==swath]
            rep,=[n for n in tree.findall(".//replicaInformation") if n.findtext("swath")==swath]
            model=dict(azimuth_steering_deg_per_s=float(steering.findtext("radarParams/azimuthSteeringRate")),
                       swst_bias_s=float(cal.findtext("swstBias")), delta_t_suppr_s=float(ins.findtext(".//deltaTSuppr")),
                       replica_source=rep.findtext("referenceReplica/chirpSource"),
                       replica_delay_s=float(rep.findtext("referenceReplica/timeDelay")),
                       carrier_hz=float(tree.findtext(".//radarFrequency")))
            models.setdefault(product,{})[swath]=model
    assert len(scope)==3
    out=dict(precise_orbit=orb,instrument=aux,models_by_grd_swath_VH=models,
             tie_grid_interval_utc=inventory["header_time_support_utc"],interval_end_basis=inventory["end_time_method"],
             gridded_earth_checks=scope,L0_embedded_vs_precise=embedded(spline),
             interpretation="Test of Earth-fixed instrument, orbit and Level-1 grid geometry. No object reference, image or detected object enters these checks. Product tie points use processor-derived quantities and do not give independently surveyed surface accuracy.")
    temp=HERE/"auxiliary.partial"
    temp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    temp.replace(HERE/"auxiliary.json")


if __name__ == "__main__":
    main()
