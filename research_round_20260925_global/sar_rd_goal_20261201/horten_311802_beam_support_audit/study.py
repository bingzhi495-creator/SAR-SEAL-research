"""Aggregate native IW1 beam support using real packet addresses, production angles and public AIS."""
from argparse import ArgumentParser
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import md5, sha256
from io import BytesIO
from itertools import accumulate
import json
from pathlib import Path
import runpy
from time import sleep
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
import requests
from scipy.interpolate import CubicHermiteSpline


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
C = 299792458
F_REF = 37_534_722.24
OFFSET = .05
WATER_HEIGHTS = (-25., 0., 25.)
RESORB = ("https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_RESORB/"
          "S1D_OPER_AUX_RESORB_OPOD_20261206T184759_V20261206T145845_20261206T181855.EOF")


def load(folder, name="study.py"):
    return runpy.run_path(str(PUBLIC / folder / name))


def read(folder, name):
    return json.loads((PUBLIC / folder / name).read_bytes())


def package(source, kind):
    receipt = source["auxiliary"][kind]
    row = receipt["product"]
    for attempt in range(3):
        try:
            with requests.Session() as session:
                session.trust_env = attempt != 1
                with session.get(row["remote_url"], stream=True, auth=lambda request: request,
                                 timeout=(7, 20), headers={"Accept-Encoding": "identity"}) as response:
                    response.raise_for_status()
                    body = response.raw.read(row["size"] + 1)
            break
        except requests.RequestException:
            if attempt == 2:
                raise
            sleep(attempt + .5)
    if (len(body), "md5:" + md5(body, usedforsecurity=False).hexdigest()) != (row["size"], row["hash"]):
        raise ValueError("Auxiliary production archive checksum mismatch")
    with ZipFile(BytesIO(body)) as z:
        member, = [n for n in z.infolist() if Path(n.filename).name == "s1d-" + kind.lower().replace("_", "-") + ".xml"]
        if member.file_size > 7_000_000:
            raise ValueError("Insufficient budget for auxiliary contents")
        root = ET.fromstring(z.read(member))
    for node in root.iter():
        node.tag = node.tag.split("}")[-1]
    return root, {"name": row["product_name"], "url": row["remote_url"],
                  "compressed_bytes": len(body), "sha256": sha256(body).hexdigest()}


def beam_table(source):
    with ThreadPoolExecutor(3) as workers:
        futures = {key: workers.submit(package, source, key) for key in ("AUX_INS", "AUX_CAL", "AUX_PP1")}
        values = {key: task.result() for key, task in futures.items()}
    ins, cal, pp = [values[key][0] for key in ("AUX_INS", "AUX_CAL", "AUX_PP1")]
    steering, = [n for n in ins.iter("swathParams") if n.findtext("swath") == "IW1"]
    rate = float(steering.findtext(".//azimuthSteeringRate"))
    expected_rows = {int(n.findtext("numPri")) for n in ins.iter("isp")
                     if n.findtext("swath") == "IW1" and n.findtext("signal") == "Echo"}
    if expected_rows != {1409}:
        raise ValueError("Unexpected production IW1 sweep aperture length")
    table, = [node.find("azimuthAntennaPattern") for node in cal.iter("calibrationParams")
              if node.findtext("swath") == "IW1" and node.findtext("polarisation") == "VH"]
    db = np.fromstring(table.findtext("values"), sep=" ")
    step = float(table.findtext("azimuthAngleIncrement"))
    angles = (np.arange(len(db)) - len(db)//2) * step
    assert len(db) == 401 and step == .005 and np.isfinite(db).all()
    peak = int(np.argmax(db))
    ranges = {}
    for drop in (3, 6):
        cut = db[peak] - drop
        lo = np.flatnonzero(db[:peak] < cut)[-1]
        hi = peak + np.flatnonzero(db[peak:] < cut)[0]
        ranges[str(drop)] = [float(np.interp(cut, db[lo:lo + 2], angles[lo:lo + 2])),
                             float(np.interp(cut, db[hi - 1:hi + 1][::-1], angles[hi - 1:hi + 1][::-1]))]
    tag_check = sorted({x.tag for x in ins.iter() if "steer" in x.tag.lower()})
    assert set(n.text for n in pp.iter("correctBistaticDelayMethod")) == {"Coarse"}
    return dict(rate=rate, emitted_count=1409, ranges=ranges, peak_angle_deg=float(angles[peak]),
                auxiliary={k:v[1] for k,v in values.items()}, ins_steering_tags=tag_check, pp1_bistatic="Coarse")


def packet(raw):
    assert len(raw) == 68 and raw[12:16].hex() == "352ef853"
    value = lambda a, b: int.from_bytes(raw[a:b], "big")
    return dict(swath=raw[64], signal=raw[63] >> 4, beam_address=value(60, 62) & 1023,
                counter=value(33, 37), ssb_flag=raw[59] >> 7, rank=raw[49] & 31,
                pri_code=value(50, 53), swst_code=value(53, 56), packet_size=value(4, 6)+7)


def packets(beams_build, annotation_build):
    module = load("horten_moss_exact_native_focus_access", "native.py")
    fixed = [r for r in read("horten_moss_exact_native_focus_access", "matched_native_receipt.json")["records"]
             if "_0C85" in r["product"]][0]
    archive = module["Archive"](fixed["url"], cap=1_450_000)
    with ZipFile(archive) as archived:
        entry, = [n for n in archived.namelist() if "-s-vh" in n and n.endswith("-annot.dat")]
        clock, sizes, missing = module["SPAN"]["read_annotations"](archived.read(entry))
    offsets = list(accumulate(sizes, initial=0))
    address_base = fixed["native_member_archive_offset"]
    pos = bisect_left(offsets, fixed["science_outer_range"][0] - address_base)
    assert offsets[pos] + address_base == fixed["science_outer_range"][0]
    assert len(fixed["packet_index"]) == 32
    echo_end = pos
    while clock[echo_end + 1] - clock[echo_end] < 625:
        echo_end += 1
    beams = beams_build.result()
    echo_start = echo_end - beams["emitted_count"] + 1
    focused = annotation_build.result()
    just_before = bisect_left(clock, module["SPAN"]["microseconds"](
        focused["burst"]["sensing_first"] - module["SPAN"]["EPOCH_ANNOTATION"]))
    checks = sorted(set((echo_start - 1, echo_start, echo_start + 1, just_before,
                         (echo_start + echo_end)//2, echo_end - 1, echo_end, echo_end + 1)
                        + tuple(range(pos, pos + 32))))

    def get(i):
        # Each worker owns its own HTTP reader. ETag/range/length are independently checked.
        reader = module["Archive"](fixed["url"], cap=72)
        fields = packet(reader.get(address_base + offsets[i], 68))
        assert fields["packet_size"] == sizes[i] and missing[i] == 0
        return fields, reader.reads[-1]

    with ThreadPoolExecutor(7) as workers:
        replies = dict(zip(checks, workers.map(get, checks), strict=True))
    headers = {i: r[0] for i,r in replies.items()}
    sec = lambda i: module["SPAN"]["EPOCH_ANNOTATION"] + timedelta(microseconds=clock[i])
    assert all(headers[i]["swath"] == 10 and headers[i]["signal"] == 0 for i in range(pos, pos+32))
    actual = [i for i in (echo_start-1, echo_start, echo_start+1) if headers[i]["swath"] == 10 and headers[i]["signal"] == 0]
    if not actual or actual[0] != echo_start or (headers[echo_end+1]["swath"], headers[echo_end+1]["signal"]) == (10,0):
        raise ValueError(f"Production count/actual echo start boundary disagree: {[(i-echo_start, h['swath'], h['signal']) for i,h in headers.items() if i in checks[:5]]}")
    assert headers[echo_end]["counter"] - headers[echo_start]["counter"] + 1 == beams["emitted_count"]
    cs = [headers[i]["beam_address"] for i in range(pos, pos + 32)]
    idx = [echo_start, (echo_start+echo_end)//2, pos, pos+31, echo_end]
    times = [sec(i) for i in range(pos,pos+32)]
    boundaries = {"first": sec(echo_start), "last": sec(echo_end)}
    proof = {k:v.isoformat() for k,v in boundaries.items()}
    proof.update(packet_group_bounds_utc=[times[0].isoformat(), times[-1].isoformat()],
                 packet_group_address_bounds=[cs[0], cs[-1]], checked_offsets_from_echo_start=[i-echo_start for i in idx],
                 tested_echo_roi_addresses=[headers[i]["beam_address"] for i in idx],
                 before_and_after_signal_type=[headers[i]["signal"] for i in (echo_start - 1, echo_end + 1)],
                 packet_group_address_increase_steps=np.unique(np.diff(cs)).tolist(),
                 header_and_annotation_bytes=archive.transferred+72*len(replies),
                 pinned_generated_sha256=fixed["science_sha256"])
    return dict(receive=times, boundaries=boundaries, headers=headers[pos], proof=proof, clock_addresses=cs)


def annotation():
    slc = load("horten_moss_slc_annotation_geometry", "probe.py")
    roots, proof = slc["read_annotations"]("24FB", ("VH",))
    root = roots["VH"]
    burst = slc["selected"](root)
    sensing = burst["sensing_first"]
    dc = next(node for node in root.findall(".//dcEstimate")
              if abs((slc["utc"](node.findtext("fineDceAzimuthStartTime"))-sensing).total_seconds()) < .02)
    dc_geometry = np.fromstring(dc.findtext("geometryDcPolynomial"), sep=" ")
    osvs = slc["orbit_vectors"](root)
    geom = dict(burst=burst, t0=float(dc.findtext("t0")), dc=dc_geometry,
                slope=float(root.findtext(".//azimuthSteeringRate")),
                frequency=float(root.findtext(".//radarFrequency")), proof=proof,
                focused_azimuth_dt=float(root.findtext(".//azimuthTimeInterval")), utc=slc["utc"])
    return geom | {"production_states":osvs, "dc_time":slc["utc"](dc.findtext("azimuthTime"))}


def absolute_orbit(geo, origin):
    read_public = load("horten_moss_slc_annotation_geometry", "probe.py")["get_public"]
    body, proof = read_public(RESORB, 750_000)
    root = ET.fromstring(body)
    assert root.findtext(".//Mission") == "Sentinel-1D" and root.findtext(".//Ref_Frame") == "EARTH_FIXED"
    as_utc = geo["utc"]
    tsec = lambda t: (t-origin).total_seconds()
    rows = [(tsec(as_utc(r.findtext("UTC").removeprefix("UTC="))), r) for r in root.findall(".//OSV")]
    centre = tsec(geo["burst"]["sensing_first"])
    rows = [(t,r) for t,r in rows if abs(t-centre) < 80]
    if not rows or not rows[0][0] < centre-10 < centre+10 < rows[-1][0]:
        raise ValueError("Public RESORB vectors do not bracket the burst.")
    vals = np.array([[float(r.findtext(k)) for k in ("X","Y","Z","VX","VY","VZ")] for _,r in rows])
    curve = CubicHermiteSpline([t for t,_ in rows], vals[:,:3], vals[:,3:], extrapolate=False)
    production = geo["production_states"]
    line = CubicHermiteSpline([tsec(r[0]) for r in production], [r[2] for r in production],
                             [r[3] for r in production], extrapolate=False)
    return curve, line, proof


def make_look_and_yaw(orbit, delay, geometry):
    """Build the common LOS and geometry-DC yaw model for the agreed WGS84 heights."""
    transform = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    wave = C / geometry["frequency"]

    def look_and_yaw(ll, clock):
        local_tx = clock - delay
        local_sat = orbit(local_tx)
        local_velocity = orbit(local_tx, 1)
        speed = np.linalg.norm(local_velocity, axis=1)
        unit = local_velocity / speed[:, None]
        for height in WATER_HEIGHTS:
            world = np.column_stack(transform.transform(ll[:, 0], ll[:, 1], np.full(len(ll), height)))
            toward = world - local_sat
            outgoing = np.linalg.norm(toward, axis=1)
            two_way = 2 * outgoing / C
            for _ in range(4):
                receive = world - orbit(local_tx + two_way)
                two_way = (outgoing + np.linalg.norm(receive, axis=1)) / C
            look = np.rad2deg(np.arcsin(np.einsum("ij,ij->i", toward, unit) / outgoing))
            dc = np.polynomial.polynomial.polyval(two_way - geometry["t0"], geometry["dc"])
            yaw = np.rad2deg(np.arcsin(-dc * wave / (2 * speed)))
            if not np.isfinite(look).all() or not np.isfinite(yaw).all():
                raise ValueError("Nonfinite orbit/geometry support on requested pulses.")
            yield look, yaw

    return look_and_yaw


def common_axis_support(look_and_yaw, coordinates, clocks, steering, lobe):
    """Intersect the fixed three heights and all three axis hypotheses."""
    low, high = lobe
    offsets = (look - steering - yaw for look, yaw in look_and_yaw(coordinates, clocks))
    return np.logical_and.reduce([(off >= low + OFFSET) & (off <= high - OFFSET) for off in offsets])


def geometry_counts(pack, beam, geo, resolver):
    obs = pack["receive"]
    origin = obs[0].replace(minute=0,second=0,microsecond=0)
    tsec = lambda t: (t-origin).total_seconds()
    orbit, production, proof = absolute_orbit(geo, origin)
    clocks = np.array([tsec(t) for t in obs])
    pri = pack["headers"]["pri_code"] / F_REF
    delay = pack["headers"]["rank"] * pri + pack["headers"]["swst_code"]/F_REF
    tx = clocks - delay
    midpoint = sum(map(tsec, pack["boundaries"].values()))/2
    pts = np.array(list(map(tsec, pack["boundaries"].values())))
    slope = beam["rate"]
    assert abs(slope - geo["slope"]) < 1e-8
    steer = slope*(clocks - midpoint)
    span = np.array(pack["proof"]["tested_echo_roi_addresses"])
    endpoints = span[[0,-1]]
    # Relative sign follows the specified backward-to-forward sweep; midpoint-address rule is a cross-check.
    coefficient = slope*(pts[1]-pts[0])/(endpoints[1]-endpoints[0])
    code = coefficient*(np.array(pack["clock_addresses"]) - endpoints.mean())
    models = {"isp_echo_centred": steer, "isp_echo_axis_minus_005deg": steer - OFFSET,
              "isp_echo_axis_plus_005deg": steer + OFFSET, "scaled_hardware_address": code,
              "zero_at_short_window_centre_control": slope*(clocks-clocks.mean()),
              "no_yaw_geometric_dc_control": steer}
    names = ("any", "all", "at_least_16_pulses")
    counts = {(name,level): {n:0 for n in names} for name in (*models, "isp_echo_all_axis_hypotheses")
              for level in beam["ranges"]}
    extended = {level: [] for level in beam["ranges"]}
    observed_axis_displacement = []
    nominal = pts[0] + np.arange(beam["emitted_count"])*pri
    constraints = np.array([tsec(resolver["START"]), tsec(resolver["END"])])
    selected = (nominal >= constraints[0]) & (nominal <= constraints[1])
    nominal = nominal[selected]
    sat = orbit(tx)
    production_sat = production(tx)
    finite = np.isfinite(production_sat).all(axis=1)
    drift = float(np.linalg.norm(sat[finite] - production_sat[finite],axis=1).max()) if finite.any() else None
    look_and_yaw = make_look_and_yaw(orbit, delay, geo)

    def consume(at):
        ll = np.array([at(t) for t in obs])
        within = {}
        for look,yaw in look_and_yaw(ll,clocks):
            observed_axis_displacement.extend([(look-steer-yaw).min(), (look-steer-yaw).max()])
            for name, swing in models.items():
                difference = look-swing-(0 if name.startswith("no_yaw") else yaw)
                for level,(low,high) in beam["ranges"].items():
                    okay = (difference >= low) & (difference <= high)
                    key = (name,level)
                    within[key] = within.get(key,np.ones(len(obs),dtype=bool)) & okay
        for level in beam["ranges"]:
            within["isp_echo_all_axis_hypotheses",level] = np.logical_and.reduce(
                [within[name,level] for name in ("isp_echo_centred","isp_echo_axis_minus_005deg","isp_echo_axis_plus_005deg")])
        for key, masks in within.items():
            counts[key]["any"] += int(masks.any())
            counts[key]["all"] += int(masks.all())
            counts[key]["at_least_16_pulses"] += int(masks.sum() >= 16)
        long_ll = np.array([at(origin+timedelta(seconds=float(x))) for x in nominal])
        for level, lobe in beam["ranges"].items():
            cut = common_axis_support(look_and_yaw, long_ll, nominal, slope*(nominal-midpoint), lobe)
            if cut.any():
                times = nominal[cut]
                extended[level].append([times[0]-pts[0],times[-1]-pts[0],(times[-1]-times[0])*1000,
                                       int(cut.sum())])

    known = resolver["apply_to_311802"](consume)
    assert known["unique_references"] == 3
    aggregate = {method:{db:counts[method,db] for db in beam["ranges"]}
                 for method in (*models, "isp_echo_all_axis_hypotheses")}
    long_scope = {}
    for level, intervals in extended.items():
        rec = {"with_support":len(intervals)}
        if intervals:
            values = np.asarray(intervals)
            rec.update(first_support_offset_s=np.quantile(values[:,0],[0,.5,1]).tolist(),
                       last_support_offset_s=np.quantile(values[:,1],[0,.5,1]).tolist(),
                       span_ms=np.quantile(values[:,2],[0,.5,1]).tolist(),
                       nominal_pulses=np.quantile(values[:,3],[0,.5,1]).tolist())
        long_scope[level] = rec
    return dict(counts=aggregate, ais=known, orbit=proof, production_same_time_orbit_max_m=drift,
                production_same_time_orbit_supported_pulses=int(finite.sum()),
                burst_geometry_dc_coefficients_hz=geo["dc"].tolist(), geo_dc_epoch=geo["dc_time"].isoformat(),
                sweep_window_midpoint_utc=(origin+timedelta(seconds=midpoint)).isoformat(),
                address_degrees_per_code=float(coefficient), maximum_abs_address_vs_time_track_degrees=float(abs(steer-code).max()),
                extrapolated_nominal_grid_pulses=len(nominal), all_axes_nominal_sweep=long_scope,
                all_objects_short_window_relative_azimuth_min_max_deg=[float(min(observed_axis_displacement)),
                                                                      float(max(observed_axis_displacement))],
                plausible_heights_wgs84_m=WATER_HEIGHTS)


def run():
    sources = read("horten_311802_range_clock_audit","results.json")
    with ThreadPoolExecutor(3) as workers:
        a = workers.submit(beam_table,sources)
        b = workers.submit(annotation)
        x = workers.submit(packets,a,b)
        beam,geo,raw = a.result(),b.result(),x.result()
    print("Public raw beam clock:",raw["proof"], flush=True)
    resolver = load("horten_moss_iw311802_position_interface","position_interface.py")
    summary = geometry_counts(raw,beam,geo,resolver)
    return dict(production_beam=beam, packet_clock=raw["proof"], annotation_read=geo["proof"],
                geometry=summary, formal_scored_water_km2=0, raw_waveform_new_bytes=0,
                focused_pixels_new_bytes=0)


if __name__ == "__main__":
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("output",type=Path)
    option = arg.parse_args()
    result = run()
    encoded = json.dumps(result,sort_keys=True,indent=2,allow_nan=False) + "\n"
    with option.output.open("x",encoding="utf-8") as out:
        out.write(encoded)
