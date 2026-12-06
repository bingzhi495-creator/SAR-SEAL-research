"""Evaluate independently reported fixed marine sites in bounded public L0 VV."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Geod, Transformer
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import transform, unary_union
import zstandard
from urllib3.exceptions import HTTPError


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "celtic_82c1_georeferenced_rd"))
import public_inputs as reference
from measure import two_way

C = 299_792_458.0
GEOD = Geod(ellps="WGS84")
TO_ECEF = Transformer.from_crs(4979, 4978, always_xy=True)
EQUAL_AREA = Transformer.from_crs(4326, 6933, always_xy=True).transform
GEOID_URL = "https://cdn.proj.org/us_nga_egm96_15.tif"
GEOID_SHA = "db493027562c9b004d7220fa881f5603adada4e1c5029b933fa7de4547b0e78d"


def footprint(ident, swath):
    raw, proof = reference.read(reference.CMR, 36_000, params={"concept_id": ident, "page_size": 1})
    item, = json.loads(raw)["feed"]["entry"]
    if (item["id"] != ident or item["orbit_calculated_spatial_domains"] != [{"orbit_number": "35525"}]
            or f"_{swath}_" not in item["title"] or "_VV_" not in item["title"]):
        raise ValueError("ASF geometry does not belong to the locked orbit, polarization and swath")
    polygon = unary_union([Polygon(np.fromstring(ring, sep=" ").reshape(-1, 2)[:, ::-1])
                           for group in item["polygons"] for ring in group])
    if not polygon.is_valid or polygon.is_empty:
        raise ValueError("ASF supplied invalid geometry")
    stable_keys = ("id", "title", "time_start", "time_end", "orbit_calculated_spatial_domains", "polygons")
    stable = json.dumps({k:item[k] for k in stable_keys}, sort_keys=True, separators=(",", ":")).encode()
    return item, polygon, proof | dict(scientific_fields_sha256=sha256(stable).hexdigest())


def calibration():
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(reference.read, reference.GRD + "manifest.safe", 28_000),
                pool.submit(reference.read, reference.GRD + "annotation/iw-vv.xml", 1_900_000),
                pool.submit(reference.orbit),
                pool.submit(reference.open_aux, ("AUX_INS", reference.AUX["AUX_INS"])),
                pool.submit(reference.open_aux, ("AUX_CAL", reference.AUX["AUX_CAL"]))]
        (manifest, mp), (annot, ap), (orbit, op), (_, ins, ip), (_, cal, cp) = [job.result() for job in jobs]
    lineage = {node.get("role"): node.get("name").rsplit("/", 1)[-1]
               for node in reference.xml_bytes(manifest).findall(".//resource")}
    if lineage.get("Level-0 Product") != reference.RAW or any(
            lineage.get(key) != record[0] + ".SAFE" for key, record in reference.AUX.items()):
        raise ValueError("Unexpected official processing lineage")
    annotation = reference.xml_bytes(annot)
    fields = ("missionId", "absoluteOrbitNumber", "missionDataTakeId", "polarisation")
    if tuple(annotation.find("adsHeader").findtext(key) for key in fields) != ("S1A", "35525", "272206", "VV"):
        raise ValueError("Production annotation is not the locked collection")
    angles = {}
    delays = {}
    for wave in ("IW1", "IW2"):
        inst, = (node for node in ins.iter("internalCalibrationParams")
                 if node.findtext("swath") == wave and node.findtext("polarisation") == "VV")
        replica, = (node.find("referenceReplica") for node in annotation.findall(".//replicaInformation")
                    if node.findtext("swath") == wave)
        if replica.findtext("chirpSource") != "Nominal" or replica.findtext("pgSource") != "Extracted":
            raise ValueError("Unexpected production reference pulse")
        delays[wave] = (float(ins.findtext(".//deltaTSuppr")) - float(replica.findtext("timeDelay"))
                        - float(inst.findtext("swstBias")))
        beam, = (node.find("azimuthAntennaPattern") for node in cal.findall(".//calibrationParams")
                 if node.findtext("swath") == wave and node.findtext("polarisation") == "VV")
        gain = np.fromstring(beam.findtext("values"), sep=" ")
        step = float(beam.findtext("azimuthAngleIncrement"))
        angles[wave] = (step * (np.arange(len(gain)) - len(gain)//2), gain)
    return dict(orbit=orbit, carrier=float(annotation.findtext(".//radarFrequency")),
                sweep=float(annotation.findtext(".//azimuthSteeringRate")),
                delays=delays, angles=angles, receipts=[mp, ap, op, ip, cp])


def read_public_grid():
    for attempt in range(3):
        try:
            return reference.read(GEOID_URL, 3_000_000)
        except (HTTPError, RuntimeError):
            if attempt == 2:
                raise


def water_and_heights(settings, points, ocean_path):
    if ocean_path is None:
        ocean, water_proof = reference.read(reference.OCEAN_GIT, 10_200_000)
    else:
        if ocean_path.stat().st_size > 10_200_000:
            raise ValueError("Local public water file is larger than the registered edition")
        ocean = ocean_path.read_bytes()
        water_proof = dict(url=reference.OCEAN_GIT, bytes=len(ocean), sha256=sha256(ocean).hexdigest())
    if sha256(ocean).hexdigest() != reference.OCEAN_SHA:
        raise ValueError("Wrong Natural Earth edition")
    clip = box(-5.30, 51.39, -3.86, 51.54)
    geometry = [shape(f["geometry"]) for f in json.loads(ocean)["features"]]
    sea = unary_union([poly.intersection(clip) for poly in geometry if box(*poly.bounds).intersects(clip)])
    wet = transform(EQUAL_AREA, sea).buffer(-settings["shore_buffer_epsg6933_metres"])
    if not all(wet.covers(Point(*EQUAL_AREA(*point))) for point in points):
        raise ValueError("A fixed site or geographic control lacks 350 m ocean support")
    geoid, proof = read_public_grid()
    if sha256(geoid).hexdigest() != GEOID_SHA:
        raise ValueError("Cited public EGM96 grid differs")
    with TemporaryDirectory(prefix="egm96_") as tmp:
        path = Path(tmp, "grid.tif")
        path.write_bytes(geoid)
        grid = Transformer.from_pipeline(f"+proj=vgridshift +grids={path.as_posix()} +multiplier=1")
        _, _, z = grid.transform(*points.T, np.zeros(len(points)), errcheck=True)
        del grid
    earth = np.column_stack(TO_ECEF.transform(*points.T, z, errcheck=True))
    return earth, z, [water_proof, proof]


def radio_metadata(site, lock):
    root = reference.BASE + f"burst_{site['native_group']}/"
    size = min(3_800_000, lock["limits"]["header_prefix_each_bytes"])
    with ThreadPoolExecutor(max_workers=3) as pool:
        burst_job = pool.submit(footprint, site["asf_focused_concept"], site["swath"])
        data_job = pool.submit(reference.read, root + "echo/zarr.json", 4_096)
        headers_job = pool.submit(reference.read, root + f"zarr.json?wavenet_prefix={size}", size, prefix=size)
        info, polygon, foot_proof = burst_job.result()
        description, arr_proof = data_job.result()
        packet_source, head_proof = headers_job.result()
    meta = json.loads(description)
    rows, cols = meta["shape"]
    row_chunk, col_chunk = meta["chunk_grid"]["configuration"]["chunk_shape"]
    if meta["data_type"] != "complex64" or meta["codecs"][1]["name"] != "zstd" or meta["zarr_format"] != 3:
        raise ValueError("Unexpected type or compression of native echo blocks")
    packets = reference.packets(packet_source, rows)
    first = packets[0]
    swath_code = {"IW1": 10, "IW2": 11}[site["swath"]]
    fields = ("pri", "swst", "rank", "range_decimation", "tx_pulse_length", "tx_pulse_start_freq",
              "tx_ramp_rate", "samples_per_line", "swath_number")
    if (first["swath_number"], first["range_decimation"], first["samples_per_line"]) != (
            swath_code, site["range_decimation"], cols):
        raise ValueError("Unexpected measured swath or sampling")
    if any(not p["sync_marker_valid"] or p["error_flag"] or p["signal_type_name"] != "echo"
           or p["pri_count"] != first["pri_count"] + row or any(p[name] != first[name] for name in fields)
           for row, p in enumerate(packets)):
        raise ValueError("Raw pulse train is not continuous or homogeneous")
    clocks = np.array([p["coarse_time"] - reference.GPS_AT_EPOCH + p["fine_time"] for p in packets])
    clock_offset = clocks[0] - reference.sec(info["time_start"])
    if abs(clock_offset) > 0.002 or max(abs(np.diff(clocks) - first["pri"])) > 1/65536:
        raise ValueError("Failed exact raw-to-focused timing binding or timing continuity")
    return dict(root=root, clocks=clocks, shape=(rows, cols), chunk=(row_chunk, col_chunk), first=first,
                ear=polygon, cmr=info, clock_offset=clock_offset, receipts=[foot_proof, arr_proof, head_proof])


def gate(site, lock, radio, cal, earth, controls):
    raw_times = radio["clocks"]
    first = radio["first"]
    n = lock["selection"]["pulses"]
    pri_delay = first["rank"] * first["pri"]
    origin = pri_delay + first["swst"]
    clock_shifts = (pri_delay, origin)
    center = (raw_times[0] + raw_times[-1])/2
    candidates = (raw_times[:1-n] + raw_times[n-1:])/2
    wave = site["swath"]
    orbit = cal["orbit"]
    absolute_angle = two_way(orbit, earth[0], candidates-clock_shifts[0])[1]
    relative_angle = absolute_angle - cal["sweep"]*(candidates-center)
    start = int(np.argmin(abs(relative_angle)))
    times = raw_times[start:start+n]
    paths, angles = zip(*(two_way(orbit, earth, times-shift) for shift in clock_shifts), strict=True)
    central = np.mean(times)
    zero = brentq(lambda t: np.dot(orbit(t)-earth[0], orbit(t, 1)), center-3, center+3)
    relative = np.array(angles) - cal["sweep"]*(times-center)
    beam_angles, gain = cal["angles"][wave]
    beam = {str(offset): np.interp(relative-offset, beam_angles, gain-np.max(gain),
                                    left=-np.inf, right=-np.inf)
            for offset in controls["pointing_sensitivity_degrees"]}
    sample_rate = 4 * 37.53472224e6 * site["range_sample_ratio"][0] / site["range_sample_ratio"][1]
    range_step = C / (2*sample_rate)
    chirp = int(round(first["tx_pulse_length"]*sample_rate))
    distance0 = (origin + cal["delays"][wave]) * C/2
    offsets = np.array(controls["range_origin_sensitivity_metres"])
    indices = (np.array(paths)[:, :, None, :] - (distance0+offsets[None, None, :, None])) / range_step
    guard = np.concatenate([np.arange(lo, hi+1) for lo, hi in controls["range_background_offsets_samples"]])
    rows, cols = radio["shape"]
    row_chunk, col_chunk = radio["chunk"]
    left = int(np.floor(indices.min())) + int(guard.min()) - 2
    right = int(np.ceil(indices.max())) + int(guard.max()) + chirp + 2
    if left < 0 or right >= cols:
        raise ValueError("Prelocked signal and range controls exceed range sampling")
    job_rows = range(start//row_chunk, (start+n-1)//row_chunk+1)
    job_cols = range(left//col_chunk, right//col_chunk+1)
    jobs = [(r, c) for r in job_rows for c in job_cols]
    if not 1 <= len(jobs) <= lock["limits"]["max_echo_objects_per_site"]:
        raise ValueError("Planned signal access exceeds the fixed site block limit")
    finite_beam = lambda mat: [float(np.min(mat)), float(np.max(mat))] if np.isfinite(mat).all() else None
    receipt = dict(group=site["native_group"], cmr=radio["cmr"]["id"],
                   cmr_wgs84_bounds=radio["ear"].bounds, asf_raw_seconds=radio["clock_offset"],
                   header_utc=[reference.iso(raw_times[0]), reference.iso(raw_times[-1])],
                   site_zero_doppler_utc=reference.iso(zero), zero_doppler_inside_stored_interval=bool(raw_times[0]<=zero<=raw_times[-1]),
                   center_minus_site_zero_doppler_s=central-zero,
                   site_center_nominal_axis_error_degrees=float(relative_angle[start]),
                   site_nominal_gain_ranges_db={offset:finite_beam(g[:,0,:]) for offset,g in beam.items()},
                   planned_window_utc=[reference.iso(times[0]), reference.iso(times[-1])], row_interval=[start,start+n],
                   range_sample_period_m=range_step, calibration_delay_m=cal["delays"][wave]*C/2,
                   native_shape=radio["shape"], chunk_shape=radio["chunk"], planned_echo_chunks=jobs,
                   start_echo_column=job_cols.start*col_chunk)
    return receipt, dict(indices=indices, paths=np.array(paths), times=times, sample_rate=sample_rate,
                         chirp=chirp, jobs=jobs, guard=guard)


def signal(site, lock, plan, geometry, radio, carrier, per_block_cap):
    ch, cw = radio["chunk"]

    def read(j):
        row, col = j
        encoded, proof = reference.read(radio["root"]+f"echo/c/{row}/{col}", per_block_cap, class_="echo")
        raw = zstandard.ZstdDecompressor().decompress(encoded, max_output_size=ch*cw*8)
        if len(raw) != ch*cw*8:
            raise ValueError("Incomplete measured echo object")
        return j, np.frombuffer(raw, dtype="<c8").reshape(ch,cw), proof

    with ThreadPoolExecutor(max_workers=5) as pool:
        readout = list(pool.map(read, plan["jobs"]))
    row_ids = sorted({j[0] for j in plan["jobs"]})
    iq = np.vstack([np.hstack([part for j,part,_ in readout if j[0] == r]) for r in row_ids])
    first, end = geometry["row_interval"]
    iq = iq[first-row_ids[0]*ch:end-row_ids[0]*ch].astype(np.complex128)
    head = radio["first"]
    n, chirp = len(iq), plan["chirp"]
    u = np.arange(chirp)/plan["sample_rate"]
    tx = np.exp(2j*np.pi*(head["tx_pulse_start_freq"]*u + .5*head["tx_ramp_rate"]*u*u))/np.sqrt(chirp)
    rc = fftconvolve(iq, tx[None, ::-1].conj(), axes=1, mode="valid")
    taper = np.hanning(n)
    tapered = rc*taper[:, None]
    rd = np.fft.fftshift(np.fft.fft(tapered, axis=0, norm="ortho"), axes=0)
    direct = max(abs(np.vdot(tx, iq[row,col:col+chirp])-rc[row,col])
                 for row,col in ((0,4), (17,rc.shape[1]//2), (n-1,rc.shape[1]-5))) / np.max(abs(rc))
    parseval = abs(np.sum(abs(rd)**2)-np.sum(abs(tapered)**2))/np.sum(abs(tapered)**2)
    if not np.isfinite(rd).all() or np.count_nonzero(rd) == 0 or not max(direct, parseval) <= 1e-11:
        raise ValueError("Measured range-compression or Doppler unit tests failed")
    dt = (np.arange(n) - (n-1)/2)*head["pri"]
    prf = 1/head["pri"]
    gauge = plan["guard"]
    results = []
    for clock in range(2):
        for point, label in enumerate(("site", "water_north", "water_east", "water_south", "water_west")):
            freq = -2*carrier/C*(plan["paths"][clock,point]@dt)/(dt@dt)
            folded = (freq+prf/2)%prf-prf/2
            for shift, range_sh in enumerate(lock["controls"]["range_origin_sensitivity_metres"]):
                num = plan["indices"][clock,point,shift]-geometry["start_echo_column"]
                idx = np.rint(num).astype(int)
                if idx.min()+gauge.min() < 0 or idx.max()+gauge.max() >= rc.shape[1]:
                    raise ValueError("A fixed coordinate or its range guards exceed measured support")
                track = tapered[np.arange(n), idx]
                adjacent = tapered[np.arange(n)[:,None], idx[:,None]+gauge]
                kernel = np.exp(-2j*np.pi*folded*dt)/np.sqrt(n)
                site_power = float(abs(track@kernel)**2)
                background = float(np.median(abs(kernel@adjacent)**2))
                frequencies = [-folded]+[folded+step*prf/n for step in lock["controls"]["doppler_control_offsets_bins"]]
                spectral = [float(abs(track@(np.exp(-2j*np.pi*f*dt)/np.sqrt(n)))**2) for f in frequencies]
                if min(site_power, background, *spectral) <= 0:
                    raise ValueError("A predeclared power comparison is undefined")
                results.append(dict(point=label, clock=clock, origin_offset_m=range_sh,
                                    folded_doppler_hz=float(folded), fixed_power=site_power,
                                    local_same_frequency_background_db=float(10*np.log10(site_power/background)),
                                    mirror_minus8_plus8_relative_db=[float(10*np.log10(site_power/y)) for y in spectral]))
    return dict(iq_shape=iq.shape, rd_shape=rd.shape, rd_nonzero=np.count_nonzero(rd), matched_pulse_samples=chirp,
                doppler_bin_spacing_hz=prf/n, direct_relative_error=float(direct), parseval_relative_error=float(parseval),
                echo_proofs=[proof for _,_,proof in readout], fixed_power_checks=results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ocean", type=Path)
    parser.add_argument("--geometry-out", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    locked = (HERE/"prelock.json").read_bytes()
    lock = json.loads(locked)
    settings = lock["controls"]
    sites = lock["sites"]
    lonlat = {}
    for name, site in sites.items():
        lon, lat = site["site_wgs84"]
        lonlat[name] = np.array([(lon,lat)]+[GEOD.fwd(lon, lat, bearing, settings["cardinal_geodesic_offset_metres"])[:2]
                                            for bearing in settings["bearings_degrees"]])
    with ThreadPoolExecutor(max_workers=4) as pool:
        cal_job = pool.submit(calibration)
        wet_job = pool.submit(water_and_heights, settings, np.vstack(list(lonlat.values())), args.ocean)
        radios = {name:pool.submit(radio_metadata, site, lock) for name,site in sites.items()}
        cal = cal_job.result()
        positions, heights, external = wet_job.result()
        metadata = {name:job.result() for name,job in radios.items()}
    plans, geometry = {}, {}
    for index,(name,site) in enumerate(sites.items()):
        points, info = lonlat[name], metadata[name]
        if not all(info["ear"].covers(Point(*point)) for point in points):
            raise ValueError("An independent site or its water control is outside the exact burst geometry")
        local, plan = gate(site,lock,info,cal,positions[5*index:5*index+5],settings)
        local["site_geoid_height_m"] = float(heights[5*index])
        geometry[name], plans[name] = local, plan
    receipts = cal["receipts"]+external+[v for group in metadata.values() for v in group["receipts"]]
    metadata_bytes = sum(v["bytes"] for v in receipts)
    if metadata_bytes > lock["limits"]["max_total_metadata_bytes"]:
        raise ValueError(f"Public source receipts exceed the declared metadata budget ({metadata_bytes} B)")
    evidence = dict(prelock_sha256=sha256(locked).hexdigest(), geometry=geometry, metadata_receipts=receipts,
                    source_class="civilian moored wave buoys, nominal sites and dated deployment evidence",
                    whole_water_truth_km2=0, scored_ship_count=0)
    dump(args.geometry_out, evidence)
    if args.out is not None:
        jobs = sum(len(plan["jobs"]) for plan in plans.values())
        cap = min(700_000, lock["limits"]["max_total_wire_echo_bytes"]//jobs)
        output = {name:signal(site, lock, plans[name], geometry[name], metadata[name], cal["carrier"], cap)
                  for name, site in sites.items()}
        budget = sum(x["bytes"] for data in output.values() for x in data["echo_proofs"])
        if not 0 < budget <= lock["limits"]["max_total_wire_echo_bytes"]:
            raise ValueError("Compressed native echoes exceed the prelocked total")
        dump(args.out, dict(evidence | dict(science=output, actual_echo_bytes=budget)))


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8",newline="\n")


if __name__ == "__main__":
    main()
