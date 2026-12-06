"""Measure a bounded public Sentinel-1 IW2 RD window at historical jetty controls."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
from scipy.interpolate import CubicHermiteSpline
from scipy.signal import fftconvolve
from shapely.geometry import Point, Polygon
from zstandard import ZstdDecompressor

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
HISTORY = BASE / "annaba_473c_historical_fixed_reference"
SOURCE = runpy.run_path(str(BASE / "celtic_82c1_georeferenced_rd" / "public_inputs.py"))
RAW = "S1B_IW_RAW__0SDV_20200628T172813_20200628T172846_022237_02A342_473C.SAFE"
GRD = ("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2020/6/28/IW/DV/"
       "S1B_IW_GRDH_1SDV_20200628T172813_20200628T172842_022237_02A342_E297/")
BUCKET = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
          "s1b-iw-raw-s-vh-20200628t172813-20200628t172846-022237-02a342.zarr/")
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CONCEPT = "G3025425966-ASF"
EPOCH = datetime(2020, 6, 28, 17, 28, tzinfo=timezone.utc)
C = 299792458
PULSES = 64
HEIGHTS = (0, 35, 70)
ORIGIN_OFFSETS = (-24, 0, 24)
FREQUENCY_OFFSETS = (0, -8, 8)
CAP = 12 * (1 << 20)
PER_CHUNK = 575_000
FILES = ("lock.json", "results.json")


def timestamp(utc):
    parsed = datetime.fromisoformat(utc.replace("Z", "+00:00"))
    return (parsed.replace(tzinfo=timezone.utc) - EPOCH).total_seconds()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(output, name, value):
    path = output / name
    with path.open("x", encoding="utf8", newline="\n") as out:
        json.dump(value, out, allow_nan=False, indent=2, sort_keys=True)
        out.write("\n")
    return digest(path)


def locations():
    history = json.loads((HISTORY / "VISUAL_REVIEW.json").read_bytes())
    coordinates = np.array([[date["Jetee du Lion"], date["Jetee Sud"]]
                            for date in history["dates"].values()]).mean(0)
    control = np.asarray([(c, r) for r in (64, 86, 108) for c in (124, 145, 166)])
    crop = np.vstack((coordinates, control))
    x, y = np.array([[390490.], [4085690.]]) + crop.T * np.array([[10.], [-10.]])
    return np.column_stack(Transformer.from_crs(32632, 4326, always_xy=True).transform(x, y))


def load_production():
    body, receipt = SOURCE["read"](GRD + "annotation/iw-vh.xml", 2_100_000)
    annotation = SOURCE["xml_bytes"](body)
    manifest_raw, lineage_receipt = SOURCE["read"](GRD + "manifest.safe", 50_000)
    manifest = SOURCE["xml_bytes"](manifest_raw)
    lineage = {n.get("role"): n.get("name").rsplit("/", 1)[-1]
               for n in manifest.iter("resource") if n.get("role") and n.get("name")}
    if lineage.get("Level-0 Product", "").removesuffix(".SAFE") != RAW.removesuffix(".SAFE"):
        raise ValueError("GRD production is not bound to the admitted Level-0 object")
    header = annotation.find("adsHeader")
    if [header.findtext(k) for k in ("missionId", "polarisation", "absoluteOrbitNumber", "missionDataTakeId")] != [
                         "S1B", "VH", "22237", str(int("02a342",16))]:
        raise ValueError("Wrong production annotation")
    orbital = annotation.findall(".//orbitList/orbit")
    states = [[timestamp(x.findtext("time")), *[float(x.findtext(path + "/" + axis))
                     for path in ("position", "velocity") for axis in "xyz"]] for x in orbital]
    states = np.asarray(states)
    orbit = CubicHermiteSpline(states[:,0], states[:,1:4], states[:,4:7], extrapolate=False)
    iw2, = [x for x in annotation.findall(".//downlinkInformation") if x.findtext("swath") == "IW2"]
    fs = float(iw2.findtext("downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation"))
    carrier = float(annotation.findtext(".//radarFrequency"))
    return orbit, fs, carrier, [receipt, lineage_receipt], lineage.get("AUX_CAL")


def header_time(fields):
    gps_epoch = datetime(1980,1,6,tzinfo=timezone.utc)
    ref = round((EPOCH - gps_epoch).total_seconds()) + 18
    return np.array([p["coarse_time"] - ref + p["fine_time"] for p in fields])


def first_header(group):
    raw, receipt = SOURCE["read"](BUCKET + f"burst_{group}/zarr.json?jetty_read=9000",
                                  9000, prefix=9000)
    h, = SOURCE["packets"](raw, 1)
    return float(header_time([h])[0]), h["swath_number"], receipt


def load_window(points):
    with ThreadPoolExecutor(max_workers=5) as pool:
        production = pool.submit(load_production)
        concept = pool.submit(SOURCE["read"], CMR, 16_000, params={"concept_id": CONCEPT, "page_size": 1})
        groups = list(pool.map(first_header, (25, 26)))
        orbit, fs, carrier, upstream, cal = production.result()
        catalogue, receipt = concept.result()
    element, = json.loads(catalogue)["feed"]["entry"]
    polygon = Polygon(np.fromstring(element["polygons"][0][0], sep=" ").reshape(-1,2)[:,::-1])
    if element["id"] != CONCEPT or "343884_IW2" not in element["title"] or not all(
            polygon.covers(Point(*p)) for p in points):
        raise ValueError("Requested references aren't jointly in the expected IW2 footprint")
    expected = timestamp(element["time_start"])
    stable = {k:element[k] for k in ("id","title","time_start","time_end","polygons")}
    receipt = {k:receipt[k] for k in ("http","url","query")}
    receipt["science_fields_sha256"] = sha256(json.dumps(stable,sort_keys=True).encode()).hexdigest()
    # Catalogue JSON includes publisher-generated link metadata that may change
    # between identical queries. The geometry and clock fields are committed.
    compatible, = [group for group, (start, swath, _) in zip((25,26), groups, strict=True)
                   if swath == 11 and abs(start-expected) < .002]
    remote = BUCKET + f"burst_{compatible}/"
    body, shape_receipt = SOURCE["read"](remote+"echo/zarr.json", 4000)
    arr = json.loads(body)
    rows, cols = arr["shape"]
    cy, cx = arr["chunk_grid"]["configuration"]["chunk_shape"]
    if arr["data_type"] != "complex64" or arr["codecs"][-1]["name"] != "zstd":
        raise ValueError("Unexpected echo encoding")
    # Complete packet set permits the full legal time support to be checked before selecting measurements.
    body, header_receipt = SOURCE["read"](remote+"zarr.json?jetty_header_bytes=4500000",
                                          4_500_000, prefix=4_500_000)
    hset = SOURCE["packets"](body, rows)
    h = hset[0]
    fields = ("rank", "pri", "swst", "tx_pulse_length", "tx_pulse_start_freq", "tx_ramp_rate",
              "range_decimation", "swath_number", "samples_per_line")
    if (h["swath_number"], h["range_decimation"], h["samples_per_line"]) != (11,11,cols) or any(
        not p["sync_marker_valid"] or p["error_flag"] or p["signal_type_name"] != "echo"
        or p["pri_count"] != h["pri_count"] + i or any(p[k] != h[k] for k in fields)
        for i,p in enumerate(hset)):
        raise ValueError("The original raw packet sequence or mode is inconsistent")
    clock = header_time(hset)
    if abs(clock[0]-expected) > .002 or max(abs(np.diff(clock)-h["pri"])) > 2e-5:
        raise ValueError("Actual pulse times do not match the public focused burst")
    selected = np.rint(np.array([.25,.5,.75])*(rows-PULSES)).astype(int)
    actual = clock[selected[:,None]+np.arange(PULSES)]
    xyz = np.asarray([np.column_stack(Transformer.from_crs(4979,4978,always_xy=True).transform(
                     *points.T, np.full(len(points), height))) for height in HEIGHTS])
    origin = C/2*(h["rank"]*h["pri"] + h["swst"])
    offset = np.array([h["rank"]*h["pri"], h["rank"]*h["pri"]+h["swst"]])
    tx = actual[None,:,:]-offset[:,None,None]
    earth = xyz[None,None,:,:,None,:]
    outgoing = np.linalg.norm(earth-orbit(tx)[:,:,None,None,:,:], axis=-1)
    rx = tx[:,:,None,None,:]+2*outgoing/C
    for _ in range(4):
        rho = (outgoing + np.linalg.norm(earth-orbit(rx), axis=-1))/2
        rx = tx[:,:,None,None,:]+2*rho/C
    lag = np.rint((rho-origin)/(C/(2*fs))).astype(int)
    chirp_length = int(round(h["tx_pulse_length"]*fs))
    jobs = []
    for i,start in enumerate(selected):
        low = int(lag[:,i].min())-32
        high = int(lag[:,i].max())+32+chirp_length-1
        if low < 0 or high >= cols:
            raise ValueError("The full guarded set lies outside raw support")
        jobs.append((range(start//cy,(start+PULSES-1)//cy+1),range(low//cx,high//cx+1)))
    tiles = sorted({(r,c) for rr,cc in jobs for r in rr for c in cc})
    if len(tiles)*PER_CHUNK > CAP:
        raise ValueError("Geometry-determined echo objects exceed the byte cap")
    lock = {"rf_public_clean_channel": "VH", "raw_group": compatible, "official_group": element["title"],
            "cmr_receipt": receipt, "grd_production_receipts": upstream, "aux_cal_identity_only": cal,
            "group_transition_seconds_after_17h28_utc": {n:[s,q] for n,(s,q,_) in zip((25,26),groups,strict=True)},
            "first_header_pair": [g[-1] for g in groups], "shape_receipt": shape_receipt,
            "native_packet_receipt": header_receipt, "range_sampling_hz": fs, "pulse_count": PULSES,
            "doppler_bin_hz": 1/(PULSES*h["pri"]), "window_starts": selected.tolist(),
            "trace_lag_scope": [int(lag.min()), int(lag.max())], "num_objects": len(tiles),
            "height_ellipsoid_m": HEIGHTS, "range_origin_offsets_samples": ORIGIN_OFFSETS,
            "geometry_before_echo": True}
    return lock, (remote, cy, cx, cols, selected, actual, jobs, tiles, h, fs, carrier, rho, lag, chirp_length)


def contrast(powers):
    site, water = powers[...,:2], powers[...,2:]
    delta = 10*np.log10(site/np.median(water,axis=-1,keepdims=True))
    return {"target_minus_water_median_dB": np.round(delta,4).tolist(),
            "target_beats_water_max": (site>water.max(axis=-1,keepdims=True)).sum(axis=0).tolist()}


def measure(window):
    remote, cy, cx, width, starts, _, jobs, tiles, h, fs, carrier, rho, lag, chirp_len = window
    def acquire(key):
        y,x = key
        raw, receipt = SOURCE["read"](remote+f"echo/c/{y}/{x}", PER_CHUNK, class_="echo")
        decoded = ZstdDecompressor().decompress(raw, max_output_size=8*cy*cx)
        spectrum = np.frombuffer(decoded,dtype="<c8").reshape(cy,-1)[:,:min(cx,width-x*cx)]
        if not np.all(np.isfinite(spectrum)):
            raise ValueError("The public echo contains invalid samples")
        return key,spectrum,receipt
    with ThreadPoolExecutor(max_workers=6) as pool:
        network = list(pool.map(acquire, tiles))
    raw = {key: value for key,value,_ in network}
    t = np.arange(chirp_len)/fs
    chirp = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(chirp_len)
    weights = np.hanning(PULSES)
    n = np.arange(PULSES)
    residual = np.exp(-2j*np.pi*n[:,None]*np.arange(-9,10)[None,:]/PULSES)
    powers, qa = [], []
    for i,(start,(yy,xx)) in enumerate(zip(starts,jobs,strict=True)):
        slab = np.vstack([np.hstack([raw[y,x] for x in xx]) for y in yy])
        first = start-yy[0]*cy
        iq = slab[first:first+PULSES].astype(np.complex128)
        rc = fftconvolve(iq,chirp[None,::-1].conj(),mode="valid",axes=1)
        for pulse, r in ((0,0),(32,rc.shape[1]//2),(63,rc.shape[1]-1)):
            qa.append(float(abs(np.vdot(chirp,iq[pulse,r:r+chirp_len])-rc[pulse,r])/np.max(abs(rc[pulse]))))
        r = rho[:,i]
        phase = weights*np.exp(4j*np.pi*carrier/C*(r-r.mean(axis=-1,keepdims=True)))
        indices = lag[:,i,...,None] - xx[0]*cx + np.arange(-32,33)
        grid = rc[n[None,None,None,:,None],indices]
        rd = np.abs(np.einsum("chxnr,chxn,nm->chxrm",grid,phase,residual,optimize=True))**2
        if not np.all(np.isfinite(rd)):
            raise ValueError("Numerical RD computation failed")
        values = []
        for origin in ORIGIN_OFFSETS:
            peaks = [rd[...,origin+24:origin+41,8+k:11+k].max(axis=(-2,-1)) for k in FREQUENCY_OFFSETS]
            values.append(np.stack([rd[...,origin+32,9],*peaks]))
        powers.append(np.stack(values))
    if max(qa)>1e-10:
        raise ValueError("Direct range correlation verification failed")
    p = np.asarray(powers)
    categories = ("exact","local_max","west_doppler_control","east_doppler_control")
    result = {label: [contrast(p[:,1,j,k,1,:]) for k in range(2)]
              for j,label in enumerate(categories)}
    details = {str(height): {str(off): [contrast(p[:,oi,1,clk,hi,:])["target_beats_water_max"]
                                         for clk in range(2)] for oi,off in enumerate(ORIGIN_OFFSETS)}
               for hi,height in enumerate(HEIGHTS)}
    return {"clock_order": ["receive_header_minus_rank_PRI","also_minus_SWST"], "primary_height_m": 35,
            "primary_origin_offset": 0, "by_clock_each_early_mid_late": result,
            "location_and_timing_sensitivity": details, "max_direct_relative_error": max(qa),
            "public_echo_bytes": sum(x[2]["bytes"] for x in network),
            "echo_receipts": [x[2] for x in network], "formal_confirmation_scored": False}


def run(output):
    lock, window = load_window(locations())
    lock.update(protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"), code_sha256=digest(Path(__file__)),
                prior_visual_lock_sha256=digest(HISTORY/"VISUAL_REVIEW.json"))
    ahead = save(output,"lock.json",lock)
    print("Pre-echo selected IW2 group",lock["raw_group"],"and",lock["num_objects"],"objects",flush=True)
    result = measure(window)
    save(output,"results.json",result|{"lock_sha256":ahead})
    print(result["by_clock_each_early_mid_late"],flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    opts = p.parse_args()
    if opts.verify:
        with TemporaryDirectory(prefix="annaba_echo_verify_",dir=HERE) as task:
            dest = Path(task)
            run(dest)
            if any((dest/name).read_bytes()!=(HERE/name).read_bytes() for name in FILES):
                raise ValueError("Independent real replay differs")
        save(HERE,"verification.json",{"byte_exact":{name:digest(HERE/name) for name in FILES}})
    else:
        run(HERE)
