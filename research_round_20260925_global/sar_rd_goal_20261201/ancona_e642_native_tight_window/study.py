"""Bounded native RD diagnostic for a historical anonymous near-time report."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Geod, Transformer
from scipy.signal import fftconvolve
from shapely.geometry import Point, box, shape
from shapely.ops import transform, unary_union
import zstandard

HERE = Path(__file__).resolve().parent
TOP = HERE.parent
sys.path.insert(0, str(TOP / "ancona_e642_terrestrial_ais"))
import probe as archive
sys.path.pop(0)

GROUP = 25
BURST = "S1_202720_IW1_20221006T052004_VH_783D-BURST"
GRD = "S1A_IW_GRDH_1SDV_20221006T051947_20221006T052012_045317_056AF5_0B26"
AUX = ("S1A_AUX_CAL_V20190228T092500_G20210104T141310", "55282da1-679d-4ecf-aeef-d06b024451cf",
       625768, "a6d9649370820c4852602fa58147e846")
N = 64
C = 299792458
WIRE_CAP = 9 * 1024 * 1024
HEADER_CAP = 3_800_000
GEO = Geod(ellps="WGS84")
EQUAL_AREA = Transformer.from_crs(4326, 6933, always_xy=True).transform
OFFSETS = (-50, 0, 50)
GATES = np.r_[np.arange(-20, -12), np.arange(13, 21)]
CELTIC = TOP / "celtic_82c1_georeferenced_rd"
sys.path.insert(0, str(CELTIC))
MEASURE = runpy.run_path(str(CELTIC / "measure.py"))
sys.path.pop(0)
two_way = MEASURE["two_way"]
sources = MEASURE["sources"]


def receipt(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    return path.write_bytes((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def load_target(data):
    _, groups = archive.geo(data)
    begin, end, poly = groups[BURST]
    media, _ = archive.fetch_member()
    parent = json.loads((archive.HERE / "result.json").read_bytes())
    if sha256(media).hexdigest() != parent["archive_7z_sha256"]:
        raise ValueError("Pinned Ancona archive changed")
    rows, _, _ = archive.selected_rows(media, archive.MID("2022-10-06T00:00:00Z"),
                                      archive.MID("2022-10-07T00:00:00Z"))
    records = []
    for utc, key, lat, lon, kind in rows:
        if kind not in archive.POSITION_TYPES or not 200_000_000 <= key < 800_000_000:
            continue
        gap = max(begin - utc, utc - end, 0)
        if gap <= 5 and poly.covers(Point(lon, lat)):
            records.append((lon, lat, utc, gap))
    target, = records
    if abs(target[-1] - 4.914) > .002:
        raise ValueError("Frozen publication's sole near-time sample did not reproduce")
    return target, poly, (begin, end)


def prepare_wet(target, area, data):
    ocean_path = data / "independent_pass_inventory/catalog_cache/ocean.json"
    if ocean_path.stat().st_size > 11_000_000:
        raise ValueError("Unexpected public sea mask byte size")
    local = box(*area.bounds).buffer(.02)
    water = unary_union([x.intersection(local) for f in json.loads(ocean_path.read_bytes())["features"]
                         if (x := shape(f["geometry"])).envelope.intersects(local)])
    covered = water.intersection(area)
    margin = transform(EQUAL_AREA, covered).buffer(-100)

    def supported(point):
        return margin.covers(Point(*EQUAL_AREA(*point)))

    centre = target[:2]
    if not covered.covers(Point(*centre)):
        return [], False, receipt(ocean_path)
    controls = [GEO.fwd(*centre, bearing, distance)[:2]
                for distance in (600, 800, 1200) for bearing in (90, 0, 270, 180)]
    chosen = [x for x in controls if supported(x)][:2]
    return [centre, *chosen], supported(centre), receipt(ocean_path)


def calibrated(data, sites):
    root = data / "adriatic_static_geometry/private"
    sys.path.insert(0, str(TOP / "adriatic_static_geometry"))
    import measure as m
    sys.path.pop(0)
    if root != m.PRIVATE:
        raise ValueError("Ordinary input root differs from known E642 binding")
    grids = json.loads((TOP / "adriatic_static_geometry/metadata.json").read_bytes())
    grd, = [x for x in grids if x["product"] == GRD]
    bound = root / GRD
    manifest = ET.parse(bound / "manifest.safe")
    lineage = {q.get("role"):q.get("name").rsplit("/",1)[-1] for q in manifest.iter() if q.tag.rsplit("}",1)[-1]=="resource"}
    if lineage.get("Level-0 Product") != archive.PRODUCT+".SAFE" or lineage.get("AUX_CAL") != AUX[0]+".SAFE":
        raise ValueError("Production lineage differs from this native acquisition")
    grid = m.Grid(grd)
    heights = []
    for ll in sites:
        p = grid.center(Point(*ll))
        if p is None:
            return None
        heights.append(float(grid.interp(p)[0, 2]))
    _, cal, proof = sources.open_aux(("AUX_CAL", AUX))
    beam, = [x.find("azimuthAntennaPattern") for x in cal.findall(".//calibrationParams")
             if x.findtext("swath") == "IW1" and x.findtext("polarisation") == "VH"]
    gain = np.fromstring(beam.findtext("values"), sep=" ")
    angle = (np.arange(len(gain)) - len(gain) // 2) * float(beam.findtext("azimuthAngleIncrement"))
    if not (np.isfinite(gain).all() and np.diff(angle).min() > 0):
        raise ValueError("Unusable beam calibration table")
    inst = root / (grd["aux_instrument"] + "_instrument.xml")
    orbit_file, = list(root.glob("S1A_OPER_AUX_POEORB*.EOF"))
    lon, lat = zip(*sites, strict=True)
    xyz = np.column_stack(m.XYZ.transform(lon, lat, heights))
    return dict(m=m, grid=grid, aux=ET.parse(inst), orbit=m.orbit(), xyz=xyz, angle=angle, gain=gain,
                stable_inputs=dict(manifest=receipt(bound / "manifest.safe"), annotation=receipt(bound/"annotation_vh.xml"),
                                   aux_ins=receipt(inst), aux_cal=proof["sha256"], precise_orbit=receipt(orbit_file)))


def plan(geometry, bounds, target):
    remote = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
              f"{archive.ZARR}/burst_{GROUP}/")
    raw, _ = sources.read(remote+"echo/zarr.json", 4096)
    array = json.loads(raw)
    rows, cols = array["shape"]
    chunk = array["chunk_grid"]["configuration"]["chunk_shape"]
    if (array["data_type"], rows, cols, chunk) != ("complex64",1409,23858,[89,1492]):
        raise ValueError("Unexpected E642 native array")
    body, proof = sources.read(remote+f"zarr.json?ancona_native_header_prefix={HEADER_CAP}", HEADER_CAP,prefix=HEADER_CAP)
    packets = sources.packets(body, rows)
    first = packets[0]
    fields = ("swst","pri","rank","samples_per_line","range_decimation","tx_pulse_length","tx_pulse_start_freq","tx_ramp_rate","swath_number")
    if (first["swath_number"], first["range_decimation"]) != (10,8) or any(
        not p["sync_marker_valid"] or p["error_flag"] or p["signal_type_name"]!="echo"
        or p["pri_count"]!=first["pri_count"]+i or any(p[k]!=first[k] for k in fields)
        for i,p in enumerate(packets)):
        raise ValueError("Raw packet metadata differs")
    epoch = archive.MID("1980-01-06T00:00:00Z")
    reference = geometry["m"].DAY.timestamp()
    clocks = np.asarray([(p["coarse_time"] + epoch - 18 - reference)+p["fine_time"] for p in packets])
    if abs(clocks[0]+reference-bounds[0])>.002 or np.max(abs(np.diff(clocks)-first["pri"]))>1/65536:
        raise ValueError("Exact packet matching failed")
    dt,fs,origin,carrier,steering = geometry["m"].physical(geometry["grid"],first,"IW1",geometry["aux"])
    delays = np.array([first["rank"]*first["pri"],dt])
    candidates = (clocks[:1-N]+clocks[N-1:])/2
    centre = (clocks[0]+clocks[-1])/2
    _, angles = two_way(geometry["orbit"],geometry["xyz"][0],candidates-delays[0])
    start = int(np.argmin(abs(angles-steering*(candidates-centre))))
    time = clocks[start:start+N]
    ranges, rawangles = zip(*(two_way(geometry["orbit"],geometry["xyz"],time-shift) for shift in delays),strict=True)
    relative = np.asarray(rawangles)-steering*(time-centre)
    gains = {}
    for offset in (-.05,0,.05):
        gain = np.interp(relative-offset, geometry["angle"], geometry["gain"]-max(geometry["gain"]),left=-np.inf,right=-np.inf)
        gains[str(offset)] = [[[float(np.min(v)),float(np.max(v))] if np.isfinite(v).all() else None for v in h] for h in gain]
    dx = C/(2*fs)
    picked = (np.asarray(ranges)[:,:,None,:]-(origin*C/2+np.asarray(OFFSETS)[None,None,:,None]))/dx
    chirp = int(round(first["tx_pulse_length"]*fs))
    lo = int(np.rint(picked).min()+GATES.min())-2
    hi = int(np.rint(picked).max()+GATES.max())+chirp+2
    count = dict(nominal_gain_ranges_db=gains, packet_header_sha256=proof["sha256"], acquisition_group=GROUP,
                 native_shape=array["shape"], chunk_shape=chunk, pulse_count=N, sample_period_m=float(dx),
                 doppler_spacing_hz=float(1/(first["pri"]*N)), selected_span_s=float(time[-1]-time[0]),
                 measurement_midpoint_gap_s=round(float(time.mean()+reference-target[2]),6))
    if not (0<=lo<=hi<cols):
        return count|dict(supported=False, reason="Predicted signal and controls extend beyond native range support"), None
    cy,cx = chunk
    jobs = [(j,k) for j in range(start//cy,(start+N-1)//cy+1) for k in range(lo//cx,hi//cx+1)]
    if len(jobs)*720000>WIRE_CAP:
        return count|dict(supported=False, reason="Predeclared echo byte cap exceeded", object_count=len(jobs)), None
    internal = dict(packet=first,chunk=chunk,remote=remote,chirp=chirp,fs=fs,carrier=carrier,time=time,
                    ranges=np.asarray(ranges), pixels=picked,start=start,jobs=jobs)
    return count|dict(supported=True, echo_object_count=len(jobs),wire_upper_bound_bytes=len(jobs)*720000), internal


def measure(plan):
    sw = plan["packet"]
    iy,ix = plan["chunk"]
    start = plan["start"]

    def acquire(pair):
        row,col = pair
        b,_ = sources.read(plan["remote"]+f"echo/c/{row}/{col}", 720000, class_="echo")
        values = zstandard.ZstdDecompressor().decompress(b,max_output_size=iy*ix*8)
        return pair,np.frombuffer(values,"<c8").reshape(iy,ix),len(b)

    with ThreadPoolExecutor(max_workers=5) as pool:
        read = list(pool.map(acquire, plan["jobs"]))
    actual = sum(size for _,_,size in read)
    if actual>WIRE_CAP:
        raise ValueError("Maximum total network echo bytes exceeded")
    decoded = {pair:arr for pair,arr,_ in read}
    rr, cc = (sorted({pair[i] for pair in decoded}) for i in (0,1))
    merged = np.vstack([np.hstack([decoded[r,c] for c in cc]) for r in rr])
    iq = merged[start-rr[0]*iy:start-rr[0]*iy+N].astype(np.complex128)
    chirp = plan["chirp"]
    t = np.arange(chirp)/plan["fs"]
    tx = np.exp(2j*np.pi*(sw["tx_pulse_start_freq"]*t+.5*sw["tx_ramp_rate"]*t*t))/np.sqrt(chirp)
    rc = fftconvolve(iq, tx[None,::-1].conj(), axes=1,mode="valid")
    weighted = rc*np.hanning(N)[:,None]
    rd = np.fft.fft(weighted,axis=0,norm="ortho")
    err = max(abs(np.vdot(tx,iq[r,c:c+chirp])-rc[r,c])
              for r,c in [(0,0),(25,rc.shape[1]//2),(N-1,rc.shape[1]-1)])/np.max(abs(rc))
    parseval = abs(np.sum(abs(rd)**2)-np.sum(abs(weighted)**2))/np.sum(abs(weighted)**2)
    if not np.isfinite(rd).all() or not np.any(rd.real) or max(err,parseval)>1e-10:
        raise ValueError("FFT or direct range filter QA failed")
    duration = plan["time"]-plan["time"].mean()
    factor = -2*plan["carrier"]/C
    out = []
    for clock in range(2):
        branches = []
        for j,ranges in enumerate(plan["ranges"][clock]):
            freq = factor*(ranges@duration)/(duration@duration)
            folded = (freq+.5/sw["pri"])%(1/sw["pri"])-.5/sw["pri"]

            def kernel(f):
                return np.exp(-2j*np.pi*f*duration)/np.sqrt(N)

            comparisons = []
            for h,off in enumerate(OFFSETS):
                indexes = np.rint(plan["pixels"][clock,j,h]).astype(int)-cc[0]*ix
                if indexes.min()+GATES.min()<0 or indexes.max()+GATES.max()>=rc.shape[1]:
                    raise ValueError("Fixed center or reference rails not supported")
                track = weighted[np.arange(N),indexes]
                guard = weighted[np.arange(N)[:,None],indexes[:,None]+GATES]
                observed = abs(kernel(folded)@track)**2
                nominal = np.median(abs(kernel(folded)@guard)**2)
                mirror = abs(kernel(-folded)@track)**2
                around = np.mean([abs(kernel(folded+s/(sw["pri"]*N))@track)**2 for s in (-8,8)])
                if min(observed,nominal,mirror,around)<=0:
                    raise ValueError("Empty power estimate at prelocked target or control")
                comparisons.append(dict(origin_shift_m=off,contrast_db=round(float(10*np.log10(observed/nominal)),6),
                    contrast_against_reversed_frequency_db=round(float(10*np.log10(observed/mirror)),6),
                    contrast_against_shifted_frequencies_db=round(float(10*np.log10(observed/around)),6)))
            branches.append(comparisons)
        out.append(branches)
    return dict(iq_shape=iq.shape, rd_shape=rd.shape,rd_nonzero=int(np.count_nonzero(rd)),
                compressed_wire_bytes=actual,source_echo_bytes=[size for _,_,size in read],
                power_diagnostics=out,matched_filter_check=float(err),parseval_check=float(parseval))


def run(data, out, check):
    target,poly,bounds = load_target(data)
    sites,margin,mask = prepare_wet(target,poly,data)
    lock = dict(protocol=receipt(HERE/"PROTOCOL_ZH.md"),archive_report=receipt(archive.HERE/"result.json"),
                sole_report_gap_to_burst_s=round(target[-1],6),conditional_reports=1,public_water_overlap=bool(sites),
                coastal_100_m_buffer=bool(margin),number_wet_controls=max(0,len(sites)-1),raw_echo_cap_bytes=WIRE_CAP,
                mask_sha256=mask,verified_civilian_vessel_count=0,formal_confirmation_scored=False,
                independent_verified_search_water_km2=0,public_group=BURST)
    window = None
    calibration = calibrated(data,sites) if len(sites)>1 else None
    if calibration:
        geo_bounds,window = plan(calibration,bounds,target)
        lock.update(geometry=geo_bounds,official_sources=calibration["stable_inputs"])
    else:
        lock["geometry"] = dict(supported=False,reason="Insufficient shared sea and production-geolocation support")
    lock_file = out/"lock.json"
    write(lock_file,lock)
    if check and (HERE/"lock.json").read_bytes()!=lock_file.read_bytes():
        raise ValueError("Second public geometry lock differs before echo")
    print("Pre-echo freeze recorded",lock["number_wet_controls"],bool(window),flush=True)
    result = dict(lock_sha256=receipt(lock_file),signal=measure(window) if window is not None else None,
                  independently_scored_ship_count=0,independently_verified_water_area_km2=0,formal_confirmation_scored=False)
    write(out/"results.json",result)
    print("Measured",None if result["signal"] is None else result["signal"]["compressed_wire_bytes"],flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    files = ("lock.json","results.json")
    if any((HERE/name).exists()!=args.verify for name in files):
        raise ValueError("Published receipt and run mode differ")
    with TemporaryDirectory(prefix="ancona_tight_rd_",dir=args.data) as folder:
        output = Path(folder)
        run(args.data,output,args.verify)
        for name in files:
            if args.verify:
                if (HERE/name).read_bytes()!=(output/name).read_bytes():
                    raise ValueError(f"Second bounded read changed {name}")
            else:
                (output/name).replace(HERE/name)
    if args.verify:
        write(HERE/"verification.json",dict(byte_exact={name:receipt(HERE/name) for name in files},formal_confirmation_scored=False))


if __name__=="__main__":
    main()
