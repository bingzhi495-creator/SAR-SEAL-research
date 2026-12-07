"""Check realized support at strictly bracketed Oulu AIS positions on already used RD blocks."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from shapely.geometry import Point
from zstandard import ZstdDecompressor

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
AISP = BASE / "oulu_eb0c_ais_berth_reference"
RAW = BASE / "oulu_eb0c_berth_native_windows"
CLOCKS = ("receiver", "device")
CONTROL = ("quay_water", "along_1", "offshore", "along_2", "inshore")
LAGS = np.r_[np.arange(-96,-47), np.arange(48,97)]
POINTING = (-.05, 0., .05)
PHYSICAL_SHIFTS = (-1., 0., 1.)
FILES = ("geometry.json", "readout.json")


def interpolate(bracket):
    if bracket is None or max(bracket[:2]) > 15:
        return None
    dt, ds, p, q = bracket
    return np.asarray(p) + (np.asarray(q) - p) * dt/(dt+ds)


def fold(value, prf):
    return (value + prf/2) % prf - prf/2


def anchor_positions(cache, measured_window, ais):
    received_anchors, receipt = ais["actual_berths"]()
    datasets, members = ais["cache_members"](cache)
    port_key, identifier, _ = received_anchors["OR"]
    static = pd.read_csv(datasets["metadata"],header=None,usecols=[2,4,5])
    alternatives = set(int(v) for v in static.loc[static[4]==identifier,2].dropna())
    assert len(alternatives)==1
    key, = alternatives
    assert key != port_key
    assert set(static.loc[static[2]==key,4].dropna().astype(int)) >= {identifier}
    stamps = np.array([ais["epoch"](x) for x in measured_window])
    events = {clock:defaultdict(set) for clock in CLOCKS}
    num_rows = 0
    for rows in pd.read_csv(datasets["location"],header=None,usecols=[0,1,2,3,4],chunksize=150_000):
        num_rows += len(rows)
        near = rows[(rows[2]==key) & rows[1].between((stamps[0]-30)*1000,(stamps[-1]+30)*1000)]
        for sec, ms, _, lon, lat in near.itertuples(index=False,name=None):
            assert -180<=lon<=180 and -90<=lat<=90
            received = ms/1000
            events["receiver"][received].add((lon,lat))
            if 0 <= sec < 60:
                sent = (received//60)*60 + sec
                sent += round((received-sent)/60)*60
                if -1 <= received-sent <= 5:
                    events["device"][sent].add((lon,lat))
    known = json.loads((AISP/"receipt.json").read_bytes())
    assert num_rows == 3_503_231 and len(static) == 183_690
    candidates = {}
    temporal = {}
    for clock, records in events.items():
        at = [ais["brackets"](records,t) for t in (stamps[0],stamps.mean(),stamps[1])]
        coords = [interpolate(b) for b in at]
        assert all(pos is not None for pos in coords)
        candidates[clock] = coords[1]
        temporal[clock] = {"start_middle_end_bracket_s":[[round(float(a),6) for a in b[:2]] for b in at]}
    return candidates, dict(anonymous_bracket=temporal, archive_crc_receipts=members,
                            port_source=receipt, previous_aggregate_sha256=sha((AISP/"receipt.json").read_bytes()),
                            original_position_ids_saved=False)


def sha(content):
    from hashlib import sha256
    return sha256(content).hexdigest()


def stamp(path, item):
    text = (json.dumps(item,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    path.write_bytes(text)
    return sha(text)


def geometry(ecef, radio, cal, engine, window, data_labels):
    source = radio["clocks"]
    h = radio["first"]
    start, stop = window["row_interval"]
    sample = source[start:stop]
    assert len(sample)==64 and all(engine["R"].iso(t)==x for t,x in zip(sample[[0,-1]],window["planned_window_utc"]))
    step = window["range_sample_period_m"]
    fs = engine["W"]["C"]/(2*step)
    chirp = round(fs*h["tx_pulse_length"])
    pri = h["pri"]
    delay = h["rank"]*pri
    original = delay+h["swst"]
    raw_r0 = (original+cal["delays"]["IW2"])*engine["W"]["C"]/2
    steer = cal["sweep"]*(sample-(source[0]+source[-1])/2)
    limits, gain = cal["angles"]["IW2"]
    start_col = window["start_echo_column"]
    matrix = {}
    report = {}
    for i, correction in enumerate((delay,original)):
        path, angle = engine["W"]["two_way"](cal["orbit"],ecef,sample-correction)
        p = (path-raw_r0)/step - start_col
        pbin = np.rint(p).astype(int)
        centered = (np.arange(len(sample))-(len(sample)-1)/2)*pri
        rate = -2*cal["carrier"]/engine["W"]["C"] * (path@centered)/(centered@centered)
        f = fold(rate,1/pri)
        actual = angle - steer
        gains = np.asarray([np.interp(actual - shift,limits,gain - np.max(gain),
                                    left=-np.inf,right=-np.inf).min(axis=1) for shift in POINTING])
        matrix[str(i)] = pbin, f
        report[str(i)] = {label:dict(relative_range_to_anchor_m=float(np.mean(path[j]-path[0])),
            range_interval_bins_in_fixed_block=[float(p[j].min()),float(p[j].max())],
            local_folded_doppler_hz=float(f[j]),
            centre_and_screening_range_supported=bool(pbin[j].min()+LAGS.min()>=0 and
                pbin[j].max()+LAGS.max()<1500*3-chirp+1),
            minimum_nominal_relative_gain_over_pointing_variants_db=float(gains[:,j].min()))
            for j,label in enumerate(data_labels)}
    assert all(x["centre_and_screening_range_supported"] for g in report.values() for x in g.values())
    return matrix, report, fs, chirp


def receive(engine, radio, old, window, fs, chirp):
    jobs = [tuple(j) for j in window["planned_echo_chunks"]]
    assert len(jobs)==3 and len({j[0] for j in jobs})==1
    expected = {rec["url"].split("/echo/c/")[-1]:rec for rec in old["echo_proofs"]}
    sy,sx = radio["chunk"]

    def pull(job):
        key = f"{job[0]}/{job[1]}"
        data, proof = engine["R"].read(radio["root"]+"echo/c/"+key,400_000,class_="echo")
        assert proof["sha256"]==expected[key]["sha256"] and proof["bytes"]==expected[key]["bytes"]
        raw = ZstdDecompressor().decompress(data,max_output_size=sy*sx*8)
        return np.frombuffer(raw,dtype="<c8").reshape(sy,sx), proof
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(pull,jobs))
    raw = np.hstack([x[0] for x in results])
    indices = np.asarray(window["row_interval"]) - jobs[0][0]*sy
    iq = raw[slice(*indices)].astype(np.complex128)
    assert iq.shape == tuple(old["iq_shape"])
    h = radio["first"]
    ramp = np.arange(chirp)/fs
    tx = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*ramp+.5*h["tx_ramp_rate"]*ramp*ramp))/np.sqrt(chirp)
    rc = fftconvolve(iq,tx[None,::-1].conj(),axes=1,mode="valid")
    assert len(rc)==64 and rc.shape == tuple(old["rd_shape"])
    checks = [(0,4),(17,rc.shape[1]//2),(63,rc.shape[1]-5)]
    error = max(abs(np.vdot(tx,iq[row,col:col+chirp])-rc[row,col]) for row,col in checks)/np.max(abs(rc))
    assert error < 1.e-11 and np.isfinite(rc).all()
    return rc*np.hanning(len(rc))[:,None], [x[1] for x in results],float(error)


def measure(data, matrix, radio, cal, labels, engine):
    pri = radio["first"]["pri"]
    dt = (np.arange(64)-31.5)*pri
    step = 1/(64*pri)
    scale = 2*cal["carrier"]/engine["W"]["C"]

    def dft(time, f):
        weight = np.exp(-2j*np.pi*dt*f)/8
        return float(abs(time @ weight)**2)

    output = {}
    for t,(cols,freq) in matrix.items():
        per_clock = {}
        for i,name in enumerate(labels):
            tile = data[np.arange(64),cols[i]]
            background = data[np.arange(64)[:,None],cols[i,:,None]+LAGS]
            scored = []
            for speed in PHYSICAL_SHIFTS:
                f = float(fold(freq[i]+scale*speed,1/pri))
                amp = dft(tile,f)
                weight = np.exp(-2j*np.pi*dt*f)/8
                reference_power = float(np.median(abs(weight @ background)**2))
                controls = [dft(tile,f + a*step) for a in (-8,8)]
                match_db = float(10*np.log10(amp/reference_power))
                off_db = [float(10*np.log10(amp/x)) for x in controls]
                scored.append(dict(assumed_los_frequency_shift_m_s=speed,
                    local_same_frequency_background_db=match_db, target_minus_offset_frequency_db=off_db,
                    reaches_8db_and_both_frequency_controls=bool(match_db>=8 and min(off_db)>0)))
            per_clock[name]=scored
        output[t]=per_clock
    return output


def run(data, dest):
    engine = runpy.run_path(str(RAW/"study.py"))
    ais = runpy.run_path(str(AISP/"probe.py"))
    raw_receipt = json.loads((RAW/"readout_refined.json").read_bytes())["windows"]["OR102"]
    fixed = json.loads((RAW/"geometry_refined.json").read_bytes())["windows"]["OR102"]
    quay = json.loads((RAW/"prelock_refined.json").read_bytes())
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(anchor_positions,data/"independent_public_coastal_pairs",fixed["planned_window_utc"],ais)
        b = pool.submit(engine["setup"],data)
        reference, time_proof = a.result()
        _, radio, cal, production, grid, _ = b.result()
    controls = engine["wet_points"](quay["quays"]["OR102"],quay["waterward_centre_m"])
    labels = CONTROL+tuple("antenna_"+k for k in CLOCKS)
    points = np.vstack([controls,*[reference[c] for c in CLOCKS]])
    assert all(radio["ear"].covers(Point(*point)) for point in points)
    earth = engine["elevations"]({"reference":points},grid,dest)["reference"]
    matrix, range_proof, fs, chirp = geometry(earth,radio,cal,engine,fixed,labels)
    geod = engine["W"]["GEOD"]
    anchor_offsets = {c:float(geod.inv(*controls[0],*r)[-1]) for c,r in reference.items()}
    bound = stamp(dest/"geometry.json",dict(registered_algorithm_sha256=sha(Path(__file__).read_bytes()),
        protocol_sha256=sha((HERE/"PROTOCOL_ZH.md").read_bytes()),
        public_original_range_receipt_sha256=sha((RAW/"geometry_refined.json").read_bytes()),
        bracket=time_proof, window=fixed["planned_window_utc"], fixed_range_support_proof=range_proof,
        antenna_to_fixed_anchor_m=anchor_offsets, same_measured_window=True, production=production,
        locked_before_echo=True, scoreable_water_area_km2=0))
    wave, objects, error = receive(engine,radio,raw_receipt,fixed,fs,chirp)
    output = measure(wave,matrix,radio,cal,labels,engine)
    for clock in output:
        old = [x["local_same_frequency_background_db"] for x in raw_receipt["fixed_power_checks"]
               if x["point"]=="berth_side" and x["origin_offset_m"]==0 and x["clock"]==int(clock)]
        np.testing.assert_allclose(output[clock]["quay_water"][1]["local_same_frequency_background_db"],old[0],atol=1.e-8)
    stamp(dest/"readout.json",dict(geometry_sha256=bound, dimensions=wave.shape, read=objects,
        total_echo_bytes=sum(j["bytes"] for j in objects), direct_compression_error=error, values=output,
        matched_fixed_anchor_reproduced=True, scoreable_water_area_km2=0,
        independent_ship_scattering_confirmed=False, ais_used_for_operational_detector=False))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if any((HERE/f).exists()!=args.verify for f in FILES):
        parser.error("Existing receipts require --verify")
    with TemporaryDirectory(prefix="oulu_ais_support_",dir=args.data) as tmp:
        dest=Path(tmp)
        run(args.data,dest)
        for f in FILES:
            if args.verify:
                fresh = json.loads((dest/f).read_bytes())
                old = json.loads((HERE/f).read_bytes())
                if f == "geometry.json":
                    # Public catalogue/calibration HTTP envelopes can acquire metadata changes.
                    fresh.pop("registered_algorithm_sha256")
                    old.pop("registered_algorithm_sha256")
                    f_port = fresh["bracket"].pop("port_source")
                    o_port = old["bracket"].pop("port_source")
                    assert f_port["url"] == o_port["url"] and f_port["status"] == o_port["status"] == 200
                    f_prod = fresh["production"].pop("cal_archive")
                    o_prod = old["production"].pop("cal_archive")
                    assert f_prod["sha256"] == o_prod["sha256"]
                else:
                    assert fresh.pop("geometry_sha256") == sha((dest/"geometry.json").read_bytes())
                    assert old.pop("geometry_sha256") == sha((HERE/"geometry.json").read_bytes())
                assert fresh==old, f
            else:
                (dest/f).replace(HERE/f)


if __name__=="__main__":
    main()
