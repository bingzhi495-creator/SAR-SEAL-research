"""Assess registered 194F sweep geometry without another science byte read."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq

import study as baseline


HERE = Path(__file__).resolve().parent
G = baseline.G
C = G["C"]
H = (-25.,0.,25.)
AXIS_UNCERTAINTY = .05
RANGE_MARGIN = 200
BASE_SHA = "be87b40676ca70513e90365af1d1563419c9ee5f9583a87d84cf054e91742e37"


def auxiliary_names():
    archive = baseline.N["Archive"](baseline.PREFIX+baseline.FOCUSED+".zip",cap=100_000)
    with baseline.ZipFile(archive) as z:
        entry, = [n for n in z.namelist() if n.endswith("/manifest.safe")]
        blob = z.read(entry)
    root = baseline.ET.fromstring(blob)
    resources = root.findall(".//{*}resource")
    names = {key:[Path(n.get("name")).stem for n in resources if n.get("role")==f"AUX_{key}"][0]
             for key in ("INS","CAL")}
    return G["instrument"]({"auxiliaries":names})


def build_orbit(root, epoch):
    rows = G["GEO"]["orbit_vectors"](root)
    frames = {r[1] for r in rows}
    if frames not in ({"Earth Fixed"},{"EARTH_FIXED"}):
        raise ValueError("Unsupported exact orbit frame")
    return CubicHermiteSpline([(r[0]-epoch).total_seconds() for r in rows],
                              [r[2] for r in rows],[r[3] for r in rows],axis=0,extrapolate=False)


def focused_support(resolve, chart, orbit, root, clock_list, epoch):
    image = root.find("./imageAnnotation/imageInformation")
    step = float(image.findtext("azimuthTimeInterval"))
    origin = float(image.findtext("slantRangeTime"))*C/2
    spacing = float(image.findtext("rangePixelSpacing"))
    zero = (chart["first_zero_doppler"]-epoch).total_seconds()
    bracket = (zero-.5,zero+(chart["height"]-1)*step+.5)
    checked, passed = 0,0
    ll = np.array([resolve(t) for t in clock_list])
    for height in H:
        for xyz in np.column_stack(G["TRANSFORM"].transform(ll[:,0],ll[:,1],np.full(len(ll),height))):
            checked += 1
            fn = lambda t:float((orbit(t)-xyz) @ orbit(t,1))
            if fn(bracket[0])*fn(bracket[1]) > 0:
                continue
            t = brentq(fn,*bracket)
            row = int(round((t-zero)/step))
            if not 0<=row<chart["height"]:
                continue
            x = (np.linalg.norm(orbit(t)-xyz)-origin)/spacing
            lo,hi = chart["first_valid_sample"][row],chart["last_valid_sample"][row]
            passed += int(0<=lo<=x<=hi)
    return {"position_height_projection_checks":checked,"projected_in_actual_vh_valid_support":passed}


def physical_support(resolve, orbit, root, native, clock_list, beam, epoch):
    times = np.array([(d-epoch).total_seconds() for d in clock_list])
    pri = native["PRI_s"]
    rank_pri = native["rank"]*pri
    command = rank_pri+native["swst_code"]/G["F_REF"]
    settings = root.find("./generalAnnotation/productInformation")
    rate = float(settings.findtext("azimuthSteeringRate"))
    if abs(rate-beam["rate"])>1e-8 or len(times)!=beam["expected_echo_pulses"]:
        raise ValueError("Actual range timing not comparable to AUX configuration")
    wavelength = C/float(settings.findtext("radarFrequency"))
    replica = float(root.findtext(".//referenceReplica/timeDelay"))
    delay = command+G["SUPPRESSION"]
    origins = [d*C/2 for d in (delay,delay-replica-beam["bias_s"])]
    spacing = native["slant_range_sample_spacing_m"]
    max_shift = (native["range_compressed_valid_cols_expected"]-1)*spacing
    dc_row = min(root.findall(".//dcEstimate"),
                 key=lambda n:abs((G["utc"](n.findtext("fineDceAzimuthStartTime"))-clock_list[0]).total_seconds()))
    dc_model = np.fromstring(dc_row.findtext("geometryDcPolynomial"),sep=" ")
    dc_ref = float(dc_row.findtext("t0"))
    steering = rate*(times-(times[0]+times[-1])/2)
    ll = np.asarray([resolve(t) for t in clock_list])
    range_ok = np.ones(len(times),dtype=bool)
    beam_masks = {name:np.ones(len(times),dtype=bool) for name in beam["lobe_bounds_deg"]}
    chosen = slice(native["selected_echo_offsets_inclusive"][0],native["selected_echo_offsets_inclusive"][1]+1)
    deviation = []
    for h in H:
        xyz = np.column_stack(G["TRANSFORM"].transform(ll[:,0],ll[:,1],np.full(len(ll),h)))
        for tx in (times-command,times-rank_pri):
            direction = xyz-orbit(tx)
            out = np.linalg.norm(direction,axis=1)
            delay = 2*out/C
            for _ in range(4):
                delay = (out+np.linalg.norm(xyz-orbit(tx+delay),axis=1))/C
            for origin in origins:
                distance = C*delay/2-origin
                range_ok &= (distance>=RANGE_MARGIN)&(distance<=max_shift-RANGE_MARGIN)
            v = orbit(tx,1)
            speed = np.linalg.norm(v,axis=1)
            look = np.rad2deg(np.arcsin(np.einsum("ij,ij->i",v,direction)/(speed*out)))
            yaw = np.rad2deg(np.arcsin(-np.polynomial.polynomial.polyval(delay-dc_ref,dc_model)*wavelength/(2*speed)))
            relative = look-steering-yaw
            deviation.extend(relative[chosen])
            for key,(lo,hi) in beam["lobe_bounds_deg"].items():
                beam_masks[key] &= (relative>=lo+AXIS_UNCERTAINTY)&(relative<=hi-AXIS_UNCERTAINTY)
    masks = {key:mask&range_ok for key,mask in beam_masks.items()} | {"range":range_ok}
    def describe(mask):
        boundaries = np.flatnonzero(np.diff(np.r_[False,mask,False]))
        lengths = boundaries[1::2]-boundaries[::2]
        return {"chosen_32_supported_pulses":int(mask[chosen].sum()),
                "bounded_actual_sweep_supported_pulses":int(mask.sum()),
                "longest_actual_sweep_run":int(np.max(lengths,initial=0))}
    return {"by_support_rule":{key:describe(mask) for key,mask in masks.items()},
            "chosen_32_relative_angle_range_deg":[float(min(deviation)),float(max(deviation))],
            "throughout_both_range_origins_m":origins,"axis_margin_deg":AXIS_UNCERTAINTY,
            "range_margin_m":RANGE_MARGIN,"heights_wgs84_m":H}


def run():
    source = (HERE/"results.json").read_bytes()
    if sha256(source).hexdigest()!=BASE_SHA:
        raise ValueError("Original ordinary admission receipt differs")
    ref = json.loads(source)
    native = ref["native_science_single_stored_measurement_range"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        f = pool.submit(baseline.read_focused)
        p = pool.submit(baseline.catalogues)
        a = pool.submit(auxiliary_names)
        d = pool.submit(baseline.read_raw_metadata)
        root, charts, focused = f.result()
        polys,cat,_ = p.result()
        beam = a.result()
        raw = d.result()
    if raw["annot_sha256"] != native["raw_annotation_sha256"] or focused["actual_vh_xml_sha256"]!=ref["focused"]["actual_vh_xml_sha256"]:
        raise ValueError("Exact input geometry changes")
    b,e = map(datetime.fromisoformat,native["radar_utc_first_last"])
    epoch = b.replace(minute=0,second=0,microsecond=0)
    orbit = build_orbit(root,epoch)
    epoch0 = baseline.SPAN["EPOCH_ANNOTATION"]
    t_from_raw = lambda t:epoch0+baseline.timedelta(microseconds=t)
    all_clock = [t_from_raw(t) for t in raw["clocks"] if b<=t_from_raw(t)<=e]
    if len(all_clock)!=native["actual_sweep_echoes"]:
        raise ValueError("Raw public annotation no longer matches actual sweep")
    focused_checks,beam_checks = {},[]
    def capture(key,resolve):
        start = baseline.UTC(cat[key]["Start"])
        end = baseline.UTC(cat[key]["End"])
        around = [start,start+(end-start)/2,end]
        focused_checks.setdefault(key,[]).append(focused_support(resolve,charts[key],orbit,root,around,epoch))
        if key == baseline.SELECTED:
            beam_checks.append(physical_support(resolve,orbit,root,native,all_clock,beam,epoch))
    actual = baseline.actual_independent(polys,cat,charts,capture)
    if actual["unique_positive_references_across_both_bursts"]!=1 or len(beam_checks)!=1:
        raise ValueError("Independently observed cohort changed from initial admission")
    return {"focused_vh_valid_mask_counts":focused_checks,"native_140335":beam_checks,
            "matched_ordinary_admission_sweep":True,"one_reference_in_both_bursts":True,
            "based_on_admission_sha256":BASE_SHA,"new_waveform_science_bytes":0,
            "new_focused_pixel_bytes":0,"formal_scored_water_km2":0}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    opt = cli.parse_args()
    answer = run()
    with opt.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(answer,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(answer,sort_keys=True),flush=True)

