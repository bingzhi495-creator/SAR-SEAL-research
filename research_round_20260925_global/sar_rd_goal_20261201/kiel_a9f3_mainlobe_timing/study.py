"""Compute a label-blind A9F3 harbour mainlobe timing bound from official metadata."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZIP_STORED, ZipFile
import zlib

import numpy as np
from pyproj import Transformer
from scipy.interpolate import CubicHermiteSpline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLOCK_DIR = ROOT/"kiel_a9f3_physical_clock"
HEIGHTS = (-25.,0.,25.)
MARGIN = 145
GUARD = .05
N = 32
LABEL = datetime.fromisoformat("2026-07-14T17:00:22+00:00")
CONTROL = 688


def longest_run(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    if not len(edges):
        return None
    score = edges[1::2]-edges[::2]
    i = int(np.argmax(score))
    return int(edges[2*i]),int(edges[2*i+1])


def antenna(mpc, source):
    def one(kind):
        return mpc.exact_auxiliary(kind,source["AUX_"+kind])
    with ThreadPoolExecutor(2) as pool:
        (ins,ireceipt),(cal,creceipt) = pool.map(one,("INS","CAL"))
    swath, = [n for n in ins.iter("swathParams") if n.findtext("swath")=="IW1"]
    rate = float(swath.findtext(".//azimuthSteeringRate"))
    count, = {int(x.findtext("numPri")) for x in ins.iter("isp")
             if x.findtext("swath")=="IW1" and x.findtext("signal")=="Echo"}
    bias, = {float(x.findtext("swstBias")) for x in ins.iter("internalCalibrationParams")
            if x.findtext("swath")=="IW1"}
    arms = {}
    for pol in ("VH","VV"):
        pattern, = [x.find("azimuthAntennaPattern") for x in cal.iter("calibrationParams")
                    if x.findtext("swath")=="IW1" and x.findtext("polarisation")==pol]
        db = np.fromstring(pattern.findtext("values"),sep=" ")
        step = float(pattern.findtext("azimuthAngleIncrement"))
        if len(db)!=401 or not np.isfinite(db).all() or not np.isclose(step,.005):
            raise ValueError("Unexpected official IW1 azimuth gain sampling")
        angles = (np.arange(len(db))-len(db)//2)*step
        peak = int(np.argmax(db))
        arms[pol] = {}
        for drop in (3,6):
            cut = db[peak]-drop
            lo = np.flatnonzero(db[:peak]<cut)[-1]
            hi = peak+np.flatnonzero(db[peak:]<cut)[0]
            arms[pol][str(drop)] = [float(np.interp(cut,db[lo:lo+2],angles[lo:lo+2])),
                                  float(np.interp(cut,db[hi-1:hi+1][::-1],angles[hi-1:hi+1][::-1]))]
    common = {name:[max(arms[p][name][0] for p in arms),min(arms[p][name][1] for p in arms)]
              for name in ("3","6")}
    return {"steering_deg_s":rate,"ins_pulses":count,"swst_bias_s":bias,
            "nominal_gain_bounds_by_polarization_deg":arms,"common_gain_bounds_deg":common,
            "auxiliary_sources":{"INS":ireceipt,"CAL":creceipt}}


def original_vh(dataset, source, pair):
    url = source["archive"]
    archive = pair["StrictArchive"](url,cap=120_000)
    with ZipFile(archive) as z:
        entry, = [n for n in z.infolist() if Path(n.filename).parent.name=="annotation"
                  and n.filename.endswith(".xml") and "-iw1-slc-vh-" in n.filename]
        if entry.compress_type!=ZIP_STORED:
            raise ValueError("Expected original stored focused annotation")
        base = pair["N"]["member_start"](archive,entry)
    jobs = [(base+i,min(64_000,entry.file_size-i)) for i in range(0,entry.file_size,64_000)]
    with ThreadPoolExecutor(8) as pool:
        data = b"".join(pool.map(lambda q:dataset.exact_read(url,*q,archive_size=archive.known_bytes),jobs))
    if zlib.crc32(data)!=entry.CRC or sha256(data).hexdigest()!=source["channels"]["vh"]["annotation_sha256"]:
        raise ValueError("Original DE88 focused annotation differs from audited file")
    return ET.fromstring(data),entry.file_size+archive.transferred


def summarize_mask(mask, receive, earliest, latest, origin, near):
    found = longest_run(mask)
    as_iso = lambda x:(origin+timedelta(seconds=float(x))).isoformat()
    middle = min(max(0,near-N//2),len(mask)-N)
    out = {"supported_count":int(mask.sum()),"control_688_pulses":int(mask[CONTROL:CONTROL+N].sum()),
           "camera_near_centre_32_pulses":int(mask[middle:middle+N].sum()),
           "camera_nearest_single_pri_supported":bool(mask[near]),"centre_32_indices_inclusive":None}
    if found is None:
        return out
    lo,hi = found
    g0,g1 = min(earliest[lo:hi]),max(latest[lo:hi])
    out.update({"longest_run":hi-lo,"longest_indices_inclusive":[lo,hi-1],
                "raw_receive_utc":[as_iso(receive[lo]),as_iso(receive[hi-1])],
                "modelled_ground_scatter_envelope_utc":[as_iso(g0),as_iso(g1)],
                "optical_exposure_minus_burn_in_s_for_ground_envelope":[float(g0),float(g1)],
                "burn_in_in_ground_envelope":bool(g0<=0<=g1)})
    if hi-lo>=N:
        start = lo+(hi-lo-N)//2
        out["centre_32_indices_inclusive"] = [start,start+N-1]
    return out


def coverage(mpc, dataset, root, clock, beam):
    h = clock["camera_nearest_packet_range_settings"]
    sweep = clock["vh_verified_group"]
    count = sweep["complete_iw1_pulse_count"]
    begin,end = [datetime.fromisoformat(x) for x in sweep["actual_utc_bounds"]]
    if h["decimation"]!=8 or count!=beam["ins_pulses"]:
        raise ValueError("Wrong native range decimation or official IW1 pulse count")
    pri = h["pri_code"]/mpc.F_REF
    swst = h["swst_code"]/mpc.F_REF
    rank = h["rank"]
    u = mpc.utc
    c = mpc.C
    freq = mpc.F_REF*(12/7)
    columns = 2*h["quads"]-round(freq*float(root.findtext(".//downlinkValues/txPulseLength")))+1
    spacing = c/(2*freq)
    rgb = (rank*pri+swst+mpc.SUPPRESSION)
    replica = float(root.findtext(".//referenceReplica/timeDelay"))
    origins = {"pdu":rgb*c/2,"production_equivalent":(rgb-replica-beam["swst_bias_s"])*c/2}
    radar = root.find("./generalAnnotation/productInformation")
    rate = float(radar.findtext("azimuthSteeringRate"))
    if abs(rate-beam["steering_deg_s"])>1e-8 or abs(pri-float(root.findtext(".//downlinkValues/pri")))>1e-8:
        raise ValueError("Focused and native time protocols disagree")
    receive = (begin-LABEL).total_seconds()+np.arange(count)*pri
    if abs(receive[-1]-(end-LABEL).total_seconds())>20e-6:
        raise ValueError("Production PRI cannot reproduce the native receive sweep")
    ar = np.asarray(mpc.GEO["orbit_vectors"](root),dtype=object)
    if set(ar[:,1]) not in ({"Earth Fixed"},{"EARTH_FIXED"}):
        raise ValueError("Expected physical Earth-fixed orbit data")
    orbit = CubicHermiteSpline([(t-LABEL).total_seconds() for t in ar[:,0]],
                              np.stack(ar[:,2]),np.stack(ar[:,3]),axis=0,extrapolate=False)
    dcrow = min(root.findall(".//dcEstimate"),key=lambda n:abs((u(n.findtext("fineDceAzimuthStartTime"))-begin).total_seconds()))
    dc = np.fromstring(dcrow.findtext("geometryDcPolynomial"),sep=" ")
    d0 = float(dcrow.findtext("t0"))
    wavelength = c/float(radar.findtext("radarFrequency"))
    steer = rate*(receive-(receive[0]+receive[-1])/2)
    tra = Transformer.from_crs(4979,4978,always_xy=True)
    earliest,latest = np.full(count,np.inf),np.full(count,-np.inf)
    joint = {x:np.ones(count,dtype=bool) for x in ("range","3","6")}
    results = {}
    near = clock["nearest_camera_pri_index"]
    for i,point in enumerate(dataset.ANCHORS):
        ranges = np.ones(count,dtype=bool)
        masks = {name:np.ones(count,dtype=bool) for name in ("3","6")}
        left,right = np.full(count,np.inf),np.full(count,-np.inf)
        for height in HEIGHTS:
            xyz = np.asarray(tra.transform(*point,height))
            for delay in (rank*pri,rank*pri+swst):
                tx = receive-delay
                line = xyz-orbit(tx)
                outgoing = np.linalg.norm(line,axis=1)
                travel = 2*outgoing/c
                for _ in range(4):
                    travel = (outgoing+np.linalg.norm(xyz-orbit(tx+travel),axis=1))/c
                if not np.isfinite(travel).all():
                    raise ValueError("Official orbit cannot support the declared site")
                radius = c*travel/2
                for start in origins.values():
                    offset = (radius-start)/spacing
                    ranges &= (offset>=MARGIN)&(offset<=(columns-1-MARGIN))
                vel = orbit(tx,1)
                speed = np.linalg.norm(vel,axis=1)
                los = np.rad2deg(np.arcsin(np.einsum("ij,ij->i",line,vel)/(outgoing*speed)))
                yaw = np.rad2deg(np.arcsin(-np.polynomial.polynomial.polyval(travel-d0,dc)*wavelength/(2*speed)))
                deviation = los-steer-yaw
                for level,(a,b) in beam["common_gain_bounds_deg"].items():
                    masks[level] &= (deviation>=a+GUARD)&(deviation<=b-GUARD)
                scatter = tx+outgoing/c
                left = np.minimum(left,scatter)
                right = np.maximum(right,scatter)
        readings = {"range":ranges,**{k:v&ranges for k,v in masks.items()}}
        results[f"harbour_anchor_{i+1}"]={k:summarize_mask(v,receive,left,right,LABEL,near) for k,v in readings.items()}
        for k,v in readings.items():
            joint[k] &= v
        earliest = np.minimum(earliest,left)
        latest = np.maximum(latest,right)
    total = {k:summarize_mask(v,receive,earliest,latest,LABEL,near) for k,v in joint.items()}
    return {"range_header_origins_m":origins,"range_sampling_spacing_m":spacing,
            "range_compressed_columns_from_header_and_focused_pulse":columns,
            "camera_nearest_native_pri":near,"by_pre_registered_anchor":results,
            "common_all_anchors":total}


def run():
    ds = SimpleNamespace(**runpy.run_path(str(CLOCK_DIR/"study.py")))
    pair = runpy.run_path(str(ROOT/"horten_194f_vv_vh_synchronous/pair.py"))
    mpc = SimpleNamespace(**runpy.run_path(str(ROOT/"horten_a8bd_092712_geometry/study.py")))
    receipt = (CLOCK_DIR/"results.json").read_bytes()
    previous = json.loads(receipt)
    if previous["native"]["dual_pol_header_status"]!="passed_sampled_physical_pairing":
        raise ValueError("Expected nominal A9F3 hardware clock and sampled receiving match")
    with ThreadPoolExecutor(2) as pool:
        cal = pool.submit(antenna,mpc,previous["focused"]["auxiliary"])
        xml = pool.submit(original_vh,ds,previous["focused"],pair)
        beam = cal.result()
        root,transferred = xml.result()
    return {"protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "recorded_clock_receipt_sha256":sha256(receipt).hexdigest(),
            "focused_metadata_transferred_bytes":transferred,"calibration":beam,
            "coverage":coverage(mpc,ds,root,previous["native"],beam),"live_echo_bytes":0,
            "vessel_labels_read":0,"formal_scoreable_water_km2":0}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    target = p.parse_args().output
    result = run()
    with target.open("x",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
