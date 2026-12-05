"""Independent 2AE9 transfer with December true raw timing and prelocked heights."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

import numpy as np
import requests
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Polygon


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "gdansk_gdynia_native_geometry"
HEIGHT = HERE.parent / "gdansk_gdynia_geoid_sensitivity" / "receipt.json"
EPOCH = datetime(2024,12,18,16,29,tzinfo=timezone.utc)
ORBIT_FILE = "S1A_OPER_AUX_POEORB_OPOD_20250107T070617_V20241217T225942_20241219T005942.EOF"
ORBIT = "https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1A/2024/12/"+ORBIT_FILE+".zip"
RAW = "S1A_IW_RAW__0SDV_20241218T162811_20241218T162844_057049_0702E9_2AE9.SAFE"
ADJACENT_RAW = "S1A_IW_RAW__0SDV_20241218T162836_20241218T162909_057049_0702E9_9975.SAFE"
GRD = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/12/18/IW/DV/"
LABELS = {"3C91":"S1A_IW_GRDH_1SDV_20241218T162815_20241218T162840_057049_0702E9_3C91",
          "5613":"S1A_IW_GRDH_1SDV_20241218T162840_20241218T162905_057049_0702E9_5613"}
BASE = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
        "s1a-iw-raw-s-vv-20241218t162811-20241218t162844-057049-0702e9.zarr/")
GROUPS = {29:("G3335116638-ASF",125199669,17), 32:("G3335107556-ASF",166167690,14)}


def record(name,value):
    data = (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    (HERE/name).write_bytes(data)
    return sha256(data).hexdigest()


def grd(parent, tag):
    src = parent["sources"]
    url = GRD+LABELS[tag]+"/"
    doc, mp = src.read(url+"manifest.safe",28_000)
    lineage = {x.get("role"):x.get("name").rsplit("/",1)[-1] for x in src.xml_bytes(doc).findall(".//resource")}
    expected = RAW if tag=="3C91" else ADJACENT_RAW
    fixed = {"Level-0 Product":expected,**{k:v[0]+".SAFE" for k,v in parent["AUX"].items()}}
    if any(lineage[k]!=v for k,v in fixed.items()):
        raise ValueError("Incorrect production lineage for December geometry")
    url += "annotation/iw-vv.xml"
    begin, bp = parent["read_range"](url,0,61_000)
    size = int(bp["content_range"].rsplit("/",1)[1])
    end, ep = parent["read_range"](url,size-152_000,size)
    pieces = []
    for raw_tag in (b"adsHeader",b"radarFrequency",b"orbitList",b"downlinkInformationList",b"replicaInformationList",b"geolocationGrid"):
        m = re.search(rb"<"+raw_tag+rb"\b[^>]*>.*?</"+raw_tag+rb">",begin+end,flags=re.S)
        if m is None:
            raise ValueError(f"December {tag} XML has no required section in the registered head/tail intervals")
        pieces.append(m.group())
    annotation = src.xml_bytes(b"<product>"+b"".join(pieces)+b"</product>")
    expected = {"missionId":"S1A","absoluteOrbitNumber":"57049","missionDataTakeId":str(int("0702E9",16)),"polarisation":"VV"}
    if any(annotation.findtext("adsHeader/"+k)!=v for k,v in expected.items()):
        raise ValueError("Exact production annotation identity mismatch")
    return tag,annotation,lineage,[mp,bp,ep]


def expected_physics(parent, orbit, tag, root):
    src,C,xyz = [parent[x] for x in ("sources","C","xyz")]
    points = [e for e in root.iter("geolocationGridPoint")]
    times = np.array([src.sec(e.findtext("azimuthTime")) for e in points])
    pos = np.array([tuple(float(e.findtext(k)) for k in ("longitude","latitude","height")) for e in points])
    slant = np.array([C/2*float(e.findtext("slantRangeTime")) for e in points])
    ecef = xyz(*pos.T)
    state = np.array([np.linalg.norm(orbit(src.sec(o.findtext("time")))-[float(o.findtext("position/"+k)) for k in "xyz"])
                      for o in root.findall(".//orbitList/orbit")])
    dr = np.linalg.norm(orbit(times)-ecef,axis=1)-slant
    dz = np.array([parent["zero_root"](orbit,point,t)-t for point,t in zip(ecef,times,strict=True)])
    if not len(points) or max(state)>25 or np.max(abs(dr))>25 or np.max(abs(dz))>.005:
        raise ValueError(f"Precise orbit fails independent annotation check for {tag}")
    f = LinearNDInterpolator(pos[:,:2],np.column_stack((times,slant,pos[:,2])))
    ev = parent["evidence"]
    return f,dict(state_distance_m=ev(state),reported_vs_orbit_slant_m=ev(dr),reported_vs_orbit_zero_seconds=ev(dz))


def asf(parent, concept):
    data, proof = parent["sources"].read(parent["sources"].CMR,15_000,params={"concept_id":concept,"page_size":1})
    row, = json.loads(data)["feed"]["entry"]
    link, = [u["href"] for u in row["links"] if u.get("href","").endswith(".xml") and
             "_057049_0702E9_" in u.get("href","")]
    with requests.get(link,auth=lambda r:r,stream=True,timeout=(6,12)) as reply:
        access = {"status":reply.status_code,"redirect_final_hostname":reply.url.split("/")[2]}
    geometry = Polygon(np.fromstring(row["polygons"][0][0],sep=" ").reshape(-1,2)[:,::-1])
    if row["id"]!=concept or "_IW1_" not in row["title"] or "_VV_" not in row["title"] or not geometry.is_valid:
        raise ValueError("Unexpected second independent IW1 CMR identity")
    return geometry,parent["sources"].sec(row["time_start"]),dict(catalogue=proof,burst_xml=link,access=access,id=concept,title=row["title"])


def production(parent, hulls):
    src = parent["sources"]
    src.EPOCH,src.ORBIT_FILE,src.ORBIT = EPOCH,ORBIT_FILE,ORBIT
    with ThreadPoolExecutor(max_workers=5) as p:
        annotations = [p.submit(grd,parent,t) for t in LABELS]
        aux_calls = list(p.map(src.open_aux,parent["AUX"].items()))
        orbit, op = src.orbit()
        notes = [f.result() for f in annotations]
    aux = {k:(xml,proof) for k,xml,proof in aux_calls}
    ins,cal = (aux[key][0] for key in ("AUX_INS","AUX_CAL"))
    timing, = [x for x in ins.iter("internalCalibrationParams") if x.findtext("swath")=="IW1" and x.findtext("polarisation")=="VV"]
    sweep, = [x for x in ins.iter("swathParams") if x.findtext("swath")=="IW1"]
    gain, = [x.find("azimuthAntennaPattern") for x in cal.iter("calibrationParams")
             if x.findtext("swath")=="IW1" and x.findtext("polarisation")=="VV"]
    amplitude = np.fromstring(gain.findtext("values"),sep=" ")
    axis = (np.arange(amplitude.size)-amplitude.size//2)*float(gain.findtext("azimuthAngleIncrement"))
    bands = [parent["crossings"](axis,amplitude,db) for db in (3,6)]
    decl = {}
    for tag,root,lineage,proof in notes:
        ref, = [k.find("referenceReplica") for k in root.iter("replicaInformation") if k.findtext("swath")=="IW1"]
        dec, = [k.find("downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation") for k in root.iter("downlinkInformation")
                if k.findtext("swath")=="IW1"]
        if not np.isclose(float(dec.text),parent["FS"],atol=.01,rtol=0) or ref.findtext("pgSource")!="Extracted":
            raise ValueError("Incorrect declared range sampling or replica path")
        calc = float(ins.findtext(".//deltaTSuppr"))-float(ref.findtext("timeDelay"))-float(timing.findtext("swstBias"))
        interp, check = expected_physics(parent,orbit,tag,root)
        decl[tag] = dict(carrier=float(root.findtext(".//radarFrequency")),difference=calc,interp=interp,
                         lineage=lineage,receipts=proof,geometry_check=check)
    exact = decl["3C91"]
    selected, chosen = {},{}
    for group,(_,way,_) in GROUPS.items():
        c = hulls[way].centroid
        options = [tag for tag in ("3C91","5613") if np.isfinite(decl[tag]["interp"](c.x,c.y)).all()]
        if not options:
            raise ValueError("No linked December GRD grid brackets the reference point")
        tag = options[0]
        chosen[group] = tag
        selected[group] = dict(carrier=exact["carrier"],sweep=float(sweep.findtext("radarParams/azimuthSteeringRate")),
                               orbit=orbit,bands=bands,delay=exact["difference"],rangetime_interp=decl[tag]["interp"])
    report = dict(calibrated_from_exact_grd="3C91", selected_grid_slice_by_group=chosen,
                  per_slice={tag:{x:y for x,y in d.items() if x!="interp"} for tag,d in decl.items()},
                  calibration_slant_adjust_m=parent["C"]*exact["difference"]/2,
                  beam_edges_deg=bands, base_receipts=[op]+[proof for _,proof in aux.values()])
    return selected,report


def reference_pages(parent):
    src = parent["sources"]
    refs = []
    for stem in ("soldek","dar-pomorza"):
        url = "https://nmm.pl/"+stem+"-godziny-otwarcia-w-2024-roku/"
        body,r = src.read(url,180_000)
        page = body.decode("utf-8")
        refs.append(dict(receipt=r, includes_december_published_closure=("2.12.2024" in page and "31.12.2024" in page and
                         "zamknięty dla zwiedzających" in page), not_an_occupancy_observation=True))
    return refs


def publish_results(parent, production_record, hist, prepared, lookup):
    height_body = HEIGHT.read_bytes()
    lock = dict(raw_identity=RAW,reference_height_ground="zero normal height plus independent fixed GUGiK point anomaly",
        normal_height_range_check_m=[0,5,15],height_receipt_sha256=sha256(height_body).hexdigest(),
        parent_sensitivity_locations_carried_forward=True,catalogue=production_record,historical_reference=hist,
        museum_2024_archival_scope=lookup, selection_radar_values_used=False,
        declared_doppler_control_bins=[-8,8], declared_nearby_range_flanks=[48,96],
        geometry=[value[0] for value in prepared],
        centered_absolute_pointing_offsets_degrees=[-.05,0.,.05])
    if any(len(value[0]["chunk_columns"])>4 for value in prepared):
        raise ValueError("Constrain the independent transfer to four fixed column chunks per site")
    digest = record("LOCK.json",lock)
    contrasts = [parent["score"](value,production_record["per_slice"]["3C91"]["carrier"]) for value in prepared]
    base = sum(x["bytes"] for x in production_record["base_receipts"])+hist["bytes"]
    base += sum(x["bytes"] for row in production_record["per_slice"].values() for x in row["receipts"])
    base += sum(x["receipt"]["bytes"] for x in lookup)
    base += sum(sum(r["bytes"] for r in [x[0]["array_proof"],x[0]["product"]["catalogue"]]+x[0]["packet_proof"]) for x in prepared)
    signal = sum(x["bytes"] for row in contrasts for x in row["echo_receipts"])
    return record("receipt.json",dict(lock_sha256=digest,official_metadata_bytes=base,echo_bytes=signal,real_windows=contrasts,
        independent_acquisition_count=1, centre_aligned_with_known_stationary_berth_assumption=True,
        independently_confirmed_at_exact_observation_times=0,scored=False))


def run():
    parent = runpy.run_path(str(PARENT/"measure.py"))
    env = parent["plan"].__globals__
    gps = (EPOCH-datetime(1980,1,6,tzinfo=timezone.utc)).total_seconds()+18
    env.update(GPS_EPOCH=gps,BASE=BASE,GROUPS={g:(c,w) for g,(c,w,_) in GROUPS.items()},
               check_asf=lambda concept:asf(parent,concept))
    hulls,hist = parent["historical_hulls"]()
    height = {x["group"]:x["height_anomaly_m"] for x in json.loads(HEIGHT.read_bytes())["sensitivity"]}
    selected,production_record = production(parent,hulls)
    xyz = parent["xyz"]
    prepared = []
    for group,(_,way,prior) in GROUPS.items():
        # Reuse the exact validated selection algorithm with a physical normal-height origin.
        correction = height[prior]
        env["xyz"] = lambda x,y,h:xyz(x,y,h+correction)
        try:
            result = parent["plan"](group,selected[group],hulls[way])
        finally:
            env["xyz"] = xyz
        result[0]["centre_height_ellipsoidal_m"] = correction
        prepared.append(result)
    publish_results(parent,production_record,hist,prepared,reference_pages(parent))


if __name__ == "__main__":
    run()
