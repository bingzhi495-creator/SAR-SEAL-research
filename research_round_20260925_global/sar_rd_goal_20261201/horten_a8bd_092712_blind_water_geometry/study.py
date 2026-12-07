"""Prepare the fixed A8BD 200 m blind water domain without ship labels or complex science."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
from time import sleep
from types import SimpleNamespace

import numpy as np
from pyproj import Transformer
from requests import RequestException
from scipy.interpolate import CubicHermiteSpline
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union
from urllib3.exceptions import HTTPError as StreamError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = runpy.run_path(str(ROOT/"horten_a8bd_092712_geometry"/"study.py"))
P = runpy.run_path(str(ROOT/"horten_a8bd_092712_vv_vh_pair"/"study.py"))
MAP = runpy.run_path(str(ROOT/"horten_moss_311802_water_scope"/"probe.py"))
API = A["REFERENCES"]["_readers"]()
C = A["C"]
STEP = 200
MARGIN_BINS = 145
MARGIN_METRES = 200
TO_GEO = Transformer.from_crs("EPSG:25832","EPSG:4326",always_xy=True)
TO_UTM = Transformer.from_crs("EPSG:4326","EPSG:25832",always_xy=True)
PAIR_SHA = "03a7c5e2a5fde54fcc4ad2b67cd02b71acc9b65755f13114ed6aa54be8610e4b"
POLARIZATIONS = ("VV","VH")
ARMS = {"main":"registered_main_lobe","tail":"old_tail"}


def retry(fn,*args):
    for i in range(3):
        try:
            return fn(*args)
        except (RequestException,StreamError):
            if i==2:
                raise
            sleep(1+i)


def fixed_water():
    county = ("3103_Moss","3901_Horten")
    with ThreadPoolExecutor(4) as workers:
        sources = [workers.submit(retry,MAP["sea"],place,SimpleNamespace(fetch=API.fetch)) for place in county]
        bursts = [workers.submit(retry,API.polygons,A["IDS"][p]) for p in POLARIZATIONS]
        maps = [job.result() for job in sources]
        coverage = [job.result() for job in bursts]
    prior = json.loads((ROOT/"horten_moss_311802_water_scope"/"receipt.json").read_bytes())
    expected = [r["member_sha256"] for r in prior["sources"]["kartverket_n50_shore"]]
    if [r["member_sha256"] for r,_ in maps]!=expected or prior["inputs"]["study_public_bbox"]!=API.BOX:
        raise ValueError("Replayed public shoreline or research frame differs from 194F grid method")
    study = transform(MAP["utm32"],box(*map(float,API.BOX.split(","))))
    scope = study.intersection(unary_union([shape for _,shape in maps]))
    for metadata,shapes in coverage:
        if metadata["http"] != 200:
            raise ValueError("Exact ASF burst polygon query not verified")
        scope = scope.intersection(transform(MAP["utm32"],unary_union(shapes)))
    if scope.is_empty:
        raise ValueError("Both official polarizations have no common N50 water")
    e0,n0 = np.ceil(np.array(scope.bounds[:2])/STEP).astype(int)
    e1,n1 = np.floor(np.array(scope.bounds[2:])/STEP).astype(int)
    rows=[]
    for y in range(n0*STEP,(n1+1)*STEP,STEP):
        for x in range(e0*STEP,(e1+1)*STEP,STEP):
            if scope.covers(Point(x,y)):
                h=STEP/2
                part=box(x-h,y-h,x+h,y+h)
                rows.append((x,y,scope.intersection(part).area,scope.covers(part)))
    return scope, rows, {"n50_public_member":{k:r for k,(r,_) in zip(county,maps,strict=True)},
                         "burst_polygon_source":{p:{"concept_id":A["IDS"][p],"metadata":r}
                                                 for p,(r,_) in zip(POLARIZATIONS,coverage,strict=True)}}


def verified_annotations(windows, pair):
    helper=P["HELPERS"]
    source=pair["source"]
    by_pol={pol:retry(helper["package"],pol,source,windows) for pol in ("vh","vv")}
    result={}
    for arm,expected in windows.items():
        from_pair=pair["matched_packet_audit"][arm]
        if from_pair["exact_synchronous_pairs"]!=32:
            raise ValueError("Existing replay has incomplete original synchronous support")
        by={}
        for pol,v in by_pol.items():
            known=pair["public_indexed_metadata"][pol]
            part=v["bounded_annotation"][arm]
            match=known["public_annotation_partial_metadata"][arm]
            if (v["index_sha256"]!=known["index_sha256"] or part["annotation_sha256"]!=match["annotation_sha256"]):
                raise ValueError("Public package/index no longer equals exact paired receipt")
            epoch=helper["EPOCH"]
            first,last=map(datetime.fromisoformat,expected["clock_bounds_utc"])
            begin=helper["SPAN"]["microseconds"](first-epoch)
            at=helper["nearest_start"](part["clocks"],begin,0)
            if at is None:
                raise ValueError("Previous exact clock not found")
            clocks=tuple(epoch+timedelta(microseconds=x) for x in part["clocks"][at:at+32])
            if len(clocks)!=32 or (clocks[0],clocks[-1])!=(first,last) or any(part["missing"][at:at+32]):
                raise ValueError("Window does not match the original paired UTC annotation")
            by[pol]=clocks
        if by["vv"]!=by["vh"]:
            raise ValueError("Actual original UTC support differs between channels")
        result[arm]=by["vh"]
    return {arm:result[name] for arm,name in ARMS.items()}


def make_orbit(root):
    vectors=A["GEO"]["orbit_vectors"](root)
    if {v[1] for v in vectors} not in ({"Earth Fixed"},{"EARTH_FIXED"}):
        raise ValueError("Focused annotation must supply Earth-fixed states")
    return CubicHermiteSpline([A["seconds"](v[0]) for v in vectors],[v[2] for v in vectors],
                              [v[3] for v in vectors],axis=0,extrapolate=False)


def masks(rows,clocks,orbit,root,beam,geom):
    lon,lat=TO_GEO.transform([r[0] for r in rows],[r[1] for r in rows])
    counts=geom["geometry"]
    h=geom["native"]["range_header"]
    r0,r1=map(datetime.fromisoformat,geom["native"]["actual_echo_endpoints_utc"])
    midpoint=(A["seconds"](r0)+A["seconds"](r1))/2
    pri=counts["pulse_interval_s"]
    ranked=h["rank"]*pri
    delay=ranked+h["swst_code"]/A["F_REF"]
    instrument=root.find("./generalAnnotation/productInformation")
    slope=float(instrument.findtext("azimuthSteeringRate"))
    carrier=float(instrument.findtext("radarFrequency"))
    if abs(slope-beam["rate"])>1e-8 or h["decimation"]!=9:
        raise ValueError("Expected native IW3 range and beam model")
    dcp=min(root.findall(".//dcEstimate"),
            key=lambda r:abs((A["utc"](r.findtext("fineDceAzimuthStartTime"))-r0).total_seconds()))
    poly=np.fromstring(dcp.findtext("geometryDcPolynomial"),sep=" ")
    t0=float(dcp.findtext("t0"))
    axis_tolerance=counts["beam_axis_uncertainty_deg"]
    lo,hi=beam["lobe_bounds_deg"]["3"]
    spacing=counts["range_bin_spacing_m"]
    range_extent=(counts["valid_compressed_columns"]-1)*spacing
    limit=max(MARGIN_METRES,MARGIN_BINS*spacing)
    range_ok=np.ones(len(rows),dtype=bool)
    lobe_ok=np.ones(len(rows),dtype=bool)
    for arm,tags in clocks.items():
        rx=np.array([A["seconds"](t) for t in tags])
        steering=slope*(rx-midpoint)
        for height in counts["heights_wgs84_m"]:
            xyz=np.column_stack(A["TRANSFORM"].transform(lon,lat,np.full(len(lon),height)))
            for offset in (delay,ranked):
                tx=rx-offset
                line=xyz[:,None,:]-orbit(tx)[None,:,:]
                outgoing=np.linalg.norm(line,axis=2)
                travel=2*outgoing/C
                for _ in range(4):
                    incoming=xyz[:,None,:]-orbit(tx[None,:]+travel)
                    travel=(outgoing+np.linalg.norm(incoming,axis=2))/C
                radius=C*travel/2
                if not np.isfinite(radius).all():
                    raise ValueError("Fixed original 32-pulse clock falls outside the exact orbit")
                for origin in counts["range_origin_variants_m"].values():
                    column=radius-origin
                    range_ok&=((column>=limit)&(column<=range_extent-limit)).all(axis=1)
                if arm=="main":
                    vel=orbit(tx,1)
                    speed=np.linalg.norm(vel,axis=1)
                    ahead=np.einsum("npi,pi->np",line,vel)/(speed[None,:]*outgoing)
                    look=np.rad2deg(np.arcsin(ahead))
                    doppler=np.polynomial.polynomial.polyval(travel-t0,poly)
                    yaw=np.rad2deg(np.arcsin(-doppler*(C/carrier)/(2*speed)))
                    axis=look-steering[None,:]-yaw
                    lobe_ok&=((axis>=lo+axis_tolerance)&(axis<=hi-axis_tolerance)).all(axis=1)
    return range_ok,lobe_ok,carrier,delay


def prepare():
    """Return rows, indexing domains, and in-memory physical context. No AIS or IQ is read."""
    geom,old,windows=P["inputs"]()
    pair=P["exact_json"](ROOT/"horten_a8bd_092712_vv_vh_pair"/"pairs.json",PAIR_SHA)
    with ThreadPoolExecutor(3) as pool:
        wet=pool.submit(fixed_water)
        foc=pool.submit(retry,A["exact_focused"])
        ann=pool.submit(verified_annotations,windows,pair)
        root,chart,focused=foc.result()
        scope,nominal,shore=wet.result()
        clocks=ann.result()
    for key in ("manifest_sha256","focused_vh_annotation_sha256","level0_manifest_parents"):
        if focused[key]!=geom["focused"][key]:
            raise ValueError("Public 4283 focus changed from prior exact source")
    beam=geom["production_beam"]
    if focused["auxiliaries"]!={k:v["product"] for k,v in beam["aux_read"].items()}:
        raise ValueError("Fixed production beam LUT does not match SAFE manifest")
    orbit=make_orbit(root)
    support,beam_support,carrier,tx_delay=masks(nominal,clocks,orbit,root,beam,geom)
    if abs(carrier-old["focused_annotation_carrier_hz"])>.5:
        raise ValueError("Production carrier changes measured RD compensation")
    rows=[item for item,available in zip(nominal,support,strict=True) if available]
    domains={"common_range":list(range(len(rows))),
             "inside_robust_main_3db":np.flatnonzero(beam_support[support]).tolist()}
    if not rows:
        raise ValueError("No common full range-control support in registered windows")
    needed={"grid_spacing_m":STEP,"scope_water_km2":scope.area/1e6,"nominal_wet_centres":len(nominal),
            "domains":{k:{"wet_centres":len(indices),
                          "intersecting_water_km2":sum(rows[i][2] for i in indices)/1e6,
                          "full_wet_m2":sum(rows[i][3] for i in indices)*STEP**2}
                       for k,indices in domains.items()}}
    commitment=sha256(json.dumps({"ordered_wet_centres":[list(r[:2]) for r in rows],"domains":domains},
                                  sort_keys=True,separators=(",",":")).encode()).hexdigest()
    counts=geom["geometry"]
    preblind=needed | {"spatial_centres_order_digest":commitment,"same_projection_as_194F":"EPSG:25832",
            "range_control_guard_bins":MARGIN_BINS,"separate_base_range_guard_m":MARGIN_METRES,
            "coast_and_footprint_sources":shore,"focused_vh_annotation_sha256":focused["focused_vh_annotation_sha256"],
            "focus_safe_manifest_sha256":focused["manifest_sha256"],"locked_pair_receipt_sha256":PAIR_SHA,
            "waveform_science_bytes":0,"AIS_or_label_rows_read":0,"formal_independent_water_km2":0,
            "production_auxiliary_beam_receipts_reused":beam["aux_read"],
            "fixed_annotation_clock_bounds":{arm:[v[i].isoformat() for i in (0,-1)] for arm,v in clocks.items()}}
    context={"orbit":orbit,"clocks":clocks,"origins_m":counts["range_origin_variants_m"],"scope":scope,
             "root":root,"chart":chart,"carrier_hz":carrier,"preblind_receipt":preblind,"epoch":A["EPOCH"],
             "utc_seconds":A["seconds"],"transmit_delay_s":tx_delay,
             "range_bin_spacing_m":counts["range_bin_spacing_m"],
             "native_valid_range_columns":counts["valid_compressed_columns"],
             "projection_utm_to_wgs84":TO_GEO,"projection_wgs84_to_utm":TO_UTM,
             "ecef_transform":A["TRANSFORM"],"registered_raw_windows":windows}
    return rows,domains,context


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    opt=cli.parse_args()
    _,_,context=prepare()
    p=context["preblind_receipt"]
    with opt.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(p,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(json.dumps(p["domains"],sort_keys=True),flush=True)

