"""Blind finite-window native RD search on independently dated public Polish 2AE9."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import sys
from time import sleep

import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PRE = BASE/"gdynia_2ae9_water_steering"
GATE = BASE/"baltic_44a7_group1_blind_water"/"study.py"
CHART = "https://jachting.waw.pl/wydawnictwaPL/Polish_Coastal_List_of_Lights_%28520%29.pdf"
TOLERANCES = (250,500)
TO_UTM = Transformer.from_crs(6933,32634,always_xy=True)
WGS_UTM = Transformer.from_crs(4326,32634,always_xy=True)


def digest(x):
    return sha256(x).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(output,name,value):
    body = (json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    path = output/name
    if path.exists():
        assert path.read_bytes()==body
    else:
        with path.open("xb") as f:
            f.write(body)
    return digest(body)


def fetch(f,*args,**kw):
    for attempt in range(3):
        try:
            return f(*args,**kw)
        except (ValueError,OSError,RuntimeError) as e:
            if attempt==2:
                raise
            print("Retry fixed public source",f.__name__,type(e).__name__,flush=True)
            sleep(attempt+1)


def open_sources():
    old_sources=sys.modules.pop("sources",None)
    sys.path.insert(0,str(PRE))
    try:
        namespace=runpy.run_path(str(PRE/"measure.py"))
    finally:
        sys.path.pop(0)
        sys.modules.pop("sources",None)
        if old_sources is not None:
            sys.modules["sources"]=old_sources
    return namespace,namespace["collect"].__globals__


def geometry(previous,s):
    old=previous["OLD"]
    names=("packet_headers","official_production","chart","geoid","eop","catalogue")
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs={k:pool.submit(fetch,s[k]) for k in names}
        inputs={k:v.result() for k,v in jobs.items()}
    h,t,addresses,pkt=inputs["packet_headers"]
    prod,gain,ta,q,grd,ann=inputs["official_production"]
    depth,tr,dr=inputs["chart"]
    tile,gp=inputs["geoid"]
    eop,er=inputs["eop"]
    poly,focus,cm=inputs["catalogue"]
    window=s["TARGET_ROWS"]
    partial=t[window]
    raw_clock=partial-h["rank"]*h["pri"]
    txs=(raw_clock,raw_clock-h["swst"])
    old["frames"].__globals__["earth"]=previous["earth"]
    body,check=old["frames"](prod["orbit"],partial,(ta,q),eop)
    assert check["registered_q3_body"]["cc_count"]==64
    axes=[old["bracketed_axes"](body,tx) for tx in txs]
    code,epoch,_=old["read_command"](t,addresses,prod["sweep"])
    variants=dict(code=code,reverse=-code,wrong_focus_first=prod["sweep"]*(partial-focus["first"]),
                  focused_mid=prod["sweep"]*(partial-focus["mid"]))
    fs=4*37.53472224e6*3/7
    n=round(fs*h["tx_pulse_length"])
    c=previous["C"]
    step=c/(2*fs)
    col=1488*s["COLS"][0]
    size=1488*len(s["COLS"])-n+1
    origin=c/2*(h["rank"]*h["pri"]+h["swst"]+prod["delay"])+step*col
    limits=(origin+previous["GUARD_SAMPLES"]*step+previous["GUARD_M"],
            origin+(size-1-previous["GUARD_SAMPLES"])*step-previous["GUARD_M"])
    old_assay=read(PRE/"audit.json")
    for a,b in zip(limits,old_assay["guarded_range_limits_m"],strict=True):
        assert abs(a-b)<1e-7
    audit,cells,masks=previous["domain"](250,poly,(depth,tr),tile,prod,txs,axes,variants,gain,limits)
    assert audit["counts"]==old_assay["coverage"]["250"]["counts"]
    scope={"two_models_shared":masks["code_6_shared"] & masks["focused_mid_6_shared"],
           "address_shared":masks["code_6_shared"],"focused_shared":masks["focused_mid_6_shared"],
           "two_models_nominal":masks["code_6"] & masks["focused_mid_6"],
           "range_phase":masks["range_phase"]}
    assert all(np.any(v) for v in scope.values())
    raw={k:cells[v] for k,v in scope.items()}
    refs=[pkt,dr,er,*ann,*gp,*cm]
    calc=dict(source=prod, tile=tile, times=txs, header=h, fs=fs, chirp_samples=n,
              origin=origin, step=step, count=size, first_range_column=col,
              pulse_start=window.start, pulse_stop=window.stop, bounds=limits)
    receipt=dict(focus=focus, production_products=grd, table_exact=True, expected_wave_shape=[64,1488*len(s["COLS"])],
                 range_chunk_columns=list(s["COLS"]), planned_independent_echo_objects=len(s["COLS"]),
                 available_lags=size, reconstructed_coverage=audit["counts"],
                 domains={name:dict(water_cells=len(a),area_km2=len(a)*.0625,
                       coordinates_sha256=digest(np.ascontiguousarray(a,dtype="<i8").tobytes()))
                        for name,a in raw.items()}, exact_utc=[s["SOURCE"].iso(x) for x in (partial[0],partial[-1])],
                 official_input_receipts=refs, absolute_axis_measured=False,
                 code_epoch_minus_focused_mid_ms=(epoch-focus["mid"])*1000)
    return raw,calc,receipt


def bounds(cells,params,s,clock,gate,nor):
    xy=cells[:,None,:]*250+np.array([(0,0),(0,250),(250,0),(250,250)])
    lon,lat=s["GEO"].inverse(xy[...,0],xy[...,1])
    h=s["height"](params["tile"],lon,lat)
    earth=s["GEO"].xyz(lon,lat,h)
    path,_=s["GEO"].two_way(params["source"]["orbit"],earth,clock)
    t=clock-clock.mean()
    factor=2*params["source"]["carrier"]/s["GEO"].C
    freq=-factor*(path@t)/(t@t)
    lag=(path-params["origin"])/params["step"]
    lo=np.floor(lag.min((1,2))).astype(int)-1
    hi=np.ceil(lag.max((1,2))).astype(int)+1
    bandlo=np.floor(((freq.min(1)-factor*nor["LOS_SPEED"])*params["header"]["pri"]+.5)*64).astype(int)-1
    bandhi=np.ceil(((freq.max(1)+factor*nor["LOS_SPEED"])*params["header"]["pri"]+.5)*64).astype(int)+1
    if not np.all((lo>=gate["GUARD"]) & (hi+gate["GUARD"]<params["count"]) & (bandhi-bandlo+1<64)):
        raise ValueError("One adopted whole cell loses measured native support")
    return {tuple(map(int,p)):(params["pulse_start"],tuple(map(int,b))) for p,b in zip(cells,np.c_[lo,hi,bandlo,bandhi],strict=True)}


def one_clock(all_scopes,candidate_positions,power,gate,nor):
    geometry=candidate_positions
    func=gate["row_values"]
    func.__globals__.update(G=32,TO_LOCAL=TO_UTM)
    a,b,core=func(nor,0,next(iter(geometry.values()))[0],power,geometry,dict(block_shape=(89,1488)))
    def centers(rows):
        if not rows:
            return []
        eps=np.column_stack(TO_UTM.transform(*np.asarray([q[5:7] for q in rows]).T,direction="INVERSE"))
        return list(map(tuple,np.floor(eps/250).astype(int)))
    prepared={k:list(zip(centers(x),x,strict=True)) for k,x in (("os",a),("range_gate",b))}
    outputs,receipt={},{}
    for scope,points in all_scopes.items():
        cells=set(map(tuple,points))
        arms={k:nor["dedup"]([q for pt,q in values if pt in cells]) for k,values in prepared.items()}
        outputs[scope]={k:v[0] for k,v in arms.items()}
        receipt[scope]={k:v[1] for k,v in arms.items()}
    return outputs,receipt,core


def associate(left,right,radius):
    if not len(left) or not len(right):
        return 0
    d=cdist(left,right)
    avail=d<=radius
    i,j=linear_sum_assignment(np.where(avail,d,1e9))
    return int(avail[i,j].sum())


def source_chart(src):
    import fitz
    body,receipt=fetch(src.read,CHART,12_000_000,class_="official_light_list")
    with fitz.open(stream=body,filetype="pdf") as pdf:
        pages=[(i,p.get_text()) for i,p in enumerate(pdf) if i<60]
        front=" ".join(x for i,x in pages if i<8)
        selected=[(i,x) for i,x in pages if all(f"0{k}" in x for k in (317,318,320,322,324,326,328))]
        assert len(selected)==1 and re.search(r"2024",front)
        page,content=selected[0]
    positions=[]
    for key in (317,318,320,322,324,326,328,332,334):
        line=re.search(r"(?m)^\s*0"+str(key)+r"\s*$",content)
        if not line:
            raise ValueError(f"Official fixed light row not found {key}")
        loc=re.search(r"54\s+(\d{2},\d{2})\s*\n?\s*18\s+(\d{2},\d{2})",content[line.end():line.end()+180])
        if loc is None:
            raise ValueError(f"Official fixed light coordinate not found {key}")
        y,x=(float(g.replace(",","."))/60 for g in loc.groups())
        positions.append((18+x,54+y))
    return np.asarray(positions),receipt | {"pdf_page_1_indexed":page+1,"fixed_lights":len(positions)}


def annotate(src,all_scopes,maps):
    points,receipt=source_chart(src)
    ref_xy=np.column_stack(WGS_UTM.transform(*points.T))
    packed={}
    for k,cells in all_scopes.items():
        # Recover valid stations in the wet grid or near cell centers without labeling alarms.
        center=np.asarray(cells)*250+125
        proj=np.column_stack(TO_UTM.transform(*center.T))
        nearest=cdist(ref_xy,proj).min(1)
        entry={str(q):int((nearest<=q).sum()) for q in TOLERANCES}
        inside_set=set(map(tuple,cells))
        native=np.column_stack(TO_UTM.transform(*ref_xy.T,direction="INVERSE"))
        inside=int(sum(tuple(x) in inside_set for x in np.floor(native/250).astype(int)))
        joined={}
        for arm in ("os","range_gate"):
            joined[arm]=[dict((str(radius),associate(np.asarray([z[5:7] for z in armmap[k][arm]]).reshape(-1,2),
                               ref_xy[nearest<=radius],radius)) for radius in TOLERANCES) for armmap in maps]
        packed[k]=dict(chart_sites_in_wet_cell=inside, chart_sites_near_fixed_water_cells=entry,
                       alarms_near_chart_fixed_sites=joined)
    return dict(source=receipt, results=packed, positive_ship_reference_count=None,
                formal_metrics=None, identity_attribution=False)


def run(output=HERE):
    previous, s = open_sources()
    all_scopes, params, lock=geometry(previous,s)
    gate=runpy.run_path(str(GATE))
    nor=runpy.run_path(str(gate["OLD"]))
    calcs=[bounds(all_scopes["range_phase"],params,s,clock,gate,nor) for clock in params["times"]]
    proof=save(output,"lock.json",lock | {"protocol_sha256":digest((HERE/"PROTOCOL_ZH.md").read_bytes()),
                "detection_source_sha256":digest(GATE.read_bytes()),
                "os_source_sha256":digest(gate["OLD"].read_bytes()), "before_echo_or_reference":True,
                "native_window_table_sha256":[gate["fingerprint"](sorted(p.items())) for p in calcs]})
    print("Pre-wave lock",proof,{k:len(x) for k,x in all_scopes.items()},flush=True)
    iq,col,receipts=fetch(s["echo"])
    assert col==params["first_range_column"] and list(iq.shape)==lock["expected_wave_shape"]
    h=params["header"]
    t=np.arange(params["chirp_samples"])/params["fs"]
    kernel=np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(len(t))
    rc,rd,numeric=s["API"]["SWANSEA"]["compress"](iq,kernel)
    assert rc.shape==rd.shape==(64,params["count"])
    maps=[]; stats=[]; support=[]
    for positions in calcs:
        a,b,c=one_clock(all_scopes,positions,np.abs(rd)**2,gate,nor)
        maps.append(a); stats.append(b); support.append(c)
    overlap={k:{arm:{str(t):associate(*[np.asarray([q[5:7] for q in x[k][arm]]).reshape(-1,2) for x in maps],t)
                     for t in (240,500)} for arm in ("os","range_gate")} for k in all_scopes}
    blind=save(output,"blind.json",dict(lock_sha256=proof, estimates=stats, full_range_trials=support,
          cross_tx_clock_matching=overlap, numeric_checks=numeric, wave_source=receipts,
          raw_alert_digest_by_domain_and_clock=[{k:gate["fingerprint"](v) for k,v in a.items()} for a in maps],
          candidate_positions_saved=False, before_chart_reference=True, formal_metrics=None))
    print("Blind arm counts",stats,flush=True)
    reference=annotate(s["SOURCE"],all_scopes,maps)
    save(output,"references.json",reference | {"blind_sha256":blind})
    print("Reference matches",reference["results"],flush=True)


if __name__=="__main__":
    run()
