"""Read disjoint 64-pulse pieces spanning 41-row public Sentinel-1B chunks."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import md5, sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import runpy
import sys
from types import FunctionType
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
from scipy.signal import fftconvolve
from shapely.geometry import shape
import shapely
from zstandard import ZstdDecompressor


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OLD = BASE/"finland_eb0c_fixed_positive_blind"/"study.py"
CAP = 36 << 20
N = 64
MODEL = 1409
EPSG_BACK = Transformer.from_crs(32635,6933,always_xy=True)


def receipt(name, body, fi):
    file = HERE/name
    raw = (json.dumps(body, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    if file.exists() and file.read_bytes()!=raw:
        raise ValueError(f"Replay diverges from {file}")
    if not file.exists():
        file.write_bytes(raw)
    return fi["digest"](raw)


def inputs(data, fi, src, geo, orbital):
    root=data/"finnish_independent_sea"/"private"
    folder=root/"official_xml"/fi["GRD"]
    manifest, mp = fi["local_xml"](folder,"manifest.safe",src)
    xml, xp = fi["local_xml"](folder,"annotation_vv.xml",src)
    lineage={x.get("role"):x.get("name").rsplit("/",1)[-1] for x in manifest.findall(".//resource")}
    if lineage["Level-0 Product"]!=fi["RAW"] or lineage["AUX_CAL"]!=fi["CAL"]+".SAFE":
        raise ValueError("Public production manifest no longer agrees")
    ins_path=root/(lineage["AUX_INS"].removesuffix(".SAFE")+"_instrument.xml")
    ins=src.xml_bytes(ins_path.read_bytes())
    archive, cp=src.read(fi["CAL_URL"],625139)
    if len(archive)!=625139 or md5(archive).hexdigest()!=fi["CAL_MD5"]:
        raise ValueError("Wrong public calibration file")
    with ZipFile(BytesIO(archive)) as z:
        filename=fi["CAL"]+".SAFE/data/s1b-aux-cal.xml"
        if z.getinfo(filename).file_size > 7_000_000:
            raise ValueError("Calibration XML exceeds expected bound")
        cal=src.xml_bytes(z.read(filename))
    ins_swath,=[x for x in ins.iter("swathParams") if x.findtext("swath")=="IW1"]
    amp,=[x for x in cal.iter("calibrationParams") if x.findtext("swath")=="IW1" and x.findtext("polarisation")=="VV"]
    pol,=[x for x in ins.iter("internalCalibrationParams") if x.findtext("swath")=="IW1" and x.findtext("polarisation")=="VV"]
    down,=[x.find("downlinkValues") for x in xml.iter("downlinkInformation") if x.findtext("swath")=="IW1"]
    replica,=[x.find("referenceReplica") for x in xml.iter("replicaInformation") if x.findtext("swath")=="IW1"]
    fs=float(down.findtext("rangeDecimation/samplingFrequencyAfterDecimation"))
    if abs(fs-4*37.53472224e6*3/7)>.01 or replica.findtext("chirpSource")!="Nominal":
        raise ValueError("IW1 production sampling or chirp differs")
    geo.FS=fs
    az=amp.find("azimuthAntennaPattern")
    gain=np.fromstring(az.findtext("values"),sep=" ")
    step=float(az.findtext("azimuthAngleIncrement"))
    orb=root/fi["ORB"]
    prod=dict(orbit=orbital(orb),suppression=float(ins.findtext(".//deltaTSuppr")),
        replica=float(replica.findtext("timeDelay")),bias=float(pol.findtext("swstBias")),fs=fs,
        rank=int(down.findtext("rank")),pri=float(down.findtext("pri")),
        carrier=float(xml.findtext(".//radarFrequency")),sweep=float(ins_swath.findtext("radarParams/azimuthSteeringRate")),
        cal_angle=(np.arange(gain.size)-gain.size//2)*step,cal_gain=gain)
    return prod,dict(manifest=mp,annotation=xp,auxiliary_cal=cp,auxiliary_cal_md5=fi["CAL_MD5"],
        auxiliary_ins_sha256=fi["file_hash"](ins_path),orbit_sha256=fi["file_hash"](orb),
        data_lineage=fi["RAW"],effective_steering_deg_s=prod["sweep"],carrier_hz=prod["carrier"],sampling_hz=fs)


def headers(fi,src,prod):
    remote=fi["REMOTE"]
    base=remote+"/burst_0/"
    raw, a=src.read(base+"echo/zarr.json",4200)
    m=json.loads(raw)
    sy,sx=m["chunk_grid"]["configuration"]["chunk_shape"]
    rows,cols=m["shape"]
    if (rows,cols,sy,sx,m["data_type"],m["zarr_format"])!=(656,23726,41,2966,"complex64",3) or (
            [q["name"] for q in m["codecs"]]!=["bytes","zstd"] or m["codecs"][0]["configuration"]["endian"]!="little"):
        raise ValueError("Wrong shape or format for partial native array")
    body,b=src.read(base+"zarr.json?finland_partial_prefix=1550000",1550000,prefix=1550000)
    packets=src.packets(body,rows)
    q=packets[0]
    terms=("swath_number","range_decimation","rank","swst","pri","tx_pulse_start_freq",
           "tx_ramp_rate","tx_pulse_length","samples_per_line")
    if (q["swath_number"],q["range_decimation"],q["samples_per_line"],q["rank"],q["pri"]) != (
            10,8,cols,prod["rank"],prod["pri"]):
        raise ValueError("Production and expected raw packet mode differ")

    def utc(p):
        return p["coarse_time"]-src.GPS_AT_EPOCH+p["fine_time"]

    if any(any(p[k]!=q[k] for k in terms) or p["pri_count"]!=q["pri_count"]+i or not p["sync_marker_valid"]
           or p["error_flag"] or p["signal_type_name"]!="echo" for i,p in enumerate(packets)):
        raise ValueError("Noncontinuous packet IDs or raw carrier mode")
    t=np.array([utc(p) for p in packets])
    stops=np.arange(0,rows,2*sy)
    starts=(stops+(2*sy-N)//2).tolist()
    for s in starts:
        if s//sy+1!=(s+N-1)//sy or np.any(abs(np.diff(t[s:s+N])-q["pri"])>1/65536):
            raise ValueError("Window not composed of exactly two consecutive 41-row physical objects")
    successor=[]
    provenance=[a,b]
    for g in (3,6):
        target=remote+f"/burst_{g}/"
        h,hp=src.read(target+"zarr.json?finland_successor_prefix=8192",8192,prefix=8192)
        grid,gp=src.read(target+"echo/zarr.json",4200)
        first,=src.packets(h,1)
        if json.loads(grid)["shape"]!=[MODEL,cols] or any(first[k]!=q[k] for k in terms):
            raise ValueError("Successor group failed complete same-swath registration")
        successor.append(utc(first))
        provenance.extend((hp,gp))
    expected_full_start=2*successor[0]-successor[1]
    truncated_full_start=t[0]-(MODEL-rows)*q["pri"]
    residual=abs(expected_full_start-truncated_full_start)
    if residual>1e-4:
        raise ValueError("Partial source nominal center does not bind to original full groups")
    chirp=round(q["tx_pulse_length"]*prod["fs"])
    return dict(t=t,q=q,base=base,cols=cols,rows=rows,starts=starts,block_shape=(sy,sx),
                fs=prod["fs"],native_bins=cols-chirp+1,chirp=chirp,
                full_center=truncated_full_start+(MODEL-1)/2*q["pri"]), dict(
        receipts=provenance,array_shape=[rows,cols],chunk_shape=[sy,sx],starts=starts,
        packet_mode=q["swath_number"],modeled_full_rows=MODEL,physical_rows=rows,
        maximum_consecutive_pri_error_s=float(max(abs(np.diff(t[s:s+N])-q["pri"]).max() for s in starts)),
        missing_prefix_clock_residual_s=float(residual),actual_start_end_utc=[src.iso(t[0]),src.iso(t[-1])])


def plan(data,fi,src,geo,prod,native,nor,gate,transfer):
    import screen
    data_cache=data/fi["FIN"].name
    broad_cache=data/"independent_pass_inventory"/"catalog_cache"
    shape_feature,=[f for f in fi["read"](data_cache/"matched.geojson")["features"] if f["properties"]["index"]==0]
    prop=shape_feature["properties"]
    if (prop["swath"],prop["pulses"])!=("IW1",656) or prop["footprint_iou"]<.99 or (
            abs(src.sec(prop["first_measured_utc"])-native["t"][0])>1e-6):
        raise ValueError("Matched public burst footprint and measured first pulse differ")
    sea=screen.masks(data_cache,data)["FIN"]
    bounds=shape(shape_feature["geometry"]).intersection(sea)
    inset,c=geo.load_ocean(broad_cache/"ocean.json",bounds.bounds)
    with patch.object(geo,"COAST_GUARD_M",0):
        water,_=geo.load_ocean(broad_cache/"ocean.json",bounds.bounds)
    cells=geo.grid(bounds,water,fi["GRID"])
    internal={tuple(v) for v in geo.grid(bounds,inset,fi["GRID"])}
    inside=np.array([tuple(v) in internal for v in cells])
    q=native["q"]
    r=native["native_bins"]
    guard=gate["GUARD"]
    distance_index=geo.C/(2*geo.FS)
    origin=geo.C/2*(q["rank"]*q["pri"]+q["swst"]+prod["suppression"]-prod["replica"]-prod["bias"])
    l,h=geo.crossings(prod["cal_angle"],prod["cal_gain"],6)
    corner=fi["GRID"]*cells[:,None,:]+np.array([[0,0],[0,250],[250,0],[250,250]])
    points=geo.xyz(*geo.inverse(corner[:,:,0],corner[:,:,1]))
    prereg={}
    for w in native["starts"]:
        tt=native["t"][w:w+N]
        tx=tt-q["rank"]*q["pri"]
        alt=tx-q["swst"]
        st=prod["sweep"]*(tt-native["full_center"])
        vel=2*prod["carrier"]/geo.C
        delta=tx-tx.mean()
        center_ranges=np.linalg.norm(points-prod["orbit"](tx.mean()),axis=2)
        cheap=np.flatnonzero((center_ranges.min(1)>origin-1200)&(center_ranges.max(1)<origin+(r-1)*distance_index+1200))
        for ix in np.array_split(cheap,max(1,1+len(cheap)//385)):
            if not len(ix):
                continue
            rho, beam=geo.two_way(prod["orbit"],points[ix],tx)
            oth, obeam=geo.two_way(prod["orbit"],points[ix],alt)
            freq=-vel*(rho@delta)/(delta@delta)
            index=(rho-origin)/distance_index
            rlow=np.floor(index.min(axis=(1,2))).astype(int)-1
            rhigh=np.ceil(index.max(axis=(1,2))).astype(int)+1
            flow=np.floor(((freq.min(1)-vel*nor["LOS_SPEED"])*q["pri"]+.5)*N).astype(int)-1
            fhigh=np.ceil(((freq.max(1)+vel*nor["LOS_SPEED"])*q["pri"]+.5)*N).astype(int)+1
            a=(oth-origin)/distance_index
            good=(rlow>=guard)&(rhigh+guard<r)&(a.min(axis=(1,2))>guard)&(a.max(axis=(1,2))<r-1-guard)&(fhigh-flow+1<N)
            relative=beam-st
            other=obeam-st
            strict=(inside[ix]&(np.minimum(relative.min(axis=(1,2)),other.min(axis=(1,2)))>=l+.05)
                     &(np.maximum(relative.max(axis=(1,2)),other.max(axis=(1,2)))<=h-.05))
            for row in np.flatnonzero(good):
                k=int(ix[row])
                quality=float(abs(relative[row,:,31].mean()))
                state=(not bool(strict[row]),quality,w)
                if k not in prereg or state<prereg[k][0]:
                    prereg[k]=(state,(int(rlow[row]),int(rhigh[row]),int(flow[row]),int(fhigh[row])))
    wave_path=native["base"].split("/resolve/",1)[1]+"echo/c"
    listing, cat=src.read("https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/"+wave_path,
                           100000,params={"recursive":"true","limit":300})
    sizes={tuple(map(int,item["path"][len(wave_path)+1:].split("/"))):int(item["size"])
           for item in json.loads(listing) if item["type"]=="file" and item["path"].startswith(wave_path+"/")}
    if set(sizes)!=set(product(range(16),range(8))) or min(sizes.values())<=0:
        raise ValueError("Expected a complete public 16-by-8 object catalogue")
    selected={}
    strict_grid={}
    all_grid={}
    sy,sx=native["block_shape"]
    for start in native["starts"]:
        indices=sorted(key for key, v in prereg.items() if v[0][2]==start)
        if not indices:
            continue
        record=sorted([(tuple(int(v) for v in cells[k]), prereg[k]) for k in indices])
        limits=np.array([p[1][1] for p in record])
        grid=[p[0] for p in record]
        centres=np.asarray(grid)*250+125
        ok=np.array([not p[1][0][0] for p in record])
        for cell, ((relaxed,quality,_),_) in record:
            all_grid[cell]=(quality,start)
            if not relaxed:
                strict_grid[cell]=(quality,start)
        left=int(limits[:,0].min())-guard
        right=int(limits[:,1].max())+guard+native["chirp"]-1
        rows=(start//sy,(start+N-1)//sy)
        columns=tuple(range(left//sx,right//sx+1))
        if right>=native["cols"] or len(set(rows))!=2:
            raise ValueError("Can not fetch a complete two-block support")
        objects=list(product(rows,columns))
        selected[start]=dict(grid=grid,centres=centres,limits=limits,strict=ok,objects=objects,
                             rows=rows,columns=columns,origin=origin)
    flat=[k for item in selected.values() for k in item["objects"]]
    if len(set(flat))!=len(flat):
        raise ValueError("Overlapping row object selection violates independent budget")
    scanned=sum(sizes[k] for k in flat)
    summary=dict(official_geom_sha256=fi["stable"](shape_feature),cartographic_source=c,catalogue=cat,
        geo_strict_cells=len(strict_grid),geo_measured_cells=len(all_grid),nominal_wet_cells=len(cells),
        nominal_wet_inset_cells=len(internal),planned_echo_bytes=scanned,planned_objects=len(flat),window_count=len(selected),
        geo_strict_sha256=fi["stable"](sorted((x,y,w) for (x,y),(_,w) in strict_grid.items())),
        geo_measured_sha256=fi["stable"](sorted((x,y,w) for (x,y),(_,w) in all_grid.items())),
        budget_plan_sha256=fi["stable"]([(s,p["limits"].tolist(),[(y,x,sizes[y,x]) for y,x in p["objects"]])
                                                     for s,p in sorted(selected.items())]),
        objects_per_window={s:len(v["objects"]) for s,v in selected.items()})
    return selected,sizes,all_grid,strict_grid,summary


def waveform(fi,src,geo,prod,native,plans,sizes,transfer,nor,gate):
    def piece(key):
        i,j=key
        body,meta=src.read(native["base"]+f"echo/c/{i}/{j}",sizes[key],class_="echo")
        if len(body)!=sizes[key] or meta["sha256"]!=fi["digest"](body):
            raise ValueError("Changed public compressed object")
        clear=ZstdDecompressor().decompress(body,max_output_size=sy*sx*8)
        a=np.frombuffer(clear,dtype="<c8").reshape(sy,sx)
        return a[:,:min(sx,native["cols"]-j*sx)], (i,j,len(body),meta["sha256"])

    sy,sx=native["block_shape"]
    q=native["q"]
    tau=np.arange(native["chirp"])/prod["fs"]
    chirp=np.exp(2j*np.pi*(q["tx_pulse_start_freq"]*tau+.5*q["tx_ramp_rate"]*tau*tau))/np.sqrt(len(tau))
    base_scan=transfer["scan"]
    scan=FunctionType(base_scan.__code__,base_scan.__globals__ | {"TO_LOCAL":fi["GRID_LOCAL"]})
    arms={g:{"original":[],"fixed_range_gate":[]} for g in ("strict","measured")}
    reports={}
    wave_receipts=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for s, p in plans.items():
            pieces=list(pool.map(piece,p["objects"]))
            rows={k:np.hstack([x for x,pf in pieces if pf[0]==k]) for k in p["rows"]}
            first=s % sy
            raw=np.vstack([rows[k] for k in p["rows"]])[first:first+64].astype(np.complex128)
            if raw.shape[0]!=64 or not np.isfinite(raw).all() or not np.any(raw.real) or not np.any(raw.imag):
                raise ValueError("Cross-block assembly did not preserve all complex measurements")
            fast=p["columns"][0]*sx
            rc=fftconvolve(raw,chirp[None,::-1].conj(),axes=1,mode="valid")
            strength=max(np.max(abs(rc)),1e-18)
            middle=rc.shape[1]//2
            ints=[(r,j) for r in (0,sy-first-1,sy-first,63) for j in (0,middle,rc.shape[1]-1)]
            direct=max(abs(np.vdot(chirp,raw[r,j:j+len(chirp)])-rc[r,j])/strength for r,j in ints)
            hanning=rc * np.hanning(N)[:,None]
            f=np.fft.fft(hanning,axis=0,norm="ortho")
            power=np.abs(f)**2
            energy=abs(float(np.sum(np.abs(hanning)**2))-float(power.sum()))/float(power.sum())
            if direct>1e-10 or energy>1e-12:
                raise ValueError("Independent direct operator checks failed after cross-block stitching")
            native_rc=np.zeros((N,native["native_bins"]),dtype=np.complex64)
            stop=fast+rc.shape[1]
            native_rc[:,fast:stop]=rc
            audit={}
            def score(power,bounds):
                if not np.array_equal(bounds,p["limits"]):
                    raise ValueError("Fixed native opportunity rectangles changed")
                if bounds[:,0].min()-gate["GUARD"]<fast or bounds[:,1].max()+gate["GUARD"]>=stop:
                    raise ValueError("A guard sample would need unmeasured ranges")
                full,peaks,ops=nor["search_frame"](power,bounds)
                crop,p2,o2=nor["search_frame"](power[:,fast:stop],bounds-np.array([fast,fast,0,0]))
                if not np.array_equal(full[:,fast:stop],crop) or (p2,o2)!=(peaks,ops):
                    raise ValueError("Native score depends on a compact boundary")
                audit["gate_power"]=power
                return full,peaks,ops
            clk=dict(tx_time=native["t"][s:s+N]-q["rank"]*q["pri"],nominal_r0=p["origin"],prf=1/q["pri"],
                     processing=dict(max_direct_range_error=float(direct),parseval_error=energy))
            found,used,report=scan(0,p["centres"],geo,prod,clk,native_rc,nor | {"search_frame":score})
            if len(used)!=len(p["grid"]):
                raise ValueError("Grid detector did not cover all declared cells")
            strict={x for x,ok in zip(p["grid"],p["strict"],strict=True) if ok}
            counts={g:{"original":0,"fixed_range_gate":0} for g in arms}
            for value,g,_,f,r,e,n in found:
                point=EPSG_BACK.transform(e,n)
                key=tuple(np.floor(np.asarray(point)/250).astype(int))
                if key not in p["grid"]:
                    raise ValueError("Alarm cell back projection does not round-trip")
                v=(value,g,s,f,r,e,n)
                passes=gate["agrees_with_controls"](audit["gate_power"],f,r)
                for scope in ("measured","strict") if key in strict else ("measured",):
                    arms[scope]["original"].append(v)
                    counts[scope]["original"]+=1
                    if passes:
                        arms[scope]["fixed_range_gate"].append(v)
                        counts[scope]["fixed_range_gate"]+=1
            wave_receipts.extend(row for _,row in pieces)
            reports[s]=dict(report,read_objects=len(pieces),row_break_inside_window=sy-first,actual_echo_bytes=sum(v[1][2] for v in pieces),
                           score_exact_compact_and_native=True,pre_dedup=counts)
            print("Measured",s,len(used),len(pieces),counts,flush=True)
    outputs,tallies={},{}
    for scope, methods in arms.items():
        outputs[scope]={}
        tallies[scope]={}
        for name,w in methods.items():
            outputs[scope][name],tallies[scope][name]=nor["dedup"](w)
            tallies[scope][name]["alarm_sha256"]=transfer["array_digest"](outputs[scope][name])
    return outputs,dict(echo_bytes=sum(x[2] for x in wave_receipts),echo_objects=len(wave_receipts),
        ordered_echo_sha256=fi["stable"](wave_receipts),by_window=reports,arms=tallies)


def run(data, only_plan):
    fi=runpy.run_path(str(OLD))
    sys.path.insert(0,str(fi["FIN"]))
    static=runpy.run_path(str(fi["FIN"]/"partial_static_rd.py"))
    april=runpy.run_path(str(fi["APRIL"]))
    _,_,_,_,_,gate,transfer,nor,dan=april["modules"]()
    src,geo=dan["src"],dan["geo"]
    src.EPOCH=fi["EPOCH"]
    src.GPS_AT_EPOCH=(src.EPOCH-datetime(1980,1,6,tzinfo=timezone.utc)).total_seconds()+18
    original=src.read
    with patch.object(src,"read",lambda *a,**k:april["retry"](original,*a,**k)):
        prod,ps=inputs(data,fi,src,geo,static["orbital"])
        native,ns=headers(fi,src,prod)
        plans,sizes,broad,strict,summary=plan(data,fi,src,geo,prod,native,nor,gate,transfer)
        result=summary | dict(source_sha256=fi["file_hash"](Path(__file__)),protocol_sha256=fi["file_hash"](HERE/"PROTOCOL_ZH.md"),
           exact_existing_detector_sha256=fi["file_hash"](nor["HERE"]/"detect.py"),
           existing_fixed_range_gate_sha256=fi["file_hash"](gate["HERE"]/"study.py"),
           sources=ps,packet_clock=ns,cap_bytes=CAP, no_wave_or_ship_positions_used_before_lock=True)
        lock=receipt("prelock.json",result,fi)
        print("Locked",summary["geo_measured_cells"],summary["geo_strict_cells"],summary["planned_echo_bytes"],lock,flush=True)
        if only_plan or not 0<summary["planned_echo_bytes"]<=CAP:
            return
        calls, measured=waveform(fi,src,geo,prod,native,plans,sizes,transfer,nor,gate)
    if measured["echo_bytes"]!=summary["planned_echo_bytes"] or measured["echo_objects"]!=summary["planned_objects"]:
        raise ValueError("Echo byte totals differ from detector reservation")
    blind=receipt("blind.json",measured | dict(plan_sha256=lock,AIS_loaded=False,individual_alerts_saved=False),fi)
    print("Blind locked",blind,{scope:{arm:v["final_blind_alerts"] for arm,v in methods.items()}
                                      for scope,methods in measured["arms"].items()},flush=True)
    scored={scope:fi["assess"]({0:(native,grid)},data,src,geo,calls[scope])
            for scope,grid in (("strict",strict),("measured",broad))}
    done=receipt("ais.json",dict(blind_sha256=blind,scopes=scored),fi)
    print("AIS",done,{scope:v["cohorts"]["receiver_30"] for scope,v in scored.items()},flush=True)


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("data_root",type=Path)
    cli.add_argument("--plan-only",action="store_true")
    args=cli.parse_args()
    run(args.data_root,args.plan_only)
