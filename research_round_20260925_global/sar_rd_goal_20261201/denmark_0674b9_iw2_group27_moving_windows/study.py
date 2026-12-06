"""Choose true group-27 pulse windows from geometry and check distinct moving public AIS references."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from pyproj import Geod
from scipy.signal import fftconvolve
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
import zstandard

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ADMIT=BASE/"denmark_other_iw2_admission"
ORIG=BASE/"denmark_0674b9_sparse_motion_local_transfer"
AXIS=BASE/"denmark_0674b9_fixed_axis_frequency"
DEN=BASE/"denmark_0674b9_hydrographic_echo_replay"
G=27
SIZE=250


def sha(b):
    return sha256(b).hexdigest()


def j(path):
    return json.loads(path.read_bytes())


def put(name,v):
    f=HERE/name
    b=(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if f.exists() and f.read_bytes()!=b:
        raise ValueError("Immutable output differs")
    if not f.exists():
        f.write_bytes(b)
    return sha(b)


def header(dan,parent):
    src=dan["src"]
    base=dan["BASE"].replace("/burst_33/","/burst_27/")
    old=parent["measurement_metadata"][str(G)]
    b,arr=src.read(base+"echo/zarr.json",4200)
    raw,hdr=src.read(base+"zarr.json?full_window_prefix=3300000",3_300_000,prefix=3_300_000)
    a=json.loads(b)
    rows,cols=a["shape"]
    sy,sx=a["chunk_grid"]["configuration"]["chunk_shape"]
    if (rows,cols,sy,sx)!=(1548,24072,97,1505) or arr["sha256"]!=old["public_metadata"][0]["sha256"] or (
            sha(raw[:1_550_000])!=old["public_metadata"][1]["sha256"]):
        raise ValueError("Public full header exposed different published identity")
    fields=src.packets(raw,rows)
    q=fields[0]
    for i,k in enumerate(fields):
        names=("rank","pri","swst","range_decimation","samples_per_line","swath_number","tx_pulse_length",
               "tx_pulse_start_freq","tx_ramp_rate")
        if not k["sync_marker_valid"] or k["error_flag"] or k["signal_type_name"]!="echo" or (
                k["pri_count"]!=q["pri_count"]+i or any(k[x]!=q[x] for x in names)):
            raise ValueError("Published full burst packet timing / mode not uniform")
    t=np.array([k["coarse_time"]-src.GPS_AT_EPOCH+k["fine_time"] for k in fields])
    if max(abs(np.diff(t)-q["pri"]))>1/65536 or (
            [src.iso(t[i]) for i in (695,758)]!=old["first_last_window_utc"]):
        raise ValueError("Exact previous centre receive UTC not reproduced")
    geo=dan["geo"]
    fs=4*37.53472224e6*4/11
    n=round(q["tx_pulse_length"]*fs)
    dr=geo.C/(2*fs)
    bins=cols-n+1
    return dict(t=t,q=q,base=base,bytes=[arr,hdr],fs=fs,chirp=n,cols=cols,rows=rows,
                dr=dr,native_bins=bins,starts=[k*sy+16 for k in range(16)],block_shape=(sy,sx))


def footprint(dan,concept):
    src=dan["src"]
    b,r=src.read(src.CMR,42000,params={"concept_id":concept,"page_size":1})
    item,=json.loads(b)["feed"]["entry"]
    if item["id"]!=concept or "_IW2_" not in item["title"] or "_VH_" not in item["title"] or (
            not any("_053265_0674B9_" in x["href"] for x in item["links"])):
        raise ValueError("Group, public product or swath binding differs")
    polygons=[Polygon(np.fromstring(s,sep=" ").reshape(-1,2)[:,::-1]) for v in item["polygons"] for s in v]
    return unary_union(polygons),src.sec(item["time_start"]),r


def windows(geo,prod,native,cells):
    t=native["t"]
    q=native["q"]
    dr=native["dr"]
    rank=q["rank"]*q["pri"]
    delay=prod["suppression"]-prod["replica"]-prod["bias"]
    origin=geo.C/2*(rank+q["swst"]+delay)
    centre=t[0]+(len(t)-1)*q["pri"]/2
    points=geo.xyz(*geo.inverse(cells[:,0,None]*SIZE+np.array([0,0,SIZE,SIZE]),
                                cells[:,1,None]*SIZE+np.array([0,SIZE,0,SIZE])))
    low,high=geo.crossings(prod["cal_angle"],prod["cal_gain"],6)
    best={}
    by_windows={}
    for s in native["starts"]:
        whole=t[s:s+64]
        w=dict(time=whole,tx_time=whole-rank,alternate_tx_time=whole-rank-q["swst"],nominal_r0=origin,
               r0=geo.C/2*(rank+q["swst"]),range_axis=(dr,(native["native_bins"]-2)*dr),center_timing=centre)
        middle=whole[31]
        cmd=prod["sweep"]*(middle-centre)
        _,a=geo.two_way(prod["orbit"],points,np.array([middle-rank]))
        tighter=(a[:, :,0]-cmd)
        shared=(tighter.min(1)>=low+.05)&(tighter.max(1)<=high-.05)
        chosen=np.flatnonzero(shared)
        eligible,_=geo.support(cells[chosen].reshape(-1,2),SIZE,w,prod,{3:geo.crossings(prod["cal_angle"],prod["cal_gain"],3),6:(low,high)})
        passed=eligible["beam6_all_offsets"]
        by_windows[s]=len(passed)
        for i in chosen:
            cell=tuple(int(v) for v in cells[i])
            if cell not in passed:
                continue
            error=float(abs(tighter[i].mean()))
            if cell not in best or (error,s)<best[cell]:
                best[cell]=error,s
    if by_windows[695]!=161:
        raise ValueError("Old published central-window 250m 10.0625 km² did not reproduce identically")
    return best,by_windows,origin


def ais_admissible(prior,transfer,archive,geometry,t,epoch):
    chart=unary_union([box(x*SIZE,y*SIZE,(x+1)*SIZE,(y+1)*SIZE) for x,y in geometry])
    ids,audit,loc=prior["local_ais"](archive,{G:(t[0]+epoch,t[-1]+epoch)},{G:chart},transfer)
    wgs=transfer["WGS_GRID"]
    coord=lambda p:tuple(np.floor(np.asarray(wgs.transform(*p))/SIZE).astype(int))
    result=[]
    classes=dict(full_AIS_keys_in_supplied_box=len(ids),has_relevant_250m_cell=0,old_central_window=0,
                 in_conditional_exact_same_cell=0,moving_over_one_kn=0,bracket_or_velocity_unavailable=0)
    for key,track in ids.items():
        options=[]
        for start in sorted({s for _,s in geometry.values()}):
            start_abs,stop_abs=t[start]+epoch,t[start+63]+epoch
            mid=(start_abs+stop_abs)/2
            p,_=loc(track,mid,30.)
            if p is None:
                continue
            c=coord(p)
            if c not in geometry or geometry[c][1]!=start:
                continue
            options.append((geometry[c][0],start,mid,c))
        if not options:
            continue
        classes["has_relevant_250m_cell"]+=1
        _,start,mid,c=min(options)
        bound=prior["brackets"](track,mid)
        a,b=[loc(track,t[s]+epoch,30.)[0] for s in (start,start+63)]
        if bound is None or a is None or b is None or coord(a)!=c or coord(b)!=c:
            classes["bracket_or_velocity_unavailable"]+=1
            continue
        classes["in_conditional_exact_same_cell"]+=1
        classes["old_central_window"]+=int(start==695)
        x,y,lo,hi=bound
        speed=Geod(ellps="WGS84").inv(*lo,*hi)[2]/(y-x)
        if speed <.51444444:
            continue
        classes["moving_over_one_kn"]+=1
        result.append((key,start,mid,bound,speed))
    return result,classes,audit


def waves_plan(prior,base,geo,prod,native,chosen,origin,epoch):
    p=native["q"]
    rows,cols=native["block_shape"]
    runs=[]
    selected=set()
    for key,s,mid,bounds,speed in chosen:
        emit=native["t"][s:s+64]-p["rank"]*p["pri"]
        q=prior["paths"](base,geo,prod,{"tx_time":emit},bounds,mid,epoch)["moving"][0]
        coord=(q-origin)/native["dr"]
        a=int(np.floor(coord.min()))-115
        b=int(np.floor(coord.max()))+117+native["chirp"]-1
        if not 0<=a<b<=native["cols"]:
            continue
        x=tuple(range(a//cols,(b-1)//cols+1))
        runs.append((key,s,q,x,speed))
        selected.update((s//rows,i) for i in x)
    return runs,tuple(sorted(selected))


def rms_wave(dan,ax,den,prod,native,origin,runs,objects):
    src=dan["src"]
    geo=dan["geo"]
    size,span=native["block_shape"]
    decoded={}
    receipts=[]
    for r,c in objects:
        b,z=src.read(native["base"]+f"echo/c/{r}/{c}",420000,class_="echo")
        clear=zstandard.ZstdDecompressor().decompress(b,max_output_size=size*span*8)
        shape=np.frombuffer(clear,dtype="<c8").reshape(size,span)
        width=min(span,native["cols"]-span*c)
        if not np.all(np.isfinite(shape)) or not np.any(shape):
            raise ValueError("Fresh anonymous IQ invalid")
        decoded[r,c]=shape[:,:width]
        receipts.append(dict(bytes=z["bytes"],sha256=z["sha256"],http=z["http"]))
    q=native["q"]
    t=np.arange(native["chirp"])/native["fs"]
    chirp=np.exp(2j*np.pi*(q["tx_pulse_start_freq"]*t+q["tx_ramp_rate"]*t*t/2))/np.sqrt(len(t))
    observations=[]
    for _,s,path,k,_ in runs:
        y=s//size
        first=s-y*size
        iq=np.hstack([decoded[y,i][first:first+64] for i in k]).astype(np.complex128)
        rc=fftconvolve(iq,chirp[None,::-1].conj(),axes=1,mode="valid")
        if not np.allclose(rc[4,12],np.vdot(chirp,iq[4,12:12+len(chirp)]),rtol=1e-9,atol=1e-8):
            raise ValueError("Exact matched filter consistency failed")
        new_r0=origin+span*k[0]*native["dr"]
        samples=ax["demodulate"](rc,path,path,new_r0,prod["carrier"],native["dr"],geo.C)
        observations.append(den["comparisons"](ax,ax["os_plane"](samples)))
    out={}
    for k in den["SHAPES"]:
        v=[r[k] for r in observations]
        out[k]=dict(valid=len(v),joint_pass=sum(r["joint_pass"] for r in v),
                    contrast_dB_min_median_max=np.quantile([r["central_db"] for r in v],[0,.5,1]).tolist())
    return out,receipts


def run(archive,ocean_path):
    m=runpy.run_path(str(ORIG/"study.py"))
    transfer=runpy.run_path(str(m["TRANSFER"]/"transfer.py"))
    nor=runpy.run_path(str(m["BLIND"]/"detect.py"))
    dan=runpy.run_path(str(m["MEASURE"]/"measure_iw2.py"))
    ax=runpy.run_path(str(AXIS/"study.py"))
    den=runpy.run_path(str(DEN/"study.py"))
    src,geo=dan["src"],dan["geo"]
    prior=j(ADMIT/"admission.json")
    r=src.read
    with patch.object(src,"read",lambda *a,**k:nor["retry"](r,*a,**k)), ThreadPoolExecutor(max_workers=3) as pool:
        pp=pool.submit(dan["production"])
        nn=pool.submit(header,dan,prior)
        ff=pool.submit(footprint,dan,prior["exact_cmr"][str(G)])
        prod=pp.result()
        native=nn.result()
        footprint_poly,start,rf=ff.result()
    if abs(native["t"][0]-start)>.002:
        raise ValueError("Exact original group sensing time does not agree with ASF")
    ocean,ro=geo.load_ocean(ocean_path,footprint_poly.bounds)
    cells=geo.grid(footprint_poly,ocean,SIZE)
    geom,by_window,origin=windows(geo,prod,native,cells)
    geometry=put("geometry_prelock.json",dict(protocol=sha((HERE/"PROTOCOL.md").read_bytes()),
        executable=sha(Path(__file__).read_bytes()),no_wave_or_reference_loaded=True,group=G,
        original_geometry_sha256=sha((ADMIT/"admission.json").read_bytes()),conditional_geo_water_cells=len(geom),
        original_central_cells=by_window[695],actual_window_cells=by_window,
        fixed_cell_to_native_window_sha256=sha(json.dumps(sorted([(x,y,s) for (x,y),(_,s) in geom.items()])).encode())))
    print("Group27 admitted geometry fixed before AIS.",len(geom),"cells",flush=True)
    epoch=src.EPOCH.timestamp()
    refs,classes,ais=ais_admissible(m,transfer,archive,geom,native["t"],epoch)
    base=runpy.run_path(str(m["OLDER"]/"measure.py"))
    plan,objects=waves_plan(m,base,geo,prod,native,refs,origin,epoch)
    def anonymous_objects(data):
        return sha(json.dumps(data).encode())
    lock=put("scientific_prelock.json",dict(geometry_sha256=geometry,AIS_aggregate=classes,qualified_raw_objects=len(objects),
                  no_echo_read=True,waveform_plan_sha256=anonymous_objects(objects)))
    receipt=[]
    result={}
    if plan and len(objects)<=24:
        with patch.object(src,"read",lambda *a,**k:nor["retry"](r,*a,**k)):
            result,receipt=rms_wave(dan,ax,den,prod,native,origin,plan,objects)
    a=dict(lock_sha256=lock,independent_previous_AIS_archive=ais,reference_counts=classes,
        registered_geometry_new_water_km2=len(geom)*SIZE**2/1e6,all_group_packet_rows=len(native["t"]),
        regional_fixed_time_window_water_km2=by_window[695]*SIZE**2/1e6,actual_target_reads=result,
        admitted_echo_blocks=len(receipt),admitted_echo_bytes=sum(x["bytes"] for x in receipt),actual_wave_sha_receipts=receipt,
        exact_public_geometry_metadata_bytes=sum(x["bytes"] for x in native["bytes"]+prod["receipts"]+[rf]),
        ocean_metadata_source=ro,unknown_complete_ship_population=True,current_acquisition_same_as_group30_33=True,
        independent_whole_scene_scored=False,no_cargo_identification_or_positions_written=True)
    put("audit.json",a)
    print(json.dumps({"area":a["registered_geometry_new_water_km2"],"reference":classes,"results":result}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ordinary_verified_archive",type=Path)
    p.add_argument("ordinary_exact_chart",type=Path)
    args=p.parse_args()
    run(args.ordinary_verified_archive,args.ordinary_exact_chart)
