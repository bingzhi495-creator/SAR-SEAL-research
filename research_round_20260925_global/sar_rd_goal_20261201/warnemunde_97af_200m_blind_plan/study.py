"""Plan a bounded two-polarization blind water grid in 97AF without reading any IQ."""
from argparse import ArgumentParser
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from pyproj import Transformer
from scipy.interpolate import CubicHermiteSpline
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
FOCUS=PUBLIC/"warnemunde_97af_311771_focused_geometry"
NATIVE=PUBLIC/"warnemunde_97af_native_echo"
sys.path.insert(0,str(FOCUS))
import native_gate as exact_gate
sys.path.remove(str(FOCUS))
S=exact_gate.S
P=runpy.run_path(str(NATIVE/"study.py"))
STEP=200
N=32
CAP=12*1024**2
MARGIN=145
AXIS=.05
TO_GEO=Transformer.from_crs(25833,4326,always_xy=True)


@dataclass(frozen=True)
class GridRow:
    grid_id: tuple[int,int]
    easting_m: int
    northing_m: int
    longitude: float
    latitude: float
    start_pri: int
    stop_pri: int
    support_first_pri: int
    support_last_pri: int
    wet_area_m2: float
    is_full_water_cell: bool

    @property
    def water_overlap_m2(self):
        return self.wet_area_m2


def load(path):
    body=path.read_bytes()
    return json.loads(body),sha256(body).hexdigest()


def wet_domain():
    area=transform(S.TO_GRID.transform,box(*S.REGION))
    with ThreadPoolExecutor(4) as work:
        f={pol:work.submit(S.polarization,pol) for pol in S.CMR}
        w={key:work.submit(S.water_layer,key,area) for key in S.SHORE}
        shaped={key:job.result() for key,job in w.items()}
        bursts={pol:job.result() for pol,job in f.items()}
    water=area.intersection(unary_union([item[0] for item in shaped.values()]))
    for shape,_ in bursts.values():
        water=water.intersection(transform(S.TO_GRID.transform,shape))
    prior,_=load(FOCUS/"results.json")
    if abs(water.area/1e6-prior["official_classes_port_and_sea_area_km2"])>1e-7:
        raise ValueError("ATKIS clipped wet area changed from previous exact port scope")
    e0,n0=np.ceil(np.asarray(water.bounds[:2])/STEP).astype(int)
    e1,n1=np.floor(np.asarray(water.bounds[2:])/STEP).astype(int)
    rows=[]
    for n in range(n0*STEP,(n1+1)*STEP,STEP):
        for e in range(e0*STEP,(e1+1)*STEP,STEP):
            if water.covers(Point(e,n)):
                cell=box(e-STEP/2,n-STEP/2,e+STEP/2,n+STEP/2)
                rows.append((e,n,water.intersection(cell).area,water.covers(cell)))
    return water,rows,{"water_class":{k:v[1] for k,v in shaped.items()},
                      "polarisations":{k:v[1] for k,v in bursts.items()}}


def packet_metadata(pol,bounds,preflight):
    meta,part=P["annotation_slice"](pol)
    expected=preflight["exact_channel_windows"][pol]
    if (part["annotation_sha256"]!=expected["annotation_sha256"] or
        meta["index_sha256"]!=expected["index_sha256"]):
        raise ValueError("This read must replay exactly the native 97AF annotation from preflight")
    base=P["EPOCH"]
    a,b=[P["SPAN"]["microseconds"](t-base) for t in bounds]
    lo,hi=(bisect_left(part["clocks"],v) for v in (a,b))
    tags=tuple(base+timedelta(microseconds=x) for x in part["clocks"][lo:hi+1])
    bounds_same=(tags[0],tags[-1])==bounds
    if not bounds_same or len(tags)!=1409 or any(part["missing"][lo:hi+1]):
        raise ValueError("No complete indexed support for the verified exact native 97AF burst")
    return {"clocks":tags,"lengths":tuple(part["sizes"][lo:hi+1]),
            "absolute_archive_offsets":tuple(meta["base"]+v for v in part["offsets"][lo:hi+2]),
            "annotation_sha256":part["annotation_sha256"],"index_sha256":meta["index_sha256"],
            "known_original_size":meta["member_bytes"]}


def receive_support(coordinates,clock,orbit,root,focused,beam,native,origins):
    tx_rank=native["rank"]*native["pri_s"]
    delays=(tx_rank,tx_rank+native["swst_s"])
    steering=beam["steering_rate_deg_s"]*(clock-(clock[0]+clock[-1])/2)
    dcp=min(root.findall(".//dcEstimate"),key=lambda n:abs(
        S.seconds(S.UTC(n.findtext("fineDceAzimuthStartTime")))-clock[0]))
    dc=np.fromstring(dcp.findtext("geometryDcPolynomial"),sep=" ")
    dc0=float(dcp.findtext("t0"))
    wavelength=S.C/focused["radar"]["carrier_hz"]
    limits=beam["lobe_bounds_deg"]["3"]
    step=native["native_range_spacing_m"]
    upper=(native["rd_shape"][1]-1-MARGIN)*step
    lower=MARGIN*step
    range_masks=np.ones((len(coordinates),len(clock)),dtype=bool)
    az_masks=np.ones_like(range_masks)
    lon,lat=coordinates.T
    for h in (-25.,0.,25.):
        xyz=np.column_stack(S.ECEF.transform(lon,lat,np.full(len(lon),h)))
        for delay in delays:
            tx=clock-delay
            line=xyz[:,None,:]-orbit(tx)[None,:,:]
            outbound=np.linalg.norm(line,axis=2)
            travel=2*outbound/S.C
            for _ in range(4):
                inbound=xyz[:,None,:]-orbit(tx[None,:]+travel)
                travel=(outbound+np.linalg.norm(inbound,axis=2))/S.C
            if not np.isfinite(travel).all():
                raise ValueError("Actual receive clock outside the same-product orbit support")
            distance=S.C*travel/2
            for origin in origins.values():
                x=distance-origin
                range_masks&=(x>=lower)&(x<=upper)
            velocity=orbit(tx,1)
            speed=np.linalg.norm(velocity,axis=1)
            look=np.rad2deg(np.arcsin(np.einsum("ijk,jk->ij",line,velocity)/(speed[None,:]*outbound)))
            yaw=np.rad2deg(np.arcsin(-np.polynomial.polynomial.polyval(travel-dc0,dc)*wavelength/(2*speed)))
            angle=look-steering[None,:]-yaw
            az_masks&=(angle>=limits[0]+AXIS)&(angle<=limits[1]-AXIS)
    return range_masks,az_masks & range_masks


def enumerate_windows(rows,clocks,orbit,root,focused,beam,native,origins,neutral):
    eligible=[]
    distance_ok=0
    seconds=np.array([S.seconds(t) for t in clocks])
    for lo in range(0,len(rows),32):
        chunk=rows[lo:lo+32]
        vals=np.asarray([r[:2] for r in chunk])
        coords=np.column_stack(TO_GEO.transform(vals[:,0],vals[:,1]))
        ranges,robust=receive_support(coords,seconds,orbit,root,focused,beam,native,origins)
        for row,(lon,lat),dist,mask in zip(chunk,coords,ranges,robust,strict=True):
            if not dist[neutral:neutral+N].all():
                continue
            distance_ok+=1
            edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
            lengths=edges[1::2]-edges[::2]
            if not len(lengths) or lengths.max()<N:
                continue
            p=int(np.argmax(lengths))
            start=int(edges[2*p]+(lengths[p]-N)//2)
            east,north,wet,all_wet=row
            eligible.append(GridRow((east//STEP,north//STEP),east,north,float(lon),float(lat),start,start+N-1,
                                    int(edges[2*p]),int(edges[2*p+1]-1),float(wet),bool(all_wet)))
    return eligible,distance_ok


def pulse_union(rows,neutral):
    p=set(range(neutral,neutral+N))
    for row in rows:
        p.update(range(row.start_pri,row.stop_pri+1))
    return p


def volume(rows,index,neutral):
    union=pulse_union(rows,neutral)
    by={pol:sum(z["lengths"][i] for i in union) for pol,z in index.items()}
    return union,by


def enforce_budget(rows,index,neutral):
    full,original=volume(rows,index,neutral)
    if sum(original.values()) <= CAP:
        return rows,full,original,None,original
    lower=min(r.start_pri for r in rows)
    upper=max(r.stop_pri for r in rows)
    # Integer doubled coordinates avoid a floating rounding choice at half-PRI centers.
    middle=lower+upper
    for scaled_half in range(upper-lower,-1,-1):
        kept=[r for r in rows if max(abs(2*r.start_pri-middle),abs(2*r.stop_pri-middle))<=scaled_half]
        pulse,qty=volume(kept,index,neutral)
        if sum(qty.values())<=CAP:
            return kept,pulse,qty,{"clock_midpoint_twice_PRI":middle,"twice_selected_halfwidth_PRI":scaled_half},original
    raise ValueError("The pre-registered neutral window itself breaks the cap")


def ranges(indices,metadata):
    if not indices:
        return []
    pulses=np.asarray(sorted(indices))
    pieces=np.split(pulses,np.flatnonzero(np.diff(pulses)>1)+1)
    offsets=metadata["absolute_archive_offsets"]
    return [(int(s[0]),int(s[-1]),offsets[s[0]],offsets[s[-1]+1]-1) for s in pieces]


def prepare():
    """Return retained rows, domains and reusable geometry plus exact raw byte plan."""
    native,nid=load(NATIVE/"results.json")
    preliminary,pid=load(NATIVE/"preflight.json")
    focused,fid=load(FOCUS/"results.json")
    area_proof,gid=load(FOCUS/"native_gate_final.json")
    if area_proof["actual_97AF_native_receipt_sha256"]!=nid or area_proof["prior_97AF_focused_receipt_sha256"]!=fid:
        raise ValueError("Actual packet and focused provenance must match prior geometry")
    focus=focused["exact_focused_and_parent"]
    receive=native["physical_receive_window"]
    endpoints=tuple(map(datetime.fromisoformat,receive["actual_utc_bounds"]))
    with ThreadPoolExecutor(4) as work:
        wet=work.submit(wet_domain)
        az=work.submit(exact_gate.focused_vectors_from_exact_xml,focus)
        data={pol:work.submit(packet_metadata,pol,endpoints,preliminary) for pol in ("vh","vv")}
        clocks={pol:work_one.result() for pol,work_one in data.items()}
        water,nominal,inputs=wet.result()
        root=az.result()
    if clocks["vh"]["clocks"]!=clocks["vv"]["clocks"]:
        raise ValueError("VV/VH annotation clocks differ within the whole native sweep")
    all_clocks=clocks["vh"]["clocks"]
    neutral=receive["relative_fixed_first_pri"]
    neutral_clock=[all_clocks[i].isoformat() for i in (neutral,neutral+N-1)]
    if neutral_clock!=native["selected_utc_bounds"]:
        raise ValueError("Neutral window does not match its actual independently verified source")
    for pol in ("vh","vv"):
        old=preliminary["exact_channel_windows"][pol]
        if list(clocks[pol]["lengths"][neutral:neutral+N])!=old["sizes"]:
            raise ValueError("Neutral preflight exact packet sizes changed")
    vh=native["decoded"]["vh"]
    vv=native["decoded"]["vv"]
    if any(vh[name]!=vv[name] for name in ("pri_s","swst_s","rank","rd_shape","native_range_spacing_m")):
        raise ValueError("Exact 97AF dual-pol range geometry mismatch")
    group=S.GEO["orbit_vectors"](root)
    orbit=CubicHermiteSpline([S.seconds(u[0]) for u in group],[u[2] for u in group],[u[3] for u in group],
                             axis=0,extrapolate=False)
    beam=S.production_from_exact_receipt(focus)
    origins=area_proof["pdu_and_production_range_origins_m"]
    all_rows,both_range=enumerate_windows(nominal,all_clocks,orbit,root,focus,beam,vh,origins,neutral)
    if not all_rows:
        raise ValueError("No exact cell has the common calibrated geometry support")
    rows,pulses,budget,sym,uncapped=enforce_budget(all_rows,clocks,neutral)
    sections={pol:ranges(pulses,metadata) for pol,metadata in clocks.items()}
    if any(sum(end-start+1 for _,_,start,end in sections[k])!=budget[k] for k in sections):
        raise ValueError("Exact future read sections do not match tested budget")
    def info(cells):
        return {"centres":len(cells),"intersected_water_km2":sum(r.wet_area_m2 for r in cells)/1e6,
                "full_water_grid_km2":sum(r.is_full_water_cell for r in cells)*STEP**2/1e6}
    digest=sha256(json.dumps([(r.grid_id,r.start_pri,r.stop_pri) for r in rows],
                             separators=(",",":")).encode()).hexdigest()
    output={"native_97af_actual_receipt_sha256":nid,"native_97af_preflight_sha256":pid,
            "focused_97af_receipt_sha256":fid,"exact_native_gate_sha256":gid,"input_geometry":inputs,
            "protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "spatial_and_per_cell_window_commitment_sha256":digest,"projection":"EPSG:25833",
            "exact_sweep_PRS":len(all_clocks),"grid_spacing_m":STEP,"window_PRI":N,
            "full_water_domain_km2":water.area/1e6,"nominal_water_centres":len(nominal),
            "neutral_range_qualified_centres":both_range,"all_before_byte_cap":info(all_rows),
            "retained_under_byte_cap":info(rows),"paired_byte_cap_including_neutral":CAP,
            "full_future_byte_plan_by_polarisation":uncapped,"capped_future_byte_plan_by_polarisation":budget,
            "retained_unique_Pri_pairs":len(pulses),"range_requests_by_polarisation":{k:len(v) for k,v in sections.items()},
            "neutral_offsets_inclusive":[neutral,neutral+N-1],"symmetric_subset_rule":sym,
            "future_absolute_archive_intervals_inclusive":{k:[list(x[2:]) for x in v] for k,v in sections.items()},
            "new_science_waveform_bytes":0,"AIS_or_ship_locations_read":0,"formal_independent_scored_water_km2":0}
    context={"clocks":all_clocks,"orbit":orbit,"range_origins_m":origins,"transmit_delay_s":vh["rank"]*vh["pri_s"]+vh["swst_s"],
             "spacing":vh["native_range_spacing_m"],"scope":water,"epoch":S.EPOCH,"utc_seconds":S.seconds,
             "carrier_hz":focus["radar"]["carrier_hz"],"sources":inputs,"packet_index_by_polarization":clocks,
             "scientific_read_plan":sections,"native_instrument":vh,"preblind_receipt":output,
             "neutral_start_pri":neutral,"to_projected":S.TO_GRID,"to_wgs84":TO_GEO,"to_ecef":S.ECEF}
    domains={"selected":list(range(len(rows)))}
    return rows,domains,context


def apply_to_grid(consumer):
    rows,_,context=prepare()
    consumer(rows,context)
    return context["preblind_receipt"]


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    opt=p.parse_args()
    _,_,context=prepare()
    result=context["preblind_receipt"]
    with opt.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["retained_under_byte_cap"],sort_keys=True),flush=True)

