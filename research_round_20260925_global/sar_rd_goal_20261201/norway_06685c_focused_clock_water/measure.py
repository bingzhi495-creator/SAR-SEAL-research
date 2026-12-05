"""Transfer the independent ASF midpoint convention to real Norwegian IQ coverage."""
from hashlib import sha256
import json
import runpy

import erfa
import numpy as np
from pyproj import Transformer
import shapely
from shapely.ops import transform

from sources import BASE,C,FS,GEO,GROUPS,HERE,SOURCE,TARGET_ROWS,collect,load_previous

CORE=runpy.run_path(str(BASE/"baltic_5996_whole_water_steering"/"measure.py"))
FRAME=CORE["OLD"]
GUARD_M=50.
GUARD_SAMPLES=98
PULSES=64
STARTS=np.arange(85)*16
FORWARD=Transformer.from_crs(4326,3035,always_xy=True)
INVERSE=Transformer.from_crs(3035,4326,always_xy=True)


def earth(t,rows):
    d=(15*3600+43*60+t)/86400
    j=np.full_like(d,2460380.5)
    xp,yp,ut,dx,dy=(a+(b-a)*d for a,b in zip(*rows.values(),strict=True))
    arc=np.deg2rad(1/3600)
    uta,utb=erfa.utcut1(j,d,ut)
    ta,tb=erfa.utctai(j,d)
    tta,ttb=erfa.taitt(ta,tb)
    x,y,s=erfa.xys06a(tta,ttb)
    ci=erfa.c2ixys(x+dx*arc/1000.,y+dy*arc/1000.,s)
    pm=erfa.pom00(xp*arc,yp*arc,erfa.sp00(tta,ttb))
    return erfa.c2tcio(ci,erfa.era00(uta,utb),pm) @ erfa.bp06(2451545.,0.)[0].T


def footprint_grid(polygon,scale):
    p=transform(FORWARD.transform,shapely.segmentize(polygon,.005))
    x0,y0,x1,y1=np.asarray(p.bounds)/scale
    x,y=np.meshgrid(np.arange(np.floor(x0),np.ceil(x1),dtype=int),np.arange(np.floor(y0),np.ceil(y1),dtype=int))
    i,j=x.ravel(),y.ravel()
    box=shapely.box(i*scale,j*scale,(i+1)*scale,(j+1)*scale)
    ok=shapely.covers(p,box)
    return np.column_stack((i[ok],j[ok]))


def configuration(t,addresses,h,known,model,focus,eop):
    FRAME["frames"].__globals__["earth"]=earth
    o=model["orbit"]
    bx,test=FRAME["frames"](o,t[TARGET_ROWS],(model["dates"],model["quats"]),eop)
    if test["registered_q3_body"]["cc_count"]!=64:
        raise ValueError("Official observed attitude must satisfy geometry check")
    tx=t-h["rank"]*h["pri"]
    clock=(tx,tx-h["swst"])
    axes=[FRAME["bracketed_axes"](bx,v) for v in clock]
    rate=model["rate"]
    nominated=rate*(t-focus["focus_mid"])
    command=dict(focus=nominated,code=.002*(addresses-511.5),opposite=-nominated,
                 wrong_head=rate*(t-focus["focus_first"]))
    widths=model["passes"]
    o0=C/2*np.array([h["rank"]*h["pri"]+h["swst"]+x for x in model["range_delay_s"].values()])
    dr=C/(2*FS)
    r=(o0.max()+GUARD_M+GUARD_SAMPLES*dr,o0.min()+(known-1-GUARD_SAMPLES)*dr-GUARD_M)
    return clock,axes,command,widths,r,test,o0


def span(ids,starts,xyz,z,orbit,clock,axes,command,carrier,guard):
    bins=starts[ids,None]+np.arange(PULSES)
    a={k:np.full(len(ids),np.inf) for k in command}
    b={k:np.full(len(ids),-np.inf) for k in command}
    phase=np.ones(len(ids))
    valid=np.ones(len(ids),dtype=bool)
    for height in (-5.,0.,5.):
        x=xyz(z[ids]+height)
        for tx,ax in zip(clock,axes,strict=True):
            body,earlier,later,_=ax
            t=tx[bins][:,None,:]
            st=body[bins][:,None,:,:]
            ee=earlier[bins][:,None,:,:]
            ll=later[bins][:,None,:,:]
            path,lo,hi=CORE["geometry"](orbit,x,t,st,ee,ll)
            valid&=(path.min(axis=(1,2))>guard[0])&(path.max(axis=(1,2))<guard[1])
            phase=np.minimum(phase,CORE["coherence"](path,t,C/carrier).min(1))
            for key in command:
                verify=command[key][bins][:,None,:]
                a[key]=np.minimum(a[key],(lo-verify).min(axis=(1,2)))
                b[key]=np.maximum(b[key],(hi-verify).max(axis=(1,2)))
    return valid,phase,a,b


def area(g,grid,poly,geo,sea,settings,prod):
    time,axes,command,bands,limits,_,origins=settings
    orbit=prod["orbit"]
    cells=footprint_grid(poly,grid)
    corners=cells*grid
    x=corners[:,0,None]+np.array([0,0,grid,grid])
    y=corners[:,1,None]+np.array([0,grid,0,grid])
    lon,lat=INVERSE.transform(x,y)
    # Expand the WGS84 enclosing rectangle by a microdegree for 3035 edge curvature.
    water=CORE["depth_condition"](*sea,lon+np.array([-1,-1,1,1])*1e-6,
                                 lat+np.array([-1,1,-1,1])*1e-6,-1.)
    depth10=CORE["depth_condition"](*sea,lon+np.array([-1,-1,1,1])*1e-6,
                                   lat+np.array([-1,1,-1,1])*1e-6,-10.)
    height=CORE["altitude"](geo,lon,lat)
    points=GEO.xyz(lon,lat,height)
    prelim=np.linalg.norm(points-orbit(np.mean(time[0])),axis=-1)
    ids=np.flatnonzero(water & (prelim.min(1)<limits[1]+500)&(prelim.max(1)>limits[0]-500))
    centres=GEO.xyz(lon[ids].mean(1),lat[ids].mean(1),height[ids].mean(1))
    approx,_=CORE["geometrical_starts"](orbit,centres,time[0],axes[0][0],command["focus"])
    starts=np.full(len(cells),-1,dtype=int)
    starts[ids]=STARTS[np.argmin(abs(approx[:,None]-STARTS),axis=1)]
    matches={k:np.zeros(len(cells),dtype=bool) for k in ("range","phase","joint_6_shared")}
    for k in command:
        for l in bands:
            matches[f"{k}_{l}"]=np.zeros(len(cells),dtype=bool)
            matches[f"{k}_{l}_shared"]=np.zeros(len(cells),dtype=bool)
    coherence_min=1.
    for batch in np.array_split(ids,max(1,(len(ids)+179)//180)):
        if not len(batch):
            continue
        xyz=lambda h:GEO.xyz(lon[batch],lat[batch],h)
        ok,ph,a,b=span(batch,starts,xyz,height,orbit,time,axes,command,prod["carrier"],limits)
        if np.any(ok):
            coherence_min=min(coherence_min,float(ph[ok].min()))
        matches["range"][batch]=ok
        ok=ok&(ph>=.5)
        matches["phase"][batch]=ok
        for name in command:
            for level,(lower,upper) in bands.items():
                nm=f"{name}_{level}"
                matches[nm][batch]=ok&(a[name]>=lower)&(b[name]<=upper)
                matches[nm+"_shared"][batch]=ok&(a[name]>=lower+.05)&(b[name]<=upper-.05)
    matches["joint_6_shared"]=matches["focus_6_shared"] & matches["code_6_shared"]
    lists={k:set(map(tuple,cells[v])) for k,v in matches.items()}
    record={k:dict(count=len(lists[k]),km2=len(lists[k])*grid**2/1e6,chart_10_cells=int((v&depth10).sum()),
                   exact_stride_16_window_count=int(len(np.unique(starts[v]))),
                   exact_reread_window_cells=int((v&(starts==TARGET_ROWS.start)).sum())) for k,v in matches.items()}
    return dict(group=g,grid_step_m=grid,total_catalogue_cells=len(cells),wet_cells_before_range=int(water.sum()),
                shoreline_support="EMODnet deepest common rectangle; no Kystverket positions",
                guard_m=limits,complete_worst_static_phase_power=coherence_min,
                coverage=record),lists


def run():
    data=collect()
    mot=data["production"]
    chart,transform,cr=data["chart"]
    tile,hr=data["geoid"]
    refs,ar=data["catalog"]
    eo,er=data["earth_orientation"]
    receipts=mot["receipts"]+ar+[cr,er]+hr
    families={}
    details={}
    for g in GROUPS:
        h,t,addr,rr=data["packets"][g]
        p,native=data["witness"][g]
        old,sha=load_previous(f"signal_{g}.json")
        if old["raw_shape"]!=[1409,23684] or old["power_shape"]!=[85,64,20313] or p["shape"]!=old["power_shape"][1:]:
            raise ValueError("Prior complete waveform checks do not verify")
        if abs(refs[g][1]["sensing"]-t[0])>2e-5:
            raise ValueError("Official UMM precise sensing clock and actual first bin did not cross-check")
        cfg=configuration(t,addr,h,p["shape"][1],mot,refs[g][1],eo)
        old_ranges,_=load_previous(f"grid_{g}.json")
        declared=[C/2*z["range_origin_s"] for z in old_ranges["parts"]]
        if max(np.abs(cfg[-1]-declared))>.01:
            raise ValueError("Published bounded calibrated range differs from prior real geometry")
        d={}
        families[g]={}
        for size in (500,250):
            row,index=area(g,size,refs[g][0],tile,(chart,transform),cfg,mot)
            d[size]=row
            families[g][size]=index
            print("Group",g,"cells",size,"focused common km2",row["coverage"]["focus_6_shared"]["km2"],flush=True)
        details[g]=dict(shape_witness=p,first_last_utc=[SOURCE.iso(t[0]),SOURCE.iso(t[-1])],
                        focus={k:SOURCE.iso(v) if k!="concept" else v for k,v in refs[g][1].items()},
                        packet_code_first_last=[int(addr[0]),int(addr[-1])],production_vh_origins_m=cfg[-1].tolist(),
                        body_controls=cfg[-2],clock_residual_us=(t[0]-refs[g][1]["sensing"])*1e6,
                        numeric_full_acquisitions_prior_sha256=sha,grids=d)
        receipts+=rr+native
    overlap={}
    for size in (500,250):
        a,b=[families[g][size] for g in GROUPS]
        overlap[size]={k:dict(union_cells=len(a[k]|b[k]),common_cells=len(a[k]&b[k]),
                              union_km2=len(a[k]|b[k])*size**2/1e6,
                              common_km2=len(a[k]&b[k])*size**2/1e6) for k in a}
    gate=(BASE/"norway_beam_window_gate"/"lock.json").read_bytes()
    provenance=json.loads(gate)
    refs=(BASE/"norway_beam_window_gate"/"results.json").read_bytes()
    previous_count=json.loads(refs)["reference_keys"]
    result=dict(state="executed_independent_acquisition_geometry_transfer",
                preregistration_sha256=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),
                previous_regional_known_AIS_reference_count=previous_count,previous_regional_ais_aggregate_sha256=sha256(refs).hexdigest(),
                previous_regional_dev_search_area_km2=provenance["area_km2"],
                previous_regional_dev_result_sha256=sha256(gate).hexdigest(),
                existing_external_ship_position_overlap_in_new_grids=None,
                geography=overlap,per_group=details,exact_imaging_production=mot["binding"],exact_gain_edges_deg=mot["passes"],
                exact_instrument_steering_rate_deg_s=mot["rate"],real_body_total_bytes=sum(v["bytes"] for v in receipts),
                received_replayed_echo_bytes=sum(v["bytes"] for v in receipts if v.get("data_class")=="echo"),
                receipts=receipts,accurate_absolute_electrical_lookup_verified=False,whole_population_engineering_scored=False)
    (HERE/"audit.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
