"""Lock two public and separately acquired Baltimore CPHD views before optical reference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,timezone
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_erosion
import shapely

HERE=Path(__file__).resolve().parent
PUB=HERE.parent
SPACING=24.
SHIFT=4
ARMS=("rd07","rd08","two_rd","two_rd_dx","two_rd_dy")
LIMIT=80<<20


def angular(first,second,location):
    view=[]
    radial=location/np.linalg.norm(location)
    elevations=[]
    for station in (first,second):
        d=station-location
        u=d/np.linalg.norm(d)
        elevations.append(float(np.rad2deg(np.arcsin(np.dot(u,radial)))))
        horiz=u-np.dot(u,radial)*radial
        view.append(horiz/np.linalg.norm(horiz))
    return dict(local_horizontal_look_angle_deg=float(np.rad2deg(np.arccos(np.clip(view[0]@view[1],-1,1)))),
                elevations_deg=elevations, native_transmitter_positions_separation_km=float(np.linalg.norm(first-second)/1000))


def capture(spec,MemoryPhaseFile,metadata,pvp_array,read_window,calculate):
    class Capped(MemoryPhaseFile):
        def part(self,start,n):
            if self.total_read+n>LIMIT:
                raise ValueError("CPHD range pilot cap exceeded")
            return super().part(start,n)
    link=Capped(spec["CPHD"])
    try:
        model=metadata(link)
        _,xml,_,sign,_=model
        ch,q=pvp_array(link,model,0,1)
        vectors=int(ch.findtext("NumVectors"))
        _,tail=pvp_array(link,model,vectors-1,1)
        x,p,idx=read_window(link,model,rank_fraction=.5)
        v=calculate(sign,x,p)
        t0=datetime.fromisoformat(xml.findtext("Global/Timeline/CollectionStart").replace("Z","+00:00"))
        offsets=[float(q["TxTime"][0]),float(p["TxTime"].mean()),float(tail["TxTime"][0])]
        stamp=[(t0+timedelta(seconds=t)).astimezone(timezone.utc).isoformat() for t in offsets]
        data=dict(identifier=spec["identifier"],whole_bytes=link.size,received_bytes=link.total_read,
                  etag=link.etag,original_vectors=vectors,first_window_vector=idx,actual_window_pulses=len(p),
                  first_central_last_utc=stamp,timing_band=v["aq"])
        return xml,sign,p,v,data
    finally:
        link.close()


def lock(project,temp,output):
    sys.path[:0]=[str(project/"tools_local"),str(temp/"raster_tools"),str(PUB/"public_motion_rd_transfer"),str(PUB/"long_beach_may02_motion")]
    from pyproj import Transformer
    from measure import MemoryPhaseFile,metadata,geometry,read,save,companion_footprint,alerts
    from water import water_mask
    from sample import pvp_array,read_window,calculate
    from plane import transfer
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from search import ring_sum,score_grid
    spec=read(HERE/"source.json")
    footprint=None
    for s in spec["sensors"]:
        f=companion_footprint(dict(catalogue_item=s["STAC"],gec_catalogue_item=s["STAC"]))
        footprint=f if footprint is None else footprint.intersection(f)
    if footprint.is_empty:
        raise ValueError("The independent radar footprints do not overlap")
    with ThreadPoolExecutor(max_workers=2) as pool:
        data=list(pool.map(lambda s:capture(s,MemoryPhaseFile,metadata,pvp_array,read_window,calculate),spec["sensors"]))
    ground,_,plane=geometry(data[0][0])
    cov=Transformer.from_crs(4978,4326,always_xy=True)
    lon,lat,_=cov.transform(*np.moveaxis(ground,-1,0))
    offered=plane & shapely.intersects_xy(footprint,lon,lat)
    temp.mkdir(exist_ok=True,parents=True)
    public_water=temp/"water_public"
    public_water.mkdir(exist_ok=True)
    masked,water_sources=water_mask(public_water,tuple(spec["county_water"]))
    water_geo=Transformer.from_crs(4978,4269,always_xy=True)
    wlon,wlat,_=water_geo.transform(*np.moveaxis(ground,-1,0))
    active=offered & shapely.intersects_xy(masked,wlon,wlat)
    arrays={}
    sensors=[]
    footprint_xyz=ground[active]
    if len(footprint_xyz)<100:
        raise ValueError("No common mapped water geometry")
    verified=active.copy()
    for tag,scene,s in zip(("07","08"),data,spec["sensors"],strict=True):
        _,sign,p,v,info=scene
        proposed=transfer(footprint_xyz,p,v,sign)
        layer=np.full(plane.shape,np.nan)
        layer[active]=np.where(proposed["valid"],proposed["rd"],np.nan)
        arrays["rd"+tag]=layer
        verified &= np.isfinite(layer)&(layer>0.)
        sensors.append(info)
    # All candidates use the same center/shift support. Rolling data cannot wrap through the exterior.
    base_exists=verified.copy()
    for axis in (0,1):
        moved=np.roll(verified,SHIFT,axis=axis)
        if axis==0:
            moved[:SHIFT]=False
        else:
            moved[:,:SHIFT]=False
        base_exists &= moved
    # Estimate per-view background with the full shared measured mask, then trim the fair candidate domain.
    ring=ring_sum(verified.astype(np.int32))
    score_ready=verified&(ring>=36)
    paired_core=base_exists&score_ready&binary_erosion(verified)
    sane={k:score_grid(v,verified,score_ready,ring) for k,v in arrays.items()}
    for axis in (0,1):
        paired_core &= np.isfinite(np.roll(sane["rd08"],SHIFT,axis=axis))
    consistent=np.logical_and.reduce([np.isfinite(a) for a in sane.values()])
    paired_core &= consistent
    sane.update(two_rd=np.minimum(sane["rd07"],sane["rd08"]),
                two_rd_dx=np.minimum(sane["rd07"],np.roll(sane["rd08"],SHIFT,axis=1)),
                two_rd_dy=np.minimum(sane["rd07"],np.roll(sane["rd08"],SHIFT,axis=0)))
    trans=Transformer.from_crs(4978,spec["crs"],always_xy=True)
    x,y,_=trans.transform(*np.moveaxis(ground,-1,0))
    xy=np.stack((x,y),axis=-1)
    final={key:alerts(np.where(paired_core,sane[key],-np.inf),paired_core,xy) for key in ARMS}
    if int(paired_core.sum()) < 100:
        raise ValueError("Insufficient common real support")
    reference=np.median(ground[paired_core],axis=0)
    angle=angular(data[0][2]["TxPos"].mean(axis=0),data[1][2]["TxPos"].mean(axis=0),reference)
    t=lambda x:datetime.fromisoformat(x.replace("Z","+00:00"))
    actual_overlap=max(0.,(min(t(s["first_central_last_utc"][-1]) for s in sensors)-max(t(s["first_central_last_utc"][0]) for s in sensors)).total_seconds())
    mids=abs((t(sensors[1]["first_central_last_utc"][1])-t(sensors[0]["first_central_last_utc"][1])).total_seconds())
    out=temp/"rankings.npz"
    with out.open("wb") as f:
        np.savez_compressed(f,core=xy[paired_core],**final)
    save(output,dict(case=spec["case"],sensors=sensors,transmitter_geometry=angle,
                     full_acquisition_time_overlap_s=actual_overlap,central_window_mid_difference_s=mids,
                     water_mask_counties=spec["county_water"],water_mask_sources=water_sources,nominal_water_cells=int(active.sum()),
                     common_signal_water_cells=int(verified.sum()),
                     jointly_comparable_cells=int(paired_core.sum()),
                     sampled_area_estimate_km2=float(paired_core.sum()*SPACING*SPACING/1e6),
                     different_view_checks={k:dict(candidates=len(v),above4=int((v[:,0]>=4.).sum())) for k,v in final.items()},
                     ranks_sha256=sha256(out.read_bytes()).hexdigest(),
                     source_spec_sha256=sha256((HERE/"source.json").read_bytes()).hexdigest(),
                     initial_optional_GEC_pass_failed="UMBRA-07 has no small public overview",
                     no_optical_pixels_or_reference_read=True,formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--temp",type=Path,required=True)
    p.add_argument("--out",type=Path,default=HERE/"radar_lock.json")
    a=p.parse_args()
    lock(a.project,a.temp,a.out)

