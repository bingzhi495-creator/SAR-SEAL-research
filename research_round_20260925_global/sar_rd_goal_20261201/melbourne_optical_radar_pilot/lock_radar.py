"""Lock actual Melbourne radar rankings independently of the optical view."""
import argparse
from datetime import datetime,timedelta
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
import shapely

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path[:0]=[str(PUBLIC/"public_motion_rd_transfer"),str(PUBLIC/"long_beach_may02_motion")]
from measure import MemoryPhaseFile,SPACING_M,alerts,companion_footprint,geometry,metadata,read,save
from sample import calculate,pvp_array,read_window
from plane import focused_overview,transfer
from focused_compare import geotiff_ranges

ARMS=("rd","opposite_rd","frequency_shift_rd","short_aperture","inverse_phase_aperture","gec")
SCIENCE_CAP=80<<20


class RadarRange(MemoryPhaseFile):
    def part(self,start,amount):
        if self.total_read+amount > SCIENCE_CAP:
            raise ValueError("Central radar window exceeds bounded science read")
        return super().part(start,amount)


def stamp(item):
    return datetime.fromisoformat(item.replace("Z","+00:00"))


def lock(project,scratch):
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from search import ring_sum,score_grid

    spec=read(HERE/"source.json")
    waterfree_spec={"catalogue_item":spec["radar_catalogue"],"gec_catalogue_item":spec["radar_catalogue"]}
    published=companion_footprint(waterfree_spec)
    source=RadarRange(spec["CPHD"])
    try:
        info=metadata(source)
        _,xml,_,sign,_=info
        channel,q=pvp_array(source,info,0,1)
        n=int(channel.findtext("NumVectors"))
        _,tail=pvp_array(source,info,n-1,1)
        start=stamp(xml.findtext("Global/Timeline/CollectionStart"))
        window=[start+timedelta(seconds=float(x["TxTime"][0])) for x in (q,tail)]
        assert max(abs((w-stamp(t)).total_seconds()) for w,t in zip(window,spec["nominal_radar_utc"],strict=True))<=2.
        vector,pvp,first=read_window(source,info,rank_fraction=.50)
        freq=calculate(sign,vector,pvp)
        xyz,_,plane=geometry(xml)
        endstamps=[start+timedelta(seconds=float(t)) for t in (pvp["TxTime"][0],pvp["TxTime"].mean(),pvp["TxTime"][-1])]
        radar=dict(total_bytes=source.size,bytes_read=source.total_read,etag=source.etag,
             declared_vectors=n, first_vector=first,pulses=len(vector),true_native_transmit_utc=[t.isoformat() for t in window],
             central_transmit_utc=[t.isoformat() for t in endstamps],timing=freq["aq"],central_frequency_bytes_limited=True)
    finally:
        source.close()
    wgs=Transformer.from_crs(4978,4326,always_xy=True)
    lon,lat,_=wgs.transform(*np.moveaxis(xyz,-1,0))
    published_core=plane & shapely.intersects_xy(published,lon,lat)
    samples=transfer(xyz[published_core],pvp,freq,sign)
    with geotiff_ranges(spec["GEC"]) as (url,rem):
        focused, overview=focused_overview(url,xyz)
        focused_info=dict(overview=overview,bytes_read=rem.total_read,total_bytes=rem.size,etag=rem.etag)
    measured=published_core.copy()
    measured[published_core]=samples["valid"] & np.logical_and.reduce([np.isfinite(samples[k])&(samples[k]>0.) for k in ARMS[:-1]])
    measured &= np.isfinite(focused)&(focused>0.)
    ring=ring_sum(measured.astype(int))
    core=measured & (ring>=36)
    trans=Transformer.from_crs(4978,spec["epsg"],always_xy=True)
    x,y,_=trans.transform(*np.moveaxis(xyz,-1,0))
    xy=np.stack((x,y),axis=-1)
    selected={}
    for arm in ARMS:
        if arm=="gec":
            image=focused
        else:
            image=np.full(plane.shape,np.nan)
            image[published_core]=samples[arm]
        z=score_grid(image,measured,core,ring)
        selected[arm]=alerts(z,core,xy)
    scratch.mkdir(exist_ok=True,parents=True)
    out=scratch/"radar_rankings.npz"
    with out.open("xb") as f:
        np.savez_compressed(f,xy_core=xy[core], **selected)
    summary=dict(case=spec["case"],radar=radar,gec=focused_info,grid_shape=list(plane.shape),cell_step_m=SPACING_M,
        nominal_geometry_cells=int(published_core.sum()),common_actual_signal_cells=int(measured.sum()), independent_of_optical_cells=int(core.sum()),
        common_umbra_plane_across_all_arms=True,rankings_sha256=sha256(out.read_bytes()).hexdigest(),
        source_spec_sha256=sha256((HERE/"source.json").read_bytes()).hexdigest(), optical_positions_read=False,
        all_footprint_ranking_no_optical_mask=True, classical_scores={k:dict(candidates=len(v),cutoff4=int((v[:,0]>=4.).sum()))
                    for k,v in selected.items()},formal_confirmation_scored=False)
    save(HERE/"radar_lock.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("scratch",type=Path)
    a=p.parse_args()
    lock(a.project,a.scratch)