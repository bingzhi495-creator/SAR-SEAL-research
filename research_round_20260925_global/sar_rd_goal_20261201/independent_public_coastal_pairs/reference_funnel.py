"""Explain the retrospective nominal-to-measured Finnish reference denominator using anonymous stage counts."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Transformer
from scipy.interpolate import LinearNDInterpolator,RegularGridInterpolator
import shapely
from shapely.geometry import Point,shape

from finland import PRODUCT,epoch,load_day
from focused_fixed import eligible_facilities
from locked_association import bracket
from screen import HERE,read,write,masks,list_raw


STAGES=("nominal_finnish_burst_water","available_GRD_and_IW_native_footprint",
        "nearest_120m_cell_within_saved_lattice","all_four_subpoints_in_finnish_burst_water",
        "nearest_cell_common_positive_power","all_nine_adjacent_cells_are_valid",
        "also_has_at_least_100_background_cells","actual_core_polygon")


class Annotation:
    def __init__(self,path):
        doc=ET.parse(path)
        nodes=np.asarray(sorted(tuple(float(n.findtext(k)) for k in ("line","pixel","longitude","latitude"))
                                        for n in doc.findall(".//geolocationGridPoint")))
        self.axes=[np.unique(nodes[:,i]) for i in (0,1)]
        self.fwd=RegularGridInterpolator(self.axes,nodes[:,2:].reshape(len(self.axes[0]),len(self.axes[1]),2))
        self.inv=LinearNDInterpolator(nodes[:,2:],nodes[:,:2])
        self.swaths={}
        for q in doc.findall(".//swathMerge"):
            v,=q.findall("swathBoundsList/swathBounds")
            self.swaths[q.findtext("swath")]=[float(v.findtext(k)) for k in
                ("firstAzimuthLine","firstRangeSample","lastAzimuthLine","lastRangeSample")]

    def native(self,ll):
        rc=self.inv(np.asarray(ll,dtype=float).reshape(-1,2))
        bounds=np.asarray([[a[0],a[-1]] for a in self.axes])
        inside=np.isfinite(rc).all(axis=1)&(rc>=bounds[:,0]+.2).all(axis=1)&(rc<=bounds[:,1]-.2).all(axis=1)
        if inside.any():
            t=rc[inside]
            for _ in range(3):
                j=np.stack([(self.fwd(t+d)-self.fwd(t-d))/.2 for d in ([.1,0],[0,.1])],axis=-1)
                t+=np.linalg.solve(j,(np.asarray(ll).reshape(-1,2)[inside]-self.fwd(t))[...,None])[...,0]
            rc[inside]=t
        rc[~inside]=np.nan
        return rc


def resources(data):
    private=data/"finnish_full_water/private";single=data/"finnish_independent_sea/private"
    catalog=read(data/HERE.name/"matched.geojson")["features"]
    lookup={f["properties"]["index"]:f for f in catalog}
    water=masks(data/HERE.name,data)["FIN"]
    conv=Transformer.from_crs(3035,4326,always_xy=True)
    xml={p.parent.name[-4:]:Annotation(p) for p in (single/"official_xml").glob("*/annotation_vv.xml")}
    modules=HERE.parent/"finnish_full_water"
    blind=read(modules/"blind.json")
    resources={}
    for grouptext in blind["by_group"]:
        group=int(grouptext)
        module=modules if group!=3 else HERE.parent/"finnish_independent_sea"
        base=private if group!=3 else single
        grid=read(module/f"grid_{group}.json")
        region=shape(lookup[group]["geometry"]).intersection(water)
        target=read(module/(f"signal_{group}.json" if group!=3 else "signal.json"))
        midpoint=(epoch(target["first_utc"])+epoch(target["last_utc"]))/2
        lattices={}
        for part in grid["parts"]:
            k=part["suffix"]
            with np.load(base/str(group)/("sea_"+k+".npz")) as f:
                m,c,xy=f["mask"],f["core"],f["xy"]
            if not m.any():continue
            selected=np.linspace(0,len(xy)-1,min(40,len(xy)),dtype=int)
            rc=xml[k].native(np.column_stack(conv.transform(*xy[selected].T)))
            idx=np.column_stack(np.nonzero(m))[selected]
            offsets=np.rint((rc-1.5)/12).astype(int)-idx
            assert np.isfinite(rc).all() and len(np.unique(offsets,axis=0))==1
            lattices[k]=m,c,offsets[0]
        poly=shapely.from_wkb((private/f"domain_{group}.wkb").read_bytes())
        resources[group]=(region,lookup[group]["properties"]["swath"],midpoint,lattices,poly)
    return blind,xml,resources


def progress(ll,region,swath,grids,poly,xml,transform):
    status=0
    for k,source in xml.items():
        rc=source.native(ll)[0]
        b=np.asarray(source.swaths[swath])
        if not np.isfinite(rc).all() or not (np.all(rc>=b[:2]) and np.all(rc<=b[2:])):continue
        status=max(status,1)
        if k not in grids:continue
        mask,core,offset=grids[k]
        absolute=np.rint((rc-1.5)/12).astype(int)
        row,col=absolute-offset
        if row<0 or col<0 or row>=mask.shape[0] or col>=mask.shape[1]:continue
        status=max(status,2)
        probe=absolute*12+1.5+np.asarray([[-3,-3],[-3,3],[3,-3],[3,3]])
        subloc=source.fwd(probe)
        good=all(region.contains(Point(v)) for v in subloc)
        if not good:
            assert not mask[row,col]
            continue
        status=max(status,3)
        if not mask[row,col]:continue
        status=max(status,4)
        padded=np.pad(mask,6)
        rr,cc=row+6,col+6
        nine=bool(padded[rr-1:rr+2,cc-1:cc+2].all())
        ring=int(padded[rr-6:rr+7,cc-6:cc+7].sum())-int(padded[rr-2:rr+3,cc-2:cc+3].sum())
        assert core[row,col]==(nine and ring>=100)
        if nine:status=max(status,5)
        if nine and ring>=100:status=max(status,6)
    inside=poly.covers(Point(*transform.transform(*ll)))
    # Polygon membership is authoritative. Nearest lattice centre is an extra descriptive test.
    return status,inside


def run(project,data):
    cache=data/HERE.name
    blind,xml,resources_=resources(data)
    tracks,types,_=load_day(cache)
    water=masks(cache,data)["FIN"]
    raw=list_raw(project,data)[PRODUCT].intersection(water)
    nominal=bracket(tracks["receiver"],(epoch("2021-09-22T15:49:39Z")+epoch("2021-09-22T15:50:12Z"))/2,30)
    parent={k for k,ll in nominal.items() if raw.covers(Point(ll))}
    facilities=eligible_facilities(cache)
    trans=Transformer.from_crs(4326,3035,always_xy=True)
    all_groups={}
    for group,(region,sw,t,grids,poly) in resources_.items():
        obs=bracket(tracks["receiver"],t,30)
        sites=[(("ais",k),ll) for k,ll in obs.items()]
        sites += [(("fixed",i),(pt.x,pt.y)) for i,(_,pt) in enumerate(facilities)]
        values={}
        for (kind,key),ll in sites:
            if not region.covers(Point(ll)):continue
            s,inside=progress(ll,region,sw,grids,poly,xml,trans)
            values[kind,key]=(s,inside)
        all_groups[group]=values
    result={}
    for scope,meta in blind["cohorts"].items():
        groups=meta["groups"]
        role={}
        for kind in ("all_broadcasts","confirmed_civilian","historical_facilities"):
            chosen=defaultdict(list)
            for g in groups:
                for (obj,k),state in all_groups[g].items():
                    if (kind=="historical_facilities" and obj=="fixed") or (obj=="ais" and (kind=="all_broadcasts" or kind=="confirmed_civilian" and k in types)):
                        chosen[k].append(state)
            stats={}
            for j,s in enumerate(STAGES):
                test=lambda value:(value[0]>=j if j<len(STAGES)-1 else value[1])
                admitted={k for k,rows in chosen.items() if any(test(v) for v in rows)}
                stats[s]=dict(unique=len(admitted),group_contacts=sum(test(v) for rows in chosen.values() for v in rows))
                if kind=="confirmed_civilian":stats[s]["classes"]=dict(Counter(types[k] for k in admitted))
            role[kind]=stats
        result[scope]=role
    return dict(source_receiver_bracket_s_each_side=30,
        parent_water_midpoint=dict(all_broadcasts=len(parent),confirmed_civilian=sum(k in types for k in parent),
                                   historical_facilities=sum(raw.covers(pt) for _,pt in facilities)),
        rules="Each echo group uses its own measured first/last midpoint; a key or facility is counted once per scope. A source point must be in the native GRD sub-swath bounds before examining its nearest 12-native-pixel lattice centre. Four subpoints, intensity and local background checks reproduce the saved masks; final exact projected core polygon is independent of nearest-centre rounding.",
        sampling_offset_check="For every nonempty GRD part, up to 40 evenly spaced retained positions independently inverted to exactly the same native row/column grid origin.",
        counts=result)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();write(HERE/"reference_funnel.json",run(a.project,a.data))

