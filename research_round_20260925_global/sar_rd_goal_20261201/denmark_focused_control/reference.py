"""Interpolate two-sided, class-qualified civil AIS broadcasts to the local GRD imaging time."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator,RegularGridInterpolator

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
LOCAL=OUT/"private"
TYPES={"Cargo","Passenger","Tanker","Fishing","Tug"}


def stamp(t):
    return datetime.fromisoformat(t.rstrip("Z")).replace(tzinfo=timezone.utc).timestamp()


class Grid:
    def __init__(self, xml):
        doc=ET.parse(xml)
        self.h=int(doc.findtext(".//numberOfLines"))
        self.w=int(doc.findtext(".//numberOfSamples"))
        data=sorted((int(p.findtext("line")),int(p.findtext("pixel")),float(p.findtext("longitude")),
                     float(p.findtext("latitude")),stamp(p.findtext("azimuthTime"))) for p in doc.findall(".//geolocationGridPoint"))
        values=np.array(data)
        yy,xx=np.unique(values[:,0]),np.unique(values[:,1])
        if len(data)!=len(yy)*len(xx) or (yy[0],xx[0],yy[-1],xx[-1])!=(0,0,self.h-1,self.w-1):
            raise ValueError("Annotations lack a complete rectangular ground grid")
        self.mid=(stamp(doc.findtext(".//productFirstLineUtcTime"))+stamp(doc.findtext(".//productLastLineUtcTime")))/2
        grid=values[:,2:].reshape(len(yy),len(xx),3)
        self.forward=RegularGridInterpolator((yy,xx),grid,bounds_error=False,fill_value=np.nan)
        self.inverse=LinearNDInterpolator(values[:,2:4],values[:,:2],fill_value=np.nan)
        mesh=np.stack(np.meshgrid((yy[1:]+yy[:-1])/2,(xx[1:]+xx[:-1])/2,indexing="ij"),axis=-1).reshape(-1,2)
        err=np.linalg.norm(self.inverse(self.forward(mesh)[:,:2])-mesh,axis=1)
        self.inverse_max_error_px=float(err.max())

    def local_time(self, lonlat):
        rc=self.inverse(np.asarray(lonlat)[None,:])[0]
        if not np.isfinite(rc).all():
            return None
        # Invert the actual bilinear cell map; triangulation gives the initial estimate.
        for _ in range(3):
            if not (0<=rc[0]<self.h-1 and 0<=rc[1]<self.w-1):
                return None
            pos=self.forward(rc[None,:])[0]
            dy=-.25 if rc[0]+.25>self.h-1 else .25
            dx=-.25 if rc[1]+.25>self.w-1 else .25
            ys,xs=self.forward(np.asarray([rc+[dy,0],rc+[0,dx]]))[:,:2]
            jac=np.column_stack(((ys-pos[:2])/dy,(xs-pos[:2])/dx))
            rc+=np.linalg.solve(jac,lonlat-pos[:2])
        out=self.forward(rc[None,:])[0]
        if not np.isfinite(out).all() or np.max(np.abs(out[:2]-lonlat))>1e-7:
            return None
        return float(out[2])


def bracket(records, when, limit):
    left=[p for p in records if 0<=when-p[0]<=limit]
    right=[p for p in records if 0<=p[0]-when<=limit]
    if not left or not right:
        return None
    t,role,lo,la=left[-1]
    u,_,x,y=right[0]
    fraction=(when-t)/(u-t) if u>t else 0.
    return role,np.array([lo+(x-lo)*fraction,la+(y-la)*fraction])


def position(records,grid,limit):
    when=grid.mid
    # A nearby actual broadcast supplies only a starting point, avoiding a midpoint-bracketing selection bias.
    start=min(records,key=lambda p:abs(p[0]-when))
    when=grid.local_time(np.asarray(start[2:]))
    if when is None:
        return None
    for _ in range(4):
        v=bracket(records,when,limit)
        if v is None:
            return None
        role,ll=v
        new=grid.local_time(ll)
        if new is None:
            return None
        if abs(new-when)<.01:
            return role,ll.tolist()
        when=new
    return None


def run():
    grid=Grid(LOCAL/"annotation.xml")
    reports=defaultdict(set)
    cols=["# Timestamp","Type of mobile","MMSI","Latitude","Longitude","Ship type"]
    archive=ROOT/"new_public_intake/private/aisdk-2024-04-03.zip"
    with ZipFile(archive) as zipfile:
        member,=[n for n in zipfile.namelist() if n.endswith(".csv")]
        with zipfile.open(member) as stream:
            for df in pd.read_csv(stream,dtype=str,usecols=cols,chunksize=160000,keep_default_na=False,encoding="utf-8-sig",encoding_errors="replace"):
                t=df["# Timestamp"]
                ok=t.between("03/04/2024 05:23:00","03/04/2024 05:27:00") & df["Ship type"].isin(TYPES) & df["Type of mobile"].isin(("Class A","Class B"))
                for tm,kind,vessel,a,b in df.loc[ok,["# Timestamp","Ship type","MMSI","Longitude","Latitude"]].itertuples(index=False,name=None):
                    try:
                        lo,la=float(a),float(b)
                    except ValueError:
                        continue
                    if not vessel.isdigit() or not (-180<=lo<=180 and -90<=la<=90):
                        continue
                    stamp_s=datetime.strptime(tm,"%d/%m/%Y %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
                    reports[vessel].add((stamp_s,kind,lo,la))
    aggregate={}
    for limit in (30,60):
        refs=[]
        conflict_ids=0
        for samples in reports.values():
            records=sorted(samples)
            if len({r[0] for r in records})!=len(records):
                conflict_ids+=1
                continue
            pos=position(records,grid,limit)
            if pos:
                refs.append(pos)
        (LOCAL/f"anonymous_{limit}.json").write_text(json.dumps(refs),encoding="utf8")
        aggregate[str(limit)]=dict(count=len(refs),ship_types=dict(Counter(p[0] for p in refs)),
                                   conflicts_excluded_in_archive_time_window=conflict_ids)
    (OUT/"reference.json").write_text(json.dumps(dict(bracket_seconds=aggregate,earliest_product_match="raw-time midpoint in GRDH slice",
        forward_inverse_grid_initial_max_pixel_error=grid.inverse_max_error_px,per_position_roundtrip_tolerance_deg=1e-7),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
