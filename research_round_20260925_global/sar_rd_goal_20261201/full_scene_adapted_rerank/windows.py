"""Extract physically co-registered full RD windows on every candidate in the declared sea."""
from collections import Counter
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.special import expit, logit
import shapely
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent/"ossdd_adaptation").is_dir() else Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201")
DATA = Path("D:/SAR_PUBLIC_RD_CONTINUATION_20261201/full_scene_adapted_rerank/private")
sys.path.insert(0,str(ROOT/"ossdd_adaptation"))
import adapt
from target import Grid, power, window
sys.path.insert(0,str(ROOT/"combined_rd_models"))
from inputs import get_truth, map_scope
from fuse import fixed, select
from mosaic import Affine, Transformer, focused_path, sources
from paired_detector.frontier import summarize
from score_ground import curve, mark_scene, read_predictions, xyz
CAL,TEST="20200719","20200724"
READ,WRITE=adapt.read,adapt.write


class MosaicWindows:
    def __init__(self,day):
        base=ROOT/("combined_rd_models" if day==CAL else "teacher_direct_rd")/"private"/day
        info=READ(focused_path(day)/"image.json")
        self.support=np.load(base/"support.npy",mmap_mode="r")
        self.db=np.load(base/"raw/VH_dB.npy",mmap_mode="r")
        assert self.support.shape==self.db.shape==tuple(info["shape"])
        self.aff=~Affine(*info["affine"])
        self.utm=Transformer.from_crs(4326,info["epsg"],always_xy=True)
        self.scale=np.pi*6371008.8/180
        self.lookup=np.power(10.,np.arange(-160,161)/10).astype("float32")

    def sample(self,lat,lon):
        east=self.scale*np.cos(np.deg2rad(lat))
        dlon,dlat=317.5/east,317.5/self.scale
        corners=np.array([[-1,1],[1,1],[-1,-1],[1,-1]])
        col,row=self.aff*self.utm.transform(lon+corners[:,0]*dlon,lat+corners[:,1]*dlat)
        col,row=col-.5,row-.5
        h,w=self.db.shape
        c0,c1=int(np.floor(col.min())),int(np.ceil(col.max()))+1
        r0,r1=int(np.floor(row.min())),int(np.ceil(row.max()))+1
        if c0<0 or r0<0 or c1>w or r1>h:
            return None
        support=np.asarray(self.support[r0:r1,c0:c1])>0
        if not support.any():
            return None
        grid=np.linspace(0,1,128)
        def interpolate(v,offset):
            top=v[0]+grid*(v[1]-v[0])
            bottom=v[2]+grid*(v[3]-v[2])
            return (top[None,:]+grid[:,None]*(bottom-top)[None,:]-offset).astype("float32")
        maps=interpolate(col,c0),interpolate(row,r0)
        if not support.all() and cv2.remap(support.astype("float32"),*maps,cv2.INTER_LINEAR).min()<1:
            return None
        db=self.db[r0:r1,c0:c1]
        assert np.isfinite(db[support]).all() and np.abs(db[support]).max()<=160
        raw=self.lookup[160+db.astype("int16")]
        return window(raw,maps)


def extract(day):
    area,signals,_=sources(day)
    registered=READ(area/"selection.json")
    domain=shape(READ(area/"water_ne.geojson")["features"][0]["geometry"])
    pieces={str(v["properties"]["id"]):shape(v["geometry"]) for v in READ(area/"searchable.geojson")["features"]}
    path=ROOT/"rolling_proposals/expanded"/day/"private/zero100.json" if day==CAL else area/"base_zero100.json"
    proposals=read_predictions(SimpleNamespace(predictions=path,format="projected"))
    assert set(registered["chart_ids"])==set(proposals)==set(pieces)
    keys=[re.search(r"VD_(\d+)_rescaled",p.name)[1] for p in sorted((signals/"native").glob("*-vh-*-VD_*_rescaled.npy"))]
    assert len(keys)==len(pieces) and set(keys)==set(pieces)
    mosaic=MosaicWindows(day)
    arrays={k:[] for k in ("base","pos","tile","support","rank")}
    for key in keys:
        geom=Grid(signals/"native"/f"DB_OPENSAR_VD_{key}.xml")
        scores,cy,cx=np.asarray(proposals[key]).reshape(-1,3).T
        la,lo=geom.geo(cx,cy)
        pts=shapely.points(lo,la)
        inds=np.flatnonzero(shapely.covers(pieces[key],pts)&shapely.covers(domain,pts))
        if not len(inds):
            continue
        raw=power(signals/"images"/(key+".npy"))
        windows,codes=[],[]
        for i in inds:
            grid=geom.grid(cx[i],cy[i])
            val=window(raw,grid) if grid is not None else None
            kind=1
            if val is None:
                val=mosaic.sample(la[i],lo[i])
                kind=2 if val is not None else 0
            windows.append(val if val is not None else np.zeros((32,32),np.float32))
            codes.append(kind)
        arrays["base"].append(scores[inds])
        arrays["pos"].append(np.stack([xyz(la[i],lo[i]) for i in inds]))
        arrays["tile"].append(np.full(len(inds),int(key)))
        arrays["support"].append(np.asarray(codes,dtype=np.uint8))
        arrays["rank"].append(adapt.ranks(np.stack(windows)))
    q={k:np.concatenate(v) for k,v in arrays.items()}
    assert len(q["base"])==READ(ROOT/"combined_rd_models"/f"streams_{day}.json")["box_with_cross_crop_repeats"]
    np.savez(DATA/(day+".npz"),**q)
    counts=Counter(q["support"].tolist())
    return q,dict(charts=len(keys),all_boxes=sum(map(len,proposals.values())),on_sea=len(q["base"]),
                  native_640m=counts[1],mosaic_640m=counts[2],original_score_fallback=counts[0])

