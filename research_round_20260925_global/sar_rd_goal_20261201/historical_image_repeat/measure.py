"""Independent earlier-pass peak measurements. Only offline public VH image tiles are read."""
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import warnings
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ["SAR_RD_PUBLIC_RESEARCH_ROOT"])
DATA=Path(os.environ["SAR_RD_DATA_ROOT"])
CACHE=DATA/HERE.name
ARCHIVE=Path(os.environ["SAR_RD_ARCHIVE_BACKGROUND"])
DAYS=("20200824","20200910")
TEACH=HERE.parent/"paired_dense_teacher"
sys.path.insert(0,str(ROOT/"archive_background"))
from raster import VH
sys.path.insert(0,str(HERE.parent/"focused_rd_agreement"))
from agree import reference,locate

def read(path):
    return json.loads(path.read_bytes())

def put(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")

class OfflineVH(VH):
    def __init__(self,part,epsg):
        folder=ARCHIVE/part["product"]
        assert (folder/"vh.xml").is_file() and (folder/"tiff_head.bin").is_file()
        super().__init__(part,epsg,cache=ARCHIVE)
        self.queried=set();self.missing=set()

    def obtain(self,tile):
        p=self.folder/(str(tile)+".deflate")
        if not p.is_file() or p.stat().st_size!=self.pg.databytecounts[tile]:
            raise RuntimeError("Cannot use unavailable local tile")
        return p

    def observed(self,e,n,offs):
        y,x,ok=self.native_locations(e,n,offs)
        yy,xx=y%self.th,x%self.tw
        ok&=(yy>=3)&(xx>=3)&(yy<self.th-3)&(xx<self.tw-3)
        ids=np.where(ok,(y//self.th)*self.cols+x//self.tw,-1)
        out=np.full(y.shape,np.nan,dtype="f4")
        for tile in map(int,np.unique(ids[ok])):
            self.queried.add(tile)
            if not (self.folder/(str(tile)+".deflate")).is_file():
                self.missing.add(tile);continue
            rows,cols=np.where(ids==tile)
            db=self.tile(tile)[0][yy[rows,cols],xx[rows,cols]]
            out[rows,cols]=np.where(db>-998,db,np.nan)
        return out

def offsets():
    y,x=np.mgrid[-8:9,-8:9]
    inner=np.stack([x.ravel(),y.ravel()],axis=1)*20
    r=(inner**2).sum(1)
    keep=np.flatnonzero(r<=160**2)
    inner=inner[keep[np.argsort(r[keep],kind="stable")]]
    angle=np.arange(24)*2*np.pi/24
    ring=np.concatenate([np.stack((rad*np.cos(angle),rad*np.sin(angle)),axis=1) for rad in (240,300,360)])
    return inner,np.vstack((inner,ring))

def moments(pair,inner):
    # Distances in a common UTM grid; both passes select the maximum separately.
    n=len(inner); common=np.isfinite(pair[:,:,:n]).all(0)
    rings=pair[:,:,n:];ok=(common.mean(1)>=.9)&(np.isfinite(rings).mean(2)>=.9).all(0)
    inds=np.argmax(np.where(common[None,:,:],pair[:,:,:n],-np.inf),axis=2)
    scores=np.take_along_axis(pair[:,:,:n],inds[:,:,None],2)[:,:,0]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="All-NaN slice encountered")
        contrast=scores-np.nanmedian(rings,axis=2)
    pos=inner[inds]
    dist=np.linalg.norm(pos[0]-pos[1],axis=1)
    flipped=np.linalg.norm(pos[0]+pos[1],axis=1)
    result=np.column_stack((contrast.T,dist,flipped))
    result[~ok]=np.nan
    return result

def lattice(day,aff):
    folder=DATA/"dense_later_replay"/day
    all_xy=[]
    counted=0
    for name in read(folder/"grid.json")["files"]:
        tile=np.load(folder/name)
        r,c,h,w=map(int,tile["core"])
        start_r,start_c=map(int,name[:-4].split("_"))
        mask=tile["domain"][r:r+h,c:c+w]
        counted+=int(mask.sum())
        # Include each kilometre-grid point by the 20-m cell that contains it.
        left,top=aff*(start_c,start_r);right,bottom=aff*(start_c+w,start_r+h)
        east,north=np.meshgrid(np.arange(np.ceil(left/1000),np.ceil(right/1000))*1000,
                    np.arange(np.floor(bottom/1000)+1,np.floor(top/1000)+1)*1000)
        col,row=np.floor((~aff)*(east.ravel(),north.ravel())).astype(int)
        assert ((col>=start_c)&(col<start_c+w)&(row>=start_r)&(row<start_r+h)).all()
        keep=mask[row-start_r,col-start_c]
        all_xy.extend(zip(east.ravel()[keep],north.ravel()[keep]))
        tile.close()
    assert len(set(all_xy))==len(all_xy)
    return np.asarray(all_xy),counted

def anchors(day):
    refs,aff,inv=reference.reference(day,DATA)
    refs=[r for r in refs if r[-1]]
    old=read(TEACH/f"scores_{day}.json")["full_supported"]
    assert Counter(r[2] for r in refs)==old["roles"]
    cut=read(TEACH/"thresholds.json")["locks"]["ordinary"]["cal_recall80"]
    with np.load(DATA/"paired_dense_teacher"/(day+"_calls.npz")) as z:
        calls=z["ordinary"];calls=calls[calls[:,0]>=cut]
    assert np.all(calls[1:,0]<=calls[:-1,0])
    pos=locate(calls,aff,inv)
    proj=reference.common(day)[-2]
    xyz=np.stack([r[1] for r in refs])
    lo=np.rad2deg(np.arctan2(xyz[:,1],xyz[:,0]))
    la=np.rad2deg(np.arctan2(xyz[:,2],np.hypot(xyz[:,0],xyz[:,1])))
    rx=np.column_stack(proj.transform(lo,la))
    cx=np.column_stack(aff*(calls[:,2]+.5,calls[:,1]+.5))
    wx,cells=lattice(day,aff)
    assert abs(cells*.0004-old["area_km2"])<1.e-8
    return np.vstack((rx,cx,wx)),(len(rx),len(cx),len(wx)),refs,pos,old

def run(day):
    assert day in DAYS
    spatial,counts,_,_,_=anchors(day)
    inv=read(ARCHIVE/f"inventory_{day}.json")
    assert inv["epsg"]==32631
    current=inv["current"]; t0=datetime.fromisoformat(current["start"].replace("Z","+00:00"))
    groups=[];calendar=[]
    for group,days_before in zip(inv["cycles"],(12,24)):
        assert group["nominal_days_before"]==days_before
        parts=[]
        for part in group["parts"]:
            t=datetime.fromisoformat(part["start"].replace("Z","+00:00"))
            assert (t0.date()-t.date()).days==days_before and t0.strftime("%Y%m%d")==day
            assert current["absolute_orbit"]-part["absolute_orbit"]==175*(days_before//12)
            assert all(current[k]==part[k] for k in ("platform","orientation","relative_orbit"))
            parts.append(OfflineVH(part,inv["epsg"]))
        calendar.append(dict(day=t.strftime("%Y%m%d"),lag_days=days_before,absolute_orbit=part["absolute_orbit"],
                        relative_orbit=part["relative_orbit"],slices=len(parts)))
        groups.append(parts)
    assert len(groups)==len(inv["cycles"])==2 and len(set(q["absolute_orbit"] for q in calendar))==2
    order=np.lexsort((spatial[:,0],np.floor(spatial[:,1]/5000)))
    values=np.empty((len(order),4))
    inner,offs=offsets()
    for i in range(0,len(order),96):
        subset=order[i:i+96];east,north=spatial[subset].T
        pair=[]
        for parts in groups:
            value=np.full((len(subset),len(offs)),np.nan,dtype="f4")
            for part in parts:
                image=part.observed(east,north,offs)
                np.copyto(value,image,where=~np.isfinite(value))
            pair.append(value)
        values[subset]=moments(np.stack(pair),inner)
    np.savez_compressed(CACHE/(day+".npz"),values=values,counts=counts,xy=spatial)
    put(HERE/("observed_"+day+".json"),dict(day=day,archive=calendar,reference_anchors=counts[0],current_report_anchors=counts[1],
        supported_sea_lattice=counts[2],native_tile_stats_by_date=[dict(tiles_requested=sum(len(a.queried) for a in g),tiles_missing=sum(len(a.missing) for a in g)) for g in groups],
        grid_spacing_m=20,inner_samples=len(inner),ring_samples=len(offs)-len(inner),calibration="relative power contrast, no absolute radiometry",prior_labels_read=False))

if __name__=="__main__":
    for d in DAYS:run(d)
