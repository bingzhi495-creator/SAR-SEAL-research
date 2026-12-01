"""Compare three pixel representations at the same historical civilian reference sites."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
import zlib

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.spatial import cKDTree
from shapely import covers,from_wkb,points
from shapely.geometry import Point
from tifffile import TiffFile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=Path("D:/SAR_PUBLIC_RD_CONTINUATION_20261201")
FOCUS=DATA/"october_focus_reference/private"
GRID=DATA/"october_independent_pass/private"
ARCHIVE=DATA/"independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip"
TILES=DATA/"october_focus_scale/native_cache"
sys.path.insert(0,str(ROOT/"october_reference_scoring"))
from score import collect,read_instrument,references,digest
sys.path.insert(0,str(ROOT/"october_focus_reference"))
from grd import read as read_public_bytes
sys.path.insert(0,str(ROOT/"tools_local"))
from pyproj import Transformer

FORWARD=Transformer.from_crs(4326,3035,always_xy=True)
BACK=Transformer.from_crs(3035,4326,always_xy=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(name,data):
    (HERE/name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


class Product:
    def __init__(self,record):
        self.name=record["product"]
        self.folder=FOCUS/self.name
        self.url=record["measurement_url"]
        self.suffix=self.name[-4:]
        self.hdr=(self.folder/"tiff_head.bin").read_bytes()
        self.xmlfile=self.folder/"annotation_vv.xml"
        self.xml=ET.parse(self.xmlfile)
        assert self.xml.findtext(".//adsHeader/polarisation")=="VV" and record["absolute_orbit"]==56269
        assert record["datatake_hex"]=="06E3F0" and record["native_pixel_spacing_m"]==[10.,10.]
        assert self.name in self.url and self.url.endswith("/measurement/iw-vv.tiff")
        receipts=read_json(ROOT/"october_independent_pass/product_xml.json")["sources"]
        receipt,=[v for v in receipts if v["product"]==self.name and v["member"]=="annotation/iw-vv.xml"]
        assert digest(self.xmlfile)==receipt["sha256"]
        with TiffFile(BytesIO(self.hdr)) as handle:
            page=handle.pages[0]
            self.height,self.width=page.shape
            self.h,self.w=page.tilelength,page.tilewidth
            self.ncols=(self.width+self.w-1)//self.w
            self.offsets=tuple(page.dataoffsets);self.sizes=tuple(page.databytecounts)
            self.predictor=int(page.predictor)
            assert page.is_tiled and int(page.compression)==8 and self.predictor in (1,2)
            assert page.dtype==np.dtype("uint16") and handle.byteorder=="<"
            assert list(page.shape)==record["native_check"]["dimensions"]
        g=self.xml.findall(".//geolocationGridPoint")
        rc=np.array([[int(q.findtext(k)) for k in ("line","pixel")] for q in g])
        ll=np.array([[float(q.findtext(k)) for k in ("longitude","latitude")] for q in g])
        y,x=np.unique(rc[:,0]),np.unique(rc[:,1])
        self.approx_rc=LinearNDInterpolator(ll,rc)
        self.native_geo=RegularGridInterpolator((y,x),ll[np.lexsort((rc[:,1],rc[:,0]))].reshape(len(y),len(x),2))

    def offsets_for_grid(self,rc,xy):
        idx=np.unique(np.linspace(0,len(rc)-1,min(80,len(rc))).astype(int))
        lon,lat=BACK.transform(*xy[idx].T)
        raw=self.approx_rc(np.column_stack((lon,lat)))
        discrete=np.rint((raw-1.5)/12).astype(int)-rc[idx]
        assert np.isfinite(raw).all() and (discrete==discrete[0]).all()
        # Reconstruct the centers independently from their native index and source annotation.
        anchors=(discrete[0]+rc[idx])*12+1.5
        pred=self.native_geo(anchors)
        test_xy=np.column_stack(FORWARD.transform(*pred.T))
        residual=np.linalg.norm(test_xy-xy[idx],axis=1).max()
        assert residual<2.,(self.suffix,residual)
        return discrete[0],float(residual)

    def path(self,index):
        old=self.folder/f"native_{index}.deflate"
        return old if old.is_file() else TILES/self.name/f"native_{index}.deflate"

    def fetch(self,index):
        path=self.path(index)
        start,size=self.offsets[index],self.sizes[index]
        data=read_public_bytes(self.url+f"?native_audit={start}",path,(start,start+size-1))
        if len(data)!=size:
            raise ValueError("Incomplete native compressed tile")

    @lru_cache(maxsize=18)
    def decoded(self,index):
        with TiffFile(BytesIO(self.hdr)) as handle:
            compressed=self.path(index).read_bytes()
            a=np.frombuffer(zlib.decompress(compressed),dtype="<u2").reshape(self.h,self.w)
            if self.predictor==2:
                a=np.cumsum(a,axis=1,dtype=np.uint16)
            b=handle.pages[0].decode(compressed,index)[0][0,:,:,0]
            assert np.array_equal(a,b)
            return a

    def tiles_for(self,r,c):
        return [i*self.ncols+j for i in range(r//self.h,(r+11)//self.h+1)
                for j in range(c//self.w,(c+11)//self.w+1)]

    def cell(self,r,c):
        buf=np.empty((12,12),dtype=np.uint16)
        for idx in self.tiles_for(r,c):
            i,j=divmod(idx,self.ncols)
            a,b=max(r,i*self.h),min(r+12,(i+1)*self.h)
            u,v=max(c,j*self.w),min(c+12,(j+1)*self.w)
            buf[a-r:b-r,u-c:v-c]=self.decoded(idx)[a-i*self.h:b-i*self.h,u-j*self.w:v-j*self.w]
        if np.any(buf==0):
            return None
        return float(buf.max())**2, float(np.square(buf,dtype=np.float64).mean())


class Part:
    def __init__(self,group,product,domain,path):
        self.group,self.product,self.domain=group,product,domain
        with np.load(path,allow_pickle=False) as data:
            mask=data["mask"]
            rc=np.argwhere(mask)
            xy=data["xy"]
            powers=data["reference"][mask]
        assert (len(rc)==len(xy)==len(powers)) and np.isfinite(powers).all() and (powers>0).all()
        offset,self.residual=product.offsets_for_grid(rc,xy)
        starts=(rc+offset)*12-4
        inside=covers(domain.buffer(-90),points(xy))
        inside&=(starts>=0).all(axis=1)&(starts[:,0]+12<=product.height)&(starts[:,1]+12<=product.width)
        self.xy=xy[inside];self.starts=starts[inside];self.power=powers[inside]
        self.tree=cKDTree(self.xy)

    def support(self,xy):
        if not self.domain.covers(Point(*xy)):
            return None
        same=np.array(self.tree.query_ball_point(xy,720),dtype=int)
        vector=self.xy[same]-xy
        d=np.linalg.norm(vector,axis=1)
        close=same[d<=240]
        ring=(d>=360)&(d<=720)
        if len(close)<9 or ring.sum()<48:
            return None
        target=close[np.argsort(d[d<=240],kind="stable")[:9]]
        angle=np.arctan2(vector[ring,1],vector[ring,0])
        indices=np.lexsort((same[ring],d[ring],angle))
        keep=np.floor((np.arange(48)+.5)*len(indices)/48).astype(int)
        back=same[ring][indices[keep]]
        return np.concatenate([target,back])


def geometric_controls(part,xy,reference_xy,rng):
    base=part.xy[part.tree.query(xy)[1]]
    pool=np.array(part.tree.query_ball_point(base,8000),dtype=int)
    pool=pool[np.linalg.norm(part.xy[pool]-base,axis=1)>=2000]
    offset=xy-base
    controls=[];locations=[]
    for idx in pool[rng.permutation(len(pool))]:
        loc=part.xy[idx]+offset
        if np.linalg.norm(reference_xy-loc,axis=1).min()<960:
            continue
        if locations and np.linalg.norm(np.asarray(locations)-loc,axis=1).min()<900:
            continue
        cells=part.support(loc)
        if cells is not None:
            locations.append(loc);controls.append(cells)
            if len(controls)==39:
                break
    return controls


def site_score(part,indices,measured):
    metrics=[measured[part.product.suffix,tuple(p)] for p in part.starts[indices]]
    if any(m is None for m in metrics):
        return None
    fine,mean=np.transpose(metrics)
    frozen=part.power[indices]
    db=lambda a,b:float(10*np.log10(a/b))
    # All routes use identical target and background cell membership.
    return {"native_peak":db(max(fine[:9]), np.median(mean[9:])),
            "mean12_peak":db(max(mean[:9]), np.median(mean[9:])),
            "frozen_peak":db(max(frozen[:9]), np.median(frozen[9:])),
            "native_and_mean12_target_mean":db(mean[:9].mean(),mean[9:].mean()),
            "frozen_target_mean":db(frozen[:9].mean(),frozen[9:].mean())}


def summarize(rows, opportunities):
    summary={}
    for method in rows[0]:
        vals=np.array([r[method] for r in rows])
        summary[method]=dict(evaluable=len(vals),median_object_contrast_db=float(np.median(vals[:,0])),
             median_matched_background_contrast_db=float(np.median(vals[:,1])),
             median_paired_object_minus_background_median_db=float(np.median(vals[:,0]-vals[:,1])),
             mean_local_rank_percent=float(vals[:,2].mean()*100),median_local_rank_percent=float(np.median(vals[:,2])*100),
             at_p_upper_le_05=int((vals[:,3]<=.05).sum()),at_rank_above_50=int((vals[:,2]>.5).sum()))
    pairs={}
    for a,b in (("native_peak","mean12_peak"),("native_peak","frozen_peak"),("mean12_peak","frozen_peak"),
                ("native_and_mean12_target_mean","frozen_target_mean")):
        delta=np.array([r[a][2]-r[b][2] for r in rows])
        tail_a=np.array([r[a][3]<=.05 for r in rows])
        tail_b=np.array([r[b][3]<=.05 for r in rows])
        pairs[a+"_minus_"+b]=dict(better=int((delta>0).sum()),same=int((delta==0).sum()),
               worse=int((delta<0).sum()),median_rank_difference_percentage_points=float(np.median(delta)*100),
               mean_rank_difference_percentage_points=float(np.mean(delta)*100),
               p05_both=int(np.sum(tail_a & tail_b)),p05_first_only=int(np.sum(tail_a & ~tail_b)),
               p05_second_only=int(np.sum(~tail_a & tail_b)),p05_neither=int(np.sum(~tail_a & ~tail_b)))
    return {"channels":summary,"within_reference_rank_comparisons":pairs,
            "controls_per_reference_distribution":dict(Counter(opportunities))}


def setup():
    dom=read_json(ROOT/"october_independent_pass/domain.json")
    domains={g:from_wkb((GRID/f"domain_{g}.wkb").read_bytes()) for g in dom["groups"]}
    assert all(digest(GRID/f"domain_{g}.wkb")==dom["private_file_commitments"][f"domain_{g}.wkb"] for g in domains)
    instrument=read_instrument(FOCUS/"matched_bursts.geojson",list(domains))
    obs,crc,n=collect(ARCHIVE,[x[1] for x in instrument.values()])
    refs,cohort=references(obs,instrument,domains,FORWARD.transform)
    assert crc=="a288d678" and n==17972911 and len(refs)==14 and cohort["inside_actual_pairs"]==16
    sources=read_json(ROOT/"october_focus_reference/grd_audit.json")["records"]
    products=[Product(row) for row in sorted(sources,key=lambda s:s["product"])]
    parts={}
    for g,d in domains.items():
        for p in products:
            f=GRID/str(g)/f"sea_{p.suffix}.npz"
            if f.is_file():
                parts[g,p.suffix]=Part(g,p,d,f)
    return dom,refs,products,parts


def case_windows(refs,products,parts):
    cases=[]; exclusions=Counter()
    for key,groups in sorted(refs.items()):
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(("20241026:"+str(key)).encode()).digest()[:8],"big"))
        admitted=False
        for g,xy in sorted(groups.items()):
            for p in products:
                part=parts.get((g,p.suffix))
                if part is None:
                    continue
                target=part.support(xy)
                if target is None:
                    continue
                controls=geometric_controls(part,xy,np.array([positions[g] for positions in refs.values() if g in positions]),rng)
                if len(controls)<19:
                    continue
                cases.append((key,xy,part,target,controls));admitted=True;break
            if admitted:
                break
        if not admitted:
            exclusions["insufficient_common_spatial_support"]+=1
    return cases,exclusions


def main():
    dom,refs,products,parts=setup()
    cases,exclusions=case_windows(refs,products,parts)
    needs=defaultdict(set)
    for _,_,part,target,controls in cases:
        for rc in part.starts[np.unique(np.concatenate([target,*controls]))]:
            needs[part.product.suffix].add(tuple(map(int,rc)))
    tasks=[]
    for p in products:
        keys=sorted({t for rc in needs[p.suffix] for t in p.tiles_for(*rc)})
        tasks.extend((p,t) for t in keys)
    intake=dict(registered_references=len(refs),geometry_admitted=len(cases),geometry_exclusions=dict(exclusions),
         random_controls_before_power=sum(len(c) for *_,c in cases),
         measured_products_with_support=sum(bool(needs[p.suffix]) for p in products),native_tiles=len(tasks),
         native_compressed_bytes=sum(p.sizes[i] for p,i in tasks),native_window_cells=sum(map(len,needs.values())),
         maximum_tie_point_forward_center_discrepancy_m=max(part.residual for part in parts.values()),
         named_sources=[p.name for p in products if needs[p.suffix]],positions_or_identifiers_exported=False)
    save("intake.json",intake)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda pair:pair[0].fetch(pair[1]),tasks))
    measured={}
    for p in products:
        for r,c in sorted(needs[p.suffix],key=lambda rc:(rc[0]//p.h,rc[1]//p.w,rc)):
            measured[p.suffix,(r,c)]=p.cell(r,c)
    rows=[];opportunities=[]
    for _,_,part,target,controls in cases:
        primary=site_score(part,target,measured)
        negative=[q for z in controls if (q:=site_score(part,z,measured)) is not None]
        if primary is None or len(negative)<19:
            exclusions["insufficient_native_nonzero_support"]+=1
            continue
        score={}
        for key,v in primary.items():
            comps=np.array([x[key] for x in negative])
            rank=(np.count_nonzero(v>comps)+.5*np.count_nonzero(v==comps))/len(comps)
            tail=(1+np.count_nonzero(comps>=v))/(1+len(comps))
            score[key]=(v,np.median(comps),rank,tail)
        rows.append(score);opportunities.append(len(negative))
    result=summarize(rows,opportunities) if rows else {}
    result.update(eligible_input_references=14,matched_evaluable_once=len(rows),exclusions=dict(exclusions),
        retained_candidate_controls=sum(opportunities),native_within_target_opportunities=1296,
        coarse_within_target_opportunities=9,background_cells=48,measurement="VV native DN squared; local power ratios only",
        domain_total_km2=dom["combined_exposure_km2"],historical_retrospective=True,blind_object_precision=None,
        per_entity_records_or_coordinates_exported=False)
    assert len(rows)+sum(exclusions.values())==14
    save("results.json",result)


if __name__=="__main__":
    main()
