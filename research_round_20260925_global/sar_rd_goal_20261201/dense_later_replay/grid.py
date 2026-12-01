"""Build complete 20 m water grids for two public historical acquisitions."""
import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.ndimage import map_coordinates

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"ossdd_dense_detector"),str(ROOT/"teacher_direct_rd"),str(ROOT)]
import scan
from mosaic import inverse_bilinear
from rc_geolocation import ChipGeometry

DATES={"20200824":187,"20200910":301}
NATIVE_TAGS={"metadata","SARData","SARProduct","SLCSwath","ProcessingData","Corner_Coord",
             "SARData_Line","SARData_Sample","Latitude","Longitude"}

def common(day):
    Affine,Transformer,_,_,shape,transform,_=scan.geolibs()
    folder=ROOT/"later_acquisitions"/day/"private"
    feature,=scan.read(folder/"water_ne.geojson")["features"]
    water=shape(feature["geometry"])
    epsg=32631
    forward=Transformer.from_crs(4326,epsg,always_xy=True)
    inverse=Transformer.from_crs(epsg,4326,always_xy=True)
    sea=transform(forward.transform,water)
    bounds=np.array(sea.bounds)
    # Add a guard around the exposed sea so the local filters can use their fixed halo.
    west,south=np.floor(bounds[:2]/20)*20-600
    east,north=np.ceil(bounds[2:]/20)*20+600
    grid=Affine(10,0,west,0,-10,north)
    dims=(int((north-south)/10),int((east-west)/10))
    return folder,feature,water,sea,grid,dims,forward,inverse

def raster(day,cache):
    folder,feature,water,sea,grid,dims,forward,inverse=common(day)
    ids=sorted(scan.read(folder/"selection.json")["chart_ids"],key=int)
    shapes=scan.read(folder/"native_shapes.json")
    assert len(ids)==DATES[day] and set(ids)==set(shapes)
    arr=np.lib.format.open_memmap(cache/"cells10.npy",mode="w+",dtype=np.int16,shape=(*dims,3))
    native=np.indices((512,512))
    counts=[]
    checks=[]
    for chart in ids:
        xml=ET.parse(folder/"native"/f"DB_OPENSAR_VD_{chart}.xml").getroot()
        assert {v.tag for v in xml.iter()}==NATIVE_TAGS
        geo=ChipGeometry.from_metadata(xml,ROOT/"engineering_local/safe_annotations",shapes[chart])
        rd=np.load(folder/"images"/(chart+".npy"),allow_pickle=False)
        focused=np.load(ROOT/"later_paired_focus/private"/day/(chart+".npy"),allow_pickle=False)
        assert rd.shape==focused.shape==(512,512) and np.isfinite(rd).all() and np.isfinite(focused).all()
        valid=geo.valid(geo.pulse(native[0]),native[1]) & (rd>0) & (focused>0)
        if not valid.any():
            counts.append(0)
            continue
        xx,yy=(~grid)*forward.transform(geo.longitudes,geo.latitudes)
        top=max(0,int(np.floor(yy.min()))-2)
        bottom=min(dims[0],int(np.ceil(yy.max()))+3)
        left=max(0,int(np.floor(xx.min()))-2)
        right=min(dims[1],int(np.ceil(xx.max()))+3)
        if top>=bottom or left>=right:
            counts.append(0)
            continue
        row,col=np.mgrid[top:bottom,left:right]
        lon,lat=inverse.transform(*(grid*(col+.5,row+.5)))
        y,x=inverse_bilinear(geo,lat,lon)
        iy,ix=np.clip(y.astype(int),0,510),np.clip(x.astype(int),0,510)
        ok=(y>=0)&(x>=0)&(y<511)&(x<511)&valid[iy,ix]&valid[iy+1,ix]&valid[iy,ix+1]&valid[iy+1,ix+1]
        r,c,y,x=row[ok],col[ok],y[ok],x[ok]
        counts.append(len(r))
        if not len(r):
            continue
        la,lo=geo.geo(y[::100],x[::100])
        cc,rr=(~grid)*forward.transform(lo,la)
        checks.append(float(np.hypot(cc-c[::100]-.5,rr-r[::100]-.5).max()))
        margin=(1+np.floor(64*np.minimum.reduce((x,y,511-x,511-y)))).astype("i2")
        keep=margin>arr[r,c,0]
        rr,cc=r[keep],c[keep]
        for j,band in enumerate((rd,focused),start=1):
            vals=map_coordinates(band,(y[keep],x[keep]),order=1,prefilter=False)
            assert np.all(vals>0)
            arr[rr,cc,j]=np.rint(20*np.log10(vals)).astype("i2")
        arr[rr,cc,0]=margin[keep]
    arr.flush()
    assert max(checks)<.01
    scan.dump(cache/"raster.json",dict(date=day,registered=len(ids),projected_charts=sum(n>0 for n in counts),
              sampled_pixel_visits=sum(counts),max_forward_residual_10m_pixels=max(checks),dimensions=dims,
              epsg=32631))
    print(day,len(ids),sum(n>0 for n in counts),flush=True)

def blocks(day,cache):
    from dense import normalize
    Affine,_,geometry_mask,box,_,_,prep=scan.geolibs()
    _,feature,_,sea,grid,dims,_,_=common(day)
    arr=np.load(cache/"cells10.npy",mmap_mode="r",allow_pickle=False)
    assert arr.shape==(*dims,3)
    base=grid*Affine.scale(2)
    boundary=prep(sea)
    h,w=np.array(dims)//2
    names=[]
    cells=0
    for r in range(0,h,scan.CHUNK):
        for c in range(0,w,scan.CHUNK):
            rend=min(h,r+scan.CHUNK)
            cend=min(w,c+scan.CHUNK)
            if not boundary.intersects(box(*(base*(c,rend)),*(base*(cend,r)))):
                continue
            r0,c0=max(0,r-scan.HALO),max(0,c-scan.HALO)
            r1,c1=min(h,rend+scan.HALO),min(w,cend+scan.HALO)
            take=arr[2*r0:2*r1,2*c0:2*c1]
            observed=take[:,:,0]>0
            if not observed.any():
                continue
            polygon=sea.intersection(box(*(base*(c0,r1)),*(base*(c1,r0))))
            if polygon.area==0:
                continue
            observed &= geometry_mask([polygon],observed.shape,grid*Affine.translation(2*c0,2*r0),invert=True)
            dims4=(r1-r0,2,c1-c0,2)
            valid=observed.reshape(dims4).all((1,3))
            if not valid.any():
                continue
            bands={}
            for j,k in enumerate(("rd","focused"),start=1):
                power=np.power(10.,np.where(observed,take[:,:,j],0).astype("f8")/10)
                avg=power.reshape(dims4).mean((1,3))
                bands[k],domain=normalize(10*np.log10(np.maximum(avg,1e-20)),valid)
            sr,sc=r-r0,c-c0
            n=int(domain[sr:sr+rend-r,sc:sc+cend-c].sum())
            if not n:
                continue
            name=f"{r}_{c}.npz"
            np.savez(cache/name,**bands,domain=domain,offset=[r0,c0],core=[sr,sc,rend-r,cend-c])
            cells+=n
            names.append(name)
    old=feature["properties"]["area_km2"]
    assert 0<cells*.0004<old*1.005
    info=dict(files=names,cells=cells,area_km2=cells*.0004,original_area_km2=old)
    scan.dump(cache/"grid.json",info)
    scan.dump(HERE/(day+"_grid.json"),dict(**scan.read(cache/"raster.json"),blocks=len(names),
              cells=cells,searchable_km2=cells*.0004,original_km2=old))
    print(day,len(names),cells,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("day",choices=DATES)
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    cache=args.data/HERE.name/args.day
    cache.mkdir(parents=True,exist_ok=True)
    raster(args.day,cache)
    blocks(args.day,cache)

