"""Read anonymous Sentinel-1 COG tiles and map local projected ground coordinates into native pixels."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import sys
import warnings
import numpy as np
from scipy.ndimage import maximum_filter,uniform_filter
import tifffile

from source import LOCAL,ROOT,read,reply,write_atomic
sys.path.insert(0,str(ROOT/"denmark_sar_teacher/private/geodeps"))
from pyproj import Transformer
sys.path.insert(0,str(ROOT/"denmark_focused_control"))
from reference import Grid


def byte_range(url,lo,hi):
    r=reply(url,headers={"Range":f"bytes={lo}-{hi}"},params={"range_block":f"{lo}-{hi}"})
    if r.status_code!=206 or len(r.content)!=hi-lo+1 or not r.headers["Content-Range"].startswith(f"bytes {lo}-{hi}/"):
        raise ValueError("Incomplete COG byte range")
    return r.content


class VH:
    def __init__(self,product,epsg,local=None,cache=None):
        self.folder=(LOCAL if cache is None else cache)/product["product"]
        self.folder.mkdir(exist_ok=True)
        self.local=local
        self.url=product["vh"]
        if local is None:
            hdr=self.folder/"tiff_head.bin"
            if not hdr.exists():write_atomic(hdr,byte_range(self.url,0,2**18-1))
            self.tiff=tifffile.TiffFile(BytesIO(hdr.read_bytes()))
            ann=self.folder/"vh.xml"
        else:
            file,=(local/"measurement").glob("*-vh-*.tiff")
            ann,=(local/"annotation").glob("*-vh-*.xml")
            self.tiff=tifffile.TiffFile(file)
        self.pg=self.tiff.pages[0]
        self.geom=Grid(ann)
        assert self.pg.is_tiled and self.pg.shape==(self.geom.h,self.geom.w)
        self.th,self.tw=self.pg.tilelength,self.pg.tilewidth
        self.cols=(self.geom.w+self.tw-1)//self.tw
        self.utm_geo=Transformer.from_crs(epsg,4326,always_xy=True)

    def pixel(self,east,north):
        lon,lat=self.utm_geo.transform(east,north)
        ll=np.c_[lon,lat]
        rc=self.geom.inverse(ll)
        axes,grid=self.geom.forward.grid,self.geom.forward.values[:,:,:2]
        for _ in range(2):
            # Differentiate the actual bilinear tie-point cell for each ground point.
            iy=np.clip(np.searchsorted(axes[0],rc[:,0])-1,0,len(axes[0])-2)
            ix=np.clip(np.searchsorted(axes[1],rc[:,1])-1,0,len(axes[1])-2)
            height=axes[0][iy+1]-axes[0][iy]
            width=axes[1][ix+1]-axes[1][ix]
            wy=((rc[:,0]-axes[0][iy])/height)[:,None]
            wx=((rc[:,1]-axes[1][ix])/width)[:,None]
            a,b,c,d=grid[iy,ix],grid[iy,ix+1],grid[iy+1,ix],grid[iy+1,ix+1]
            top=a+(b-a)*wx
            bottom=c+(d-c)*wx
            pos=top+(bottom-top)*wy
            sy=(bottom-top)/height[:,None]
            sx=((1-wy)*(b-a)+wy*(d-c))/width[:,None]
            dl=ll-pos
            denom=sy[:,0]*sx[:,1]-sx[:,0]*sy[:,1]
            rc[:,0]+=(dl[:,0]*sx[:,1]-sx[:,0]*dl[:,1])/denom
            rc[:,1]+=(sy[:,0]*dl[:,1]-dl[:,0]*sy[:,1])/denom
        return rc

    def native_locations(self,east,north,offsets):
        e=east[:,None]+offsets[None,:,0]
        n=north[:,None]+offsets[None,:,1]
        yx=self.pixel(e.ravel(),n.ravel()).reshape(e.shape+(2,))
        ok=np.isfinite(yx).all(2)
        yx=np.rint(np.nan_to_num(yx,nan=-9999.)).astype(np.int32)
        y,x=yx[:,:,0],yx[:,:,1]
        good=ok&(y>=3)&(x>=3)&(y<self.geom.h-3)&(x<self.geom.w-3)
        return y,x,good

    def obtain(self,tile):
        f=self.folder/(str(tile)+".deflate")
        if self.local is not None:return None
        if not f.is_file():
            start=self.pg.dataoffsets[tile]
            size=self.pg.databytecounts[tile]
            payload=byte_range(self.url,start,start+size-1)
            try:
                if not f.exists():write_atomic(f,payload)
            except PermissionError:
                if not f.is_file() or f.read_bytes()!=payload:raise
        if f.stat().st_size!=self.pg.databytecounts[tile]:raise ValueError("Invalid archived tile length")
        return f

    @lru_cache(maxsize=20)
    def tile(self,index):
        offset=self.pg.dataoffsets[index]
        size=self.pg.databytecounts[index]
        if self.local is None:
            data=self.obtain(index).read_bytes()
        else:
            self.tiff.filehandle.seek(offset)
            data=self.tiff.filehandle.read(size)
        raw=self.pg.decode(data,index)[0][0,:,:,0].astype(np.float32)
        power=uniform_filter(raw**2,3,mode="nearest")
        db=10*np.log10(np.maximum(power,1))
        observed=(raw>0)&(power>0)
        db[~observed]=-999.
        return db,maximum_filter(db,size=5,mode="nearest")

    def sample(self,east,north,offsets,max_count=0):
        y,x,good=self.native_locations(east,north,offsets)
        idx=(y//self.th)*self.cols+x//self.tw
        idx[~good]=-1
        # Native tile edges lack neighbouring pixels for local filters; preserve that as unknown support.
        yy,xx=y%self.th,x%self.tw
        idx[(yy<3)|(xx<3)|(yy>=self.th-3)|(xx>=self.tw-3)]=-1
        ids=[int(i) for i in np.unique(idx) if i>=0]
        if self.local is None:
            with ThreadPoolExecutor(8) as pool:list(pool.map(self.obtain,ids))
        result=np.full(y.shape,np.nan,np.float32)
        for i in ids:
            rows,cols=np.nonzero(idx==i)
            db,peaks=self.tile(i)
            v=np.where(cols<max_count,peaks[yy[rows,cols],xx[rows,cols]],db[yy[rows,cols],xx[rows,cols]])
            result[rows,cols]=np.where(v>-998,v,np.nan)
        return result


def historical(day):
    inv=read(LOCAL/"inventory.json")[day]
    epsg=read(ROOT/"teacher_cohort_overlap/private"/day/"official/image.json")["epsg"]
    return [[VH(p,epsg) for p in g["parts"]] for g in inv["cycles"]],epsg


def mosaic(slices,east,north,offsets,max_count=0):
    out=None
    for scene in slices:
        d=scene.sample(east,north,offsets,max_count)
        if out is None:out=d
        else:np.copyto(out,d,where=~np.isfinite(out))
    return out
