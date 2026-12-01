"""Independently check cloud-tile decoding, local physical arithmetic and ground-window linearization."""
import json
import sys
import zlib
import numpy as np
from source import ROOT,OUT,LOCAL,DAYS,read,save
from raster import VH,Transformer,historical
import rasterio
from rasterio.windows import Window


def run(day):
    inv=read(LOCAL/"inventory.json")[day]
    historical_scenes,epsg=historical(day)
    dst=Transformer.from_crs(4326,epsg,always_xy=True)
    records=[]
    for hist in historical_scenes:
        for source in hist:
            decoded=0
            discrepancy=0
            chunks=sorted(source.folder.glob("*.deflate"),key=lambda p:int(p.stem))
            for packed in chunks[::max(1,len(chunks)//5)][:5]:
                i=int(packed.stem)
                raw=packed.read_bytes()
                assert int(source.pg.compression)==8 and source.pg.dtype.name=="uint16"
                expected=source.pg.decode(raw,i)[0][0,:,:,0]
                checked=np.frombuffer(zlib.decompress(raw),dtype=source.tiff.byteorder+"u2").reshape(source.th,source.tw)
                if int(source.pg.predictor)==2:
                    checked=np.cumsum(checked,axis=1,dtype=np.uint16)
                else:
                    assert int(source.pg.predictor)==1
                discrepancy=max(discrepancy,int(np.max(np.abs(expected.astype(np.int32)-checked.astype(np.int32)))))
                decoded+=1
            assert decoded>0 and discrepancy==0
            sample=np.linspace(.2,.8,5)
            iy,ix=np.meshgrid(sample*(source.geom.h-1),sample*(source.geom.w-1),indexing="ij")
            lon,lat=source.geom.forward(np.c_[iy.ravel(),ix.ravel()])[:,:2].T
            e,n=map(np.array,dst.transform(lon,lat))
            base=source.pixel(e,n)
            dy=(source.pixel(e,n+40)-base)/40
            dx=(source.pixel(e+40,n)-base)/40
            errors=[]
            roundtrips=[]
            for ox,oy in ((400,0),(0,400),(-400,0),(0,-400)):
                precise=source.pixel(e+ox,n+oy)
                errors.extend(np.linalg.norm(precise-base-ox*dx-oy*dy,axis=1))
                lonlat=source.geom.forward(precise)[:,:2]
                re,rn=dst.transform(lonlat[:,0],lonlat[:,1])
                roundtrips.extend(np.hypot(re-e-ox,rn-n-oy))
            records.append(dict(independent_deflate_tiles_decoded=decoded,maximum_uint16_discrepancy=discrepancy,
                                test_positions_400m=len(errors),maximum_rejected_local_linearization_error_px=float(np.max(errors)),
                                maximum_used_exact_400m_coordinate_roundtrip_m=float(np.max(roundtrips)),
                                COG_selected_native_tiles=len(chunks),COG_total_native_tiles=len(source.pg.dataoffsets),
                                bytes_selected=sum(p.stat().st_size for p in chunks)))
    safe=ROOT/"teacher_cohort_overlap/private"/day/"product.SAFE"
    source=VH(inv["current"],epsg,safe)
    image,=(safe/"measurement").glob("*-vh-*.tiff")
    discrepancies=[]
    with rasterio.open(image) as original:
        for p in (.33,.49,.61,.73):
            y,x=int(p*(source.geom.h-1)),int(p*(source.geom.w-1))
            lon,lat=source.geom.forward([[y,x]])[0,:2]
            e,n=dst.transform([lon],[lat])
            got=source.sample(np.array(e),np.array(n),np.zeros((2,2)),1).ravel()
            patch=original.read(1,window=Window(x-3,y-3,7,7)).astype(float)**2
            if not np.all(np.isfinite(got)) or not np.all(patch>0):continue
            sub=np.lib.stride_tricks.sliding_window_view(patch,(3,3)).mean(axis=(-2,-1))
            expected=10*np.log10([sub.max(),sub[2,2]])
            discrepancies.append(float(np.max(abs(expected-got))))
    assert discrepancies and max(discrepancies)<1e-4
    return dict(past_slices=records,local_full_tiff_window_count=len(discrepancies),
                maximum_independent_decibel_difference=max(discrepancies))


if __name__=="__main__":
    save(OUT/"audit.json",{day:run(day) for day in DAYS})
