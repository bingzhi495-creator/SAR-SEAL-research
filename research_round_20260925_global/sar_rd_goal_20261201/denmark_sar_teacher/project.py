"""Prepare the xView3 reference dB and 10 m UTM inputs, retaining the old recipe for comparison."""
from pathlib import Path
from xml.etree import ElementTree as ET
import json
import sys
import argparse
import math

import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE/"private"
sys.path.insert(0,str(BASE/"geodeps"))
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform,Resampling
from rasterio.windows import Window


def main(work,epsg,summary):
    dim=work/"ground.dim"
    tree=ET.parse(dim)
    bands=[n.findtext("BAND_NAME") for n in tree.findall(".//Spectral_Band_Info")]
    assert set(bands)=={"Sigma0_VV","Sigma0_VH"},bands
    output=None
    for pol in ("VV","VH"):
        with rasterio.open(work/"ground.data"/f"Sigma0_{pol}.img") as src:
            assert src.count==1 and (src.crs.to_epsg()==4326 or src.crs.to_string()=="OGC:CRS84")
            height,width=src.height,src.width
            if epsg is None:
                lon=(src.bounds.left+src.bounds.right)/2
                lat=(src.bounds.top+src.bounds.bottom)/2
                zone=min(60,max(1,1+math.floor((lon+180)/6)))
                epsg=(32600 if lat>=0 else 32700)+zone
            if not (32601<=epsg<=32660 or 32701<=epsg<=32760):raise ValueError("Expected WGS84 UTM EPSG")
            target_crs="EPSG:"+str(epsg)
            transform,w,h=calculate_default_transform(src.crs,target_crs,width,height,*src.bounds,resolution=10)
            if output is None:
                output=dict(source_pixel_grid=[height,width],shape=[h,w],epsg=epsg,affine=list(transform)[:6],
                            terrain_correction_m=20,final_spacing_m=10,post_dB_reprojection="GDAL nearest-neighbor",
                            nodata=-32768,data_type="float16",valid_pixel_counts={})
            assert output["affine"]==list(transform)[:6]
            interim=work/f"{pol}_geo_db.tif"
            with rasterio.open(interim,"w",driver="GTiff",width=width,height=height,count=1,dtype="float32",
                               transform=src.transform,crs=src.crs,nodata=-32768,tiled=True) as dest:
                for row in range(0,height,128):
                    win=Window(0,row,width,min(128,height-row))
                    signal=src.read(1,window=win)
                    valid=np.isfinite(signal)&(signal>0)
                    storage=np.full(signal.shape,-32768,dtype="float32")
                    storage[valid]=10*np.log10(signal[valid])
                    dest.write(storage,1,window=win)
            with rasterio.open(interim) as sig,WarpedVRT(sig,crs=target_crs,width=w,height=h,transform=transform,
                    resampling=Resampling.nearest,nodata=-32768,src_nodata=-32768) as vrt:
                arr=np.lib.format.open_memmap(work/f"{pol}_dB.npy",mode="w+",dtype=np.float16,shape=(h,w))
                count=0
                for row in range(0,h,128):
                    vals=vrt.read(1,window=Window(0,row,w,min(128,h-row))).astype(np.float16)
                    count+=np.count_nonzero(vals!=-32768)
                    arr[row:row+len(vals)]=vals
                arr.flush()
                if count==0:raise ValueError("No calibrated data")
                output["valid_pixel_counts"][pol]=int(count)
    summary.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=BASE)
    parser.add_argument("--utm-epsg",type=int)
    parser.add_argument("--summary",type=Path)
    parser.add_argument("--source-work",type=Path)
    parser.add_argument("--recipe",choices=["reference","legacy"],default="reference")
    args=parser.parse_args()
    summary=args.summary or ((HERE if args.work==BASE else args.work)/"image.json")
    if args.recipe=="reference":
        from reference_project import main as reference_main
        reference_main(args.source_work or args.work,args.work,args.utm_epsg,summary)
    else:
        if args.source_work and args.source_work!=args.work:raise ValueError("Legacy mode uses one working directory")
        main(args.work,args.utm_epsg,summary)
