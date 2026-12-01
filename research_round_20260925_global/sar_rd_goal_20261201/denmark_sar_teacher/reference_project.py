"""Apply the two pinned xView3 data-processing scripts' numeric and GDAL grid conventions."""
import ctypes as ct
from ctypes.util import find_library
from pathlib import Path
from xml.etree import ElementTree as ET
import json

import numpy as np
import rasterio
from rasterio.windows import Window

COMMIT="5ea1034e826f2f335810ff976bf521291ff95a75"


def gdalwarp(src,out,args):
    """Use the GDAL application API underlying gdalwarp with the specified command-line flags."""
    libdir=Path(rasterio.__file__).resolve().parent.parent/"rasterio.libs"
    libraries=[p for p in libdir.glob("*gdal*") if ".dll" in p.name or ".so" in p.name or ".dylib" in p.name]
    gdal=ct.CDLL(str(libraries[0]) if libraries else find_library("gdal"))
    ptr=ct.c_void_p
    char=ct.c_char_p
    gdal.GDALOpen.argtypes=[char,ct.c_int]
    gdal.GDALOpen.restype=ptr
    gdal.GDALClose.argtypes=[ptr]
    gdal.GDALWarpAppOptionsNew.argtypes=[ct.POINTER(char),ptr]
    gdal.GDALWarpAppOptionsNew.restype=ptr
    gdal.GDALWarpAppOptionsFree.argtypes=[ptr]
    gdal.GDALWarp.argtypes=[char,ptr,ct.c_int,ct.POINTER(ptr),ptr,ct.POINTER(ct.c_int)]
    gdal.GDALWarp.restype=ptr
    gdal.CPLGetLastErrorMsg.restype=char
    options=(char*(len(args)+1))(*[a.encode() for a in args],None)
    module_dir=Path(rasterio.__file__).resolve().parent
    proj=module_dir/"proj_data"
    if proj.is_dir():
        gdal.OSRSetPROJSearchPaths.argtypes=[ct.POINTER(char)]
        gdal.OSRSetPROJSearchPaths((char*2)(str(proj).encode(),None))
    with rasterio.Env():
        handle=gdal.GDALOpen(str(src).encode(),0)
        if not handle:raise ValueError(gdal.CPLGetLastErrorMsg().decode())
        opt=gdal.GDALWarpAppOptionsNew(options,None)
        source=(ptr*1)(handle)
        err=ct.c_int()
        output=gdal.GDALWarp(str(out).encode(),None,1,source,opt,ct.byref(err))
        try:
            if not output or err.value:raise ValueError(gdal.CPLGetLastErrorMsg().decode())
        finally:
            if output:gdal.GDALClose(output)
            gdal.GDALWarpAppOptionsFree(opt)
            gdal.GDALClose(handle)


def main(source,work,epsg,summary):
    work.mkdir(parents=True,exist_ok=True)
    tree=ET.parse(source/"ground.dim")
    bands={n.findtext("BAND_NAME") for n in tree.findall(".//Spectral_Band_Info")}
    assert {"Sigma0_VV","Sigma0_VH"}<=bands
    report={}
    for pol in ("VV","VH"):
        native=source/"ground.data"/f"Sigma0_{pol}.img"
        db=work/f"{pol}_reference_dB.tif"
        support=work/f"{pol}_physical.tif"
        with rasterio.open(native) as src:
            height,width=src.height,src.width
            lon=(src.bounds.left+src.bounds.right)/2
            lat=(src.bounds.top+src.bounds.bottom)/2
            zone=int(round((183+lon)/6,0))
            authorized_epsg=int(32700-round((45+lat)/90,0)*100)+zone
            if epsg is not None and epsg!=authorized_epsg:raise ValueError("Requested UTM differs from the reference code")
            epsg=authorized_epsg
            profile=dict(driver="GTiff",height=height,width=width,count=1,transform=src.transform,crs=src.crs,tiled=True)
            with rasterio.open(db,"w",**profile,dtype="float32",nodata=0) as writer, rasterio.open(support,"w",**profile,dtype="uint8",nodata=0) as sw:
                for y in range(0,height,128):
                    win=Window(0,y,width,min(128,height-y))
                    signal=src.read(1,window=win)
                    m=np.isfinite(signal)
                    if src.nodata is not None:m&=signal!=src.nodata
                    if (signal[m]<0).any():raise ValueError("Negative nonmasked linear Sigma0")
                    val=np.zeros_like(signal,dtype=np.float32)
                    val[m]=10*np.log10(signal[m]+np.float32(.00001))
                    writer.write(val,1,window=win)
                    sw.write((m&(signal>0)).astype("uint8"),1,window=win)
            input_nodata=src.nodata
        params=["-s_srs","EPSG:4326","-t_srs","EPSG:"+str(epsg),"-tr","10","10"]
        projected=work/f"{pol}_int16_utm.tif"
        gdalwarp(db,projected,params+["-r","bilinear","-ot","Int16","-srcnodata","-99999","-dstnodata","-32768","-overwrite"])
        support_utm=work/f"{pol}_physical_utm.tif"
        gdalwarp(support,support_utm,params+["-r","near","-ot","Byte","-srcnodata","0","-dstnodata","0","-overwrite"])
        with rasterio.open(projected) as out,rasterio.open(support_utm) as su:
            assert out.nodata==-32768 and out.dtypes==("int16",) and out.shape==su.shape and out.transform==su.transform
            if not report:
                report=dict(source_pixel_grid=[height,width],shape=list(out.shape),epsg=epsg,affine=list(out.transform)[:6],
                    terrain_correction_m=20,final_spacing_m=10,post_dB_reprojection="GDAL bilinear Int16",
                    log_offset_linear=.00001,log_function="10*log10(A + 0.00001)",declared_log_nodata=0,
                    warp_srcnodata=-99999,nodata=-32768,data_type="int16 stored; float16 detector input",
                    upstream_commit=COMMIT,valid_pixel_counts={},positive_linear_nearest_counts={},source_nodata={})
            arr=np.lib.format.open_memmap(work/f"{pol}_dB.npy",mode="w+",dtype=np.float16,shape=out.shape)
            phy=np.lib.format.open_memmap(work/f"{pol}_physical.npy",mode="w+",dtype=np.bool_,shape=out.shape)
            nfile=npositive=0
            for y in range(0,out.height,128):
                win=Window(0,y,out.width,min(128,out.height-y))
                v=out.read(1,window=win)
                m=su.read(1,window=win)!=0
                arr[y:y+len(v)]=v.astype(np.float16)
                phy[y:y+len(v)]=m
                nfile+=int(np.count_nonzero(v!=-32768)); npositive+=int(m.sum())
            arr.flush();phy.flush()
            report["valid_pixel_counts"][pol]=nfile
            report["positive_linear_nearest_counts"][pol]=npositive
            report["source_nodata"][pol]=input_nodata
    summary.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
