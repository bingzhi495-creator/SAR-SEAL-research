from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import requests


AUTHOR = "https://raw.githubusercontent.com/liyiniiecas/A_Dual-polarimetric_SAR_Ship_Detection_Dataset/b93c0ae86dbfcb7548cc3113a54cf11736c3ed77"
MPC = "https://planetarycomputer.microsoft.com/api/data/v1"
ITEM = "S1A_IW_GRDH_1SDV_20210326T095454_20210326T095519_037168_046065_rtc"
TARGETS = {
    "000333": ("train", [8515,384]),
    "000336": ("test", [9475,1105]),
}
# These regions are search bounds, not ground-control points.
WINDOWS = {
    "south": [121.68,29.96,122.31,30.43],
    "north_alternative": [121.47,31.30,122.11,31.77],
    "wrong_coast": [120.44,30.69,121.08,31.16],
}
WORLD_X_M = 96405
WORLD_Y_M = 110854
SIDE = 1050


def get(url, cap, params=None):
    for proxy in (True, False, True):
        with requests.Session() as session:
            session.trust_env = proxy
            session.auth = lambda request:request
            try:
                with session.get(url,params=params,timeout=(8,22),stream=True,allow_redirects=False) as response:
                    if response.status_code!=200:
                        raise ValueError(f"HTTP {response.status_code} from {url}")
                    data=response.raw.read(cap+1,decode_content=True)
                    if len(data)>cap:
                        raise ValueError("Exceeded public source byte cap")
                    return data,{"url":url,"bytes":len(data),"sha256":sha256(data).hexdigest()}
            except requests.RequestException as exc:
                failed=type(exc).__name__
    raise ConnectionError(f"Public HTTP failure: {failed}") from None


def array(data):
    with Image.open(BytesIO(data)) as im:
        return np.array(im)


def get_chip(sample):
    split,_ = TARGETS[sample]
    url=f"{AUTHOR}/PNGImages/{split}/{sample}.png"
    body,receipt=get(url,170000)
    img=array(body)
    if img.shape!=(256,256,3):
        raise ValueError("Unexpected source chip")
    return img,receipt


def get_window(bounds, band):
    box=",".join(str(x) for x in bounds)
    url=f"{MPC}/item/bbox/{box}/{SIDE}x{SIDE}.png"
    params={"collection":"sentinel-1-rtc","item":ITEM,"assets":band,
            "rescale":"0,0.025" if band=="vh" else "0,0.13","resampling":"bilinear"}
    data,receipt=get(url,1700000,params)
    img=array(data)
    if img.shape[:2]!=(SIDE,SIDE):
        raise ValueError("RTC window response unexpected shape")
    if img.ndim==3 and img.shape[2]==2:
        valid=img[:,:,1] > 0
        img=img[:,:,0]
    elif img.ndim==3 and img.shape[2]==4:
        valid=img[:,:,3] > 0
        img=img[:,:,0]
    else:
        valid=np.ones(img.shape[:2], dtype=bool)
        if img.ndim==3:
            img=img[:,:,0]
    return np.log1p(img.astype("float32")),valid.astype("float32"),receipt | {"band":band,"bounds":bounds}


def chip_channel(src, band):
    channel=0 if band=="vh" else 1
    return np.log1p(src[:,:,channel].astype("float32"))


def transforms(bounds, sign):
    x0,y0,x1,y1=bounds
    x_units=SIDE/((x1-x0)*WORLD_X_M)
    y_units=SIDE/((y1-y0)*WORLD_Y_M)
    for x_m,y_m,shear in product((12,15,18,21),(11,14,17),(0.14,0.20)):
        # Both terms include the rotation of the acquisition grid off geographic east/north.
        yield np.array([[x_m*x_units, -shear*y_m*x_units*sign],
                        [-shear*x_m*y_units, -y_m*y_units*sign]],dtype="float32")


def warp_chip(chip, transform):
    corners=np.array([[0,0],[255,255],[0,255],[255,0]],dtype="float32")
    values=corners@transform.T
    lower=values.min(axis=0)
    upper=values.max(axis=0)
    shift=np.rint(-lower).astype("float32")
    matrix=np.column_stack((transform,shift))
    w,h=np.ceil(upper-lower+1).astype(int)
    # Repeatably removes edge padding. Window values are log-amplitude.
    image=cv2.warpAffine(chip,matrix,(w,h),flags=cv2.INTER_LINEAR)
    valid=cv2.warpAffine(np.ones(chip.shape,dtype="uint8"),matrix,(w,h),flags=cv2.INTER_NEAREST)
    valid=cv2.erode(valid,np.ones((5,5),dtype="uint8"))
    return image,valid,transform@np.array([127.5,127.5])+shift


def feature(img, valid):
    zeros=(valid==0)
    filled=img.copy()
    filled[zeros]=np.median(img[~zeros])
    smooth=cv2.GaussianBlur(filled,(0,0),1.1)
    bg=cv2.GaussianBlur(smooth,(0,0),5)
    return smooth-bg


def peaks(img, valid, rendered, win, n=8):
    template,mask,center=rendered
    fh=feature(template,mask)
    cc=cv2.matchTemplate(img,fh,cv2.TM_CCOEFF_NORMED,mask=mask)
    count=cv2.matchTemplate(valid,mask.astype("float32"),cv2.TM_CCORR)
    cc[(~np.isfinite(cc)) | (count<0.995*mask.sum())]=-1
    x0,y0,x1,y1=win
    for _ in range(n):
        _,quality,_,(col,row)=cv2.minMaxLoc(cc)
        if quality<=-0.9:
            break
        x,y=np.array([col,row])+center
        lon=x0+(x+0.5)/SIDE*(x1-x0)
        lat=y1-(y+0.5)/SIDE*(y1-y0)
        yield float(quality),float(lon),float(lat)
        cc[max(0,row-30):row+31,max(0,col-30):col+31]=-1


def cross_consistency(best1, best2):
    # Same transform sends the two known local raster centers to geographic candidates.
    world=np.array([WORLD_X_M,-WORLD_Y_M])
    dx=np.array(TARGETS["000336"][1])-np.array(TARGETS["000333"][1])
    accepted=[]
    for item1,item2 in product(best1,best2):
        n1,n2=item1["match"],item2["match"]
        a1=np.array(item1["matrix"])
        a2=np.array(item2["matrix"])
        difference=np.array(n2[1:])-np.array(n1[1:])
        if item1["world_window"]!=item2["world_window"] or item1["orientation"]!=item2["orientation"] or np.linalg.norm(a1-a2)>0.12:
            continue
        bounds=WINDOWS[item1["world_window"]]
        displacement=(a1+a2)/2@dx*np.array([(bounds[2]-bounds[0])/SIDE,-(bounds[3]-bounds[1])/SIDE])
        error=float(np.linalg.norm((difference-displacement)*world))
        accepted.append((error,(n1[0]+n2[0])/2,item1,item2))
    return sorted((r for r in accepted if r[0]<600),key=lambda r:-r[1])[:5]


def run(outfile):
    with ThreadPoolExecutor(max_workers=5) as pool:
        sample_futures={k:pool.submit(get_chip,k) for k in TARGETS}
        window_futures={(k,band):pool.submit(get_window,bounds,band)
                        for k,bounds in WINDOWS.items() for band in ("vv","vh")}
        samples={k:f.result() for k,f in sample_futures.items()}
        windows={k:f.result() for k,f in window_futures.items()}
    results={}
    for (win,band),(img,valid,_) in windows.items():
        fixed=feature(img,valid)
        for chip,(src,_) in samples.items():
            variants=[]
            for sign in (1,-1):
                for affine in transforms(WINDOWS[win],sign):
                    warped=warp_chip(chip_channel(src,band),affine)
                    for observation in peaks(fixed,valid,warped,WINDOWS[win],n=3):
                        variants.append({"match":observation,"matrix":affine.tolist(),"orientation":sign,"world_window":win})
            results[(win,band,chip)]=sorted(variants,key=lambda m:-m["match"][0])
            highest=results[(win,band,chip)][0]
            print(win,band,chip,highest,flush=True)
    strongest={str(k):v[:8] for k,v in results.items()}
    spatial={}
    for win, band in product(WINDOWS,("vv","vh")):
        consistent=cross_consistency(results[(win,band,"000333")],results[(win,band,"000336")])
        spatial[f"{win}/{band}"]=consistent
    data={"author_reference":AUTHOR,"rtc_item":ITEM,"windows":WINDOWS,"shape":[SIDE,SIDE],
          "author_bytes_read_total":sum(x[1]["bytes"] for x in samples.values()),
          "rtc_sources":[x[2] for x in windows.values()],"peaks":strongest,"paired_candidates":spatial}
    outfile.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    cli=ArgumentParser(__doc__)
    cli.add_argument("output",type=Path)
    run(cli.parse_args().output)
