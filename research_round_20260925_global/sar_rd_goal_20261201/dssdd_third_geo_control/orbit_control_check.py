"""Predict held-out DSSDD coast locations with public Sentinel-1 orbit geometry."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

import cv2
import numpy as np
from PIL import Image
import requests
from scipy.optimize import root, brentq
from scipy.interpolate import CubicHermiteSpline


AUTHOR = "https://raw.githubusercontent.com/liyiniiecas/A_Dual-polarimetric_SAR_Ship_Detection_Dataset/b93c0ae86dbfcb7548cc3113a54cf11736c3ed77"
ORBIT = "https://s1-orbits.s3.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20210415T121716_V20210325T225942_20210327T005942.EOF"
MPC = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox"
STAC_ITEM = "S1A_IW_GRDH_1SDV_20210326T095454_20210326T095519_037168_046065_rtc"
TIME_ORIGIN = datetime.fromisoformat("2021-03-26T09:55:00+00:00").timestamp()
COHORT = {
    "000330": ("train", [6453,960]),
    "000332": ("train", [6657,1105]),
    "000346": ("train", [6261,1311]),
    "000348": ("train", [7196,1887]),
    "000371": ("test", [7580,5244]),
    "000360": ("test", [9667,3006]),
    "000350": ("test", [10794,1695]),
    "000363": ("train", [11562,2814]),
}
WGS84_SEMI_MAJOR_AXIS_M = 6378137
WGS84_ECCENTRICITY_SQUARED = 0.0066943799901413165
LON_LAT_M = np.array([96405.,110854.])
SIDE = 600


def fetch(url, max_bytes, params=None):
    for trust_env in [True, False, True]:
        with requests.Session() as session:
            session.trust_env=trust_env
            session.auth=lambda request:request
            try:
                with session.get(url,params=params,headers={"Accept-Encoding":"identity"},timeout=(8,26),
                                 stream=True,allow_redirects=False) as response:
                    if response.status_code!=200:
                        raise ValueError(f"HTTP {response.status_code} at {url}")
                    body=response.raw.read(max_bytes+1,decode_content=True)
                    if len(body)>max_bytes:
                        raise ValueError("Response exceeds predefined public read bound")
                    return body,{"url":url,"bytes":len(body),"sha256":sha256(body).hexdigest()}
            except requests.RequestException as error:
                exception=type(error).__name__
    raise ConnectionError(exception) from None


def state_vectors():
    body,receipt=fetch(ORBIT,6_000_000)
    data=ElementTree.fromstring(body)
    times=[]; positions=[]; velocities=[]
    for row in data.findall(".//OSV"):
        t=datetime.fromisoformat(row.findtext("UTC").split("=")[1]).replace(tzinfo=timezone.utc).timestamp()-TIME_ORIGIN
        if abs(t)<=120:
            times.append(t)
            positions.append([float(row.findtext(axis)) for axis in ("X","Y","Z")])
            velocities.append([float(row.findtext(axis)) for axis in ("VX","VY","VZ")])
    return CubicHermiteSpline(times, positions, velocities), receipt | {"state_vectors_within_120_s":len(times)}


def earth_xyz(lon_lat):
    lon,lat=np.deg2rad(lon_lat)
    ratio=WGS84_SEMI_MAJOR_AXIS_M / np.sqrt(1-WGS84_ECCENTRICITY_SQUARED*np.sin(lat)**2)
    return ratio*np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),
                           (1-WGS84_ECCENTRICITY_SQUARED)*np.sin(lat)])


def radar_geometry(orbit, lon_lat):
    earth=earth_xyz(lon_lat)
    t=brentq(lambda trial:np.dot(orbit(trial)-earth,orbit(trial,1)),-95,95,xtol=1e-10)
    return np.array([np.linalg.norm(orbit(t)-earth),t])


def physical_geolocation(orbit, sat_coordinates, initial):
    slant,t=sat_coordinates
    sat=orbit(t)
    velocity=orbit(t,1)
    along=velocity/np.linalg.norm(velocity)

    def residual(lon_lat):
        delta=sat-earth_xyz(lon_lat)
        return [np.linalg.norm(delta)-slant, np.dot(delta,along)]

    solved=root(residual,initial,tol=1e-11)
    if not solved.success and np.linalg.norm(residual(solved.x))>0.05:
        raise ValueError("Range-Doppler geolocation failed to find a local solution")
    return solved.x


def controls(cache):
    previous=json.loads(cache.read_text())
    data={}
    for chip,xy in {"000333":[8515,384],"000336":[9475,1105]}.items():
        coords=[r["centre_lon_lat"] for r in previous["estimates"] if r["case"]=="south" and r["chip"]==chip]
        if len(coords)!=2:
            raise ValueError("Missing previous independent polarisation fits")
        data[chip]=(np.array(xy),np.mean(coords,axis=0))
    return list(data.values())


def predictions(orbit, pairs):
    (pix_1,geo_1),(pix_2,geo_2)=pairs
    rd_1,rd_2=map(lambda geo:radar_geometry(orbit,geo),(geo_1,geo_2))
    resolution=(rd_2-rd_1)/(pix_2-pix_1)
    def predict(xy):
        return physical_geolocation(orbit,rd_1+resolution*(np.array(xy)-pix_1),geo_1)
    def centre_matrix(xy):
        q=np.array(xy)
        projected = [(predict(q+d)-predict(q-d))*LON_LAT_M / 2 for d in np.eye(2)]
        return np.array(projected).T
    return predict,centre_matrix,resolution


def raster(body):
    with Image.open(BytesIO(body)) as image:
        return np.array(image)


def chip_data(chip):
    split,_=COHORT[chip]
    image_url=f"{AUTHOR}/PNGImages/{split}/{chip}.png"
    xml_url=f"{AUTHOR}/annotations/HorizontalBox/{split}/{chip}.xml"
    png,png_receipt=fetch(image_url,200_000)
    xml,xml_receipt=fetch(xml_url,12_000)
    annotations=ElementTree.fromstring(xml)
    valid=np.ones((256,256),dtype="bool")
    valid[:12]=False; valid[-12:]=False; valid[:,:12]=False; valid[:,-12:]=False
    boxes=annotations.findall(".//bndbox")
    for box in boxes:
        xmin,ymin,xmax,ymax=[int(float(box.findtext(field))) for field in ["xmin","ymin","xmax","ymax"]]
        valid[max(0,ymin-10):ymax+11,max(0,xmin-10):xmax+11]=False
    return raster(png),valid,(png_receipt,xml_receipt | {"excluded_known_ship_boxes":len(boxes)})


def rtc_data(centre, band, item=STAC_ITEM):
    box=np.concatenate((centre-[.038,.031],centre+[.038,.031])).round(6)
    url=f"{MPC}/"+",".join(map(str,box))+f"/{SIDE}x{SIDE}.png"
    params={"collection":"sentinel-1-rtc","item":item,"assets":band,
            "rescale":"0,0.13" if band=="vv" else "0,0.025","resampling":"bilinear"}
    body,receipt=fetch(url,1_100_000,params)
    image=raster(body)
    if image.shape!=(SIDE,SIDE,2):
        raise ValueError("Expected grey plus alpha data from RTC")
    return image[:,:,0],image[:,:,1]>0,box,receipt | {"band":band,"item":item}


def dog(image, valid, sx,large):
    material=np.log1p(image.astype("float32"))
    material[~valid]=np.percentile(material[valid],50)
    smoothed=cv2.GaussianBlur(material,(0,0),sx)
    return smoothed-cv2.GaussianBlur(smoothed,(0,0),large)


def regional_correlation(img, valid, reference, geometry, band):
    pixels,allow,_,_=reference
    src,guard,_=img
    band_index=1 if band=="vv" else 0
    tpl=dog(src[:,:,band_index],guard,0.7,4.)
    corr=[]
    for shift in [1.0,0.966,1.034]:
        transform=np.array(geometry,dtype="float32")*shift
        inverse=np.diag([1.0,-1.0])@transform
        corners=np.array([[-127.5,-127.5],[-127.5,127.5],[127.5,-127.5],[127.5,127.5]])@inverse.T
        width,height=np.ceil(corners.max(axis=0)-corners.min(axis=0)+1).astype(int)
        origin=-corners.min(axis=0)
        t=origin-inverse@np.array([127.5,127.5])
        kernel=np.column_stack((inverse,t))
        template=cv2.warpAffine(tpl,kernel,(width,height),flags=cv2.INTER_LINEAR)
        train=guard.copy(); train[128:,:]=False
        holdout=guard.copy(); holdout[:128,:]=False
        masks=[cv2.warpAffine(m.astype("uint8"),kernel,(width,height),flags=cv2.INTER_NEAREST)>0
               for m in [train,holdout]]
        valid_ref=allow.astype("float32")
        p=dog(pixels,allow,0.9,5.5)
        cc=cv2.matchTemplate(p,template,cv2.TM_CCOEFF_NORMED,mask=masks[0].astype("uint8"))
        enough=cv2.matchTemplate(valid_ref,masks[0].astype("float32"),cv2.TM_CCORR) >= 0.98*masks[0].sum()
        cc[(~enough)|(~np.isfinite(cc))]=-1
        _,value,_,(px,py)=cv2.minMaxLoc(cc)
        if value<=-0.99:
            continue
        end=p[py:py+height,px:px+width]
        b=masks[1] & allow[py:py+height,px:px+width]
        if b.sum()<0.95*masks[1].sum() or min(end[b].std(),template[b].std())<=1e-7:
            continue
        held=np.corrcoef(end[b],template[b])[0,1]
        box=reference[2]
        ctr=np.array([px,py])+origin
        found=box[[0,3]]+((ctr+0.5)/SIDE)*(box[2:]-box[:2])*np.array([1.,-1.])
        corr.append({"train_ncc":value,"held_ncc":held,"centre":found.tolist(),"trial_scale":shift})
    return max(corr,key=lambda candidate:candidate["train_ncc"],default=None)


def run(control_receipt, output):
    cv2.setNumThreads(1)
    orbit,orbit_receipt=state_vectors()
    prior=controls(control_receipt)
    predict,jacobian,resolution=predictions(orbit,prior)
    checked={}
    receipts=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        work={}
        for chip,(_,xy) in COHORT.items():
            prediction=predict(xy)
            chip_future=pool.submit(chip_data,chip)
            maps={band:pool.submit(rtc_data,prediction,band) for band in ("vv","vh")}
            work[chip]=prediction,xy,chip_future,maps
        for chip,(prediction,xy,chip_future,maps) in work.items():
            img=chip_future.result()
            receipts.extend(img[-1])
            row={}
            for band,future in maps.items():
                window=future.result()
                receipts.append(window[-1])
                pixel_ground=(window[2][2:]-window[2][:2])*LON_LAT_M/SIDE
                matrix=jacobian(xy)/pixel_ground[:,None]
                peak=regional_correlation(img,img[1],window,matrix,band)
                if peak:
                    peak["physical_model_error_m"]=float(np.linalg.norm((np.array(peak["centre"])-prediction)*LON_LAT_M))
                row[band]=peak
            if all(row.values()):
                row["vv_vh_centre_spread_m"]=float(np.linalg.norm((np.array(row["vv"]["centre"])-row["vh"]["centre"])*LON_LAT_M))
            checked[chip]=row | {"physical_model_prior_lon_lat":prediction.tolist()}
            print(chip,checked[chip],flush=True)
    output.write_text(json.dumps({"rtc_stac_item":STAC_ITEM,"orbit":orbit_receipt,"public_read_receipts":receipts,
                         "sea_level_assumed":True,"calibration_controls":2,
                         "range_spacing_m_azimuth_spacing_s_fit":resolution.tolist(),"validation_candidates":checked,
                         "no_full_scene_or_raw_waveform_bytes":True},indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("previous_masked_tiepoints",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    run(args.previous_masked_tiepoints,args.output)
