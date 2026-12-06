"""Refine two static-context registration candidates in small same-capture RTC windows."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
from scipy.optimize import minimize

import experimental_match as match


SIDE = 720
COARSE_LOCATIONS = {
    "000333": [122.10230,30.15697],
    "000336": [122.22624,30.26804],
}
NEGATIVE_LOCATIONS = {
    ("north", "000333", "vv"): [122.04216,31.43212],
    ("north", "000333", "vh"): [121.81211,31.38168],
    ("north", "000336", "vv"): [122.01625,31.49296],
    ("north", "000336", "vh"): [121.98761,31.48535],
    ("wrong_coast", "000333", "vv"): [120.69434,30.98519],
    ("wrong_coast", "000333", "vh"): [120.92535,31.08098],
    ("wrong_coast", "000336", "vv"): [120.91684,31.09035],
    ("wrong_coast", "000336", "vh"): [120.91407,31.10536],
}
WORLD = np.array([match.WORLD_X_M, match.WORLD_Y_M])
PIXEL_GRID = np.mgrid[-127.5:128:1.0,-127.5:128:1.0][::-1].astype("float32")
MASK = np.zeros((256,256),dtype="bool")
MASK[10:-10,10:-10] = True
HOLDOUT = np.indices(MASK.shape)[0] >= 128
FIT = MASK & ~HOLDOUT
HOLDOUT &= MASK


def get_public_rtc(loc, band):
    x,y = loc
    bounds = [round(x-0.025,6),round(y-0.022,6),round(x+0.025,6),round(y+0.022,6)]
    request = f"{match.MPC}/item/bbox/{','.join(map(str,bounds))}/{SIDE}x{SIDE}.png"
    rescale = "0,0.025" if band=="vh" else "0,0.13"
    body,receipt = match.get(request,1_250_000,{"collection":"sentinel-1-rtc","item":match.ITEM,
                                               "assets":band,"rescale":rescale,"resampling":"bilinear"})
    rtc=match.array(body)
    if rtc.shape!=(SIDE,SIDE,2):
        raise ValueError("RTC patch must be grey+alpha at the requested size")
    return np.log1p(rtc[:,:,0].astype("float32")),rtc[:,:,1],bounds,receipt | {"rescale":rescale,"band":band}


def correlation(a,b,mask):
    a,b=a[mask],b[mask]
    a=a-a.mean()
    b=b-b.mean()
    denominator=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/denominator) if denominator else 0.0


def mask_authored_ship_boxes(chip):
    split,_ = match.TARGETS[chip]
    url=f"{match.AUTHOR}/annotations/HorizontalBox/{split}/{chip}.xml"
    body,receipt=match.get(url,12000)
    root=ElementTree.fromstring(body)
    mark=np.zeros((256,256),dtype="bool")
    boxes=root.findall(".//bndbox")
    for box in boxes:
        x0,y0,x1,y1=(int(float(box.findtext(key))) for key in ("xmin","ymin","xmax","ymax"))
        margin=10
        mark[max(0,y0-margin):y1+margin+1,max(0,x0-margin):x1+margin+1]=True
    return mark,receipt | {"author_ship_boxes_excluded":len(boxes)}


def fit_one(body, rtc, roi, band, ship_mask):
    img,valid,bounds,_=rtc
    training=FIT & ~ship_mask
    holdout=HOLDOUT & ~ship_mask
    p=match.chip_channel(body,band)
    author=match.feature(p,MASK)
    x0,y0,x1,y1=bounds
    m_per_pixel=np.array([(x1-x0)/SIDE,(y1-y0)/SIDE])*WORLD

    def geometry(pars):
        tx,ty,sx,sy,skew_x,skew_y=pars
        offset=np.array([(SIDE-1)/2+tx,(SIDE-1)/2+ty], dtype="float32")
        matrix=np.array([[sx,-skew_x*sy],[-skew_y*sx,-sy]],dtype="float32")
        matrix=matrix/m_per_pixel[:,None]
        return offset,matrix

    def align(pars):
        offset,matrix=geometry(pars)
        coords=np.einsum('ij,jkl->ikl',matrix,PIXEL_GRID)+offset[:,None,None]
        xx,yy=coords.astype("float32")
        pix=cv2.remap(img,xx,yy,cv2.INTER_LINEAR)
        good=cv2.remap(valid,xx,yy,cv2.INTER_NEAREST)>0
        return match.feature(pix,good),good

    def score(pars):
        image,good=align(pars)
        if np.count_nonzero(good&training)<0.97*np.count_nonzero(training):
            return 1.0
        return -correlation(author,image,good&training)

    bounds_fit=[(-44,44),(-44,44),(11,21),(10,20),(0.09,0.27),(0.09,0.27)]
    # Restart within the coarse-grid uncertainty, choosing by the top half only.
    starts=[(i,j,15,14,.19,.19) for i,j in product((-12,0,12),repeat=2)]
    opt=min((minimize(score,start,method="Powell",bounds=bounds_fit,
                      options={"maxiter":15,"xtol":0.12,"ftol":0.0005}) for start in starts),key=lambda x:x.fun)
    offset,matrix=geometry(opt.x)
    matched,good=align(opt.x)
    if -float(opt.fun) <= -1.0 or np.count_nonzero(good&holdout)<0.97*np.count_nonzero(holdout):
        return {"chip":roi,"band":band,"fitted_ncc_top_half":None,"holdout_ncc_bottom_half":None,
                "reason":"valid_rtc_overlap_below_97_percent","rtc_source":rtc[3]}
    lon=x0+(offset[0]+.5)/SIDE*(x1-x0)
    lat=y1-(offset[1]+.5)/SIDE*(y1-y0)
    return {"chip":roi,"band":band,"centre_lon_lat":[lon,lat],
            "fitted_ncc_top_half":-float(opt.fun),
            "holdout_ncc_bottom_half":correlation(author,matched,good&holdout),
            "nominal_xy_scales_m_per_author_pixel":list(opt.x[2:4]),
            "local_orientation_skew_ratios":list(opt.x[4:6]),
            "rtc_rendered_raster_width_height":[SIDE,SIDE],
            "degree_per_rtc_pixel":[(x1-x0)/SIDE,(y1-y0)/SIDE],
            "number_of_fitting_pixels":int(np.count_nonzero(good&training)),
            "number_of_holdout_pixels":int(np.count_nonzero(good&holdout)),
            "rtc_source":rtc[3]}


def run(outfile):
    cv2.setNumThreads(1)
    sample_keys=tuple(COARSE_LOCATIONS)
    queries={("south",chip,band):COARSE_LOCATIONS[chip] for chip,band in product(sample_keys,("vv","vh"))}
    queries.update(NEGATIVE_LOCATIONS)
    with ThreadPoolExecutor(max_workers=5) as pool:
        sources=dict(zip(sample_keys,pool.map(match.get_chip,sample_keys)))
        masks=dict(zip(sample_keys,pool.map(mask_authored_ship_boxes,sample_keys)))
        windows=dict(zip(queries,pool.map(lambda key:get_public_rtc(queries[key],key[2]),queries)))
    results=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={key:pool.submit(fit_one,sources[key[1]][0],windows[key],key[1],key[2],masks[key[1]][0]) for key in queries}
        for key,future in futures.items():
            row=future.result() | {"case":key[0]}
            results.append(row)
            print(key,row["fitted_ncc_top_half"],row["holdout_ncc_bottom_half"],flush=True)
    error={}
    for key in sample_keys:
        found=[r for r in results if r["chip"]==key and r["case"]=="south"]
        pair=[r["centre_lon_lat"] for r in found]
        error[key]=float(np.linalg.norm(np.diff(pair,axis=0)[0]*WORLD))
    residuals={}
    delta_grid=np.diff(np.array([match.TARGETS[key][1] for key in sample_keys]),axis=0)[0]
    for band in ("vv","vh"):
        rows=[r for r in results if r["band"]==band and r["case"]=="south"]
        delta_observed=np.diff(np.array([r["centre_lon_lat"] for r in rows]),axis=0)[0]*WORLD
        for row in rows:
            sx,sy=row["nominal_xy_scales_m_per_author_pixel"]
            skew_x,skew_y=row["local_orientation_skew_ratios"]
            predicted=np.array([[sx,-skew_x*sy],[skew_y*sx,sy]])@delta_grid
            residuals[f'{row["chip"]}/{band}']=float(np.linalg.norm(predicted-delta_observed))
    outfile.write_text(json.dumps({"rtc_item":match.ITEM,"estimates":results,
                        "cross_polarization_centre_spread_m_repeatability_only":error,
                        "single_local_affine_cross_chip_extrapolation_residual_m":residuals,
                        "author_png_source_receipts":[v[1] for v in sources.values()],
                        "author_xml_source_receipts":[v[1] for v in masks.values()],
                        "whole_scene_affine_verified":False,"formal_sea_area_km2_added":0,"raw_waveform_bytes":0},
                        indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    run(cli.parse_args().output)
