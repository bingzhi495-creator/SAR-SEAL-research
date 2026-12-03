"""Blind, shoreline-separated optical-flow control on public ICEYE Durban SAR VID."""
import argparse
import json
from math import ceil, cos, radians
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator
import shapely
import tifffile

from cog import BUDGET, ITEM, RangeIO, open_asset
from lzw_tile import decode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_background_feature_audit"))
from shore_shape import clipped_land, coast_distance

BOX = (31.020, -29.888, 31.052, -29.862)
FRAME_IDS = (0, 6, 12, 18, 24)
CONTROL_ORDER = (1, 0, 2, 4, 3)
STRIDE = 36
CORE = 9
SEARCH = 14
EDGE = CORE + SEARCH
LAND_GUARD_M = 75
REF_CONTRAST = 0.65
MIN_CORRELATION = 0.40
WGS_UNIT_M = np.array([111320 * cos(radians((BOX[1]+BOX[3])/2)), 111132])


def tile_plan(tif, remaining):
    base = tif.pages[0]
    if base.axes != "YXS" or base.samplesperpixel != 25:
        raise ValueError("Unexpected chronological axis length or layout")
    points = np.asarray(base.tags[33922].value).reshape(-1, 6)
    for level in (1, 2):
        page = tif.pages[level]
        if page.dtype != np.dtype("uint16") or page.compression != 5 or page.planarconfig != 1 or page.predictor != 1:
            raise ValueError("Unexpected public VID unsigned integer TIFF encoding")
        width, height = page.imagewidth, page.imagelength
        ratio = np.array([width/base.imagewidth, height/base.imagelength])
        to_wgs = LinearNDInterpolator(points[:, :2]*ratio, points[:, 3:5])
        rows, cols = page.tilelength, page.tilewidth
        try_intervals = {}
        blocks_wide = ceil(width / cols)
        for j, off in enumerate(page.dataoffsets):
            by, bx = divmod(j, blocks_wide)
            a, b = bx*cols, by*rows
            yy, xx = np.meshgrid(np.linspace(b, min(b+rows-1,height-1),13),
                                 np.linspace(a,min(a+cols-1,width-1),13),indexing="ij")
            ll = to_wgs(np.stack((xx.ravel(), yy.ravel()),axis=-1))
            if np.isfinite(ll).any():
                lons, lats = ll.T
                if np.nanmin(lons) <= BOX[2] and np.nanmax(lons) >= BOX[0] and np.nanmin(lats) <= BOX[3] and np.nanmax(lats) >= BOX[1]:
                    try_intervals[j] = off, page.databytecounts[j]
        if not try_intervals:
            raise ValueError("No tile intersects predeclared geographic box")
        if sum(x[1] for x in try_intervals.values()) <= remaining:
            return dict(level=level, intervals=try_intervals, geometry=to_wgs,
                        shape=(height,width), tile=(rows,cols))
    raise RuntimeError("Fixed geographic crop needs more than the capped available bytes")


def mosaic(stream, plan):
    headers = plan["intervals"]
    rows, cols = plan["tile"]
    height, width = plan["shape"]
    imagery = np.zeros((len(FRAME_IDS), height,width),dtype=np.uint16)
    buffers = stream.payloads(headers.values())
    for k, address in headers.items():
        y, x = np.array(divmod(k,ceil(width/cols)))*[rows,cols]
        valid_h, valid_w = min(height-y,rows),min(width-x,cols)
        tile = decode(buffers.pop(address), (rows,cols,25))
        imagery[:,y:y+valid_h,x:x+valid_w] = tile[:valid_h,:valid_w,FRAME_IDS].transpose(2,0,1)
    return imagery


def geography(path, geometry, grid):
    center = np.array([(BOX[0]+BOX[2])/2, (BOX[1]+BOX[3])/2])
    ll = geometry(grid[:,::-1])
    roi = shapely.box(BOX[0]-.025, BOX[1]-.025, BOX[2]+.025, BOX[3]+.025)
    local = lambda a: (a-center)*WGS_UNIT_M
    inside = ((ll >= BOX[:2]) & (ll <= BOX[2:])).all(axis=1)
    with ZipFile(path) as z:
        land, _ = clipped_land(z, roi)
    land = shapely.make_valid(shapely.transform(land, local))
    distance = np.full(len(grid),np.nan)
    distance[inside] = coast_distance(land, local(ll[inside]))
    delta = geometry(grid[inside][:,::-1] + [1,0]) - ll[inside]
    meter = np.nanmedian(np.linalg.norm(delta*WGS_UNIT_M, axis=-1))
    return distance, meter


def patch(frame, y, x, k):
    return frame[y-k:y+k+1,x-k:x+k+1]


def adjust_axis(a, b, c):
    div = a - 2*b + c
    return float(np.clip((a-c)/(2*div),-.5,.5)) if div < -1.e-8 else 0.


def pair_offset(template, target):
    if not np.all(target > 0.) or np.std(template) < .15:
        return np.full(2,np.nan), np.nan
    corr = cv2.matchTemplate(target,template,cv2.TM_CCOEFF_NORMED)
    i, j = np.unravel_index(np.argmax(corr),corr.shape)
    if min(i,j) < 1 or max(i,j) >= 2*SEARCH or corr[i,j] < MIN_CORRELATION:
        return np.full(2,np.nan), float(corr[i,j])
    sub = [adjust_axis(corr[i-1,j],corr[i,j],corr[i+1,j]),
           adjust_axis(corr[i,j-1],corr[i,j],corr[i,j+1])]
    return np.array([i,j],dtype=float) - SEARCH + sub, float(corr[i,j])


def tracker(im, plan, shore_path):
    cv2.setNumThreads(1)
    frames = np.log1p(im.astype(np.float32))
    reference = frames[2]
    starts = np.mgrid[EDGE:im.shape[1]-EDGE:STRIDE,EDGE:im.shape[2]-EDGE:STRIDE].reshape(2,-1).T
    intermediate = []
    for y,x in starts:
        window = patch(reference,y,x,8)
        dy,dx = np.unravel_index(np.argmax(window),window.shape)
        intermediate.append([np.clip(y+dy-8, EDGE, im.shape[1]-EDGE-1),
                             np.clip(x+dx-8, EDGE, im.shape[2]-EDGE-1)])
    grid = np.array(intermediate)
    distances, meters = geography(shore_path,plan["geometry"],grid)
    land, water = distances < -LAND_GUARD_M, distances > LAND_GUARD_M
    checker = ((starts-EDGE)//STRIDE).sum(axis=1)%2 == 0
    choices = np.full((len(grid),len(FRAME_IDS),2),np.nan)
    corr = np.full((len(grid),len(FRAME_IDS)),np.nan)
    contrast = np.full(len(grid),np.nan)
    for k in np.flatnonzero(land|water):
        y,x = grid[k]
        base = patch(reference,y,x,EDGE)
        template = patch(reference,y,x,CORE)
        if not np.all(base > 0.):
            continue
        contrast[k] = reference[y,x] - np.median(base)
        if contrast[k] < REF_CONTRAST:
            continue
        for band in [0,1,3,4]:
            choices[k,band],corr[k,band] = pair_offset(template,patch(frames[band],y,x,EDGE))
        choices[k,2] = 0.
        corr[k,2] = 1.
    complete = np.isfinite(choices).all(axis=(1,2))
    fit, hold, pool = land & checker, land & ~checker, water
    if (fit & complete).sum() < 8 or (hold & complete).sum() < 8:
        raise RuntimeError(f"Insufficient blind fit/hold land support: {(fit & complete).sum()}, {(hold & complete).sum()}")
    global_move = np.nanmedian(choices[fit & complete],axis=0)
    corrected = choices - global_move
    raw = np.linalg.norm(corrected[:,-1] - corrected[:,0],axis=1)
    floor = np.quantile(raw[hold & complete],.95)

    def signal(a):
        t = np.arange(a.shape[1]) - a.shape[1]//2
        centered = a - a.mean(axis=1,keepdims=True)
        approx = t[None,:,None]*np.einsum("j,ijk->ik",t,centered)[:,None,:]/(t@t)
        ss = (centered**2).sum(axis=(1,2))
        err = ((centered-approx)**2).sum(axis=(1,2))
        return np.divide(ss-err,ss,out=np.zeros_like(ss),where=ss>0.)

    signal_pre = signal(corrected)
    signal_wrong = signal(corrected[:,CONTROL_ORDER])
    def brief(mask):
        use = mask & complete
        visible = mask & np.isfinite(contrast) & (contrast >= REF_CONTRAST)
        return {
            "geometric_count":int(mask.sum()),"usable_reference_count":int(visible.sum()),
            "all_frames":int(use.sum()), "quantiles_median_90_95_max_endpoint_px":
                np.quantile(raw[use],[.50,.90,.95,1.]).tolist() if use.any() else None,
            "original_tail_coherent_count":int((use & (raw > floor) & (signal_pre >= .8)).sum()),
            "swapped_order_tail_coherent_count":int((use & (raw > floor) & (signal_wrong >= .8)).sum()),
            "above_static_tail_count":int((use & (raw > floor)).sum()),
            "median_minimum_template_correlation": float(np.median(corr[use].min(axis=1))) if use.any() else None,
            "median_reference_contrast": float(np.median(contrast[use])) if use.any() else None,
        }
    return dict(frame_numbers_one_based=[i+1 for i in FRAME_IDS],
                meters_per_column_overview_pixel=meters,
                global_fit_translation_dy_dx_px=global_move.tolist(),
                stationary_holdout_endpoint_p95_px=float(floor),land_fit=brief(fit),
                land_holdout=brief(hold),water=brief(pool))


def run(shore):
    item,url = open_asset()
    with RangeIO(url) as stream,tifffile.TiffFile(stream) as tif:
        plan = tile_plan(tif,BUDGET-stream.reserved)
        receipt = dict(level=plan["level"],shape=plan["shape"], tile_ids=list(plan["intervals"]),
                       ranges=[list(r) for r in plan["intervals"].values()],
                       archived_scientific_bytes=stream.size)
        print("Predeclared reads:",len(receipt["tile_ids"]),"tiles",
              sum(x[1] for x in receipt["ranges"]),"bytes",flush=True)
        image = mosaic(stream,plan)
        fields = tracker(image,plan,shore)
        return dict(scene=item["id"],source_item=ITEM,source_vid=url, roi_lonlat=BOX,
                    receipt=receipt,tiff_total_bytes=stream.read_bytes,
                    tiff_get_count=stream.get_count, tiff_etag=stream.etag, aggregate=fields)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("shore",type=Path, help="Existing official GSHHG 2.3.7 full-resolution zip")
    result = run(arg.parse_args().shore)
    (HERE/"results.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n",encoding="utf-8")

