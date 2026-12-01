"""Ground-project the measured historical single-VH RD onto official IW1 coordinates."""
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.stats import spearmanr
import shapely
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

from sensor import annotations, orbit, prescription, S3, S3ROOT
from signals import CACHE, DATA, HERE, METADATA, ROOT, read, write
import map_pass
map_pass.CACHE = CACHE
from map_pass import intensity, project, Transformer
sys.path.insert(0, str(ROOT / "denmark_rd_blind_search"))
from search import ring_sum


def geometry(group):
    feature, = [f for f in read(METADATA / "matched_local.geojson")["features"]
                if f["properties"]["index"] == group]
    assert feature["properties"]["swath"] == "IW1"
    footprint = shape(feature["geometry"])
    zones = read(DATA / "north_atlantic_source_check/zones.geojson")["features"]
    zone = unary_union([shapely.make_valid(shape(f["geometry"])).intersection(footprint)
                        for f in zones if f["properties"]["mrgid"] == 5686])
    region = read(DATA / "independent_pass_inventory/catalog_cache/ocean.json")["features"]
    water = unary_union([shapely.make_valid(shape(f["geometry"])).intersection(footprint) for f in region])
    return footprint, zone.intersection(water), footprint.difference(water)


def subsample(xml, region, read_focus):
    doc = ET.parse(xml)
    records = doc.findall(".//geolocationGridPoint")
    rc = np.array([[int(r.findtext(k)) for k in ("line", "pixel")] for r in records])
    llh = np.array([[float(r.findtext(k)) for k in ("longitude", "latitude", "height")] for r in records])
    yr, xr = np.unique(rc[:, 0]), np.unique(rc[:, 1])
    grid = llh[np.lexsort((rc[:, 1], rc[:, 0]))].reshape(len(yr), len(xr), 3)
    forward = RegularGridInterpolator((yr, xr), grid)
    inverse = LinearNDInterpolator(llh[:, :2], rc)
    edge = np.concatenate([grid[0, :, :2], grid[1:, -1, :2], grid[-1, -2::-1, :2], grid[-2:0:-1, 0, :2]])
    area = region.intersection(Polygon(edge))
    if area.is_empty or area.area < 1.e-7:
        return None
    inset = area.buffer(-.00002)
    border = shapely.get_coordinates(shapely.segmentize(inset, .004))
    if len(border) == 0:
        return None
    approx = inverse(border)
    approx = approx[np.isfinite(approx).all(axis=1)]
    if len(approx) == 0:
        return None
    swath, = [s for s in doc.findall(".//swathMerge") if s.findtext("swath") == "IW1"]
    bounds, = swath.findall("swathBoundsList/swathBounds")
    lower = np.array([int(bounds.findtext(k)) for k in ("firstAzimuthLine", "firstRangeSample")])
    upper = np.array([int(bounds.findtext(k)) for k in ("lastAzimuthLine", "lastRangeSample")])
    lo = np.maximum.reduce([approx.min(axis=0) - 120, rc.min(axis=0) + 7, lower + 5])
    hi = np.minimum.reduce([approx.max(axis=0) + 120, rc.max(axis=0) - 9, upper - 5])
    rows, cols = [np.arange(np.ceil(a/12)*12, np.floor(b/12)*12+1, 12, dtype=int) for a,b in zip(lo,hi)]
    if min(len(rows), len(cols)) < 2:
        return None
    valid = np.ones((len(rows), len(cols)), dtype=bool)
    samples, points = [], []
    shapely.prepare(region)
    for dr, dc in [(-3,-3),(-3,3),(3,-3),(3,3)]:
        rr, cc = np.meshgrid(rows+dr+1.5, cols+dc+1.5, indexing="ij")
        lon, lat, h = np.moveaxis(forward(np.stack((rr,cc),axis=-1)), -1, 0)
        valid &= shapely.contains_xy(region, lon, lat)
        # Pixel centers on the COG 4x overview are located at 4*k+1.5
        # native samples. Interpolate linear intensity on that same grid.
        sample = read_focus(rows+dr, cols+dc)
        valid &= np.isfinite(sample) & (sample>0)
        samples.append(sample)
        lo, la = np.deg2rad(lon), np.deg2rad(lat)
        radius = 6378137/np.sqrt(1-6.6943799901413165e-3*np.sin(la)**2)
        points.append(np.stack(((radius+h)*np.cos(la)*np.cos(lo), (radius+h)*np.cos(la)*np.sin(lo),
                                (radius*(1-6.6943799901413165e-3)+h)*np.sin(la)), axis=-1))
    return valid, np.array(points)[:,valid,:], np.mean(samples,axis=0), rows, cols


def evaluate(group, check_land=False):
    footprint, water, land = geometry(group)
    local = CACHE / str(group)
    packet = read(local/"headers.json")["attributes"]["metadata"]
    clock = read(local/"clock.json")
    power = np.load(local/"power.npy", mmap_mode="r",allow_pickle=False)
    assert power.shape[:2] == (85,64)
    _, orb = orbit()
    transform = Transformer.from_crs(4978,3035,always_xy=True)
    parts = []
    for xml in annotations():
        name = xml.parent.name
        suffix = name[-4:]
        url = S3+S3ROOT+name+"/measurement/iw-vh.tiff"
        region = land if check_land else water
        grid = subsample(xml,region,lambda rows,cols:intensity(url,rows,cols))
        if grid is None:
            continue
        valid, xyz, focus, rows, cols = grid
        if not valid.any():
            continue
        params = prescription(packet,xml)
        assert power.shape[-1] == packet[0]["samples_per_line"]-round(params["fs"]*packet[0]["tx_pulse_length"])+1
        if check_land:
            # Take a deterministic uniform grid-position sample, independent of either intensity.
            selected = np.linspace(0,xyz.shape[1]-1,min(4096,xyz.shape[1]),dtype=int)
            xyz = xyz[:,selected]
        field, support = project(power,{"xyz":xyz},clock,params,return_support=True,orbit=orb)
        keep = (support>0) & np.isfinite(field).all(axis=0) & (field[0]>0)
        if not keep.any():
            continue
        rec = dict(suffix=suffix, common=int(keep.sum()), without_range_support=int(np.count_nonzero(support==0)),
                   support_all_85=int(np.count_nonzero(support==85)), range_origin_s=params["physical_range_origin_s"],
                   matched_instrument=params["instrument_model"])
        if check_land:
            reference = focus[valid][selected][keep]
            rec["spearman_with_grd"] = {k:float(spearmanr(a[keep],reference).statistic) for k,a in zip(
                ("signed","opposite","permuted_doppler_bins","frequency_marginal"),field)}
        else:
            mask=np.zeros_like(valid);mask[valid]=keep
            applied=np.full(mask.shape,np.nan);applied[mask]=field[0,keep]
            focus[~mask]=np.nan
            core=ndimage.binary_erosion(mask,structure=np.ones((3,3))) & (ring_sum(mask.astype("i4"))>=100)
            xy=np.stack(transform.transform(*xyz[:,keep].mean(axis=0).T)[:2],axis=1)
            assert len(xy)==mask.sum() and np.isfinite(xy).all()
            out=local/("sea_"+suffix+".npz")
            np.savez(out.with_suffix(".partial.npz"),mask=mask,core=core,power=applied,reference=focus,xy=xy)
            out.with_suffix(".partial.npz").replace(out)
            rec.update(shape=list(mask.shape),search_core=int(core.sum()))
        parts.append(rec)
    filename = ("land_" if check_land else "grid_")+str(group)+".json"
    write(HERE/filename,dict(group=group,polarization="VH",epsg=3035,pixel_step=12,center_subpoints=4,
                              used_references=False,parts=parts))
    if not check_land:
        assert parts and sum(p["search_core"] for p in parts)>0
    return parts


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("group",type=int,choices=(30,33));p.add_argument("--land",action="store_true")
    a=p.parse_args()
    print(evaluate(a.group,a.land),flush=True)

