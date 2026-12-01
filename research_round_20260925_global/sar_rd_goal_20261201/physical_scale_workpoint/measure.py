"""Calibrate on July 19 and replay on July 24 using the same physical sea at both scales."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from shapely.geometry import shape
from shapely.ops import transform
from shapely.prepared import prep

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "denmark_sar_teacher/private/geodeps"))
from affine import Affine
from pyproj import Transformer
from rasterio.features import geometry_mask

sys.path.insert(0, str(ROOT))
from score_ground import curve, mark_scene, metrics, reference_by_product, xyz
sys.path.insert(0, str(ROOT / "denmark_rd_blind_search"))
from search import box_sum, suppress


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


def block_average(array, n):
    h, w = array.shape
    return array.reshape(h//n,n,w//n,n).mean(axis=(1,3), dtype=np.float64)


def scene_inputs(day, polarization="VH"):
    if polarization not in {"VH", "VV"}:
        raise ValueError("Expected measured Sentinel-1 polarization")
    if day == "20200719":
        stage = ROOT / "combined_rd_models/private" / day
        cover = ROOT / "third_development_footprint/additional" / day / "private"
    elif day == "20200724":
        stage = ROOT / "teacher_direct_rd/private" / day
        cover = ROOT / "later_acquisitions" / day / "private"
    else:
        raise ValueError("Date is not a registered development pass")
    official = ROOT / "teacher_cohort_overlap/private" / day / "official"
    feature, = read(cover/"water_ne.geojson")["features"]
    water = shape(feature["geometry"])
    product = feature["properties"]["product"]
    meta = read(official/"image.json")
    grid = Affine(*meta["affine"])
    assert (grid.a, grid.e, grid.b, grid.d) == (10,-10,0,0)
    forward = Transformer.from_crs(4326,meta["epsg"],always_xy=True)
    inverse = Transformer.from_crs(meta["epsg"],4326,always_xy=True)
    sea = transform(forward.transform,water)
    shape_hw = meta["shape"]
    west,south,east,north = sea.bounds
    left,top = (~grid)*(west,north)
    right,bottom = (~grid)*(east,south)
    col,row = max(0,int(left)//12*12),max(0,int(top)//12*12)
    # Fine and coarse footprints share the original UTM grid origin. Exclude partial edge cells.
    end_col = min(int(np.ceil(right/12))*12,shape_hw[1]//12*12)
    end_row = min(int(np.ceil(bottom/12))*12,shape_hw[0]//12*12)
    arrays = [np.load(path,mmap_mode="r",allow_pickle=False) for path in
              (stage/"raw"/(polarization+"_dB.npy"), official/(polarization+"_dB.npy"),
               stage/"support.npy", official/(polarization+"_physical.npy"))]
    assert all(tuple(a.shape)==tuple(shape_hw) for a in arrays)
    fine_shape = ((end_row-row)//6,(end_col-col)//6)
    fine = {k:np.zeros(fine_shape,dtype=np.float64) for k in ("rd","focused")}
    valid = np.zeros(fine_shape,dtype=bool)
    for r in range(row,end_row,120):
        stop = min(r+120,end_row)
        loc = grid*Affine.translation(col,r)
        piece = np.s_[r:stop,col:end_col]
        mask = geometry_mask([sea],(stop-r,end_col-col),loc,invert=True)
        mask &= (arrays[2][piece] != 0) & (arrays[3][piece] != 0)
        for a in arrays[:2]:
            mask &= np.isfinite(a[piece]) & (a[piece] != -32768)
        rows = slice((r-row)//6,(stop-row)//6)
        valid[rows] = block_average(mask,6) == 1
        for k,a in zip(fine,arrays):
            db = np.where(mask,a[piece],0).astype(np.float64)
            fine[k][rows] = block_average(np.power(10.,db/10),6)
    coarse = {k:block_average(a,2) for k,a in fine.items()}
    bands = {60:(fine,valid), 120:(coarse,block_average(valid,2)==1)}
    meta_info = dict(original_area_km2=feature["properties"]["area_km2"],epsg=meta["epsg"])
    truth = reference_by_product(cover/"source.csv",{product:prep(water)})[product]
    return bands, grid*Affine.translation(col,row), forward, inverse, truth, meta_info


def local_domain(mask, width, guard):
    count = box_sum(mask.astype(np.int64),width)-box_sum(mask.astype(np.int64),guard)
    inside = ndimage.binary_erosion(mask,structure=np.ones((3,3)),border_value=0)
    return inside & (count*144 >= (width*width-guard*guard)*100),count


def peaks(array, valid, support, counts, width, guard, grid):
    field = np.zeros(array.shape)
    power = array[valid]
    assert (power>0).all() and np.isfinite(power).all()
    field[valid] = 10*np.log10(power)
    field[valid] -= np.median(field[valid])
    denom = np.maximum(counts,1)
    mean = (box_sum(field,width)-box_sum(field,guard))/denom
    sq = field*field
    variance = (box_sum(sq,width)-box_sum(sq,guard))/denom-mean*mean
    usable = support & (variance>1e-12)
    scores = np.full(array.shape,-np.inf)
    scores[usable] = (field[usable]-mean[usable])/np.sqrt(variance[usable])
    rr,cc = np.where((scores>0) & (scores==ndimage.maximum_filter(scores,3,mode="constant",cval=-np.inf)))
    x,y = grid*(cc+.5,rr+.5)
    return suppress([("water", float(scores[r,c]),0,0,int(r),int(c),float(e),float(n)) for r,c,e,n in zip(rr,cc,x,y)])


def choose(points):
    strict = max((r for r in points if r["tp"] and r["precision"]>=.9 and r["fp_per_1000_km2"]<=1),
                 key=lambda r:(r["tp"],r["threshold"]),default=None)
    loose = next((r for r in points if r["recall"]>=.8),None)
    return {"strict":None if strict is None else strict["threshold"],
            "recall_80":None if loose is None else loose["threshold"],"fixed_four":4.}


def run_day(day, locked=None, polarization="VH"):
    bands, origin, forward, inverse, original, info = scene_inputs(day,polarization)
    sizes = {60:(25,9),120:(13,5)}
    domains = {s:local_domain(mask,*sizes[s]) for s,(_,mask) in bands.items()}
    common = domains[120][0] & (block_average(domains[60][0],2)==1)
    area = int(common.sum())*120**2/1e6
    assert 0 < area <= info["original_area_km2"]*1.005
    base_grid = origin*Affine.scale(12)
    true_events = []
    for role,pt in original:
        lon = np.degrees(np.arctan2(pt[1],pt[0]))
        lat = np.degrees(np.arctan2(pt[2],np.hypot(pt[0],pt[1])))
        c,r = np.floor((~base_grid)*forward.transform(lon,lat)).astype(int)
        if 0 <= r < common.shape[0] and 0 <= c < common.shape[1] and common[r,c]:
            true_events.append((role,pt))
    counts = Counter(t for t,_ in true_events)
    info.update(original_refs=dict(Counter(t for t,_ in original)), common_refs=dict(counts),
                common_cells_120m=int(common.sum()), common_area_km2=area,
                valid_cells_before_interior={s:int(m.sum()) for s,(_,m) in bands.items()},
                interior_before_common={s:int(a.sum()) for s,(a,_) in domains.items()})
    results = {}
    thresholds = {}
    for scale,(channel,mask) in bands.items():
        domain = common if scale==120 else common.repeat(2,0).repeat(2,1)
        grid = origin*Affine.scale(scale//10)
        for name,arr in channel.items():
            key = f"{name}_{scale}m"
            peaks_xy = peaks(arr,mask,domain,domains[scale][1],*sizes[scale],grid)
            calls = []
            for peak in peaks_xy:
                lon,lat = inverse.transform(*peak[-2:])
                calls.append((peak[1],xyz(lat,lon),"mosaic"))
            marks,merged = mark_scene(true_events,calls)
            assert merged==0 and len(marks)==len(calls)
            points = curve(marks,counts["ship"],area)
            op = choose(points) if locked is None else locked[key]
            thresholds[key]=op
            outcomes = {kind:(None if value is None else metrics(Counter(t for s,t in marks if s>=value),
                         counts["ship"],area,value)) for kind,value in op.items()}
            results[key] = dict(positive_peaks=len(calls),outcomes=outcomes,all_peaks=points[-1] if points else None)
    return dict(date=day,domain=info,methods=results),thresholds


if __name__=="__main__":
    result,locked = run_day("20200719")
    write("calibration.json",result)
    write("thresholds.json",locked)
    later,_ = run_day("20200724",read(HERE/"thresholds.json"))
    write("development.json",later)
