"""Fit source imagery alignment, then measure held-out author tiles."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import shapely
from pyproj import Geod

import source

HERE = Path(__file__).resolve().parent
SHAPE = (2000, 3000)
FACTOR = 8
RADIUS = 24
MARGIN = 11
STEP = 7
GEOD = Geod(ellps="WGS84")


@dataclass(frozen=True)
class Tile:
    x: int
    y: int
    image: np.ndarray
    fit: bool


def norm(image, log=False):
    image = image.astype(np.float32)
    good = image > 0
    if log:
        image = np.log1p(image)
    lo, hi = np.quantile(image[good], [.02, .995]) if good.any() else (0., 1.)
    out = np.clip((image-lo) * (255 / max(hi-lo, 1.)), 0, 255).astype(np.uint8)
    out[~good] = 0
    return out


def registered_tiles(manifest):
    raw = manifest.read_bytes()
    doc = json.loads(raw)
    if len(doc["tiles"]) != 56 or doc["actual_valid_jpegs"] != 56 or doc["source_scene_wh"] != [24000,16000]:
        raise ValueError("Need a complete verified bounded #15 author atlas")
    rows = sorted({item["row_1based"] for item in doc["tiles"]})
    cols = sorted({item["col_1based"] for item in doc["tiles"]})
    tiles = []
    for item in doc["tiles"]:
        local = item["completed"]
        path = manifest.parent / local["file"].replace("\\", "/")
        b = path.read_bytes()
        if len(b) != local["bytes"] or sha256(b).hexdigest() != local["sha256"]:
            raise ValueError("Author chip digest changed")
        image = cv.imdecode(np.frombuffer(b, dtype=np.uint8), cv.IMREAD_GRAYSCALE)
        if image.shape != (800,800):
            raise ValueError("Author chip does not have original 800px support")
        row, col = item["row_1based"], item["col_1based"]
        x, y = item["origin_xy0"]
        if (x, y) != ((col-1)*800, (row-1)*800):
            raise ValueError("Unexpected author tile origin")
        small = cv.resize(image, (100,100), interpolation=cv.INTER_AREA)
        tiles.append(Tile(x//FACTOR, y//FACTOR, norm(small), (rows.index(row)+cols.index(col)) % 2 == 0))
    return tiles, dict(author_receipt_sha256=sha256(raw).hexdigest(),
                       retrieved_author_range_bytes=doc["actual_valid_range_bytes"], tiles=len(tiles))


def stable_pixel_mask(image, geometry, land):
    rows, cols = np.indices(image.shape, dtype=np.float32)
    en = geometry(np.column_stack((rows.ravel()*FACTOR, cols.ravel()*FACTOR)))
    ok = shapely.contains_xy(land, en[:, 0], en[:, 1]).reshape(image.shape)
    return ok & (image > 0)


def sift(image, mask, cap=11000):
    detector = cv.SIFT_create(nfeatures=cap, contrastThreshold=.018)
    keys, vec = detector.detectAndCompute(image, mask)
    return np.asarray([k.pt for k in keys], dtype=np.float32).reshape(-1,2), vec


def reciprocal(matcher, a, b):
    fwd = {x.queryIdx: x.trainIdx for x, y in matcher.knnMatch(a,b,k=2) if x.distance < .78*y.distance}
    back = {x.queryIdx: x.trainIdx for x, y in matcher.knnMatch(b,a,k=2) if x.distance < .78*y.distance}
    return [(i, j) for i, j in fwd.items() if back.get(j) == i]


def estimate(tiles, image, mask):
    authored, vectors, group = [], [], []
    inset = np.zeros_like(tiles[0].image)
    inset[12:-12, 12:-12] = 255
    for k, t in enumerate(tiles):
        if not t.fit:
            continue
        pts, v = sift(t.image, inset, cap=145)
        if v is not None:
            authored.extend(pts + [t.x,t.y])
            vectors.extend(v)
            group.extend([k]*len(v))
    a = np.asarray(authored, dtype=np.float32)
    vectors = np.asarray(vectors, dtype=np.float32)
    groups = np.asarray(group)
    matcher = cv.BFMatcher(cv.NORM_L2)
    tested = []
    best = None
    best_key = (-1,-1)
    for fx, fy in ((False,False),(True,False),(False,True),(True,True)):
        flip = (slice(None,None,-1 if fy else 1), slice(None,None,-1 if fx else 1))
        b, d = sift(image[flip].copy(), (mask[flip]*255).astype(np.uint8))
        if fx:
            b[:, 0] = image.shape[1]-1-b[:, 0]
        if fy:
            b[:, 1] = image.shape[0]-1-b[:, 1]
        matched = reciprocal(matcher, vectors, d)
        ia, ib = np.array(matched,dtype=int).reshape(-1,2).T
        pair_a, pair_b = a[ia], b[ib]
        model, ok = cv.estimateAffine2D(pair_a, pair_b, method=cv.RANSAC, ransacReprojThreshold=4.,
                                       maxIters=12000, confidence=.999) if len(ia)>=3 else (None,None)
        keep = ok[:,0].astype(bool) if ok is not None else np.zeros(len(ia),bool)
        info = dict(flip_x=fx,flip_y=fy,mutual_pairs=len(matched),affine_inliers=int(keep.sum()),
                    fit_tiles_with_inliers=int(np.unique(groups[ia][keep]).size))
        tested.append(info)
        key = (info["affine_inliers"],info["fit_tiles_with_inliers"])
        if model is not None and key > best_key:
            best_key = key
            best = (model, pair_a, pair_b, keep, info)
    if best is None or best_key[0] < 10 or best_key[1] < 3:
        return None, None, dict(candidates=tested, fit_landmarks=int(len(a)), admission=False)
    affine, aa, bb, keep, info = best
    h, hmask = cv.findHomography(aa, bb, cv.RANSAC, 4., maxIters=12000, confidence=.999)
    fit_error = np.linalg.norm(points(np.vstack((affine,[0,0,1])),aa[keep])-bb[keep],axis=1)
    return np.vstack((affine,[0,0,1])), h, dict(candidates=tested, selected=info, fit_landmarks=int(len(a)),
        admission=True, affine_fit_error_overview_px=summary(fit_error),
        homography_fit_inliers=int(hmask.sum()) if hmask is not None else 0)


def points(model, xy):
    arr = np.asarray(xy, dtype=float).reshape(-1,2)
    p = np.column_stack((arr,np.ones(len(arr)))) @ model.T
    return p[:, :2]/p[:, 2:]


def translated_template(tile, canvas, x, y):
    h, w = tile.shape
    lo_x, lo_y = x+MARGIN-RADIUS, y+MARGIN-RADIUS
    hi_x, hi_y = x+w-MARGIN+RADIUS, y+h-MARGIN+RADIUS
    if min(lo_x,lo_y)<0 or hi_x>canvas.shape[1] or hi_y>canvas.shape[0]:
        return None
    pattern = tile[MARGIN:-MARGIN,MARGIN:-MARGIN].astype(np.float32)
    ref = np.ascontiguousarray(canvas[lo_y:hi_y,lo_x:hi_x],dtype=np.float32)
    sim = cv.matchTemplate(ref, pattern, cv.TM_CCOEFF_NORMED)
    mirror = cv.matchTemplate(ref, np.ascontiguousarray(pattern[:,::-1]),cv.TM_CCOEFF_NORMED)
    _, peak, _, (ix,iy) = cv.minMaxLoc(sim)
    sim[max(0,iy-STEP):iy+STEP+1,max(0,ix-STEP):ix+STEP+1] = -1
    second = float(sim.max())
    return dict(delta_xy=[ix-RADIUS,iy-RADIUS],peak=float(peak),second=second,
                mirror_peak=float(mirror.max()), boundary=ix in (0,2*RADIUS) or iy in (0,2*RADIUS))


def summary(vals):
    a = np.asarray(vals)
    if not len(a):
        return None
    return dict(n=int(len(a)),median=float(np.median(a)),p90=float(np.quantile(a,.9)),maximum=float(a.max()))


def held(tile, canvas, src_support, model, geo, land):
    center = np.array([tile.x+49.5,tile.y+49.5])
    predicted = points(model,center)[0]
    dcoord = (src_support[0]-1,src_support[1]-1)
    if not (0 <= predicted[0] <= dcoord[1] and 0 <= predicted[1] <= dcoord[0]):
        return {"status":"predicted_outside_source"}
    wgs = geo(predicted[::-1][None, :] * FACTOR)[0]
    if not shapely.contains_xy(land,*wgs):
        return {"status":"center_not_strict_interior_land"}
    m = translated_template(tile.image, canvas, tile.x, tile.y)
    if m is None:
        return {"status":"not_full_search"}
    if m["boundary"] or m["peak"]<.45 or m["peak"]-m["second"]<.055 or m["peak"]-m["mirror_peak"]<.06:
        return {"status":"weak_ambiguous_or_boundary", "peak":m["peak"]}
    source_point = points(model,center + m["delta_xy"])[0]
    a,b = geo(np.vstack((predicted[::-1],source_point[::-1]))*FACTOR)
    error = GEOD.inv(*a,*b)[2]
    if not np.isfinite(error):
        return {"status":"corrected_outside_source"}
    return dict(status="admitted", geodetic_distance_m=float(error),
                source_native_error_px=float(np.linalg.norm(predicted-source_point)*FACTOR), **m)


def evaluate(tiles, target, model, geo, land):
    dst = (SHAPE[1],SHAPE[0])
    canvas = cv.warpPerspective(target, model, dst, flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR)
    rows = [held(t,canvas,target.shape,model,geo,land) for t in tiles if not t.fit]
    accepted = [r for r in rows if r["status"]=="admitted"]
    reasons = {k:sum(r["status"]==k for r in rows) for k in sorted({r["status"] for r in rows})}
    return dict(counts=reasons,
                geodetic_distance_m=summary([a["geodetic_distance_m"] for a in accepted]),
                source_native_error_px=summary([a["source_native_error_px"] for a in accepted]),
                below_120m=sum(a["geodetic_distance_m"]<=120. for a in accepted),
                below_200m=sum(a["geodetic_distance_m"]<=200. for a in accepted),
                valid_peaks=summary([r["peak"] for r in rows if "peak" in r]),
                mirror_minus_match=summary([a["mirror_peak"]-a["peak"] for a in accepted]))


def save(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("author_manifest",type=Path)
    parser.add_argument("output_dir",type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True)
    lock_path = args.output_dir/"lock.json"
    if lock_path.exists() or (args.output_dir/"results.json").exists():
        raise FileExistsError("Use a new result directory")
    cv.setNumThreads(3)
    cv.setRNGSeed(1526)
    tiles, authors = registered_tiles(args.author_manifest)
    official, official_receipt = source.overview()
    geo, geo_receipt = source.geolocation()
    land, land_receipt = source.land_geometry()
    stable = stable_pixel_mask(official,geo,land)
    signal = norm(official,log=True)
    affine, homography, fit = estimate(tiles,signal,stable)
    baseline = np.diag((official.shape[1]/SHAPE[1], official.shape[0]/SHAPE[0], 1.))
    save(lock_path, dict(official=official_receipt,authors=authors,geolocation=geo_receipt,land=land_receipt,
        opencv=cv.__version__, fit=fit, fit_tiles=sum(t.fit for t in tiles), held_out_tiles=sum(not t.fit for t in tiles),
        protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        fit_code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        source_code_sha256=sha256(Path(source.__file__).read_bytes()).hexdigest(),
        matrices_author_to_official_overview={k:(v.tolist() if v is not None else None)
            for k,v in (("affine",affine),("homography",homography),("size_only",baseline))},
        ship_labels_opened=False, independent_rd_scored=False))
    print("Registration estimated and frozen before held-out matching.",flush=True)
    suite = {k:evaluate(tiles,signal,v,geo,land) if v is not None else None
             for k,v in (("affine",affine),("homography",homography),("size_only",baseline))}
    save(args.output_dir/"results.json",dict(holdout=suite,lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),
                                            ship_labels_opened=False,independent_rd_scored=False))


if __name__ == "__main__":
    main()
