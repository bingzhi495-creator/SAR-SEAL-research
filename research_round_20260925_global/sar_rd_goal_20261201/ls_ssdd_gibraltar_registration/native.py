"""Evaluate an already-frozen coarse registration on bounded native GRD blocks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import zlib

import cv2 as cv
import numpy as np
import shapely

import source
from register import GEOD, norm, points, save, summary, translated_template

HERE = Path(__file__).resolve().parent
CAP = 19_000_000
CHIP = 256
PAD = 36


def predicted_native(coarse, size):
    scale8 = np.array([[8.,0.,3.5],[0.,8.,3.5],[0.,0.,1.]])
    affine = scale8 @ coarse @ np.linalg.inv(scale8)
    sx, sy = size[0]/24000., size[1]/16000.
    flip = np.array([[-sx,0.,size[0]-.5-.5*sx],[0.,sy,.5*sy-.5],[0.,0.,1.]])
    return {"frozen_affine": affine, "analytic_horizontal_flip_resize": flip}


def select_tiles(chips, models, shape, land, geo):
    rows = sorted({a["row_1based"] for a in chips})
    cols = sorted({a["col_1based"] for a in chips})
    used = set()
    entries = []
    for a in chips:
        y,x = a["row_1based"],a["col_1based"]
        if (rows.index(y)+cols.index(x)) % 2 == 0:
            continue
        center = np.asarray(a["origin_xy0"])+399.5
        mapped = points(models["frozen_affine"],center)[0]
        if not (0 <= mapped[0] < shape[0] and 0 <= mapped[1] < shape[1]):
            continue
        ll = geo(mapped[::-1][None,:])[0]
        if not shapely.contains_xy(land,*ll):
            continue
        ident = np.floor(mapped/source.TILE).astype(int)
        origin = ident*source.TILE
        u = CHIP/2+PAD+2
        vertices = center + np.array([[-u,-u],[u,-u],[-u,u],[u,u]])
        support = np.concatenate([points(model,vertices) for model in models.values()],axis=0) - origin
        if np.min(support)<0 or np.max(support)>source.TILE-1:
            continue
        key = tuple(ident.tolist())
        if key in used:
            continue
        used.add(key)
        entries.append((a,center,origin,key))
        if len(entries)==8:
            break
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("author_manifest",type=Path)
    p.add_argument("coarse_lock",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    cv.setNumThreads(3)
    if a.output.exists():
        raise FileExistsError("Use a new native receipt")
    lock = json.loads(a.coarse_lock.read_bytes())
    coarse = np.asarray(lock["matrices_author_to_official_overview"]["affine"])
    author_bytes = a.author_manifest.read_bytes()
    if sha256(author_bytes).hexdigest() != lock["authors"]["author_receipt_sha256"]:
        raise ValueError("Author manifest revision changed")
    author_doc = json.loads(author_bytes)
    geo, geo_rec = source.geolocation()
    land, land_rec = source.land_geometry()
    url = f"{source.BASE}/measurement/iw-vv.tiff"
    get = source.SCOPE["s3_range"]
    header, head = get(url,0,131_071)
    if sha256(header).hexdigest() != lock["official"]["ifd_header_sha256"]:
        raise ValueError("Official native source revision changed")
    pg = source.ifds(header)[0]
    size = [pg[i][2] for i in (256,257)]
    offs, lengths = (source.values(header,pg,i) for i in (324,325))
    if [pg[i][2] for i in (258,259,317,322,323)] != [16,8,1,source.TILE,source.TILE]:
        raise ValueError("COG native decoding assumptions changed")
    models = predicted_native(coarse,size)
    entries = select_tiles(author_doc["tiles"],models,size,land,geo)
    across = (size[0]+source.TILE-1)//source.TILE
    reads = [y*across+x for _,_,_,(x,y) in entries]
    spend = sum(lengths[i] for i in reads)+len(header)
    if spend>CAP:
        raise ValueError("Native COG transfer cap crossed")

    report = {k:[] for k in models}
    hashes = []
    for (item, center, origin, _), deep in zip(entries,reads,strict=True):
        ix, n = offs[deep], lengths[deep]
        body,_ = get(url,ix,ix+n-1,head["object_bytes"])
        decoder = zlib.decompressobj()
        decoded = decoder.decompress(body,2*source.TILE**2+1)
        if not decoder.eof or decoder.unused_data or len(decoded)!=2*source.TILE**2:
            raise ValueError("Unexpected native uint16 tile")
        tile = norm(np.frombuffer(decoded,dtype="<u2").reshape(source.TILE,source.TILE),log=True)
        hashes.append(sha256(body).hexdigest())
        record = item["completed"]
        author = (a.author_manifest.parent/record["file"].replace("\\","/")).read_bytes()
        if sha256(author).hexdigest() != record["sha256"]:
            raise ValueError("Author shot does not match the coarse lock")
        chip = cv.imdecode(np.frombuffer(author,dtype=np.uint8),cv.IMREAD_GRAYSCALE)
        half = CHIP//2
        tpl = norm(chip[400-half:400+half,400-half:400+half])
        corner = center - (CHIP/2-.5) - PAD
        for name, model in models.items():
            render = model.copy()
            render[:2,2] += model[:2,:2]@corner - origin
            canvas = cv.warpAffine(tile,render[:2],(CHIP+2*PAD,CHIP+2*PAD),
                                   flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR)
            match = translated_template(tpl,canvas,PAD,PAD)
            if (match["boundary"] or match["peak"]<.45 or match["peak"]-match["second"]<.055
                    or match["peak"]-match["mirror_peak"]<.06):
                report[name].append(dict(admitted=False,peak=match["peak"]))
                continue
            pair = points(model,[center,center+match["delta_xy"]])
            ll, pp = geo(pair[:,::-1])
            report[name].append(dict(admitted=True, geodetic_m=float(GEOD.inv(*ll,*pp)[2]),
                        target_px=float(np.linalg.norm(pair[0]-pair[1])), **match))
    counts = {}
    for name, rows in report.items():
        accepted = [r for r in rows if r["admitted"]]
        counts[name] = dict(qualified=len(accepted), source_native_px=summary([r["target_px"] for r in accepted]),
                            geodetic_m=summary([r["geodetic_m"] for r in accepted]),
                            within_120_m=sum(r["geodetic_m"]<=120. for r in accepted),
                            within_200_m=sum(r["geodetic_m"]<=200. for r in accepted),
                            correlation=summary([r["peak"] for r in accepted]))
    save(a.output,dict(protocol_sha256=sha256((HERE/"NATIVE_PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        fit_lock_sha256=sha256(a.coarse_lock.read_bytes()).hexdigest(), code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        eligible_tiles=len(entries), cog_range_bytes=spend, annotation=geo_rec, land=land_rec,
        tile_receipt_sha256=hashes, transforms={k:x.tolist() for k,x in models.items()},
        summary=counts, ship_labels_opened=False, independent_rd_scored=False))


if __name__ == "__main__":
    main()
