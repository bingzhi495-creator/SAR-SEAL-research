"""Read only COG tiles needed for geographically aligned historical reference crops."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "archive_background"))
from raster import VH, Transformer
from source import URL, record, reply, write_atomic
sys.path.append(str(ROOT))
from build_source_event_map import collapse


def roster():
    other = json.loads((ROOT / "teacher_split_audit/overlap.json").read_text())["scenes"].values()
    reserved = {r["utc_day"] for r in other} | {"20200221", "20200226"}
    orbits = {tuple(r["slc_product"].split("_")[i] for i in (0,7)) for r in other}
    products = {}
    with (ROOT / "engineering_local/mapping.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            parts = row["SLC_product_identifier"].split("_")
            day = parts[5][:8]
            if row["DATA_PARTITION"] == "validation" and day < "20200706" and day not in reserved and (parts[0],parts[7]) not in orbits:
                products[row["SLC_product_identifier"]] = (day,row["GRD_product_identifier"])
    days = sorted({day for day,_ in products.values()})
    if (len(products),len(days)) != (13,12):
        raise ValueError("Source scene roster changed")
    return products,set(days[3::4])


def read_references(products):
    indexed = defaultdict(lambda:defaultdict(list))
    with (ROOT / "engineering_local/SLCvalidation.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            prod = row["SLC_product_identifier"]
            if prod in products:
                indexed[prod][row["detect_id"]].append(row)
    events = {}
    for prod, by_id in indexed.items():
        refs = []
        for ident, rows in by_id.items():
            obj, _ = collapse(rows)
            role = obj["is_vessel"] if obj["confidence"] in ("HIGH","MEDIUM") else None
            location, = {(float(r["detect_lon"]),float(r["detect_lat"])) for r in rows}
            refs.append((ident,role,location))
        loc = np.deg2rad([r[2] for r in refs])
        lon,lat = loc.T
        xyz = 6371008.8*np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
        isolated = cKDTree(xyz).query(xyz,k=2)[0][:,1] > 200
        candidates = [r for r,ok in zip(refs,isolated) if ok and r[1] is not None]
        def order(row):
            return hashlib.sha256(("external-sar-20261201:"+row[0]).encode()).digest()
        subset = []
        for role in (False,True):
            subset.extend(sorted((r for r in candidates if r[1] == role),key=order)[:32])
        events[prod] = (subset, dict(total_events=len(refs),
                            isolated_known_counts=dict(Counter("ship" if r[1] else "nonship" for r in candidates))))
    return events


class Power(VH):
    @lru_cache(maxsize=12)
    def raw(self,tile):
        compressed = self.obtain(int(tile)).read_bytes()
        amplitude = self.pg.decode(compressed,int(tile))[0][0,:,:,0].astype(np.float32)
        return amplitude**2

    def patch(self, e, n):
        offsets = (np.arange(128) - 63.5)*5
        xx,yy = np.meshgrid(e+offsets,n-offsets)
        rc = self.pixel(xx.ravel(),yy.ravel())
        if not np.isfinite(rc).all():
            return None
        iy,ix = np.floor(rc).astype(int).T
        if iy.min()<0 or ix.min()<0 or iy.max()+1>=self.geom.h or ix.max()+1>=self.geom.w:
            return None
        dy,dx = (rc-np.floor(rc)).T
        val = np.zeros(len(rc))
        for y,x,w in ((iy,ix,(1-dy)*(1-dx)),(iy+1,ix,dy*(1-dx)),
                      (iy,ix+1,(1-dy)*dx),(iy+1,ix+1,dy*dx)):
            tile_ids = y//self.th*self.cols + x//self.tw
            for tile in np.unique(tile_ids):
                take = tile_ids==tile
                sampled = self.raw(int(tile))[y[take]%self.th,x[take]%self.tw]
                if np.any(sampled<=0):
                    return None
                val[take] += sampled*w[take]
        pooled = val.reshape(32,4,32,4).mean(axis=(1,3))
        return ((rankdata(pooled).reshape(32,32)-.5)*2/pooled.size-1).astype(np.float32)


def take_scene(args):
    prod, day, gid, held, entry, cache = args
    work = cache / prod
    work.mkdir(exist_ok=True)
    report = work / "admission.json"
    datafile = work / "windows.npz"
    if report.is_file() and datafile.is_file():
        return json.loads(report.read_text())
    subset, counts = entry
    stac_id = gid.rsplit("_",1)[0]
    asset = record(reply(URL+"/collections/sentinel-1-grd/items/"+stac_id).json())
    if asset["product"].rsplit("_",1)[0] != stac_id:
        raise ValueError("Archive sensing identifiers do not match the published GRD")
    assetdir = cache / asset["product"]
    assetdir.mkdir(exist_ok=True)
    annotation = assetdir / "vh.xml"
    if not annotation.is_file():
        write_atomic(annotation,reply(asset["annotation"]).content)
    lon,lat = np.median([r[2] for r in subset],axis=0)
    epsg = (32600 if lat>0 else 32700) + int(np.floor((lon+180)/6))+1
    radar = Power(asset,epsg,cache=cache)
    transform = Transformer.from_crs(4326,epsg,always_xy=True)
    xs, ys, coords, excluded = [], [], [], Counter()
    for _,ship,ll in subset:
        val = radar.patch(*transform.transform(*ll))
        if val is None:
            excluded["ship" if ship else "nonship"] += 1
            continue
        xs.append(val)
        ys.append(int(ship))
        coords.append(ll)
    radar.tiff.close()
    radar.raw.cache_clear()
    if not xs:
        raise ValueError("No radar windows in a selected product")
    np.savez_compressed(work/"partial.npz",x=np.stack(xs),y=np.asarray(ys),ll=np.asarray(coords))
    (work/"partial.npz").replace(datafile)
    summary = dict(slc=prod,grd_source=gid,grd_measured=asset["product"],vh_measurement=asset["vh"],
                   vh_annotation=asset["annotation"],date=day,source_holdout=held,
                   selected_counts=dict(Counter("ship" if r[1] else "nonship" for r in subset)),
                   valid_counts=dict(Counter("ship" if y else "nonship" for y in ys)),
                   excluded=dict(excluded),**counts)
    report.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print("admitted",day,summary["valid_counts"],flush=True)
    return summary


def run(cache):
    cache.mkdir(parents=True,exist_ok=True)
    products, held = roster()
    events = read_references(products)
    args = [(p,d,g,d in held,events[p],cache) for p,(d,g) in sorted(products.items(),key=lambda item:item[1])]
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(take_scene,args))
    (HERE / "admission.json").write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,default=HERE/"private")
    run(parser.parse_args().cache)
