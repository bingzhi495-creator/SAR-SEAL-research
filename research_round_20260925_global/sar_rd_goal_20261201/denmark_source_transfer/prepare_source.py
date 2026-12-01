"""Re-measure the admitted public focused GRD objects at the held-out ground lattice scale."""
import argparse
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
import zlib

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import tifffile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = HERE/"private"
sys.path.insert(0, str(ROOT/"tools_local"))
from pyproj import Geod
sys.path.insert(0, str(ROOT/"external_focused_objects"))
from source_audit import frames, native_inverse


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def samples(page, folder, byteorder, centers):
    th, tw = page.tilelength, page.tilewidth
    cols = (page.shape[1] + tw - 1)//tw
    assert int(page.compression) == 8 and int(page.predictor) in (1,2)
    @lru_cache(maxsize=12)
    def power(tile):
        filename = folder / (str(tile)+".deflate")
        if not filename.exists():
            return None
        data = filename.read_bytes()
        if len(data) != page.databytecounts[tile]:
            raise ValueError("Source compressed byte count mismatch")
        raw = np.frombuffer(zlib.decompress(data),dtype=byteorder+"u2").reshape(th,tw)
        if int(page.predictor) == 2:
            raw = np.cumsum(raw, axis=1, dtype=np.uint16)
        return raw.astype(np.float64)**2
    # A marginal consists of two separated four-sample groups at each of three coarse centers.
    axis = (np.array([-12, 0, 12])[:,None,None] + np.array([-3,3])[None,:,None] +
            np.array([-1.5,-.5,.5,1.5])[None,None,:]).reshape(-1)
    images, kept = [], []
    for i, (row, col) in enumerate(centers):
        y, x = np.meshgrid(row + axis, col + axis, indexing="ij")
        lo_y, lo_x = np.floor(y).astype(int), np.floor(x).astype(int)
        if lo_y.min()<0 or lo_x.min()<0 or lo_y.max()+1>=page.shape[0] or lo_x.max()+1>=page.shape[1]:
            continue
        value = np.zeros(y.shape)
        complete = True
        for dy,dx in ((0,0),(0,1),(1,0),(1,1)):
            yy, xx = lo_y+dy, lo_x+dx
            tiles = yy//th*cols + xx//tw
            for tile in np.unique(tiles):
                a = power(int(tile))
                if a is None:
                    complete=False
                    break
                idx = tiles == tile
                v = a[yy[idx]%th, xx[idx]%tw]
                if not np.all(v>0):
                    complete=False
                    break
                value[idx] += .25*v
            if not complete:
                break
        if complete:
            images.append(value.reshape(3,8,3,8).mean((1,3)))
            kept.append(i)
    return np.asarray(images), np.asarray(kept, dtype=int)


def beam_spacing(annotation, centers):
    xml=ET.parse(annotation)
    pts=sorted((int(g.findtext("line")),int(g.findtext("pixel")),float(g.findtext("longitude")),
                float(g.findtext("latitude"))) for g in xml.findall(".//geolocationGridPoint"))
    a=np.array(pts)
    rows,cols=np.unique(a[:,0]),np.unique(a[:,1])
    fn=RegularGridInterpolator((rows,cols), a[:,2:].reshape(len(rows),len(cols),2))
    geo=Geod(ellps="WGS84"); ll=fn(centers)
    distances=[]
    for delta in ((12,0),(0,12)):
        other=fn(centers+delta)
        distances.append(geo.inv(ll[:,0],ll[:,1],other[:,0],other[:,1])[2])
    return np.stack(distances,axis=1)


def run(cache):
    LOCAL.mkdir(exist_ok=True)
    xs, ys, scene, held, spacing = [], [], [], [], []
    data = []
    for i,(row,labels,ll) in enumerate(frames(cache)):
        folder=cache/row["grd_measured"]
        annotation=folder/"vh.xml"
        rc, residual=native_inverse(annotation,ll)
        center=np.rint(rc).astype(int)
        pitch=beam_spacing(annotation,center)
        within=np.all((pitch>=108)&(pitch<=132),axis=1)
        with tifffile.TiffFile(BytesIO((folder/"tiff_head.bin").read_bytes())) as t:
            image, ix=samples(t.pages[0],folder,t.byteorder,center)
        missing_support=len(labels)-len(ix)
        take=within[ix]
        bad_spacing=int((~take).sum())
        ix, image=ix[take], image[take]
        xs.append(image)
        ys.append(labels[ix])
        held.extend([row["source_holdout"]]*len(ix))
        scene.extend([i]*len(ix))
        spacing.append(pitch[ix])
        data.append(dict(source_day=row["date"], source_holdout=row["source_holdout"], admitted=len(labels),
                         valid=len(ix), ships=int(labels[ix].sum()), nonships=int(len(ix)-labels[ix].sum()),
                         missing_coarse_window_or_spacing=int(len(labels)-len(ix)),
                         missing_native_or_positive_power=missing_support, rejected_physical_spacing=bad_spacing,
                         max_inverse_residual_degrees=residual))
    pitch=np.concatenate(spacing)
    np.savez_compressed(LOCAL/"coarse_source.npz",power=np.concatenate(xs).astype(np.float32),y=np.concatenate(ys),
                        scene=np.asarray(scene),held=np.asarray(held))
    dump(HERE/"scale.json",dict(scenes=data, grid_input_shape=[3,3], previously_saved_shape=[32,32],
        stored_source_window_nominal_m=640, common_nominal_window_m=360,
        nominal_32_cells_at_target_pitch_m=3840, measured_spacing_min_median_max_m={
            k:np.percentile(pitch[:,j],[0,50,100]).tolist() for j,k in enumerate(("row","column"))}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    run(parser.parse_args().cache)
