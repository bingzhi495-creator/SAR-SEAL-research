"""Measure nine Doppler shares at previously fixed search candidates and at July training anchors."""
import argparse
from collections import Counter
from pathlib import Path
import os
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import xlogy

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ROOT = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", PUBLIC))
sys.path.insert(0, str(PUBLIC/"focused_identity_full_sea"))
from measure_windows import banks, get, put, scan
sys.path.insert(0, str(PUBLIC/"dense_identity_heads"))
from identity_data import adapt, retained, split, POLAR
sys.path.insert(0, str(PUBLIC/"azimuth_spectrum_observability"))
from spectrum_grid import DAYS, GRID, SAFE, geometry, prepare_path, PATTERN, sensor_parameters
from sample import common, inverse_bilinear

def points(data, day):
    """Only July contributes labelled points. Return points in original fixed order."""
    Affine = scan.geolibs()[0]
    if day == DAYS[0]:
        _, _, _, _, _, grid, _, forward, inverse = scan.geometry(day)
    else:
        _, _, _, _, grid, _, forward, inverse = common(day)
    affine = grid * Affine.scale(2)
    calls = banks(data, day)
    counts = {key: len(c) for key, c in calls.items()}
    rc = np.concatenate([a[:, 1:] for a in calls.values()])
    x, y = affine*(rc[:, 1]+.5, rc[:, 0]+.5)
    xy = np.column_stack((x, y))
    labels = []
    if day == DAYS[0]:
        _, entries, truth_aff, _ = adapt.read_truth(day, data)
        assert affine == truth_aff
        kept = retained(entries, data/"dense_polar_channels"/day)
        anchors = [(k, v) for k, v, r, c in kept if k in ("ship","nonship") and
                   split(day, r, c) == "train" and adapt.inside(r, c)]
        xyz = np.array([v for _, v in anchors])
        lon, lat = np.rad2deg(np.arctan2(xyz[:,1], xyz[:,0])), np.rad2deg(np.arctan2(xyz[:,2], np.hypot(xyz[:,0], xyz[:,1])))
        ax, ay = forward.transform(lon, lat)
        xy = np.vstack((xy, np.column_stack((ax, ay))))
        labels = [int(k=="ship") for k,_ in anchors]
    lon, lat = inverse.transform(xy[:,0], xy[:,1])
    return counts, np.asarray(labels,dtype="i1"), xy, lon, lat, forward

def spectrum(path, raw_header, day, key, row, col):
    """Aperture-weighted within-window shares, concentration and mean band energy."""
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    prm = sensor_parameters(raw_header, SAFE[1], len(raw))
    start = (len(raw)-256)//2
    block = np.asarray(raw[start:start+256], dtype="c16").reshape(8,32,512)
    rng = np.random.default_rng([20261203,549,int(day),int(key)])
    inputs = (block, block*np.exp(2j*np.pi*rng.random((8,32,1))))
    powers = [np.abs(np.fft.fft(v,axis=1,norm="ortho"))**2 for v in inputs]
    total = np.zeros((len(col),2,11))
    weights = np.zeros(len(col))
    num = np.zeros(len(col),dtype=int)
    geom = prm[0]
    given = geom.valid(geom.pulse(row),col)
    for j in range(8):
        freq, rg, w = geometry(prm, start+32*j+15.5,row,col)
        kk = (np.floor(freq*32+.5).astype(int)[:,None]+np.arange(-4,5))%32
        cc = np.clip(np.floor(rg+.5).astype(int),1,510)[:,None]
        valid = given & (rg>=.5) & (rg<510.5) & (w>0)
        values = []
        for p in powers:
            bins = (p[j,kk,cc]+p[j,kk,cc-1]+p[j,kk,cc+1])/3
            norm = bins.sum(axis=1)
            shares = np.divide(bins,norm[:,None],out=np.zeros_like(bins),where=norm[:,None]>0)
            conc = 1+xlogy(shares,shares).sum(axis=1)/np.log(9)
            values.append(np.column_stack((norm/9.,conc,shares)))
            valid &= norm>0
        total += np.stack(values,axis=1)*np.where(valid,w,0)[:,None,None]
        weights += np.where(valid,w,0)
        num += valid
    assert (num>=4).all() and (weights>0).all()
    result = total / weights[:,None,None]
    assert np.allclose(result[:,:,2:].sum(axis=2),1.,rtol=0,atol=2e-13)
    return result

def run(data,day):
    jobs, labels, xy, lon, lat, forward = points(data,day)
    tree = cKDTree(xy)
    paths, folder = prepare_path(day)
    sizes = get(folder/"native_shapes.json")
    result = np.full((len(xy),2,11),np.nan)
    best = np.full(len(xy),-np.inf)
    max_distance = 0.
    max_power_err = max_conc_err = 0.
    chart_count = 0
    for path in paths:
        key = PATTERN.fullmatch(path.name)[7]
        head = ET.parse(path.with_name("DB_OPENSAR_VD_"+key+".xml")).getroot()
        from grid import ChipGeometry
        geo = ChipGeometry.from_metadata(head, SAFE[1], sizes[key])
        corners = np.column_stack(forward.transform(geo.longitudes,geo.latitudes))
        cen = corners.mean(0)
        idx = np.array(tree.query_ball_point(cen,np.linalg.norm(corners-cen,axis=1).max()+100),dtype=int)
        if not len(idx):continue
        r,c = inverse_bilinear(geo,lat[idx],lon[idx])
        a = np.clip(np.rint((r-2)/4).astype(int),0,len(GRID)-1)
        b = np.clip(np.rint((c-2)/4).astype(int),0,len(GRID)-1)
        la,lo = geo.geo(GRID[a],GRID[b])
        x,y = forward.transform(lo,la)
        dist = np.hypot(xy[idx,0]-x,xy[idx,1]-y)
        margin = np.minimum.reduce((r,c,511-r,511-c))
        with np.load(data/"azimuth_spectrum_observability"/day/(key+".npz")) as f:
            old = f["values"][:,a,b]
        # Source charts are visited in increasing numerical ID. Equal margins keep the first.
        ok = (margin>=0)&(dist<=60)&np.isfinite(old).all(0)&(old[0]>0)&(old[3]>0)&(margin>best[idx])
        if not ok.any():continue
        ids = idx[ok]
        grid_rc, recover = np.unique(np.column_stack((GRID[a[ok]],GRID[b[ok]])),axis=0,return_inverse=True)
        measured = spectrum(path,head,day,key,*grid_rc.T)[recover]
        previous_power = old[[0,3]][:,ok].T
        previous_conc = old[[1,2]][:,ok].T
        max_power_err = max(max_power_err,float(np.max(np.abs(measured[:,:,0]-previous_power)/previous_power)))
        max_conc_err = max(max_conc_err,float(np.max(np.abs(measured[:,:,1]-previous_conc))))
        result[ids]=measured
        best[ids]=margin[ok]
        max_distance=max(max_distance,float(dist[ok].max()))
        chart_count+=1
    assert max_power_err<1e-6 and max_conc_err<1e-6
    cache = data/HERE.name
    cache.mkdir(parents=True,exist_ok=True)
    info={}
    start=0
    for name,n in jobs.items():
        v=result[start:start+n]
        start+=n
        supp=np.isfinite(v).all(axis=(1,2))
        info[name]={"candidates":n,"spectra":int(supp.sum()),"fallback":int((~supp).sum())}
        np.savez(cache/f"{day}_{name}.npz",measure=v)
    if day==DAYS[0]:
        anchors=result[start:]
        supported=np.isfinite(anchors).all(axis=(1,2))
        assert len(labels)==len(anchors)
        info["july_train_anchors"]={key:dict(total=int((labels==i).sum()),measured=int(((labels==i)&supported).sum())) for i,key in enumerate(("nonship","ship"))}
        np.savez(cache/"july_train_anchors.npz",measure=anchors,label=labels)
    else:assert start==len(result)
    put(HERE/f"support_{day}.json",dict(support=info,charts_with_retained_updates=chart_count,
            maximum_allowed_match_distance_m=60,maximum_admitted_match_distance_over_updates_m=max_distance,
            original_band_power_max_relative_error=max_power_err,original_concentration_max_absolute_error=max_conc_err,
            late_object_reference_rows_read=0))
    print(day,info,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("day",choices=DAYS)
    args=p.parse_args();run(args.data,args.day)

