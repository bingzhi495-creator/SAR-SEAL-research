"""Compare five ground radial-velocity hypotheses without changing actual sea support."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.stats import spearmanr
from shapely import from_wkb
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "norway_beam_window_gate"))
import gate
from gate import GROUPS, KEEP

C = 299_792_458.
VELOCITIES = (-4., -2., 0., 2., 4.)
MOTION = {"frequency_only": 0., "signed_walk": 1., "opposite_walk": -1.}
METHODS = ("all_static", "center_static", *MOTION)


def selected_power(power, frame, freq, columns, pri):
    n_bins = power.shape[1]
    bins = freq * pri * n_bins + n_bins / 2
    bin0 = np.floor(bins).astype(np.intp)
    col0 = np.floor(columns).astype(np.intp)
    fb = bins - bin0
    fc = columns - col0
    lo, hi = bin0 % n_bins, (bin0 + 1) % n_bins
    left = (1-fb) * power[frame, lo, col0] + fb * power[frame, hi, col0]
    right = (1-fb) * power[frame, lo, col0+1] + fb * power[frame, hi, col0+1]
    return (1-fc) * left + fc * right


def measurements(xyz, power, t, clock, params, orbit, centers, geometry):
    coords = xyz.reshape(-1, 3)
    breadth, cells = xyz.shape[:2]
    assert breadth == 4
    all_static = np.empty(len(coords))
    center_static = np.empty(len(coords))
    swept = np.empty((len(MOTION), len(VELOCITIES), len(coords)))
    outside = np.empty(len(coords), dtype=bool)
    pri = clock["pri_s"]
    freq_per_speed = -2 * params["carrier_hz"] / C
    fast_columns_per_m = 2 * params["fs"] / C
    tref = (t[0] + t[-1]) / 2
    r_max = power.shape[2] - 1
    for start in range(0, len(coords), 384):
        part = slice(start, min(start + 384,len(coords)))
        delay, nominal_f = geometry(coords[part], t, clock["rank_swst_s"], orbit, params["carrier_hz"])
        col = (delay - params["physical_range_origin_s"]) * params["fs"]
        original = gate.lookup(power, nominal_f, col, pri)
        all_static[part] = original.mean(axis=1)
        half = (col.mean(axis=1) < power.shape[2] / 2).astype(int)
        order = np.argsort(np.abs(nominal_f - centers[half]), axis=1, kind="stable")[:, :KEEP]
        selected_f = np.take_along_axis(nominal_f, order, axis=1)
        selected_r = np.take_along_axis(col, order, axis=1)
        center_value = np.take_along_axis(original, order, axis=1).mean(axis=1)
        center_static[part] = center_value
        walk = (t[order] - tref) * fast_columns_per_m
        shifted_extent = max(map(abs, VELOCITIES)) * np.abs(walk)
        safe = np.all((selected_r >= shifted_extent) & (selected_r + shifted_extent < r_max), axis=1)
        outside[part] = ~safe
        for mi, sign in enumerate(MOTION.values()):
            swept[mi, :, part] = center_value
            if not safe.any():
                continue
            for vi, v in enumerate(VELOCITIES):
                f = selected_f[safe] + freq_per_speed * v
                r = selected_r[safe] + sign * v * walk[safe]
                swept[mi, vi, part][safe] = selected_power(power, order[safe], f, r, pri).mean(axis=1)
    zero = VELOCITIES.index(0.)
    assert np.allclose(swept[:,zero],center_static[None],rtol=2e-14,atol=0)
    center = center_static.reshape(breadth,cells).mean(axis=0)
    fields = {"all_static": all_static.reshape(breadth,cells).mean(axis=0), "center_static":center}
    speed_values = swept.reshape(len(MOTION),len(VELOCITIES),breadth,cells).mean(axis=2)
    fall_back = outside.reshape(breadth,cells).any(axis=0)
    picks = {}
    for j,name in enumerate(MOTION):
        mean_power = speed_values[j]
        mean_power[:,fall_back] = center[fall_back]
        chosen = np.argmax(mean_power,axis=0)
        fields[name] = np.take_along_axis(mean_power, chosen[None,:],axis=0)[0]
        picks[name] = np.bincount(chosen[~fall_back],minlength=len(VELOCITIES)).tolist()
    return fields, {"shared_static_fallback_cells": int(fall_back.sum()), "chosen_velocity_counts":picks,
                    "range_cell_spacing_m": 1/fast_columns_per_m}


def blinded(data):
    sys.path.insert(0, str(PUBLIC / "norway_doppler_drift"))
    from drift import config, old, original
    from projector import geometry
    sys.path.insert(0, str(PUBLIC / "finnish_independent_sea"))
    from blind import apply_rules
    from search import ring_sum, score_grid

    annotations,orbit=config()
    source=old.CACHE
    archive=data/"norway_aperture_compare"
    prior=gate.read(PUBLIC/"norway_beam_window_gate"/"lock.json")
    peaks=defaultdict(list)
    thresholds={m:{"z4":4.} for m in METHODS}
    polygons=[]
    details={}
    for g in GROUPS:
        power=np.load(archive/f"p128_{g}.npy",mmap_mode="r",allow_pickle=False)
        p64=np.load(source/str(g)/"power.npy",mmap_mode="r",allow_pickle=False)
        clock=gate.read(archive/f"clock_{g}.json")
        t=np.asarray(clock["centres_s"])
        old_clock=gate.read(source/str(g)/"clock.json")
        assert len(t)==81 and np.array_equal(t,old_clock["centres_s"][2:-2])
        assert power.shape[:2]==(81,128)
        centers,guides=gate.guide(p64[2:-2],t,1/clock["pri_s"])
        assert guides==prior["rates"][str(g)]["empirical"]
        packet=gate.read(source/str(g)/"headers.json")["attributes"]["metadata"]
        _,water,_=original.geometry(g)
        polygons.append(from_wkb((source/f"domain_{g}.wkb").read_bytes()))
        details[str(g)]={}
        specs=gate.read(PUBLIC/"norway_rd_search"/f"grid_{g}.json")["parts"]
        for part,suffix in enumerate(sorted(p["suffix"] for p in specs)):
            xml,=(x for x in annotations if x.parent.name[-4:]==suffix)
            params=original.prescription(packet,xml)
            with np.load(source/str(g)/f"sea_{suffix}.npz",allow_pickle=False) as cache:
                mask,core,ref=cache["mask"],cache["core"],cache["reference"]
                xy=np.full(mask.shape+(2,),np.nan)
                xy[mask]=cache["xy"]
            if not core.any():
                continue
            gmask,xyz,_,_,_=original.subsample(xml,water,lambda y,x:np.ones((len(y),len(x))))
            assert gmask.shape==mask.shape and np.all(gmask[mask])
            fields, diagnostics = measurements(xyz[:,mask[gmask]],power,t,clock,params,orbit,centers,geometry)
            with np.load(archive/f"water_{g}_{suffix}.npz",allow_pickle=False) as old_rows:
                np.testing.assert_allclose(fields["all_static"],old_rows["common128"][mask],rtol=2e-12,atol=0)
            count=ring_sum(mask.astype("i4"))
            focused=score_grid(ref,mask,core,count)[core]
            diagnostics["core_cells"]=int(core.sum())
            diagnostics["all_valid_cells"]=int(mask.sum())
            correlations={}
            for name,vector in fields.items():
                field=np.full(mask.shape,np.nan)
                field[mask]=vector
                scores=score_grid(field,mask,core,count)
                correlations[name]=float(spearmanr(scores[core],focused).statistic)
                if name in ("all_static","center_static"):
                    arm="all" if name=="all_static" else "center"
                    expected=prior["parts"][str(g)][suffix]["correlation"][arm]
                    assert abs(correlations[name]-expected)<1e-12
                maxima=ndimage.maximum_filter(scores,size=3,mode="constant",cval=-np.inf)
                found=core & (scores>0) & (scores==maxima)
                peaks[name].extend((name,float(scores[r,c]),g,part,int(r),int(c),*xy[r,c]) for r,c in zip(*np.nonzero(found)))
            diagnostics["grd_spearman"]=correlations
            details[str(g)][suffix]=diagnostics
            print(g,suffix,diagnostics["core_cells"],diagnostics["shared_static_fallback_cells"],flush=True)
    area=unary_union(polygons).area/1.e6
    assert abs(area-prior["area_km2"])<1e-7
    stats,rows=apply_rules(area,peaks,thresholds)
    assert stats["all_static"]==prior["scores"]["classical_all"]
    assert stats["center_static"]==prior["scores"]["classical_center"]
    lock={"groups":list(GROUPS),"velocity_m_s":VELOCITIES,"searched_area_km2":area,"windows_per_center_arm":KEEP,
          "protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
          "geometry_notes":details,"scores":stats,"receipt_uses_tracks":False,"formal_confirmation_scored":False,
          "new_waveform_transfer_bytes":0,"new_array_files":0}
    return lock,rows


def write(path, record):
    with path.open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(record,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    names=("lock.json","results.json")
    if any((a.out/n).exists() for n in names):
        raise FileExistsError("Use a new release or replay directory")
    a.out.mkdir(exist_ok=True)
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(a.project)
    os.environ["SAR_RD_DATA_ROOT"]=str(a.data)
    sys.path.insert(0,str(a.project/"denmark_rd_blind_search"))
    lock,rows=blinded(a.data)
    write(a.out/"lock.json",lock)
    print("Blinded fields verified and alarm counts frozen",flush=True)
    gate.assess(a.project,a.data,a.out,rows)
    print(json.dumps(gate.read(a.out/"results.json")["results"]),flush=True)
