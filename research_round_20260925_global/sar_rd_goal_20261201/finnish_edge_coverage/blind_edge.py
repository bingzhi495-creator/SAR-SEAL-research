"""Apply frozen classical scores to predeclared edge masks. Does not read any vessel or facility reference."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy import ndimage
import shapely
from shapely.ops import unary_union

HERE=Path(__file__).resolve().parent
RULES=("A","B","C")
SOURCES=("rd","focused","permuted_rd","constant")


def read(p):
    return json.loads(p.read_bytes())


def write(p,obj):
    temp=p.with_suffix(".part")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    temp.replace(p)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def run(project,data):
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from search import ring_sum,score_grid,suppress
    bases=HERE.parent/"finnish_full_water"
    frozen=read(bases/"blind.json")
    cache=data/HERE.name/"private"
    grouped={r:defaultdict(lambda:defaultdict(list)) for r in RULES}
    group_sizes=defaultdict(dict);domain_commits={};areas=defaultdict(dict)
    for label in frozen["by_group"]:
        g=int(label)
        module=HERE.parent/("finnish_independent_sea" if g==3 else "finnish_full_water")
        folder=data/module.name/"private"/label
        meta=read(module/f"grid_{g}.json")
        assert not meta["used_references"]
        sizes={r:0 for r in RULES}
        for part,rec in enumerate(sorted(meta["parts"],key=lambda rec:rec["suffix"])):
            suffix=rec["suffix"]
            with np.load(folder/f"sea_{suffix}.npz") as grid:
                valid=grid["mask"]
                rd,focus=grid["power"],grid["reference"]
                xy=np.full((*valid.shape,2),np.nan);xy[valid]=grid["xy"]
                A=grid["core"]
            assert np.array_equal(valid,valid&np.isfinite(rd)&np.isfinite(focus)&(rd>0)&(focus>0))
            ring=ring_sum(valid.astype("i4"))
            assert np.array_equal(A,ndimage.binary_erosion(valid,structure=np.ones((3,3)))&(ring>=100))
            with np.load(cache/f"masks_{g}_{suffix}.npz") as m:
                B,C=m["B"],m["C"]
            masks=dict(A=A,B=B,C=C)
            assert np.all(~A|B) and np.all(~B|C) and not np.any(B&~valid) and not np.any(C&~valid)
            assert np.all(ring[B]>=100) and np.all(ring[C]>=36)
            for rule,mask in masks.items():sizes[rule]+=int(mask.sum())
            rng=np.random.default_rng(20240403+g+part)
            permuted=np.full(rd.shape,np.nan)
            permuted[valid]=rng.permutation(rd[valid])
            for key,field in zip(SOURCES,(rd,focus,permuted,np.ones(rd.shape))):
                scores=score_grid(field,valid,C,ring)
                for rule,mask in masks.items():
                    layer=np.where(mask,scores,-np.inf)
                    peaks=mask & (layer>0) & (layer==ndimage.maximum_filter(layer,size=3,mode="constant",cval=-np.inf))
                    for row,col in zip(*np.nonzero(peaks)):
                        grouped[rule][g][key].append((key,float(layer[row,col]),g,part,int(row),int(col),*xy[row,col]))
        assert sizes["A"]==frozen["by_group"][label]["cells"]
        group_sizes[label]=sizes
        domain_commits[label]={}
        for rule in RULES:
            p=cache/f"{rule}_{g}.wkb"
            areas[rule][g]=shapely.from_wkb(p.read_bytes())
            domain_commits[label][rule]=digest(p)
            assert areas[rule][g].is_valid
    summaries={};snapshot={}
    for scope,setting in frozen["cohorts"].items():
        groups=setting["groups"];caps=setting["caps"]
        src=data/"finnish_full_water/private"/f"blind_{scope}.npz"
        assert digest(src)==setting["blind_sha256"]
        with np.load(src) as original:
            listed={k.split("__")[0].removeprefix("classical_") for k in original.files if k.startswith("classical_")}
            assert listed==set(SOURCES)
            for rule in RULES:
                poly=unary_union([areas[rule][g] for g in groups]);km2=poly.area/1e6
                if rule=="A":assert abs(km2-setting["area_km2"])<1e-7
                records={};by_method={}
                for arm in SOURCES:
                    base=setting["reports"]["classical_"+arm]
                    pool=[q for g in groups for q in grouped[rule][g][arm]]
                    ordered=suppress(pool)
                    sets=dict(low=ordered[:caps[0]],medium=ordered[:caps[1]])
                    sets.update({k:[r for r in ordered if r[1]>=limit] for k,limit in base["thresholds"].items() if limit is not None})
                    emitted={}
                    for kind,rows in sets.items():
                        k=arm+"__"+kind
                        a=np.asarray([[r[2],r[1],*r[-2:]] for r in rows]).reshape(-1,4)
                        records[k]=a
                        emitted[kind]=len(a)
                        if rule=="A":assert np.array_equal(a,original["classical_"+k])
                        if len(a):
                            for g in np.unique(a[:,0]).astype(int):
                                pts=a[a[:,0]==g,2:]
                                assert np.all(shapely.covers(areas[rule][g],shapely.points(pts))), (rule,g,arm,kind)
                    if rule=="A":assert len(pool)==base["local_peaks"] and len(ordered)==base["after_nms"]
                    by_method[arm]=dict(local_maxima=len(pool),after_global_suppression=len(ordered),
                                        thresholds=base["thresholds"],emitted=emitted)
                p=cache/f"blind_{scope}_{rule}.npz"
                temp=p.with_suffix(".part.npz");np.savez_compressed(temp,**records);temp.replace(p)
                snapshot[scope+"_"+rule]=digest(p)
                summaries[scope+"_"+rule]=dict(groups=groups,area_km2=km2,unchanged_absolute_alarm_caps=caps,
                    additional_area_km2=km2-setting["area_km2"],sections_areal_overlap_removed_km2=sum(areas[rule][g].area for g in groups)/1e6-km2,
                    searched_lattice_centers=sum(group_sizes[str(g)][rule] for g in groups),methods=by_method)
    write(HERE/"blind.json",dict(uses_positions=False,original_classical_alarm_lists_byte_for_byte_numeric_equal=True,
        publication="Only aggregate counts and local ordinary archive commitments.",inputs=group_sizes,
        domain_sha256=domain_commits,blind_sha256=snapshot,sets=summaries))


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("project",type=Path);a.add_argument("data",type=Path)
    s=a.parse_args();run(s.project,s.data)

