"""Independently replay all new local ring scores and global suppression, using measured grids and frozen masks."""
import argparse
from collections import defaultdict
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import shapely
from shapely.ops import unary_union

from blind_edge import HERE,RULES,SOURCES,read,write,digest
from pathlib import Path


def keep(peaks):
    a=sorted(peaks,key=lambda row:(-row[0],*row[1:5]))
    if not a:return []
    blocked=np.zeros(len(a),dtype=bool);out=[]
    xy=np.asarray([p[-2:] for p in a]);tree=cKDTree(xy)
    for i,p in enumerate(a):
        if blocked[i]:continue
        out.append(p)
        ids=tree.query_ball_point(xy[i],240)
        blocked[ids]=True
    return out


def local(data,meta,cache):
    ring=np.ones((13,13),"f8");ring[4:9,4:9]=0
    events=defaultdict(list);sizes=defaultdict(int)
    for g_str in meta["domain_sha256"]:
        g=int(g_str);module=HERE.parent/("finnish_independent_sea" if g==3 else "finnish_full_water")
        base=data/module.name/"private"/str(g)
        for pi,part in enumerate(sorted(read(module/f"grid_{g}.json")["parts"],key=lambda x:x["suffix"])):
            s=part["suffix"]
            with np.load(base/f"sea_{s}.npz") as z:
                m=z["mask"];rd=z["power"];focus=z["reference"];a=z["core"]
                xy=np.zeros(m.shape+(2,));xy[m]=z["xy"]
            with np.load(cache/f"masks_{g}_{s}.npz") as zz:
                domains={"A":a,"B":zz["B"],"C":zz["C"]}
            n=ndimage.correlate(m.astype("f8"),ring,mode="constant",cval=0)
            assert np.all(np.rint(n)==n)
            denom=np.maximum(n,1)
            permuted=np.full(m.shape,np.nan)
            permuted[m]=np.random.default_rng(20240403+g+pi).permutation(rd[m])
            for key,field in (("rd",rd),("focused",focus),("permuted_rd",permuted)):
                p=np.zeros(m.shape)
                if not m.any():continue
                vals=10*np.log10(field[m])
                p[m]=vals-np.median(vals)
                mean=ndimage.correlate(p,ring,mode="constant",cval=0)/denom
                var=ndimage.correlate(p*p,ring,mode="constant",cval=0)/denom-mean**2
                sigma=np.sqrt(np.maximum(var,1e-12))
                z=(p-mean)/sigma
                for kind,mask in domains.items():
                    layer=np.where(mask & (var>1e-12),z,-np.inf)
                    positive=mask&(layer>0)&(layer==ndimage.maximum_filter(layer,size=3,mode="constant",cval=-np.inf))
                    for r,c in zip(*np.where(positive)):
                        events[kind,g,key].append((float(layer[r,c]),g,pi,int(r),int(c),*xy[r,c]))
            for k,q in domains.items():sizes[g,k]+=int(q.sum())
    return events,sizes


def verify(data):
    m=read(HERE/"blind.json");cache=data/HERE.name/"private"
    all_events,sizes=local(data,m,cache)
    from assess_edge import assign,reference_inputs,trim
    count=0;positions=0;max_delta=0.;checks={};overlap_checks={}
    all_geometries={r:{int(g):shapely.from_wkb((cache/f"{r}_{g}.wkb").read_bytes())
                         for g in m["domain_sha256"]} for r in RULES}
    refs={r:reference_inputs(geom,data) for r,geom in all_geometries.items()}
    for tag,scope in m["sets"].items():
        name,rule=tag.rsplit("_",1);groups=scope["groups"];caps=scope["unchanged_absolute_alarm_caps"]
        regions=[]
        for g in groups:
            p=cache/f"{rule}_{g}.wkb"
            assert digest(p)==m["domain_sha256"][str(g)][rule]
            regions.append(shapely.from_wkb(p.read_bytes()))
        area=unary_union(regions).area/1e6
        assert abs(area-scope["area_km2"])<1e-8
        assert sum(sizes[g,rule] for g in groups)==scope["searched_lattice_centers"]
        src=cache/f"blind_{tag}.npz";assert digest(src)==m["blind_sha256"][tag]
        with np.load(src) as f:
            for key in SOURCES:
                peak=[v for g in groups for v in all_events[rule,g,key]]
                ordered=keep(peak)
                summary=scope["methods"][key]
                assert len(peak)==summary["local_maxima"] and len(ordered)==summary["after_global_suppression"]
                selections={"low":ordered[:caps[0]],"medium":ordered[:caps[1]]}
                selections.update({k:[p for p in ordered if p[0]>=c] for k,c in summary["thresholds"].items() if c is not None})
                for mode,v in selections.items():
                    orig=f[key+"__"+mode]
                    q=np.asarray([(row[1],row[0],*row[-2:]) for row in v]).reshape(-1,4)
                    assert np.array_equal(q[:,2:],orig[:,2:]),(tag,key,mode)
                    different=q[:,0]!=orig[:,0]
                    if different.any():
                        # The identical focused GRD cell can be visible simultaneously in two bursts.
                        # Floating addition order changes which burst wins a true numerical tie.
                        assert key=="focused" and np.max(np.abs(q[different,1]-orig[different,1]))<1e-8
                        tracks,types,sites=refs[rule]
                        reports=trim(tracks["receiver",30],groups)
                        civil={k:v for k,v in reports.items() if k in types}
                        changes={}
                        for rad in (120,200,240):
                            for role,ref in (("all_broadcast",reports),("civilian",civil),("fixed",trim(sites,groups))):
                                old,_=assign(orig,ref,rad);alternate,_=assign(q,ref,rad)
                                changes[f"{role}_{rad}"]=dict(net=len(alternate)-len(old),changed_matched_keys=len(set(alternate)^set(old)))
                        overlap_checks[f"{tag}_{mode}"]=dict(identical_location_alternative_burst=int(different.sum()),association_changes=changes)
                    if len(q):
                        delta=float(abs(q[:,1]-orig[:,1]).max())
                        assert delta<5e-6
                        max_delta=max(max_delta,delta)
                        if len(q)>1:assert cKDTree(orig[:,2:]).query(orig[:,2:],k=2)[0][:,1].min()>240
                    count+=1;positions+=len(q)
        checks[tag]=dict(checked_real_union_km2=area,grid_centers=scope["searched_lattice_centers"])
    return dict(area_and_mask_replay=checks,verified_all_ordered_emission_coordinates=True,
        shared_focused_grd_cell_burst_ties=overlap_checks,signal_method="Direct 13x13 discrete correlation with its central 5x5 removed, positive z, independent cKDTree suppression.",
        merged_method_workpoints=count,emission_rows_including_repeated_workpoints=positions,
        maximum_absolute_z_difference=max_delta,all_points_registered_and_rule_radius_m=240)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);a=p.parse_args()
    write(HERE/"verification.json",verify(a.data))

