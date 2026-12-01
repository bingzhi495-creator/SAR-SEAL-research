"""Train paired single-date and geographically cleaned two-date civilian RD models."""
import argparse
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import box,shape
from shapely.ops import transform

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"ossdd_dense_adaptation"))
import adapt
from adapt import DAY as FIRST,LATE as SECOND,scan,get,put,STEPS,SEEDS,WIN,CONTEXT
START=("position","random")
ARMS=("single","double","prior_hard")
LATER=("20200824","20200910")
EARLY=(FIRST,SECOND)


def split(day,r,c):
    code=f"{day}/{r//512}/{c//512}".encode()
    return "cal" if int.from_bytes(hashlib.sha256(code).digest()[:4],"big")%3==0 else "train"


def folder(data,day):
    return data/("ossdd_dense_detector" if day in EARLY else "dense_later_replay")/day


def raw_sea(day,forward):
    src=ROOT/"third_development_footprint/additional"/day/"private" if day==FIRST else ROOT/"later_acquisitions"/day/"private"
    feature,=get(src/"water_ne.geojson")["features"]
    return transform(forward.transform,shape(feature["geometry"]))


def screen(data):
    aff,Transformer,*_=scan.geolibs()
    forward=Transformer.from_crs(4326,32631,always_xy=True)
    seas={d:raw_sea(d,forward) for d in (*EARLY,*LATER)}
    info=get(ROOT/"teacher_cohort_overlap/private"/SECOND/"official/image.json")
    assert info["epsg"]==32631
    base=aff(*info["affine"])*aff.scale(2)
    src=folder(data,SECOND)
    manifest=get(src/"grid.json")
    keep={}
    totals=Counter()
    raw_min=[]
    for filename in manifest["files"]:
        with np.load(src/filename) as z:
            r0,c0=z["offset"]
            sr,sc,h,w=z["core"]
            r,c=r0+sr,c0+sc
            # Use full 512-pixel block including portions outside its measured sea.
            polygon=box(*(base*(c,r+512)),*(base*(c+512,r)))
            distances=[float(polygon.distance(seas[day])) for day in LATER]
            count=int(z["domain"][sr:sr+h,sc:sc+w].sum())
            if min(distances)>1400:
                keep[filename]=split(SECOND,r,c)
                totals["retained_pre_guard_cells"]+=count
                raw_min.append(distances)
            else:
                totals["excluded_pre_guard_cells"]+=count
    assert sum(totals.values())==manifest["cells"]
    put(data/HERE.name/"eligible.json",keep)
    assert seas[FIRST].disjoint(seas[SECOND])
    stats=dict(registered_second_blocks=len(manifest["files"]),retained_second_blocks=len(keep),
               rejected_second_blocks=len(manifest["files"])-len(keep),pre_guard_cells=dict(totals),
               minimum_retained_whole_block_to_later_sea_m=np.min(raw_min,axis=0).tolist() if raw_min else None,
               first_date_original_sea_to_later_m=[float(seas[FIRST].distance(seas[d])) for d in LATER],
               two_early_original_seas_disjoint=True,two_early_original_seas_minimum_distance_m=float(seas[FIRST].distance(seas[SECOND])),
               later_dates=LATER,buffer_m=1400,second_full_supported_area_km2=manifest["area_km2"],second_original_area_km2=manifest["original_km2"])
    return keep,stats


def prepare(data,time_transfer=False):
    keep,stats=screen(data)
    if time_transfer:
        manifest=get(folder(data,SECOND)/"grid.json")
        keep={name:split(SECOND,*map(int,Path(name).stem.split("_"))) for name in manifest["files"]}
        put(data/HERE.name/"eligible_time.json",keep)
        stats=dict(registered_second_blocks=len(keep),spatial_intersection_with_later_possible=True,
                   eval_subdomain_buffer_m=2100,second_full_supported_area_km2=manifest["area_km2"],second_original_area_km2=manifest["original_km2"])
    _,entries,_,_=adapt.read_truth(SECOND,data)
    by_tile=defaultdict(list)
    roles={k:Counter() for k in ("train","cal","guard","removed")}
    for role,_,r,c in entries:
        name=adapt.tile_name(r,c)
        bucket=keep.get(name,"removed")
        if bucket in ("train","cal") and not adapt.inside(r,c):
            bucket="guard"
        roles[bucket][role]+=1
        by_tile[name].append((role,r,c))
    count={k:Counter() for k in ("train","cal")}
    src=folder(data,SECOND)
    records={k:[] for k in ("rd","mask","target")}
    for name,group in keep.items():
        with np.load(src/name) as z:
            r0,c0=z["offset"];sr,sc,h,w=z["core"]
            r,c=r0+sr,c0+sc
            rr,cc=np.ogrid[r:r+h,c:c+w]
            valid=z["domain"][sr:sr+h,sc:sc+w]&adapt.inside(rr,cc)
            count[group]["blocks"]+=1
            count[group]["cells"]+=int(valid.sum())
            if not valid.any() or group!="train":
                continue
            ship=np.zeros((h,w),bool)
            unknown=np.zeros_like(ship)
            for role,row,col in by_tile[name]:
                if role=="ship":ship[row-r,col-c]=True
                if role=="uncertain":unknown[row-r,col-c]=True
            known=valid&((adapt.around(unknown)>10)|ship)
            heat=np.exp(-adapt.around(ship)**2/(2*1.5**2)).astype("f4")
            channel=np.pad(z["rd"],CONTEXT)
            for i in range(0,h,WIN):
                for j in range(0,w,WIN):
                    ih,jw=min(WIN,h-i),min(WIN,w-j)
                    sl=np.s_[i:i+ih,j:j+jw]
                    if not known[sl].any():continue
                    pad=((0,WIN-ih),(0,WIN-jw))
                    records["mask"].append(np.pad(known[sl],pad))
                    records["target"].append(np.pad(heat[sl],pad))
                    crop=channel[sr+i:sr+i+ih+2*CONTEXT,sc+j:sc+j+jw+2*CONTEXT]
                    records["rd"].append(np.pad(crop,((0,WIN+2*CONTEXT-crop.shape[0]),(0,WIN+2*CONTEXT-crop.shape[1]))))
    for c in count.values():c["area_km2"]=c["cells"]*.0004
    usable=bool(roles["train"]["ship"] and roles["train"]["nonship"] and all(count[k]["cells"] for k in count))
    stats.update(clearance_uses_later_references=False,roles=roles,eligible_domains=count,usable=usable,
                 first_date=get(ROOT/"ossdd_dense_adaptation/split.json"))
    if usable:
        arrays={k:np.stack(v) for k,v in records.items()}
        positives=(arrays["target"]==1)&arrays["mask"]
        assert positives.sum()==roles["train"]["ship"]
        stats.update(second_windows=len(positives),second_positive_windows=int(positives.any((1,2)).sum()),
                     second_valid_training_loss_cells=int(arrays["mask"].sum()))
        np.savez(data/HERE.name/"second_patches.npz",**arrays)
    put(HERE/("time_admission.json" if time_transfer else "admission.json"),stats)
    print(usable,stats["roles"],stats["eligible_domains"],flush=True)


def train(data,equal_only=False):
    import torch.nn.functional as F
    from dense import CenterModel
    torch=adapt.gpu_setup()
    assert get(HERE/"time_admission.json")["usable"]
    cache=data/HERE.name
    recs=[]
    for file in (data/"ossdd_dense_adaptation/patches.npz",cache/"second_patches.npz"):
        with np.load(file) as ar:
            recs.append({k:ar[k] for k in ("rd","mask","target")})
    counts=[len(z["mask"]) for z in recs]
    centers=[((z["target"]==1)&z["mask"]).sum((1,2)) for z in recs]
    center_counts=np.concatenate(centers)
    x,known,target=(torch.from_numpy(np.concatenate([z[k] for z in recs])[:,None]).cuda() for k in ("rd","mask","target"))
    runs={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        one=np.column_stack((rng.choice(counts[0],(STEPS,2)),rng.choice(np.flatnonzero(centers[0]),(STEPS,2))))
        rng2=np.random.default_rng(np.random.SeedSequence([seed,20200724]))
        two=one.copy()
        two[:,1]=counts[0]+rng2.choice(counts[1],STEPS)
        two[:,3]=counts[0]+rng2.choice(np.flatnonzero(centers[1]),STEPS)
        if equal_only:
            rng_equal=np.random.default_rng(np.random.SeedSequence([seed,20200724,1]))
            equal=one.copy()
            for step in range(STEPS):
                for slot in (1,3):
                    target_count=centers[0][one[step,slot]]
                    candidates=np.flatnonzero(centers[1]==target_count)
                    equal[step,slot]=counts[0]+rng_equal.choice(candidates)
            assert np.array_equal(center_counts[equal],center_counts[one])
        variants=(("double_equal",equal),) if equal_only else (("single",one),("double",two))
        for init in START:
            for tag,idx in variants:
                torch.manual_seed(seed)
                m=CenterModel().cuda().train()
                if init=="position":
                    m.load_state_dict(torch.load(data/"ossdd_dense_detector"/f"{init}_{seed}.pt",map_location="cpu"))
                opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001)
                losses=[]
                for ix in idx:
                    heat,mask=target[ix],known[ix]
                    logit=m(x[ix])[:,:,CONTEXT:-CONTEXT,CONTEXT:-CONTEXT]
                    p=logit.sigmoid()
                    positive=(heat==1)&mask
                    neg=F.softplus(logit)*p.square()*(1-heat)**4
                    pos=F.softplus(-logit)*(1-p).square()*positive
                    loss=((neg*mask).sum()+pos.sum())/positive.sum().clamp_min(1)
                    opt.zero_grad();loss.backward();opt.step()
                    losses.append(float(loss.detach()))
                name=f"{init}_{tag}_{seed}"
                record=dict(first8=float(np.mean(losses[:8])),last8=float(np.mean(losses[-8:])),
                            distinct_windows=len(np.unique(idx)),center_exposures=int(center_counts[idx].sum()),
                            exposures_by_day=[int((idx<counts[0]).sum()),int((idx>=counts[0]).sum())],
                            schedule_sha256=hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest())
                if equal_only:
                    record["all_four_center_count_slots_identical_to_single_on_every_step"]=True
                if tag=="single":
                    old=torch.load(data/"ossdd_dense_adaptation"/f"{init}_rd_{seed}.pt",map_location="cpu")
                    record["maximum_baseline_parameter_difference"]=max(float((v.cpu()-old[k]).abs().max()) for k,v in m.state_dict().items())
                    assert record["maximum_baseline_parameter_difference"]==0
                torch.save(m.state_dict(),cache/(name+".pt"))
                runs[name]=record
    put(HERE/("training_equal.json" if equal_only else "training.json"),dict(seeds=SEEDS,updates=STEPS,batch_size=4,parameters=sum(v.numel() for v in m.parameters()),
                                  hardware=torch.cuda.get_device_name(),fits=runs))


def predict(data,day,equal_only=False):
    torch=adapt.gpu_setup()
    from dense import CenterModel,peak_indices,suppress
    cache=data/HERE.name
    src=folder(data,day)
    only=get(cache/"eligible_time.json") if day==SECOND else {}
    nets={}
    for init in START:
        for tag in (("double_equal",) if equal_only else ARMS):
            name=f"{init}_{tag}"
            nets[name]=[]
            for seed in SEEDS:
                file=data/"dense_hard_background"/f"{init}_hard_{seed}.pt" if tag=="prior_hard" else cache/f"{name}_{seed}.pt"
                m=CenterModel().cuda().eval()
                m.load_state_dict(torch.load(file,map_location="cpu"))
                nets[name].append(m)
    count=parts=0
    rows=defaultdict(list)
    rows_sub=defaultdict(list)
    subcells=0
    subset=np.load(cache/(day+"_domain.npz")) if day in LATER else None
    for name in get(src/"grid.json")["files"]:
        with np.load(src/name) as z,torch.inference_mode():
            sr,sc,h,w=z["core"];r0,c0=z["offset"];r,c=r0+sr,c0+sc
            if (day==FIRST and adapt.split(r,c)!="cal") or (day==SECOND and only.get(name)!="cal"):
                continue
            domain=z["domain"]
            qr,qc=np.ogrid[r:r+h,c:c+w]
            mask=np.zeros_like(domain)
            mask[sr:sr+h,sc:sc+w]=domain[sr:sr+h,sc:sc+w]&(adapt.inside(qr,qc) if day in EARLY else True)
            count+=int(mask.sum());parts+=1
            if subset is not None:
                submask=np.zeros_like(mask)
                submask[sr:sr+h,sc:sc+w]=subset[name[:-4]]
                assert not np.any(submask&~mask)
                subcells+=int(submask.sum())
            x=torch.from_numpy(z["rd"][None,None]).cuda()
            for arm,models in nets.items():
                field=torch.stack([m(x) for m in models]).mean(0)[0,0].cpu().numpy()
                ys,xs=peak_indices(field,domain)
                take=mask[ys,xs];ys,xs=ys[take],xs[take]
                rows[arm].append(np.column_stack((field[ys,xs],r0+ys,c0+xs)))
                if subset is not None:
                    ok=submask[ys,xs]
                    rows_sub[arm].append(rows[arm][-1][ok])
    if subset is not None:subset.close()
    calls={}
    for arm,arrays in rows.items():
        a=np.concatenate(arrays)
        inp=[("sea",float(s),0,0,int(r),int(c),c*20.,r*20.) for s,r,c in a]
        calls[arm]=np.asarray([(v[1],v[4],v[5]) for v in suppress(inp)],dtype="f8").reshape(-1,3)
    expected=(get(HERE/"time_admission.json")["eligible_domains"]["cal"]["cells"] if day==SECOND else
              get(ROOT/"ossdd_dense_adaptation/split.json")["domains"]["cal"]["cells"] if day==FIRST else get(src/"grid.json")["cells"])
    assert count==expected
    if day!=SECOND and not equal_only:
        ref=data/"dense_hard_background"/(day+".npz") if day==FIRST else src/"calls_hard.npz"
        with np.load(ref) as old:
            for init in START:
                for tag,previous in (("single","plain"),("prior_hard","hard")):
                    key=init+"_"+previous+("" if day==FIRST else "__rd")
                    assert np.array_equal(calls[init+"_"+tag],old[key])
    suffix="_equal" if equal_only else ""
    np.savez_compressed(cache/(day+suffix+".npz"),**calls)
    if rows_sub:
        subcalls={}
        for arm,arrays in rows_sub.items():
            a=np.concatenate(arrays)
            inp=[("sea",float(s),0,0,int(r),int(c),c*20.,r*20.) for s,r,c in a]
            subcalls[arm]=np.asarray([(v[1],v[4],v[5]) for v in suppress(inp)],dtype="f8").reshape(-1,3)
        np.savez_compressed(cache/(day+suffix+"_sub.npz"),**subcalls)
        assert subcells==get(HERE/"geography.json")["later_subdomains"][day]["cells"]
    put(HERE/f"scan{suffix}_{day}.json",dict(cells=count,blocks=parts,area_km2=count*.0004,candidates={k:len(v) for k,v in calls.items()},
                                     previous_four_streams_exact=True if day!=SECOND and not equal_only else None))
    print(day,count,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("prepare","prepare_time","train","predict"))
    p.add_argument("data",type=Path);p.add_argument("--day",choices=(*EARLY,*LATER),default=FIRST);p.add_argument("--equal-only",action="store_true")
    a=p.parse_args();(a.data/HERE.name).mkdir(parents=True,exist_ok=True)
    if a.stage in ("prepare","prepare_time"):prepare(a.data,a.stage=="prepare_time")
    elif a.stage=="train":train(a.data,a.equal_only)
    else:predict(a.data,a.day,a.equal_only)
