"""Scan the fixed sea grid and apply the geographic mask before separate cross-tile suppression."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from identity_data import HERE,ROOT,POLAR,ARMS,EARLY,LATER,SEEDS,adapt,get,put,split
from network import load_trained,ship_score
from train_scan import model as dual_source_model
from dense import peak_indices,suppress


def names():
    return ["ordinary"]+[k for arm in (*ARMS,"true_object") for k in (arm,*(f"{arm}_{s}" for s in SEEDS))]


def compress(rows):
    result={}
    for key,v in rows.items():
        points=[("sea",float(s),0,0,int(r),int(c),c*20.,r*20.) for s,r,c in np.concatenate(v)]
        result[key]=np.array([(p[1],p[4],p[5]) for p in suppress(points)],dtype="f8").reshape(-1,3)
    return result


def predict(data,day):
    adapt.gpu_setup()
    src=data/"dense_polar_channels"/day
    nets={(a,s):load_trained(data,a,s) for a in ARMS for s in SEEDS}
    ordinary=[]
    for seed in SEEDS:
        _,m=dual_source_model(data,seed,torch)
        m.load_state_dict(torch.load(src.parent/f"aligned_{seed}.pt",weights_only=True,map_location="cpu"))
        ordinary.append(m.cuda().eval())
    full=defaultdict(list)
    external=defaultdict(list)
    cal=day in EARLY
    cells,subcells=0,0
    geom=np.load(data/"multidate_dense_control"/f"{day}_domain.npz") if not cal else None
    for name in get(src/"grid.json")["files"]:
        with np.load(src/name) as f,torch.inference_mode():
            ro,co=f["offset"]
            sr,sc,h,w=f["core"]
            r,c=ro+sr,co+sc
            if cal and split(day,r,c)!="cal":
                continue
            domain=f["domain"]
            mask=np.zeros_like(domain)
            rr,cc=np.ogrid[r:r+h,c:c+w]
            core=np.s_[sr:sr+h,sc:sc+w]
            mask[core]=domain[core] & (adapt.inside(rr,cc) if cal else True)
            cells+=int(mask.sum())
            if geom is not None:
                sub=np.zeros_like(domain)
                sub[core]=geom[name[:-4]]
                assert not (sub & ~mask).any()
                subcells+=int(sub.sum())
            x=torch.from_numpy(np.stack((f["vh"],f["vv"]))[None]).cuda()
            fields={}
            for (arm,seed),net in nets.items():
                o,s=net(x)
                fields[f"{arm}_{seed}"]=ship_score(o,s,with_identity=arm!="center")
                if arm=="true":
                    fields[f"true_object_{seed}"]=ship_score(o,s,with_identity=False)
            for arm in (*ARMS,"true_object"):
                fields[arm]=torch.stack([fields[f"{arm}_{s}"] for s in SEEDS]).mean(0)
            fields["ordinary"]=torch.stack([m(x) for m in ordinary]).mean(0)
            for key,tensor in fields.items():
                field=tensor[0,0].cpu().numpy()
                a,b=peak_indices(field,domain)
                ok=mask[a,b]
                a,b=a[ok],b[ok]
                resolved=np.column_stack((field[a,b],a+ro,b+co))
                full[key].append(resolved)
                if geom is not None:
                    external[key].append(resolved[sub[a,b]])
    cache=data/HERE.name
    selected=compress(full)
    assert set(selected)==set(names())
    with np.load(src.parent/f"{day}_calls.npz") as old:
        assert np.array_equal(old["aligned"],selected["ordinary"])
    np.savez_compressed(cache/f"{day}_calls.npz",**selected)
    expected=get(POLAR/"admission.json")[day]["cal_cells"] if cal else get(src/"grid.json")["joint_core_cells"]
    assert cells==expected
    if geom is not None:
        geom.close()
        assert subcells==get(ROOT/"multidate_dense_control/geography.json")["later_subdomains"][day]["cells"]
        isolated=compress(external)
        np.savez_compressed(cache/f"{day}_sub_calls.npz",**isolated)
    put(HERE/f"scan_{day}.json",dict(cells=cells,area_km2=cells*.0004,isolated_cells=None if cal else subcells,
          isolated_area_km2=None if cal else subcells*.0004,ordinary_model_calls_equal_original_every_row=True,
          calls={k:len(v) for k,v in selected.items()},isolated_calls=None if cal else {k:len(v) for k,v in isolated.items()}))
    print(day,cells,subcells,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("day",choices=(*EARLY,*LATER))
    a=p.parse_args();predict(a.data,a.day)
