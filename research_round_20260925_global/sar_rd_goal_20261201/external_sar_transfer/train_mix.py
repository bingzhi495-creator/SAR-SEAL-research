"""Replace every fourth OpenSAR training pair with two vetted LS-SSDD training chips."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"focused_adapt"))
from train_focused import build_model,load_chart,mask_uncertain,read_training,shuffled


def external_stream(rows,rng):
    scene_rows=defaultdict(list)
    for row in rows:
        scene_rows[row["original_scene_id"]].append(row)
    while True:
        scene_ids=sorted(scene_rows)
        rng.shuffle(scene_ids)
        queues={s:list(scene_rows[s]) for s in scene_ids}
        for queue in queues.values():
            rng.shuffle(queue)
        while any(queues.values()):
            for s in scene_ids:
                if queues[s]:
                    yield queues[s].pop()


def external_chart(manifest_dir,row,rng):
    path=manifest_dir/row["path"]
    with Image.open(path) as raw:
        if raw.size!=(800,800):
            raise ValueError("Unexpected LS-SSDD dimensions")
        a=np.asarray(raw.convert("L"),dtype="float32")
    image=torch.from_numpy(np.clip(a/max(float(np.percentile(a,99.8)),1.e-6),0,1))
    boxes=torch.as_tensor(row["boxes"],dtype=torch.float32).reshape(-1,4)
    if ((row["role"]=="ship")!=(len(boxes)>0) or not torch.isfinite(boxes).all()
            or (boxes<0).any() or (boxes>800).any() or (boxes[:,2:]<=boxes[:,:2]).any()):
        raise ValueError("Invalid admitted boxes")
    if rng.random()<.5:
        image=image.flip(-1)
        boxes[:,[0,2]]=800-boxes[:,[2,0]]
    return image[None].repeat(3,1,1).cuda(),{"boxes":boxes.cuda(),"labels":torch.ones(len(boxes),dtype=torch.long,device="cuda")}


def run(a):
    data=json.loads(a.manifest.read_text(encoding="utf8"))
    rows=data["records"]
    if len({r["chip_id"] for r in rows})!=len(rows) or any(int(r["original_scene_id"]) not in range(1,11) for r in rows):
        raise ValueError("Duplicate chip or scene outside the LS-SSDD author training split")
    pools_ext={role:[r for r in rows if r["role"]==role] for role in ("ship","empty")}
    if not all(pools_ext.values()):
        raise ValueError("Admitted external manifest lacks one of the required source roles")
    rng=random.Random(43); erng=random.Random(1043)
    np.random.seed(43);torch.manual_seed(43);torch.cuda.manual_seed_all(43)
    torch.backends.cudnn.benchmark=False;torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.37)
    pos,neg,_=read_training(a)
    native=[shuffled(pos,rng),shuffled(neg,rng)]
    ext=[external_stream(pools_ext[k],erng) for k in ("ship","empty")]
    model,_,_=build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    model.load_state_dict(torch.load(a.teacher,map_location="cpu",weights_only=True))
    for name,p in model.named_parameters():
        p.requires_grad_(not name.startswith("backbone.body."))
    mask_uncertain(model);model.train().cuda();model.backbone.body.eval()
    opt=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.001,momentum=.9,weight_decay=.0001)
    retained,removed,selected=Counter(),Counter(),Counter()
    scene_exposures=Counter();used_external=set();used_native=set();object_exposures=0;losses=[]
    for k in range(384):
        original=[next(pool) for pool in native]
        if (k+1)%4==0:
            for target in original:
                removed[target[0].stem]+=1
            pair=[next(pool) for pool in ext]
            for row in pair:
                selected[row["role"]]+=1;scene_exposures[row["original_scene_id"]]+=1
                used_external.add(row["chip_id"]); object_exposures+=len(row["boxes"])
            images,targets=zip(*(external_chart(a.manifest.parent,row,rng) for row in pair))
        else:
            for target in original:
                used_native.add(target[0].stem);retained[target[0].stem]+=1
            images,targets=zip(*(load_chart(c,rng) for c in original))
        for group in opt.param_groups:
            group["lr"]=(.001 if k<288 else .00025)*min(1.,(k+1)/24)
        opt.zero_grad(set_to_none=True)
        terms=model(list(images),list(targets));loss=sum(terms.values())
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite adaptation loss")
        loss.backward();opt.step();losses.append(float(loss.detach()))
        if (k+1)%64==0:
            print("steps",k+1,"mean_loss",np.mean(losses[-64:]),flush=True)
    a.weights.parent.mkdir(exist_ok=True,parents=True)
    tmp=a.weights.with_suffix(".tmp");torch.save({n:p.cpu() for n,p in model.state_dict().items()},tmp);tmp.replace(a.weights)
    report={"steps":384,"batch":2,"seed":43,"external_sampler_seed":1043,
            "admitted_charts":len(rows),"admitted_roles":{k:len(v) for k,v in pools_ext.items()},
            "native_presentations":sum(retained.values()),"native_distinct_charts":len(used_native),
            "native_replaced_presentations":sum(removed.values()),"external_presentations":dict(selected),
            "external_distinct_charts":len(used_external),"external_presentations_per_original_scene":dict(scene_exposures),
            "external_ship_box_presentations":object_exposures,"external_chip_ids":sorted(used_external),
            "per_64_step_mean_losses":[float(np.mean(losses[i:i+64])) for i in range(0,384,64)],
            "peak_gpu_allocated_gb":torch.cuda.max_memory_allocated()/1.e9}
    a.summary.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("training-images","training-xml","events","teacher","weights","summary","manifest"):
        p.add_argument("--"+k,type=Path,required=True)
    run(p.parse_args())
