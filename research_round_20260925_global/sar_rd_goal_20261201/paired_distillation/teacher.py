"""Read training-only SLC semantic logits from fixed-size event windows using a frozen detector."""
from collections import defaultdict
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import numpy as np
import tifffile
import torch
from torchvision.models.detection.transform import resize_boxes

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT.parent/"sar_rd_cv_training_20261201"))
from train_cv import build_model


def main():
    folder=OUT/"private"
    rows=json.loads((folder/"train_events.json").read_text(encoding="utf8"))
    stage=ROOT/"rolling_origin"
    registry=json.loads((stage/"training.json").read_text(encoding="utf8"))
    assert set(registry["products"])=={r["scene"] for r in rows}
    model,_,_=build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    model.load_state_dict(torch.load(stage/"private/last.pt",map_location="cpu",weights_only=True))
    model.eval().requires_grad_(False).cuda()
    torch.set_num_threads(2)
    groups=defaultdict(list)
    for i,v in enumerate(rows):
        groups[v["chart"]].append(i)
    result=np.full(len(rows),np.nan,dtype=np.float32)
    embeddings=None
    members=sorted(groups,key=int)
    with torch.inference_mode():
        for start in range(0,len(members),4):
            charts=members[start:start+4]
            images,boxes=[],[]
            for k in charts:
                sc=tifffile.imread(ROOT/f"slc_local/train/DB_OPENSAR_VD_{k}_SLC_VH.tiff")
                assert sc.shape==(512,512) and np.iscomplexobj(sc) and np.isfinite(sc).all()
                mag=np.abs(sc).astype("float32")
                mag=np.clip(mag/max(float(np.percentile(mag,99.8)),1e-6),0,1)
                images.append(torch.from_numpy(mag).cuda()[None].repeat(3,1,1))
                coords=[]
                for i in groups[k]:
                    x,y=rows[i]["col"]+.5,rows[i]["row"]+.5
                    coords.append([x-12,y-12,x+12,y+12])
                boxes.append(torch.tensor(coords,dtype=torch.float32,device="cuda"))
            batch,_=model.transform(images,None)
            scaled=[resize_boxes(b,(512,512),size) for b,size in zip(boxes,batch.image_sizes)]
            maps=model.backbone(batch.tensors)
            h=model.roi_heads.box_roi_pool(maps,scaled,batch.image_sizes)
            values=model.roi_heads.box_head(h)
            logits,_=model.roi_heads.box_predictor(values)
            assert logits.ndim==2 and logits.shape[1]==2
            vals=(logits[:,1]-logits[:,0]).cpu().numpy()
            positions=[i for k in charts for i in groups[k]]
            result[positions]=vals
            if embeddings is None:
                embeddings=np.full((len(rows),values.shape[1]),np.nan,dtype=np.float32)
            embeddings[positions]=values.cpu().numpy()
    assert np.isfinite(result).all()
    existing=folder/"teacher_train_logits.npy"
    if existing.exists():
        assert np.array_equal(np.load(existing,allow_pickle=False),result)
    np.save(existing,result,allow_pickle=False)
    assert np.isfinite(embeddings).all()
    np.save(folder/"teacher_train_features.npy",embeddings,allow_pickle=False)
    print("Frozen fixed-window binary SLC logits",len(result),len(members))


if __name__=="__main__":
    main()
