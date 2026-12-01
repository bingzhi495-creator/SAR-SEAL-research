"""Apply the author's single detector and 180-degree augmentation over the entire projected scene."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import pickle
from pathlib import Path
import sys
import types

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BASE=HERE/"private"

WEIGHT="val_only_TimmUnet_resnet34_77_xview"
SHA="e8996b174d0e8f352a6e4a9f7bf84f3cf5dbcb418498b4cead403aa687b8fda8"


class ModelUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={"_codecs":{"encode"},"collections":{"OrderedDict"},"numpy":{"dtype"},
                 "numpy.core.multiarray":{"scalar"},"torch":{"FloatStorage","LongStorage"},
                 "torch._utils":{"_rebuild_tensor_v2"}}
        if name not in allowed.get(module,set()):
            raise pickle.UnpicklingError("Unexpected checkpoint object type")
        return super().find_class(module,name)


def load_net(model_cache):
    sys.path.insert(0,str(model_cache/"networkdeps"))
    sys.path.insert(0,str(model_cache/"model"))
    from zoo.unet import TimmUnet
    cfg=json.loads((model_cache/"model/conf_inf/r34.json").read_text())
    n=TimmUnet(**cfg["encoder_params"])
    file=model_cache/WEIGHT
    assert hashlib.sha256(file.read_bytes()).hexdigest()==SHA
    restricted=types.ModuleType("model_checkpoint_loader")
    restricted.Unpickler=ModelUnpickler
    c=torch.load(file,map_location="cpu",pickle_module=restricted)
    expected=n.state_dict()
    params={(k[7:] if k.startswith("module.") else k):v for k,v in c["state_dict"].items()}
    extras=set(params)-set(expected)
    assert len(extras)==8 and all(k.startswith(("object_mask.","conf_mask.")) for k in extras)
    # Author's loader discards unused head keys before passing strict=True.
    n.load_state_dict({k:params[k] for k in expected},strict=True)
    return n.cuda().eval()


def normalize(band):
    band[band < -32760]=-100
    ignored=band==-100
    if np.all(ignored):
        band[:]=0
    else:
        band=(band+40)/15
        band[ignored]=0
    return band


@torch.inference_mode()
def run(smoke,work,model_cache,summary):
    net=load_net(model_cache)
    from inference.tiling import Tiler
    torch.set_num_threads(2)
    size=3584
    if smoke:
        with torch.autocast("cuda",dtype=torch.float16):
            dummy=net(torch.zeros((1,2,size,size),device="cuda"))
        print({k:tuple(v.shape) for k,v in dummy.items()},torch.cuda.max_memory_allocated())
        return
    vv,vh=[np.load(work/f"{p}_dB.npy",mmap_mode="r") for p in ("VV","VH")]
    assert vv.shape==vh.shape and vv.dtype==vh.dtype==np.float16
    tiler=Tiler(*vh.shape,size,overlap=704)
    masks=[np.lib.format.open_memmap(work/(name+".npy"),mode="w+",dtype=np.uint8,shape=vh.shape)
           for name in ("center","vessel")]
    scene_tiles=tiler.generate_slices()
    for i,s in enumerate(scene_tiles):
        # Same IEEE half precision loading, pad value, numeric normalization and tile update as the author.
        b=np.stack([normalize(tiler.get_crop(v,s)) for v in (vv,vh)])
        x=torch.from_numpy(b).float()[None].cuda()
        with torch.autocast("cuda",dtype=torch.float16):
            original=net(x)
            turned=net(torch.rot90(x,2,(2,3)))
            for idx,key in enumerate(("center_mask","vessel_mask")):
                a=original[key]
                z=torch.rot90(turned[key],2,(2,3))
                if idx:a,z=a.sigmoid(),z.sigmoid()
                a=(a+z)*.5
                a=(a*255 if idx else torch.clamp(a,0,255))[0,0].cpu().numpy().astype(np.uint8)
                tiler.update_crop(masks[idx],a,s)
        del original,turned
        if i%20==0: print("tiles",i+1,len(scene_tiles),flush=True)
    for mask in masks:mask.flush()
    with (model_cache/"model/folds.csv").open() as fp:
        folds=Counter(int(x["fold"]) for x in csv.DictReader(fp))
    output=dict(tiles=len(scene_tiles),extent=list(vh.shape),tile_size=size,overlap=704,half_precision=True,
                rotation_180=True,fit_scene_ids=sum(folds.values())-folds[77],validation_fold_77=folds[77],
                strict_weight_keys=True,model_input=["VV_sigma0_dB","VH_sigma0_dB"],source="single R34, no Denmark fine-tuning")
    summary.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--work",type=Path,default=BASE)
    p.add_argument("--model-cache",type=Path,default=BASE)
    p.add_argument("--summary",type=Path)
    args=p.parse_args()
    summary=args.summary or ((HERE if args.work==BASE else args.work)/"scan.json")
    run(args.smoke,args.work,args.model_cache,summary)
