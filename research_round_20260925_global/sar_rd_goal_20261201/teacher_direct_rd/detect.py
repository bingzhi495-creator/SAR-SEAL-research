"""Apply the exact same frozen author model to RD-only and masked focused rasters at their native UTM scale."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PUBLIC_MODEL=ROOT/"denmark_sar_teacher"
STAGE=HERE/"private/20200724"
FOCUS=ROOT/"teacher_cohort_overlap/private/20200724/official"
spec=importlib.util.spec_from_file_location("frozen_detector",PUBLIC_MODEL/"scan.py")
up=importlib.util.module_from_spec(spec)
spec.loader.exec_module(up)


@torch.inference_mode()
def predict(net,inputs):
    ten=torch.from_numpy(inputs).float()[None].cuda()
    outs=[]
    with torch.autocast("cuda",dtype=torch.float16):
        original=net(ten)
        rotated=net(torch.rot90(ten,2,(2,3)))
        for i,k in enumerate(("center_mask","vessel_mask")):
            a=original[k]
            b=torch.rot90(rotated[k],2,(2,3))
            if i:
                a,b=a.sigmoid(),b.sigmoid()
            field=(a+b)*.5
            if i:
                field=field*255
            else:
                field=torch.clamp(field,0,255)
            outs.append(field[0,0].cpu().numpy().astype(np.uint8))
    return outs


def run(name,stage=STAGE,focused=FOCUS,report_dir=HERE,day="20200724"):
    if not (report_dir/"mosaic.json").is_file():
        raise ValueError("The RD mosaic must have finished")
    torch.set_num_threads(2)
    net=up.load_net(PUBLIC_MODEL/"private")
    from inference.tiling import Tiler
    src=dict(rd=stage,raw=stage/"raw",focused=focused)[name]
    if name=="raw" and not (report_dir/"raw_mosaic.json").is_file():
        raise ValueError("Unmapped control is incomplete")
    band=[np.load(src/(pol+"_dB.npy"),mmap_mode="r") for pol in ("VV","VH")]
    support=np.load(stage/"support.npy",mmap_mode="r")
    h,w=support.shape
    if not all(m.shape==(h,w) and m.dtype==np.float16 for m in band):
        raise ValueError("Inconsistent band/source shape")
    work=stage/name
    work.mkdir(exist_ok=True)
    output=[np.lib.format.open_memmap(work/(k+".npy"),mode="w+",dtype=np.uint8,shape=(h,w)) for k in ("center","vessel")]
    tiler=Tiler(h,w,3584,overlap=704)
    slices=tiler.generate_slices()
    empty=0
    blank=None
    for j,tile in enumerate(slices):
        ys=slice(tile.y,min(h,tile.y+3584))
        xs=slice(tile.x,min(w,tile.x+3584))
        m=support[ys,xs]!=0
        if m.any():
            tile_data=[]
            for observed in band:
                # Shared standardized padding including missing support and the outer raster boundary.
                layer=np.zeros((3584,3584),np.float16)
                piece=observed[ys,xs]
                exists=m&(piece!=-32768)
                valid=layer[:m.shape[0],:m.shape[1]]
                valid[exists]=(piece[exists]+40)/15
                tile_data.append(layer)
            preds=predict(net,np.stack(tile_data))
        else:
            empty+=1
            if blank is None:
                blank=predict(net,np.zeros((2,3584,3584),np.float16))
            preds=blank
        for target,result in zip(output,preds):
            tiler.update_crop(target,result,tile)
        if (j+1)%20==0:
            print(name,j+1,len(slices),flush=True)
    for m in output:
        m.flush()
    report=dict(day=day,mode=name,slices=len(slices),slices_with_support=len(slices)-empty,
        empty_slices_sharing_same_constant_network_prediction=empty,rotation_180=True,trained_weights=0,
        tile=3584,overlap=704,network="published R34 fold77",dtype="FP16 autocast",
        standard_missing_input=0,source_channels=["VV","VH"],read_test_focused_image_values=name=="focused")
    (report_dir/("scan_"+name+".json")).write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("rd","raw","focused"))
    run(p.parse_args().mode)
