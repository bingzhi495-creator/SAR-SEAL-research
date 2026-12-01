"""Read whole native VH range-compressed chips and apply the already fitted focused-source CNN."""
from pathlib import Path
import argparse
import json
import sys
from xml.etree import ElementTree as ET
import numpy as np

HERE=Path(__file__).resolve().parent
DAYS=("20200719","20200724","20200824","20200910")
EXPECTED=(364,379,187,301)


def folder(project,day):
    return project/("third_development_signal/additional" if day==DAYS[0] else "later_acquisitions")/day/"private"


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def main(project,data,cache):
    sys.path.insert(0,str(HERE.parent/"native_rd_crop_classification"))
    from fit import Net,SEEDS
    from prepare import rd_view
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    nets=[]
    for seed in SEEDS:
        net=Net()
        p=data/"native_rd_bag_sar_transfer"/"derived"/f"expanded_{seed}.pt"
        net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
        nets.append(net.eval())
    cache.mkdir(parents=True,exist_ok=True)
    rep={}
    for day,expect in zip(DAYS,EXPECTED):
        src=folder(project,day)
        shapes=json.loads((src/"native_shapes.json").read_text())
        paths={int(p.name.split("-VD_")[1].split("_")[0]):p for p in (src/"native").glob("*-vh-*-VD_*_rescaled.npy")}
        ids=np.array(sorted(paths))
        assert {str(k) for k in ids}==set(shapes) and len(ids)==expect
        xs=[];valid=[];sw=[];errors=[]
        for k in ids:
            q=ET.parse(src/"native"/f"DB_OPENSAR_VD_{k}.xml").getroot()
            assert day in q.findtext("SARData/SARProduct") and not q.findall(".//Ship")
            sw.append(int(q.findtext("SARData/SLCSwath")))
            z=np.load(paths[k],mmap_mode="r",allow_pickle=False)
            assert tuple(z.shape)==tuple(shapes[str(k)])
            view=rd_view(z)
            valid.append(view is not None)
            if view is not None:
                xs.append(view[0]);errors.append(view[2:])
        valid=np.array(valid,dtype=bool)
        score=np.full((len(ids),len(nets)),np.nan)
        if xs:
            inp=torch.from_numpy(np.stack(xs)[:,None])
            with torch.inference_mode():
                for j,net in enumerate(nets):
                    score[valid,j]=torch.cat([net(batch).sigmoid() for batch in inp.split(64)]).numpy()
        np.savez(cache/f"{day}_chart.npz",ids=ids,valid=valid,swath=sw,seed_probability=score)
        e=np.asarray(errors)
        rep[day]=dict(released=len(ids),finite_positive_input=int(valid.sum()),
            invalid_full_signal=int((~valid).sum()),swath_counts={str(i):int((np.asarray(sw)==i).sum()) for i in (1,2,3)},
            power_conservation_max_relative_error=float(e[:,0].max()),direct_fft_max_relative_error=float(e[:,1].max()))
        print(day,len(ids),int(valid.sum()),flush=True)
    write(HERE/"chart_admission.json",rep)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ["project","data","cache"]:p.add_argument("--"+arg,required=True,type=Path)
    main(**vars(p.parse_args()))
