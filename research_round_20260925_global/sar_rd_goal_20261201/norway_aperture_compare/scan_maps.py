"""Fix the emitted reports from every method before loading the historical reference record."""
from collections import defaultdict
from hashlib import sha256
import sys
import numpy as np
from scipy import ndimage
import torch

from spectra import HERE,LOCAL,DATA,ROOT,old,read,save
sys.path.insert(0,str(HERE.parent/"coarse_sea_training"))
from train import get_network,prior
sys.path.insert(0,str(ROOT/"denmark_rd_blind_search"))
from search import score_grid,ring_sum,suppress

def cnn(image,core,nets):
    output=np.full(core.shape,-np.inf)
    yy,xx=np.nonzero(core)
    window=np.lib.stride_tricks.sliding_window_view(image,(3,3))
    for n in range(0,len(yy),16384):
        r,c=yy[n:n+16384],xx[n:n+16384]
        x=prior.relative(window[r-1,c-1])
        output[r,c]=np.mean([prior.scores(net,x) for net in nets],axis=0)
    return output


def main():
    torch.set_num_threads(2)
    register=read(HERE.parent/"norway_rd_search/blind.json")
    oldcnn=read(HERE.parent/"coarse_sea_training/blind.json")
    ccut=oldcnn["source_only_thresholds"]["sea_background"]
    nets=[get_network("sea_background",s) for s in prior.SEEDS]
    peaks=defaultdict(list)
    total=0
    for g in (30,33):
        qa=read(HERE/f"water_{g}.json")
        for pi,part in enumerate(register["groups"][str(g)]["parts"]):
            suffix=part["part"]
            with np.load(old.CACHE/str(g)/f"sea_{suffix}.npz") as archive:
                valid,core=archive["mask"],archive["core"]
                xy=np.full((*valid.shape,2),np.nan);xy[valid]=archive["xy"]
                fields={"focused":archive["reference"]}
            assert core.sum()==part["searched_cells"] and valid.sum()==qa["parts"][suffix]["cells"]
            total+=int(core.sum())
            with np.load(LOCAL/f"water_{g}_{suffix}.npz") as archive:
                fields.update({key:archive[key] for key in archive.files})
            counts=ring_sum(valid.astype("i4"))
            for ap,a in fields.items():
                for model,score in (("contrast",score_grid(a,valid,core,counts)),("source_cnn",cnn(a,core,nets))):
                    key=model+"_"+ap
                    take=core&(score==ndimage.maximum_filter(score,size=3,mode="constant",cval=-np.inf))
                    if model=="contrast":take&=score>0
                    for row,col in zip(*np.nonzero(take)):
                        peaks[key].append((key,float(score[row,col]),g,pi,int(row),int(col),*xy[row,col]))
    area=register["union_km2"];cap1=int(area//100);cap2=int(area//20)
    assert (total,cap1,cap2)==(46522,6,32)
    out={};summary={};overlap={}
    for key,rows in peaks.items():
        order=suppress(rows)
        cut=4. if key.startswith("contrast_") else ccut
        summary[key]={"peaks":len(rows),"after_nms":len(order),"cutoff":cut}
        for tag,selected in (("low",order[:cap1]),("medium",order[:cap2]),("threshold",[r for r in order if r[1]>=cut])):
            out[key+"__"+tag]=np.array([(r[2],r[1],*r[-2:]) for r in selected],dtype=float).reshape(-1,4)
            summary[key][tag]=len(selected)
    with np.load(old.CACHE/"blind_positions.npz") as target:
        for name,target_name in (("old64","rd"),("focused","focused")):
            for tag,setting in (("low","capped"),("threshold","z4")):
                assert np.array_equal(out["contrast_"+name+"__"+tag][:,[0,2,3]],target[target_name+"_"+setting])
    with np.load(DATA/"coarse_sea_training/blind.npz") as target:
        for name,chan in (("old64","rd"),("focused","focused")):
            for tag,s in (("low","low"),("medium","medium"),("threshold","source")):
                assert np.array_equal(out["source_cnn_"+name+"__"+tag],target["sea_background_"+chan+"__"+s])
    for method in ("contrast","source_cnn"):
        for tag in ("low","medium"):
            arr=[out[method+"_"+ap+"__"+tag] for ap in ("common64","common128")]
            overlap[method+"__"+tag]=len(set(map(tuple,arr[0][:,[0,2,3]]))&set(map(tuple,arr[1][:,[0,2,3]])))
    target=LOCAL/"blind.npz";np.savez_compressed(target,**out)
    save("blind.json",dict(area_km2=area,core_grid_count=total,caps=[cap1,cap2],methods=summary,
              exact_candidate_lattice_intersections=overlap,read_broadcast=False,
              original_outputs_verified=True,candidate_sha256=sha256(target.read_bytes()).hexdigest()))


if __name__=="__main__":
    main()
