"""Apply the registered historic source-only networks to a complete, label-free ocean grid."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time
sys.dont_write_bytecode=True

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.ops import unary_union
import torch

HERE=Path(__file__).resolve().parent
MODES=("centered","sea_background")
SEEDS=(11,29,47)
GROUPS=[1,4,7,10,13,16,19]
ANCHOR={"centered":.6591365337371826,"sea_background":.5868316292762756}


def load(p):return json.loads(p.read_text(encoding="utf8"))


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".partial")
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(p)


def bind(root):
    sys.path.insert(0,str(root/"denmark_source_transfer"))
    from model import network,relative,scores
    from search import domain_geometry,ring_sum,suppress,peak_rss_mib
    return network,relative,scores,domain_geometry,ring_sum,suppress,peak_rss_mib


def checkpoints(root,network):
    base=root/"source_sea_background"
    source=load(base/"source.json")
    nets={};out={}
    for mode in MODES:
        row=source["models"][mode]
        assert row["fixed_source_threshold"]==ANCHOR[mode]
        nets[mode]=[];out[mode]={}
        for seed in SEEDS:
            net=network()
            net.load_state_dict(torch.load(base/"private"/f"{mode}_{seed}.pt",map_location="cpu",weights_only=True))
            weights=hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters())).hexdigest()
            assert weights==row["seeds"][str(seed)]["final_parameters_sha256"]
            nets[mode].append(net.eval());out[mode][str(seed)]=weights
    return nets,dict(source_metrics_receipt=digest(base/"source.json"),model_parameter_digests=out,
        thresholds=ANCHOR,seeds=SEEDS,source_polarization="VH",evaluation_polarization="VV",
        october_groups=GROUPS,nominal_cell_m=120, uses_october_broadcast=False,
        checkpoint_origin="Earlier SAR ship and explicit nonship cohort, with/without measured weak ocean background")


def scan(root,domain_path,cache,qa=False):
    clock=time.perf_counter()
    network,relative,scores,domain_geometry,ring_sum,suppress,peak_rss=bind(root)
    nets,reg=checkpoints(root,network)
    assert json.dumps(reg,sort_keys=True)==json.dumps(load(HERE/"registration.json"),sort_keys=True)
    domain=load(domain_path);groups=domain["groups"]
    assert domain.get("uses_broadcast",False) is False
    if qa:
        assert groups==list(range(7,35,3))
    else:
        assert groups==GROUPS and domain["source_crs"]=="EPSG:3035" and not domain["uses_broadcast"]
    by_method={f"cnn_{m}_{chan}":[] for chan in ("rd","focused") for m in MODES}
    count_total=0;polys=[]
    for g,d in zip(groups,domain["parts"]):
        assert g==d["group"]
        pieces=[]
        for pi,part in enumerate(d["parts"]):
            suffix=f"{g}_12_{part['part']}" if qa else part["suffix"]
            fp=cache/str(g)/("sea_"+suffix+".npz")
            with np.load(fp,allow_pickle=False) as observed:
                m,rd,fo=observed["mask"],observed["power"],observed["reference"]
                mapxy=np.full(m.shape+(2,),np.nan)
                mapxy[m]=observed["xy"]
            finite=m&np.isfinite(rd)&np.isfinite(fo)&(rd>0)&(fo>0)
            core=ndimage.binary_erosion(finite,structure=np.ones((3,3)),border_value=0)&(ring_sum(finite.astype(np.int32))>=100)
            p,_=domain_geometry(mapxy,core)
            ref_area=part["outline_km2"] if qa else part["projected_km2"]
            assert p.is_valid and np.isclose(p.area/1e6,ref_area,atol=1e-6,rtol=1e-10)
            assert int(core.sum())==part["searched_cells"]
            pieces.append(p);count_total+=int(core.sum())
            r,c=np.nonzero(core)
            if len(r)==0:
                continue
            for chan,field in (("rd",rd),("focused",fo)):
                windows=np.lib.stride_tricks.sliding_window_view(field,(3,3))
                surfaces={mode:np.full(core.shape,-np.inf) for mode in MODES}
                for start in range(0,len(r),16384):
                    rr=r[start:start+16384];cc=c[start:start+16384]
                    x=relative(windows[rr-1,cc-1])
                    for mode in MODES:
                        surfaces[mode][rr,cc]=np.mean([scores(n,x) for n in nets[mode]],axis=0)
                for mode,s in surfaces.items():
                    name=f"cnn_{mode}_{chan}"
                    peaks=core&(s==ndimage.maximum_filter(s,size=3,mode="constant",cval=-np.inf))
                    by_method[name].extend((name,float(s[y,x]),g,pi,int(y),int(x),*mapxy[y,x])
                                           for y,x in zip(*np.nonzero(peaks)))
        polys.append(unary_union(pieces))
    assert count_total==domain["summed_searched_native_cells"]
    actual=unary_union(polys).area/1e6
    assert np.isclose(actual,domain["combined_exposure_km2"],atol=1e-6,rtol=1e-10)
    cap=math.floor(domain["combined_exposure_km2"]/100)
    methods={};arrays={}
    for name,raw_peaks in by_method.items():
        kept=suppress(raw_peaks)
        mode=name[4:].rsplit("_",1)[0]
        for suffix,candidates,cut in (("low",kept[:cap],None),("threshold",[p for p in kept if p[1]>=ANCHOR[mode]],ANCHOR[mode])):
            k=name+"_"+suffix
            arr=np.array([[p[2],*p[-2:],p[1]] for p in candidates],dtype=np.float64).reshape(-1,4)
            assert np.isfinite(arr).all() and not cKDTree(arr[:,1:3]).query_pairs(240)
            arrays[k]=arr
            methods[k]=dict(alarms=len(arr),established=True,threshold=cut,total_alarm_cap=cap if cut is None else None,
                            by_group={str(g):n for g,n in sorted(Counter(int(a) for a in arr[:,0]).items())})
    if qa:
        prior=np.load(root/"source_sea_background/private/blind.npy",allow_pickle=False)
        combos=[f"cnn_{m}_{c}" for c in ("rd","focused") for m in MODES]
        for i,base in enumerate(combos):
            for s,ix in (("low",0),("threshold",2)):
                assert np.array_equal(prior[(prior[:,0]==i)&(prior[:,1]==ix),2:],arrays[base+"_"+s][:,:3])
        write(HERE/"qa.json",dict(postprocessing_slots_exactly_replayed=8,prior_april_positions_and_group_rows_equal=True,
                                 reference_labels_accessed=False,prior_points_per_method={k:len(a) for k,a in arrays.items()}))
        return
    rows=list(arrays.values())
    aggregates=dict(method=np.concatenate([np.full(len(v),k) for k,v in arrays.items()]),
        group=np.concatenate([a[:,0].astype(int) for a in rows]),xy=np.concatenate([a[:,1:3] for a in rows]),
        score=np.concatenate([a[:,3] for a in rows]))
    fp=HERE/"private/blind_positions.npz";fp.parent.mkdir(parents=True,exist_ok=True)
    tmp=fp.with_suffix(".partial.npz");np.savez_compressed(tmp,**arrays,**aggregates);tmp.replace(fp)
    write(HERE/"manifest.json",dict(uses_broadcast=False,source_crs="EPSG:3035",methods=methods,groups=groups,
        positions_digest=digest(fp),domain_receipt=digest(domain_path),registered_model_receipt=digest(HERE/"registration.json"),
        source_fixed_thresholds=ANCHOR,actual_searched_cells=count_total,combined_exposure_km2=actual,
        elapsed_s=round(time.perf_counter()-clock,2),peak_rss_mib=peak_rss(),
        october_matches=None,whole_sea_precision=None,whole_sea_false_alarm_rate=None))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","april-qa","october"))
    parser.add_argument("--research-root",type=Path,required=True)
    parser.add_argument("--domain",type=Path)
    parser.add_argument("--grids",type=Path)
    opt=parser.parse_args();torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if opt.action=="register":
        net=bind(opt.research_root)[0]
        _,record=checkpoints(opt.research_root,net)
        write(HERE/"registration.json",record)
    elif opt.action=="april-qa":
        scan(opt.research_root,opt.research_root/"denmark_rd_blind_search/blind_search.json",
             opt.research_root/"denmark_iw3_repeat/private",True)
    else:
        if opt.domain is None or opt.grids is None:parser.error("October requires the complete domain and measured-grid directory")
        scan(opt.research_root,opt.domain,opt.grids)


if __name__=="__main__":main()
