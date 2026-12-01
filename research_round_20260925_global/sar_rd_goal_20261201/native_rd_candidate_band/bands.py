"""Read all Doppler rows but only a candidate's nominal slant-range band on a frozen feature map."""
import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native_rd_chart_rerank"))
from chart_scores import DAYS, folder, write
sys.path.insert(0, str(HERE.parent / "native_rd_predict"))
from predict import load_weights
from prepare import rd_view

WIDTHS = (4, 8)


def classify_band(net, feature, start, width):
    block = feature[:, :, :, start:start+width]
    pooled = torch.cat((block.mean((2,3)), block.amax((2,3))), dim=1)
    return net.fc(pooled).flatten().sigmoid()


def classify_day(data, project, day, nets):
    old = data / "native_rd_chart_rerank/derived" / f"{day}_verified_chart.npz"
    with np.load(old) as f:
        ids, valid = f["ids"], f["valid"]
    paths = {int(p.name.split("-VD_")[1].split("_")[0]): p for p in
             (folder(project,day)/"native").glob("*-vh-*-VD_*_rescaled.npy")}
    images = np.stack([rd_view(np.load(paths[i], mmap_mode="r", allow_pickle=False))[0] for i in ids[valid]])
    x = torch.from_numpy(images[:,None])
    results = {w:np.full((len(ids),17-w,3),np.nan) for w in (*WIDTHS,16)}
    with torch.inference_mode():
        for si, net in enumerate(nets):
            hs = torch.cat([net.layers(batch) for batch in x.split(64)])
            assert hs.shape == (int(valid.sum()),24,16,16)
            for w, scores in results.items():
                for j in range(17-w):
                    scores[valid,j,si] = classify_band(net,hs,j,w).numpy()
    with np.load(data/"weak_background_chart_rerank/derived"/f"{day}_chart_scores.npz") as f:
        assert np.array_equal(ids,f["id"]) and np.array_equal(valid,f["valid"])
        prior = f["empty"][valid]
    delta = float(np.max(abs(results[16][valid,0]-prior)))
    assert delta < 2e-6
    # Exact shared baseline matters when the two models are compared at tied thresholds.
    results[16][valid,0] = prior
    return ids, valid, results, delta


def prepare(project, data):
    cache=data/HERE.name
    cache.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    nets=load_weights(data/"native_rd_empty_training","empty")
    summary={}
    for day in DAYS:
        ids,valid,results,error=classify_day(data,project,day,nets)
        fields={f"width_{w}":v for w,v in results.items()}
        np.savez_compressed(cache/f"{day}_bands.npz",ids=ids,valid=valid,**fields)
        summary[day]=dict(released=len(ids),valid=int(valid.sum()),maximum_whole_probability_difference=error,
                          four_column_positions=13,eight_column_positions=9)
    write(HERE/"admission.json",summary)


def geometries(project,day,ids):
    from rc_geolocation import ChipGeometry
    root=folder(project,day)
    shapes=json.loads((root/"native_shapes.json").read_bytes())
    return [ChipGeometry.from_metadata(ET.parse(root/"native"/f"DB_OPENSAR_VD_{i}.xml").getroot(),
        project/"engineering_local/safe_annotations",shapes[str(i)]) for i in ids]


def locate(project,data):
    sys.path[:0]=[str(project/"ossdd_dense_detector"),str(project/"dense_later_replay"),str(project/"teacher_direct_rd"),str(project)]
    import scan
    from affine import Affine
    from grid import common
    from mosaic import inverse_bilinear
    cache=data/HERE.name
    archives=data/"native_rd_chart_rerank/derived"
    summary={}
    for day in DAYS:
        with np.load(cache/f"{day}_bands.npz") as f: ids=f["ids"]
        geoms=geometries(project,day,ids)
        cal=day in DAYS[:2]
        geom=scan.geometry(day) if cal else common(day)
        aff,inv=geom[5 if cal else 4]*Affine.scale(2),geom[-1]
        for scope in (["cal"] if cal else ["full","sub"]):
            with np.load(archives/f"{day}_{scope}_association.npz") as f: chosen=f["selected"]
            with np.load(archives/f"{day}_{scope}_scores.npz") as f: base=f["base"]
            lo,la=inv.transform(*(aff*(base[:,2]+.5,base[:,1]+.5)))
            cols=np.full(len(base),np.nan)
            error=0.
            for j in np.unique(chosen[chosen>=0]):
                use=chosen==j
                r,c=inverse_bilinear(geoms[j],la[use],lo[use])
                assert np.all(geoms[j].valid(geoms[j].pulse(r),c)) and np.all((c>=0)&(c<=511))
                la2,lo2=geoms[j].geo(r,c)
                error=max(error,float(np.max(abs(la[use]-la2))),float(np.max(abs(lo[use]-lo2))))
                cols[use]=c
            assert error<1e-8 and np.array_equal(np.isfinite(cols),chosen>=0)
            stem=f"{day}_{scope}"
            np.savez_compressed(cache/f"{stem}_columns.npz",source=chosen,col=cols)
            summary[stem]=dict(candidates=len(base),available=int((chosen>=0).sum()),max_roundtrip_deg=error)
    write(HERE/"geometry.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("features","locations"));p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    args=p.parse_args()
    (prepare if args.stage=="features" else locate)(args.project,args.data)
