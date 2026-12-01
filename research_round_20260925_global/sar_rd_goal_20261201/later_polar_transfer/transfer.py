"""Blind scan using fixed July models and score the July-6 working points on subsequent dates."""
from collections import Counter
from types import SimpleNamespace
import argparse
import sys

from sources import OUT, ROOT, LOCAL, DATES, read, save
sys.path.insert(0,str(ROOT/"dual_channel_detector"))
from run import channels, weight
from pair import combine

MODELS=("vh","vv","dual","paired")


def scores():
    rules=read(ROOT/"dual_channel_detector/thresholds.json")
    return dict(vh=rules["vh"],vv=rules["vv"],dual=rules["dual"],paired=read(ROOT/"dual_channel_detector/pair_thresholds.json"))


def scan():
    import torch
    from focused_reference import build_model
    torch.set_num_threads(2)
    counts={}
    for date in DATES:
        data=ROOT/"later_acquisitions"/date/"private"
        keys=sorted(read(data/"selection.json")["chart_ids"])
        inputs=(data/"images",LOCAL/date/"vv")
        if not all({p.stem for p in folder.glob("*.npy")}==set(keys) for folder in inputs):
            raise ValueError("Missing one or more observed channels")
        pred={}
        for mode in MODELS[:-1]:
            net,_,_=build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
            net.load_state_dict(torch.load(weight(mode),weights_only=True,map_location="cpu"))
            net.eval().cuda()
            pred[mode]={}
            with torch.inference_mode():
                for i in range(0,len(keys),4):
                    batch=keys[i:i+4]
                    imgs=[torch.from_numpy(channels(k,inputs,mode)).cuda() for k in batch]
                    for k,p in zip(batch,net(imgs)):
                        pred[mode][k]={v:p[v].cpu().tolist() for v in ("boxes","scores")}
            del net
        pred["paired"]={}
        n_pairs=0
        for k in keys:
            pred["paired"][k],n=combine(pred["vh"][k],pred["vv"][k])
            n_pairs+=n
        counts[date]=dict(charts=len(keys),pairs=n_pairs,candidates={m:sum(len(v["scores"]) for v in p.values()) for m,p in pred.items()})
        for mode,p in pred.items():
            save(LOCAL/date/(mode+".json"),p,compact=True)
        print(date,counts[date],flush=True)
    save(OUT/"scan.json",counts)


def evaluate():
    from score_ground import geocode,reference_by_product,mark_scene,metrics
    from shapely.geometry import shape
    from shapely.prepared import prep
    from equal_budget_flights.score import fixed
    rules=scores()
    result={}
    for coast in ("ne","gshhg"):
        stages={}
        all_marks={m:[] for m in MODELS}
        total_n=0
        total_area=0.
        for date in DATES:
            data=ROOT/"later_acquisitions"/date/"private"
            table=read(data/"selection.json")
            scene=table["product"]
            f,=read(data/("water_"+coast+".geojson"))["features"]
            area=f["properties"]["area_km2"]
            pieces={str(r["properties"]["id"]):prep(shape(r["geometry"])) for r in read(data/"searchable.geojson")["features"]}
            assert set(table["chart_ids"])==set(pieces)
            region={scene:prep(shape(f["geometry"]))}
            events=reference_by_product(data/"source.csv",region)[scene]
            n=sum(role=="ship" for role,_ in events)
            total_n+=n
            total_area+=area
            stage={}
            for mode in MODELS:
                cfg=SimpleNamespace(validation=data/"native",safe=ROOT/"engineering_local/safe_annotations",
                                    format="projected",predictions=LOCAL/date/(mode+".json"))
                calls=geocode(cfg,region,pieces,expected_charts=len(pieces)).get(scene,[])
                marks,_=mark_scene(events,calls)
                all_marks[mode].extend(marks)
                stage[mode]=dict(all_emitted_tp=sum(k=="tp" for _,k in marks),
                                 workpoints={pt:fixed(marks,n,area,t) for pt,t in rules[mode].items()})
            stages[date]=dict(reference_ships=n,area_km2=area,models=stage)
        pools={}
        for mode,marks in all_marks.items():
            pools[mode]={}
            for pt,t in rules[mode].items():
                row=fixed(marks,total_n,total_area,t)
                if row is not None:
                    breakdown=Counter()
                    for e in stages.values():
                        breakdown.update(e["models"][mode]["workpoints"][pt]["breakdown"])
                    assert metrics(breakdown,total_n,total_area,t)==row
                pools[mode][pt]=row
        result[coast]=dict(by_date=stages,reference_ships=total_n,area_km2=total_area,pooled=pools)
    save(OUT/"results.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan","score"))
    if parser.parse_args().stage=="scan":
        scan()
    else:
        evaluate()
