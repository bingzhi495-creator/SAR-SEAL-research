"""Check the closed predictions and condense the paired experiment into public tables."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2)+"\n", encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


STOCK = "STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl"
SEEDS = ["5202","5203"]
HEADS = ["5217","5218","5219"]
STRATA = ["all_valid","eligible","short_lt8","short_8_to_lt16","short_ge16","dense","high_background_variation"]


def verify_streams(base, split, report):
    raw = base/split
    exported = read(raw/"export.json")
    assert report["images"]==exported["images"] and report["split"]==split
    for name, entry in report["arms"].items():
        token = digest(raw/name/STOCK)
        assert token == entry["predictions_sha256"] and exported["mapped"]==entry["candidates"]
        if name in exported["predictions"]:
            assert token == exported["predictions"][name]
        else:
            assert name=="base" and token == read(raw/name/"replay.json")["stock_sha256"]
    return exported


def concise(report):
    rows = {}
    for name,entry in report["arms"].items():
        rows[name] = {k:v for k,v in entry.items() if k!="continuous_iou_by_group"}
    return {**{k:v for k,v in report.items() if k not in ["fixed_pairs_by_group","arms"]},"arms":rows}


def values(entry):
    out = dict(entry["coco"])
    for tag in ["all_valid","eligible"]:
        out["iou_"+tag] = entry["by_stratum"][tag]["group_equal_iou"]
    return out


def difference(a,b):
    return {k:a[k]-b[k] for k in a if a[k] is not None and b[k] is not None}


def nora(base):
    folder = base/"nora"
    orig = read(folder/"base_summary.json")
    dev = read(folder/"dev_summary.json")
    assert orig["original_3_seed_SU_exact"] and orig["all_18_base_bundles_exact"]
    results=read(folder/"local_metrics.json")
    arms=results["arms"]
    for name, row in arms.items():
        path = (base/"dev" if name in ("base","local") else folder)/name/STOCK
        assert digest(path)==row["predictions_sha256"]
        if name not in ("base","local"):
            rec = (orig if name.startswith("base_") else dev)["heads"][name]
            assert rec["predictions_sha256"]==row["predictions_sha256"]
    fits={}
    for source, sub in [("base","base_5fold"),("local","fit")]:
        ref=read(folder/sub/"RESULT_SAFE.json")
        assert len(ref["all_initializations"])==18 and all(r["steps"]==200 for r in ref["all_initializations"])
        for r in ref["all_initializations"]:
            if r["fold"] is None:
                name=("base_" if source=="base" else "refit_")+str(r["seed"])
                assert r["weights_sha256"]==(orig if source=="base" else dev)["heads"][name]["bundle_sha256"]
        fits[source]={k:ref[k] for k in ("supervision","preparation","head_updates")}
    stats={k:values(v) for k,v in arms.items()}
    means={}
    for mode in ["base","frozen","refit"]:
        rows=[stats[mode+"_"+s] for s in HEADS]
        means[mode]={k:mean(r[k] for r in rows) for k in rows[0]}
    gains={k:difference(v,stats["base" if k=="base" else "local"]) for k,v in means.items()}
    interaction={k:difference(gains[k],gains["base"]) for k in ["frozen","refit"]}
    total={k:difference(means[k],means["base"]) for k in ["frozen","refit"]}
    paired={}
    for k in ["frozen","refit"]:
        paired[k]={s:difference(stats[k+"_"+s],stats["base_"+s]) for s in HEADS}
    return dict(fit=fits,counts=dict(base=orig["counts"],local=dev["counts"]),by_seed=stats,
                mean=means,nora_gains=gains,gain_difference=interaction,final_vs_base_nora=total,
                same_head_seed_final_deltas=paired,scoring=concise(results))


def collect(work,out):
    out.mkdir(exist_ok=True,parents=True)
    table = {}
    for seed in SEEDS:
        folder=work/seed
        train=read(folder/"train/train.json")
        assert (train["images"],train["matched_instances"],train["steps"])==(2937,9256,735)
        for key, v in train["arms"].items():
            loss=v.pop("loss")
            assert len(loss)==v["updates"]==735 and all(math.isfinite(x) for x in loss)
            assert digest(folder/"train"/(key+".pt"))==v["state_sha256"]
            v.update(first_50_loss=mean(loss[:50]),last_50_loss=mean(loss[-50:]))
        table[seed] = dict(training=train, replay=read(folder/"dev/base/replay.json"))
        for split in ["dev","rsdd"]:
            result = read(folder/(split+".json"))
            table[seed][split] = dict(export=verify_streams(folder,split,result), measurement=concise(result))
    assert table["5202"]["training"]["ordered_fit_sha256"]==table["5203"]["training"]["ordered_fit_sha256"]
    for split in ["dev","rsdd"]:
        comparison=read(work/(split+"_paired.json"))
        assert comparison["reports_sha256"]=={s:digest(work/s/(split+".json")) for s in SEEDS}
        table[split+"_paired"]=comparison["contrasts"]
    table["NORA"]=nora(work/"5202")
    table["timing"]=read(work/"5202/timing.json")
    write(out/"results.json",table)
    for split in ["dev","rsdd"]:
        for seed in SEEDS:
            print(seed,split)
            for k,v in table[seed][split]["measurement"]["arms"].items():
                print(k," ".join(f"{x:.5f}" if x is not None else "-" for x in values(v).values()))
    print(json.dumps(table["NORA"]["final_vs_base_nora"], indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    collect(args.work,args.out)
