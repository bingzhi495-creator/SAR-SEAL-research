"""Select label-pool-balanced rosters across dated development flights without using model output."""
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import random


ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent


def choose(rows,limit,seed):
    rng=random.Random(seed)
    groups=defaultdict(list)
    for r in sorted(rows,key=lambda r:r["id"]):
        groups[r["scene"]].append(r)
    sequences={}
    for scene,items in sorted(groups.items()):
        rng.shuffle(items)
        sequences[scene]=deque(items)
    order=sorted(sequences)
    rng.shuffle(order)
    selected=[]
    while len(selected)<limit:
        before=len(selected)
        for scene in order:
            if sequences[scene]:
                selected.append(sequences[scene].popleft())
                if len(selected)==limit:
                    break
        if len(selected)==before:
            raise ValueError("Insufficient candidates")
    return selected


def main():
    rows=json.loads((ROOT/"rolling_origin/private/base_records.json").read_text(encoding="utf8"))
    if len(rows)!=339: raise ValueError("Expected the independent 5-flight cohort")
    result={}
    for mode in ("april","all"):
        pool=[r for r in rows if mode=="all" or r["scene"].split("_")[5].startswith("202004")]
        if len({r["scene"] for r in pool})!=(5 if mode=="all" else 2):
            raise ValueError("Unexpected number of training scenes")
        for seed in (13,37):
            selected=[]
            for j,(tag,n) in enumerate((("ship",71),("nonship",23))):
                selected+=choose([r for r in pool if r["group"]==tag],n,seed+1000*j)
            key=f"{mode}_{seed}"
            folder=OUT/"private"/key
            folder.mkdir(parents=True,exist_ok=True)
            (folder/"roster.json").write_text(json.dumps(selected),encoding="utf8")
            by_scene=defaultdict(Counter)
            for r in selected:
                by_scene[r["scene"]][r["group"]]+=1
                by_scene[r["scene"]]["ship_boxes"]+=len(r["positive"])
            result[key]={"charts":len(selected),"by_scene":dict(by_scene)}
    (OUT/"selection.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
