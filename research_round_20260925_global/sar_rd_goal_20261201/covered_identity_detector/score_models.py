"""Use the original role-checked spatial matching and independently evaluate labelled reference centres."""
import argparse
from pathlib import Path
import numpy as np
from covered import HERE,FIXED,STOPS,load,put
import evaluate_heads
import conditional

def run(data,stage,fixed=False):
    # The original evaluator consumes this experiment's full per-date predictions and writes local aggregates.
    folder=FIXED if fixed else HERE
    if stage in ("calibrate","evaluate"):
        evaluate_heads.HERE=folder
        getattr(evaluate_heads,stage)(data)
        return
    original=conditional.stats
    def stats(items):
        y=np.array([k=="ship" for k,_ in items])
        z=np.array([v for _,v in items])
        pred=z>=0
        return dict(**original(items),zero_logit_confusion=dict(ship_as_ship=int((y&pred).sum()),
            ship_as_nonship=int((y&~pred).sum()),nonship_as_ship=int((~y&pred).sum()),
            nonship_as_nonship=int((~y&~pred).sum())))
    conditional.stats=stats
    for checkpoint in ((192,) if fixed else STOPS):
        conditional.load_trained=lambda data,arm,seed,device:load(data,arm,seed,checkpoint,device,fixed)
        conditional.put=lambda path,obj:put(folder/f"conditional_{checkpoint}.json",obj)
        conditional.main(data)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    p.add_argument("stage",choices=("calibrate","evaluate","conditional"))
    p.add_argument("--fixed",action="store_true");a=p.parse_args();run(a.data,a.stage,a.fixed)

