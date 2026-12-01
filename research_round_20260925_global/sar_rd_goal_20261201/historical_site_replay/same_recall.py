"""Compare pre-existing crop rankings at an identical number of known vessel-containing chips."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def fixed_recall(y, scores, allowed):
    n=int((y==1).sum())
    goal=(4*n+4)//5
    positives=np.sort(scores[(y==1)&allowed])[::-1]
    if len(positives)<goal:
        return None
    t=positives[goal-1]
    take=(scores>=t)&allowed
    counts=dict(known_ship_chips_called=int((take&(y==1)).sum()),
                known_nonship_chips_called=int((take&(y==0)).sum()),
                reference_empty_chips_called=int((take&(y==-1)).sum()))
    assert counts["known_ship_chips_called"]>=goal and ((scores>t)&(y==1)&allowed).sum()<goal
    return counts


def run(data):
    with np.load(data/"native_rd_empty_training/held_scores.npz") as a,np.load(data/"native_rd_empty_support/held_scores.npz") as b:
        y,flags,days=a["true_y"],a["flag"],a["day"]
        assert np.unique(y,return_counts=True)[1].tolist()==[174,97,190]
        sources={k:v[k] for v,models in ((a,("original","repeated_nonship","empty")),(b,("high_support","unrestricted_matched"))) for k in models}
    result={}
    for scope, choose in {"all":np.ones(len(y),bool),**{d:days==d for d in np.unique(days)}}.items():
        result[scope]={}
        for name,s in sources.items():
            result[scope][name]={k:fixed_recall(y[choose],s[choose],permitted[choose]) for k,permitted in
                                 (("image_only",np.ones(len(y),bool)),("image_with_history",~flags))}
    (HERE/"same_recall.json").write_text(json.dumps(dict(posthoc_ranking_only=True,minimum_recall=.8,
        tied_score_groups_kept_whole=True,scopes=result),indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    run(p.parse_args().data)
