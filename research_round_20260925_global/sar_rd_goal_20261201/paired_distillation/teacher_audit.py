"""Check whether a fixed linear readout of focused ROI features separates classes across earlier flights."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.preprocessing import StandardScaler

OUT=Path(__file__).resolve().parent
PRIVATE=OUT/"private"


def metrics(y,s):
    return dict(ship_ap=float(average_precision_score(y,s)),nonship_ap=float(average_precision_score(1-y,-s)),
                auroc=float(roc_auc_score(y,s)))


def main():
    rows=json.loads((PRIVATE/"train_events.json").read_text(encoding="utf8"))
    owners=np.array([r["scene"] for r in rows])
    y=np.array([r["y"] for r in rows])
    x=np.load(PRIVATE/"teacher_train_features.npy",allow_pickle=False)
    src=np.load(PRIVATE/"teacher_train_logits.npy",allow_pickle=False)
    assert len(x)==len(src)==len(y)
    scores=np.full(len(y),np.nan)
    held={}
    for s in sorted(set(owners)):
        test=owners==s
        scale=StandardScaler().fit(x[~test])
        head=LogisticRegression(C=.05,class_weight="balanced",solver="liblinear",random_state=43,max_iter=1000)
        head.fit(scale.transform(x[~test]),y[~test])
        scores[test]=head.decision_function(scale.transform(x[test]))
        held[s]=dict(ship=int(y[test].sum()),nonship=int((1-y[test]).sum()),original=metrics(y[test],src[test]),
                     held_readout=metrics(y[test],scores[test]))
    assert np.isfinite(scores).all()
    np.save(PRIVATE/"frozen_roi_oof_logits.npy",scores.astype(np.float32),allow_pickle=False)
    report=dict(frozen_roi_width=x.shape[1],n_events=len(y),reference="five prior training flights only",
                out_of_fold_pooled=metrics(y,scores),original_pooled=metrics(y,src),by_scene=held,
                macro_auroc={k:float(np.mean([v[k]["auroc"] for v in held.values()])) for k in ("original","held_readout")})
    (OUT/"teacher_audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report["original_pooled"],report["out_of_fold_pooled"],report["macro_auroc"])


if __name__=="__main__":
    main()
