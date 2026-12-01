"""Independent confusion/ranking checks and post-hoc within-date/swath comparisons."""
import argparse
from pathlib import Path
import json
import numpy as np


def auc(y, s):
    plus = s[y == 1]
    minus = s[y == 0]
    n = len(plus)*len(minus)
    if not n:
        return 0., 0
    a = np.searchsorted(np.sort(minus), plus, side="left")
    b = np.searchsorted(np.sort(minus), plus, side="right")
    return float((a+b).sum()/2), n


def verify(cache, results, out):
    results = json.loads(results.read_text(encoding="utf8"))["results"]
    report = {}
    with np.load(cache/"cohort.npz",allow_pickle=False) as z, np.load(cache/"scores.npz",allow_pickle=False) as ss:
        day, sw, y = z["day"], z["swath"], z["y"]
        later = np.isin(day,["20200724","20200824","20200910"])
        assert int(later.sum()) == 154 and len(set(z["key"])) == len(y)
        for m in ["true", "within_date_permuted", "power"]:
            s = ss[m].astype("f8")
            cal = np.isin(day, ["20200706","20200719"])
            cand = sorted(set(s[cal]) | {np.nextafter(s[cal].max(),np.inf)},reverse=True)
            def criterion(c):
                return np.mean(s[cal & (y==1)]>=c)+np.mean(s[cal & (y==0)]<c)
            cut = max(cand,key=criterion)
            orig=results[m]
            assert cut == orig["calibrated_cut"]
            good = s[later] >= cut
            cells = [sum((y[later]==num)&(good==pred)) for num,pred in [(1,1),(0,1),(1,0),(0,0)]]
            assert list(map(int,cells)) == [orig["groups"]["later"][n] for n in ["tp","fp","fn","tn"]]
            strata={}
            for group, date in [("three_dates",later)]+[(d,day==d) for d in sorted(set(day[later]))]:
                num=den=usable=0
                for d in sorted(set(day[date])):
                    for w in sorted(set(sw[date])):
                        inside = date & (day==d) & (sw==w)
                        numer, pairs = auc(y[inside],s[inside])
                        num+=numer; den+=pairs; usable+=int(pairs>0)
                whole, total=auc(y[date],s[date])
                source=orig["groups"]["later" if group=="three_dates" else group]["auc"]
                assert abs(whole/total-source)<1.e-12
                strata[group]=dict(positive_negative_pairs_all=total, matched_date_and_swath_pairs=den,
                    groups_with_both_classes=usable,pair_weighted_auc_same_date_and_swath=num/den if den else None)
            report[m]=strata
    out.write_text(json.dumps(dict(post_hoc=True,scope="same-date, same-swath positive-negative pair comparisons",rankings=report),
                                  indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["cache","results","output"]:
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    verify(a.cache,a.results,a.output)
