"""Verify source predictions, candidate preservation, and chart selection with a separate numerical inverse."""
from pathlib import Path
import argparse
import json
import sys
from xml.etree import ElementTree as ET
import numpy as np
from scipy.optimize import root
from chart_scores import HERE,DAYS,folder,write


def main(project,data,cache):
    sys.path[:0]=[str(project/"denmark_sar_teacher/private/geodeps"),str(project/"ossdd_dense_detector"),
                  str(project/"dense_later_replay"),str(project/"teacher_direct_rd"),str(project)]
    from affine import Affine
    from shapely.geometry import Point,Polygon
    import scan
    from grid import common
    from rc_geolocation import ChipGeometry
    verification={}
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        mask=np.isin(z["day"],DAYS[1:])
        dates,keys=z["day"][mask],z["key"][mask].astype(int)
    with np.load(data/"native_rd_bag_sar_transfer/derived/held_scores.npz") as z:
        known=z["rd_expanded"]
    assert len(known)==len(keys)==154
    previous_errors=[]
    for day in DAYS:
        with np.load(cache/f"{day}_verified_chart.npz") as z:
            ids=z["ids"];valid=z["valid"];seed=z["seed_probability"]
        valid_ix=np.flatnonzero(valid)
        probs=seed.mean(1)
        if np.any(dates==day):
            previous_errors.extend(np.abs(probs[np.searchsorted(ids,keys[dates==day])]-known[dates==day]))
        orig=folder(project,day)
        sizes=json.loads((orig/"native_shapes.json").read_text())
        geos=[];polys=[];boxes=[]
        for k in ids:
            g=ChipGeometry.from_metadata(ET.parse(orig/"native"/f"DB_OPENSAR_VD_{k}.xml").getroot(),
                                         project/"engineering_local/safe_annotations",sizes[str(k)])
            p=Polygon(np.stack([g.longitudes,g.latitudes],axis=1))
            geos.append(g);polys.append(p);boxes.append(p.bounds)
        boxes=np.asarray(boxes)
        if day in DAYS[:2]:
            item=scan.geometry(day);aff,inv=item[5]*Affine.scale(2),item[-1]
        else:
            item=common(day);aff,inv=item[4]*Affine.scale(2),item[-1]
        for scope in (["cal"] if day in DAYS[:2] else ["full","sub"]):
            with np.load(cache/f"{day}_{scope}_association.npz") as z:
                selected=z["selected"];mult=z["valid"]
            with np.load(cache/f"{day}_{scope}_scores.npz") as z:
                arrays={k:z[k] for k in z.files}
            base=arrays["base"]
            def ordered(tab):return tab[np.lexsort((tab[:,2],tab[:,1]))]
            ordered_base=ordered(base)
            assert len(np.unique(ordered_base[:,1:],axis=0))==len(base)
            for arm,tab in arrays.items():
                assert np.array_equal(ordered(tab)[:,1:],ordered_base[:,1:]) and np.all(np.diff(tab[:,0])<=0)
            loc=np.lexsort((base[:,2],base[:,1]))
            expect=base[:,0].astype("f8").copy()
            good=selected>=0
            prob=probs[selected[good]]
            expect[good]+=np.log(prob/(1-prob))
            np.testing.assert_allclose(ordered(arrays["paired"])[:,0],expect[loc],rtol=0,atol=1e-12)
            test=np.unique(np.r_[np.linspace(0,len(base)-1,23,dtype=int),np.flatnonzero(mult>1)])
            for i in test:
                c,r=base[i,2],base[i,1]
                lon,lat=inv.transform(*(aff*(c+.5,r+.5)))
                bounds=(boxes[:,0]<=lon)&(lon<=boxes[:,2])&(boxes[:,1]<=lat)&(lat<=boxes[:,3])
                candidates=[]
                for j in valid_ix[bounds[valid_ix]]:
                    if not polys[j].covers(Point(lon,lat)):continue
                    g=geos[j]
                    def residual(v):return np.subtract(g.geo(v[0],v[1]),[lat,lon])
                    sol=root(residual,[255,255])
                    assert np.max(abs(sol.fun))<1.e-9
                    rr,cc=sol.x
                    if g.valid(g.pulse(rr),cc):
                        candidates.append((min(rr,cc,511-rr,511-cc),j))
                assert len(candidates)==mult[i]
                best=min(candidates,key=lambda x:(-x[0],ids[x[1]]))[1] if candidates else -1
                assert best==selected[i]
            counts=np.bincount(selected[good],minlength=len(ids))
            active=counts[counts>0]
            verification[f"{day}_{scope}"]=dict(checked_alternative_inverse=len(test),all_multiple_choices=int((mult>1).sum()),
                unique_candidates_preserved_every_arm=len(base),
                peaks_per_assigned_chart_median=float(np.median(active)),peaks_per_assigned_chart_max=int(active.max()))
    assert len(previous_errors)==154 and max(previous_errors)<1.e-6
    write(HERE/"verification.json",dict(previous_single_reference_crops=len(previous_errors),
         focused_source_ensemble_probability_max_difference=float(max(previous_errors)),domain_checks=verification))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ["project","data","cache"]:p.add_argument("--"+arg,required=True,type=Path)
    main(**vars(p.parse_args()))
