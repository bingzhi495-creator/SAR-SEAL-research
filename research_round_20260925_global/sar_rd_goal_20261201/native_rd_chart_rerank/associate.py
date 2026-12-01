"""Associate a frozen ground-RD candidate to its most interior supported historical chip."""
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse
import json
import sys
import numpy as np
from scipy.special import logit
from chart_scores import HERE,DAYS,folder,write

ARMS=("base","paired","shuffled","paired_half","shuffled_half")


def derange(available,sw,day):
    rng=np.random.default_rng(np.random.SeedSequence([4181,int(day)]))
    perm=np.arange(len(sw))
    for code in (1,2,3):
        order=rng.permutation(np.flatnonzero(available&(sw==code)))
        if len(order)>1:
            perm[order]=np.roll(order,1)
    assert np.array_equal(np.sort(perm),np.arange(len(sw))) and np.array_equal(sw,sw[perm])
    return perm


def assign(lon,lat,geoms,available):
    from shapely import points
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    from mosaic import inverse_bilinear
    pts=points(lon,lat)
    tree=STRtree(pts)
    selected=np.full(len(pts),-1,int)
    margin=np.full(len(pts),-np.inf)
    n_nom=np.zeros(len(pts),int);n_eff=n_nom.copy()
    maxerr=0.
    for j,geom in enumerate(geoms):
        poly=Polygon(np.stack((geom.longitudes,geom.latitudes),axis=1))
        assert poly.is_valid
        hits=tree.query(poly,predicate="covers")
        n_nom[hits]+=1
        if not available[j] or not len(hits):continue
        r,c=inverse_bilinear(geom,lat[hits],lon[hits])
        checklat,checklon=geom.geo(r,c)
        maxerr=max(maxerr,float(np.max(abs(checklat-lat[hits]))),float(np.max(abs(checklon-lon[hits]))))
        ok=geom.valid(geom.pulse(r),c)
        hits=hits[ok]
        m=np.minimum.reduce((r[ok],c[ok],511-r[ok],511-c[ok]))
        n_eff[hits]+=1
        improve=m>margin[hits]
        margin[hits[improve]]=m[improve]
        selected[hits[improve]]=j
    assert np.array_equal(n_eff>0,selected>=0) and maxerr<1.e-8
    return selected,n_nom,n_eff,maxerr


def main(project,data,cache,stage):
    sys.path[:0]=[str(project/"denmark_sar_teacher/private/geodeps"),str(project/"ossdd_dense_detector"),
                  str(project/"dense_later_replay"),str(project/"teacher_direct_rd"),str(project)]
    import scan
    from grid import common
    from affine import Affine
    from rc_geolocation import ChipGeometry
    out={}
    for day in (DAYS[:2] if stage=="cal" else DAYS[2:]):
        original=folder(project,day)
        sizes=json.loads((original/"native_shapes.json").read_text())
        with np.load(cache/f"{day}_verified_chart.npz",allow_pickle=False) as f:
            ids=f["ids"];ok=f["valid"];sw=f["swath"];prob=f["seed_probability"]
        score=np.full(len(ids),np.nan)
        score[ok]=logit(prob[ok].mean(1))
        assert np.isfinite(score[ok]).all()
        perm=derange(ok,sw,day)
        geoms=[ChipGeometry.from_metadata(ET.parse(original/"native"/f"DB_OPENSAR_VD_{k}.xml").getroot(),
                    project/"engineering_local/safe_annotations",sizes[str(k)]) for k in ids]
        if stage=="cal":
            item=scan.geometry(day);aff,inv=item[5]*Affine.scale(2),item[-1]
        else:
            item=common(day);aff,inv=item[4]*Affine.scale(2),item[-1]
        scopes=["cal"] if stage=="cal" else ["full","sub"]
        for scope in scopes:
            owner="paired_rd_external_water" if scope=="sub" else "dual_source_control"
            with np.load(data/owner/f"{day}_calls.npz",allow_pickle=False) as f:calls=f["position"]
            r,c=calls[:,1:].T
            lon,lat=inv.transform(*(aff*(c+.5,r+.5)))
            chosen,nom,eff,err=assign(lon,lat,geoms,ok)
            good=chosen>=0
            assert (perm[chosen[good]]!=chosen[good]).all()
            arrays={"base":calls}
            for arm,pair,w in [("paired",score,1.),("shuffled",score[perm],1.),
                               ("paired_half",score,.5),("shuffled_half",score[perm],.5)]:
                tab=calls.astype("f8",copy=True)
                tab[good,0]+=w*pair[chosen[good]]
                assert np.array_equal(tab[~good,0],calls[~good,0])
                # Stable sorting preserves the original deterministic ordering at ties.
                arrays[arm]=tab[np.argsort(-tab[:,0],kind="stable")]
            np.savez(cache/f"{day}_{scope}_scores.npz",**arrays)
            np.savez(cache/f"{day}_{scope}_association.npz",selected=chosen,nominal=nom,valid=eff)
            out[f"{day}_{scope}"]=dict(candidates=len(calls),with_nominal_chart=int((nom>0).sum()),
                valid_chart=int(good.sum()),fallback=int((~good).sum()),multiple_valid_choices=int((eff>1).sum()),
                distinct_assigned_charts=len(np.unique(chosen[good])),shuffled_different_chart=int(good.sum()),
                max_roundtrip_degrees=err)
    write(HERE/f"association_{stage}.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["cal","late"])
    for arg in ["project","data","cache"]:p.add_argument("--"+arg,required=True,type=Path)
    main(**vars(p.parse_args()))
