"""Independently rebuild local historical hits and crop membership on all thirteen previously lost positive bags."""
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse
import numpy as np
from scipy.spatial.distance import cdist
from measure import HERE,DAYS,setup,read,write,source,campaign,xyz


def main(project,data,cache):
    setup(project)
    from study import catalogue
    from footprints import in_convex_quad
    from chart_scores import folder
    from mosaic import inverse_bilinear
    from rc_geolocation import ChipGeometry
    history,_=catalogue()
    prior_xyz,roles,dates=history[0].data,history[1],history[2]
    with np.load(data/"native_rd_multiref_transfer/cohort.npz") as z:
        keys=z["key"].astype(int);mixed=(z["ships"]>0)&(z["nonships"]>0)
    with np.load(data/"native_rd_multiref_transfer/predictions.npz") as z:
        chosen=keys[mixed&z["flag"]&(z["scores"]>=.41456925868988037)]
    assert len(chosen)==13
    baseline=read(HERE/"results.json")["results"]
    agg={}
    for day,tag in zip(DAYS[1:],["july24_diagnostic","august","september"]):
        mask,calls=campaign(project,data,day);aff,fw,inv=source(day)
        ll=np.stack(inv.transform(*(aff*(calls[:,2]+.5,calls[:,1]+.5))),axis=1)
        with np.load(cache/f"{day}_evidence.npz") as z:q={k:z[k] for k in z.files}
        src=folder(project,day)
        shapes=read(src/"native_shapes.json")
        rates=[];n_lo=n_hi=paired_ship=0
        for i in np.flatnonzero(np.isin(q["key"],chosen)):
            k=q["key"][i]
            geo=ChipGeometry.from_metadata(ET.parse(src/"native"/f"DB_OPENSAR_VD_{k}.xml").getroot(),
                                         project/"engineering_local/safe_annotations",shapes[str(k)])
            corners=np.column_stack([geo.longitudes,geo.latitudes])
            # Four-edge dot-product test independent of prepared GEOS point queries.
            ix=np.flatnonzero(in_convex_quad(corners,ll))
            row,col=inverse_bilinear(geo,ll[ix,1],ll[ix,0])
            ix=ix[geo.valid(geo.pulse(row),col)]
            assert set(ix)==set(q["peak_index"][q["ptr"][i]:q["ptr"][i+1]])
            valid=[]
            for j in ix:
                ixh=np.flatnonzero(np.linalg.norm(prior_xyz-q["peak_xyz"][j],axis=1)<=200.)
                reject=len(set(dates[ixh]))>=2 and np.all(roles[ixh]=="nonship")
                assert reject==q["vetoed"][j]
                if not reject:valid.append(j)
            valid=np.asarray(valid,dtype=int)
            cut=read(HERE/"results.json")["ground_cuts"]
            lo=valid[q["score"][valid]>=cut["cal_recall80"]]
            hi=valid[q["score"][valid]>=cut["cal_best_f1"]]
            n_lo+=bool(len(lo));n_hi+=bool(len(hi))
            xml=ET.parse(project/"intake_local/full_labels/train"/f"DB_OPENSAR_VD_{k}.xml").getroot()
            ships=[];nonships=[]
            for item in xml.findall(".//List_of_ships/Ship"):
                ct=item.find("Centroid_Position")
                lo1=float(ct.findtext("Longitude"));la1=float(ct.findtext("Latitude"))
                if item.findtext("Is_Vessel").lower()=="false":
                    nonships.append(xyz(lo1,la1))
                else:
                    c,r=np.floor((~aff)*fw.transform(lo1,la1)).astype(int)
                    if 0<=r<mask.shape[0] and 0<=c<mask.shape[1] and mask[r,c]:
                        ships.append(xyz(lo1,la1))
            assert ships
            okship=(cdist(q["peak_xyz"][lo],np.array(ships))<=200).any(axis=1)
            also_non=(cdist(q["peak_xyz"][lo],np.array(nonships))<=200).any(axis=1)
            paired_ship+=int((okship&~also_non).any())
            rates.append(float(q["measured"][i]/q["nominal"][i]))
        assert len(rates)==baseline["cal_recall80"][tag]["legacy_harmed"]["all"]["charts"]
        assert n_lo==baseline["cal_recall80"][tag]["legacy_harmed"]["all"]["calls"]["local_veto"]["known_positive_called"]
        assert n_hi==baseline["cal_best_f1"][tag]["legacy_harmed"]["all"]["calls"]["local_veto"]["known_positive_called"]
        assert paired_ship==baseline["cal_recall80"][tag]["legacy_harmed"]["all"]["local_surviving_ship_without_nearby_explicit_nonship"]
        agg[day]=dict(rechecked=len(rates),min_area_fraction=min(rates),max_area_fraction=max(rates),
                      original_threshold_local_evidence=n_lo,best_f1_local_evidence=n_hi,
                      reference_ship_proximity_without_same_window_nonship=paired_ship)
    write(HERE/"verification.json",dict(by_day=agg,confirmed_previously_lost_mixed_charts=sum(x["rechecked"] for x in agg.values()),
                                      measurement_unit="chart; historic civil research only"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ["project","data","cache"]:p.add_argument("--"+key,required=True,type=Path)
    main(**vars(p.parse_args()))
