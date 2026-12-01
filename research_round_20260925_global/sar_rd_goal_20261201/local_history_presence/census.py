"""Compare matched chart-level calls only where their actual ground-search support warrants a decision."""
from collections import Counter
from pathlib import Path
import argparse
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial.distance import cdist
from measure import HERE,DAYS,read,write,setup,source,campaign,supported,xyz


def roster(data):
    groups={}
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as a:
        for k,d,y in zip(a["key"],a["day"],a["y"]):
            if d in DAYS:groups[int(k)]=(str(d),"single_ship" if y else "single_nonship")
    with np.load(data/"native_rd_multiref_transfer/cohort.npz") as a:
        for k,d,s,n in zip(a["key"],a["day"],a["ships"],a["nonships"]):
            assert int(k) not in groups
            groups[int(k)]=(str(d),"mixed" if s and n else "only_ships" if s else "only_nonships")
    with np.load(data/"native_rd_empty_chips/empty.npz") as a:
        allowed=(a["sea"]=="all_sea_both")&a["represented"]
        for k,d in zip(a["key"][allowed],a["day"][allowed]):
            assert int(k) not in groups
            groups[int(k)]=(str(d),"empty")
    assert len(groups)==521
    return groups


def object_geometry(project,day,k,kind,fw,aff,mask):
    path=project/"intake_local/full_labels/train"/f"DB_OPENSAR_VD_{k}.xml"
    xml=ET.parse(path).getroot()
    assert day in xml.findtext("SARData/SARProduct")
    rows=xml.findall(".//List_of_ships/Ship")
    if not rows:
        assert kind=="empty"
        return np.empty((0,3)),np.empty((0,3)),np.array([],bool)
    ship=[];ns=[];visible=[]
    for r in rows:
        assert r.findtext("Confidence").upper() in {"HIGH","MEDIUM"}
        st=r.findtext("Is_Vessel").strip().lower()
        assert st in {"true","false"}
        loc=r.find("Centroid_Position")
        lo,la=float(loc.findtext("Longitude")),float(loc.findtext("Latitude"))
        pos=xyz(lo,la)
        if st=="false":
            ns.append(pos)
        else:
            ship.append(pos)
            c,rr=np.floor((~aff)*fw.transform(lo,la)).astype(int)
            # All reference centers in the admitted labelled cohorts already passed same-chart native support.
            visible.append(bool(supported(mask,rr,c)))
    assert (len(ship)>0)==(kind in {"mixed","only_ships","single_ship"})
    assert (len(ns)>0)==(kind in {"mixed","only_nonships","single_nonship"})
    return np.asarray(ship).reshape(-1,3),np.asarray(ns).reshape(-1,3),np.array(visible,bool)


def metrics(rows):
    count=Counter(r["level"] for r in rows)
    pos=[r for r in rows if r["pol"]==1]
    neg=[r for r in rows if r["pol"]==0]
    emp=[r for r in rows if r["pol"]==-1]
    out={}
    for key in ("ground","whole_veto","local_veto","focus","focus_whole"):
        out[key]=dict(known_positive_called=sum(r[key] for r in pos),known_negative_called=sum(r[key] for r in neg),
                      weak_no_reference_called=sum(r[key] for r in emp))
    change={}
    for name,part in [("known_positive",pos),("known_negative",neg),("weak_no_reference",emp)]:
        change[name]=dict(new_positive=sum(r["local_veto"] and not r["whole_veto"] for r in part),
                          lost_positive=sum(r["whole_veto"] and not r["local_veto"] for r in part))
    return dict(charts=len(rows),levels=count,positive=len(pos),negative=len(neg),weak_no_reference=len(emp),
                positive_with_ship_center_in_search=sum(r["ship_supported"] for r in pos),calls=out,
                whole_to_local_positive_changes=change,
                local_surviving_within_200m_supported_ship=sum(r["near_ship"] for r in pos),
                local_surviving_ship_without_nearby_explicit_nonship=sum(r["isolated_ship"] for r in pos))


def main(project,data,cache):
    setup(project)
    reg=roster(data)
    lock=read(HERE.parent/"dual_source_control/thresholds.json")["locks"]["position"]
    # The source crop protocol's known-identity 80%-recall operating point was already applied to all 133 bags.
    cut=read(HERE.parent/"native_rd_empty_training/calibration.json")["models"]["original"]["image_only"]["cutoff_known_only"]
    assert np.isclose(cut,.41456925868988037)
    stored={};store_agg={}
    for day in DAYS:
        aff,fw,_=source(day)
        mask,_=campaign(project,data,day)
        with np.load(cache/f"{day}_evidence.npz") as z:q={k:z[k] for k in z.files}
        with np.load(data/"native_rd_chart_rerank/derived"/f"{day}_verified_chart.npz") as z:
            assert np.array_equal(z["ids"],q["key"])
            probability=z["seed_probability"].mean(1)
        for j,k in enumerate(q["key"]):
            if k not in reg:continue
            tagged,kind=reg[k]
            assert day==tagged
            n,v=int(q["nominal"][j]),int(q["measured"][j])
            lvl="full" if v==n else "zero" if v==0 else "partial90" if 10*v>=9*n else "partial_less90"
            ships,nonships,on=object_geometry(project,day,k,kind,fw,aff,mask)
            pol=-1 if kind=="empty" else int(bool(len(ships)))
            f=bool(probability[j]>=cut)
            flagged=bool(q["whole_history"][j])
            ii=q["peak_index"][q["ptr"][j]:q["ptr"][j+1]]
            for mode in ("cal_recall80","cal_best_f1"):
                over=ii[q["score"][ii]>=lock[mode]]
                left=over[~q["vetoed"][over]]
                near=cdist(q["peak_xyz"][left],ships[on])<=200
                near_nonship=cdist(q["peak_xyz"][left],nonships)<=200
                r=dict(day=day,kind=kind,pol=pol,level=lvl,ship_supported=bool(on.any()),ground=bool(len(over)),
                       whole_veto=bool(len(over)) and not flagged,local_veto=bool(len(left)),focus=f,focus_whole=f and not flagged,
                       legacy_harmed=(kind=="mixed" and f and flagged),near_ship=bool(near.any()),
                       isolated_ship=bool(np.any(np.any(near,axis=1)&~np.any(near_nonship,axis=1))))
                stored.setdefault(mode,[]).append(r)
    for mode,rr in stored.items():
        grouped={}
        for label,dates in [("early_diagnostic",DAYS[:1]),("july24_diagnostic",DAYS[1:2]),
                            ("later_primary",DAYS[2:]),("august",DAYS[2:3]),("september",DAYS[3:]),
                            ("previous_three",DAYS[1:])]:
            sel=[r for r in rr if r["day"] in dates]
            groups={"all":sel,"mixed":[r for r in sel if r["kind"]=="mixed"],"empty":[r for r in sel if r["kind"]=="empty"],
                    "legacy_harmed":[r for r in sel if r["legacy_harmed"]]}
            grouped[label]={}
            for name,s in groups.items():
                grouped[label][name]={level:metrics([r for r in s if level=="all" or r["level"]==level])
                                      for level in ("all","full","partial90","partial_less90","zero")}
                grouped[label][name]["at_least90"]=metrics([r for r in s if r["level"] in ("full","partial90")])
            grouped[label]["positive_reference_center_supported"]=metrics([r for r in sel if r["ship_supported"]])
        assert grouped["previous_three"]["legacy_harmed"]["all"]["charts"]==13
        assert grouped["later_primary"]["legacy_harmed"]["all"]["charts"]==10
        assert grouped["previous_three"]["mixed"]["all"]["charts"]==30
        store_agg[mode]=grouped
    write(HERE/"results.json",dict(focused_source_cut=float(cut),ground_cuts={m:lock[m] for m in stored},
                                   support_counting_unit="nominal quadrilateral 20m cell centers",results=store_agg))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ["project","data","cache"]:p.add_argument("--"+n,type=Path,required=True)
    main(**vars(p.parse_args()))
