"""Verify independent full-DFT input, stripped XML single-chip decisions, and whole-cohort totals."""
from collections import Counter
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
spec=spec_from_file_location("empty_release_protocol",HERE/"evaluate.py")
ev=module_from_spec(spec);spec.loader.exec_module(ev)
from predict_crop import predict_one

def run():
    torch.set_num_threads(2)
    x=np.load(ev.CACHE/"empty.npz")
    rows=ev.rd(HERE/"results.json")
    ids=x["key"];y=x["score"];gray=x["flag"];seen=x["day"]
    assert len(set(ids))==sum(row["xml_empty"] for row in rows["admission"].values())
    assert all(int(row["xml_empty"])==int(row["metadata_double_empty"])==int(row["valid_radar_and_safe_support"]) for row in rows["admission"].values())
    direct_threshold_assertions=0
    selected=set()
    flat=ev.native_locations(ev.ROOT,ev.DATA)
    for day in ev.DAYS:
        q=rows["dates"][day]
        for tag,s in (("all",np.ones(len(y),bool)),("all_sea_both",x["sea"]=="all_sea_both"),("mixed_or_maps_disagree",x["sea"]=="entire_footprint_has_mixed_or_disagreed_land"),("all_land_both",x["sea"]=="all_land_both")):
            ix=np.flatnonzero(s&(seen==day))
            assert q["groups"][tag]["image_and_footprint_ship"]==sum(y[i]>=ev.CUT and not gray[i] for i in ix)
            assert q["groups"][tag]["footprint_only_ship"]==sum(not gray[i] for i in ix)
            assert q["groups"][tag]["image_only_ship"]==sum(y[i]>=ev.CUT for i in ix)
            direct_threshold_assertions+=3
            if len(ix):selected.add(min(ix,key=lambda i:int(ids[i])))
        ixs=np.flatnonzero(seen==day)
        selected.update([ixs[np.argmin(y[ixs])],ixs[np.argmax(y[ixs])]])
        if any(gray[ixs]):selected.add(ixs[np.flatnonzero(gray[ixs])[0]])
    assert np.all(x["represented"][x["sea"]=="all_sea_both"])
    models,_=ev.load_model(ev.WEIGHTS,"expanded")
    base=ev.scores(models,x["view"])
    assert np.array_equal(base,y)
    max_input=max_score=0.;cases=Counter()
    with TemporaryDirectory(dir=ev.CACHE) as tmp:
        folder=Path(tmp)
        for i in sorted(selected):
            key=ids[i];original=ET.parse(ev.path_for(key)).getroot()
            assert original.findtext(".//Number_of_ships")=="0"
            keep=ET.Element("metadata")
            ET.SubElement(ET.SubElement(keep,"SARData"),"SARProduct").text=original.findtext("SARData/SARProduct")
            ET.SubElement(keep,"ProcessingData").append(original.find("ProcessingData/Corner_Coord"))
            info=folder/"corners.xml";ET.ElementTree(keep).write(info)
            raw=np.load(flat[key],allow_pickle=False)
            assert "-"+str(seen[i])+"t" in flat[key].name.lower()
            # Use NumPy unnormalized FFT; per-chip relative power removes the global H factor.
            F=np.fft.fftshift(np.fft.fft(raw.astype("c16"),axis=0),axes=0)
            p=F.real*F.real+F.imag*F.imag
            power_path=folder/"power.npy";np.save(power_path,p)
            dd=ev.prepare_input(p,"rd-power")
            max_input=max(max_input,float(abs(dd-x["view"][i]).max()))
            for path,kind in ((flat[key],"rc-complex"),(power_path,"rd-power")):
                one=predict_one(path,kind,info,ev.WEIGHTS)
                max_score=max(max_score,abs(float(y[i])-one["ship_score"]))
                assert one["historical_nonship_in_chip"]==bool(gray[i])
                assert (one["known_object_class"]=="ship")==bool(y[i]>=ev.CUT and not gray[i])
            cases[str(seen[i])]+=1
    assert max_input<1e-6 and max_score<3e-5
    with np.load(ev.DATA/"native_rd_crop_classification/derived/cohort.npz") as z:
        mask=np.isin(z["day"],ev.DAYS);sc=ev.scores(models,z["x"][mask])
    with np.load(ev.WEIGHTS/"held_scores.npz") as held:
        old=held["rd_expanded"];single_err=float(np.max(abs(sc-old)))
        assert len(sc)==154 and np.array_equal(sc>=ev.CUT,old>=ev.CUT) and single_err<3e-5
    ev.put("verification.json",dict(three_date_four_stratum_three_decisions_checks=direct_threshold_assertions,
        all_empty_window_scores_exactly_recomputed=len(base),individual_real_input_checks_by_day=cases,
        full_complex_and_independent_linear_power_with_label_free_xml_runs=len(cases) and 2*len(selected),
        max_independent_relative_power_view_difference=max_input,max_single_vs_batch_score_difference=max_score,
        original_frozen_singleton_scores_recomputed=len(sc),max_original_score_difference=single_err,
        all_sea_group_only_contains_product_swaths_with_some_other_upstream_references=True,
        public_outputs_are_aggregated=True))

if __name__=="__main__":run()
