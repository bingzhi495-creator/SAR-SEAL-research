"""Rerun the pure-SAR weights and validate the operating point without a present-day object centre."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from scipy.fft import fft, fftshift
import torch

from predict_crop import HERE, load_model, predict_one, scores
from footprints import LATE_DAYS, footprint_flags, metrics
from study import ROOT, get, put
from prepare import native_locations


def main(data):
    torch.set_num_threads(2)
    weights = data / "native_rd_bag_sar_transfer/derived"
    models, _ = load_model(weights, "expanded")
    with np.load(data / "native_rd_crop_classification/derived/cohort.npz") as z:
        day, keys, views, y = [z[k] for k in ("day","key","x","y")]
    late, cal = np.isin(day,LATE_DAYS), np.isin(day,("20200706","20200719"))
    with np.load(weights / "source.npz") as f:
        assert np.array_equal(keys,f["key"])
        early_scores=scores(models,f["x"][cal])
    early_y=y[cal].astype(bool)
    early_flags=footprint_flags(keys[cal])[0]["two_dates"]
    threshold=float(np.sort(early_scores[early_y & ~early_flags])[::-1][int(np.ceil(.8*early_y.sum()))-1])
    ref=get(HERE / "crop_calibration.json")["models"]["focused_expanded_uniform"]["with_footprint"]["locks"]["recall80"]
    assert threshold == ref
    held=scores(models,views[late])
    with np.load(weights / "held_scores.npz") as f:
        err=float(np.max(abs(held-f["rd_expanded"])))
        assert err < 3e-5 and np.array_equal(held>=threshold,f["rd_expanded"]>=threshold)
    flags=footprint_flags(keys[late])[0]["two_dates"]
    expected=get(HERE/"crop_workpoints.json")["locks_results"]["focused_expanded_uniform"]["with_footprint"]["recall80"]
    for name,idx in [("all",np.ones(len(held),dtype=bool)),*[(d,day[late]==d) for d in LATE_DAYS]]:
        assert metrics(y[late][idx].astype(bool), ((held>=threshold) & ~flags)[idx])==expected[name]
    raw=native_locations(ROOT,data)
    base=data / "historical_crop_checks"
    base.mkdir(exist_ok=True)
    checked=0
    # Supply only product and footprint to the command implementation. Late
    # reference positions and class fields are physically absent from this XML.
    with TemporaryDirectory(dir=base) as temp:
        working=Path(temp)
        for d in LATE_DAYS:
            for vetoed in (False,True):
                selected=[i for i in np.flatnonzero((day[late]==d)&(flags==vetoed)) if str(keys[late][i]) in raw]
                if not selected:
                    continue
                i=selected[0]
                key=str(keys[late][i])
                xml=ET.parse(ROOT/f"intake_local/full_labels/train/DB_OPENSAR_VD_{key}.xml").getroot()
                stripped=ET.Element("root")
                ET.SubElement(ET.SubElement(stripped,"SARData"),"SARProduct").text=xml.findtext("SARData/SARProduct")
                ET.SubElement(stripped,"ProcessingData").append(xml.find("ProcessingData/Corner_Coord"))
                met=working/"footprint.xml"
                ET.ElementTree(stripped).write(met)
                a=predict_one(raw[key],"rc-complex",met,weights)
                rc=np.load(raw[key],allow_pickle=False)
                power=np.abs(fftshift(fft(rc.astype("c16"),axis=0,norm="ortho"),axes=0))**2
                rd=working/"rd.npy"
                np.save(rd,power)
                b=predict_one(rd,"rd-power",met,weights)
                assert a==b and abs(a["ship_score"]-held[i])<2e-5
                assert a["historical_nonship_in_chip"] == bool(vetoed)
                assert (a["known_object_class"]=="ship") == bool((held[i]>=threshold) and not vetoed)
                checked+=1
    assert checked==6
    put(HERE/"crop_verification.json",dict(early_focused_inputs=len(early_scores),all_late_native_scores=len(held),
        direct_weight_max_abs_error=err,independent_order_statistic_threshold=threshold,
        operating_point_reproduced_pooled_and_each_date=True, raw_examples_both_input_types_without_current_reference_fields=checked))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    main(p.parse_args().data)
