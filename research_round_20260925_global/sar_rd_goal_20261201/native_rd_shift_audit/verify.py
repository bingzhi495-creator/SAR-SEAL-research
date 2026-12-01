"""Reconcile cached geometric admission with separately run physical extraction and verify a cyclic impulse."""
from collections import Counter,defaultdict
import numpy as np
from inventory import HERE,ROOT,DAYS,dayof,get,put


def verify():
    recorded=get(HERE/"inventory.json")["dates"]
    held=get(HERE.parent/"native_rd_crop_classification"/"admission.json")["dates"]
    charts=ROOT/"chart_detection/charts_private/train"
    records=get(charts/"index_private.json");geo=get(charts/"geometry_private.json")
    events=defaultdict(lambda:defaultdict(set));charts_by_day=defaultdict(Counter)
    for r in records:
        if len(r["objects"])!=1:continue
        o,=r["objects"]
        if o["confidence"] not in ("HIGH","MEDIUM") or o["is_vessel"] is None:continue
        kind="ship" if o["is_vessel"] else "nonship";day=dayof(r["scene"])
        (line,col,valid),=geo[str(r["patch"])]["centers"]
        h,w=r["native_shape"]
        if valid and 0<=line<h and 0<=col<w:
            charts_by_day[day][kind]+=1
            events[day][kind].add(o["id"])
    for day in DAYS:
        r=recorded[day]
        a=held[day]["counts"]
        for kind in ("ship","nonship"):
            assert charts_by_day[day][kind]==r["single_concordant_valid_center_"+kind]==a["pre_signal_"+kind]
            assert len(events[day][kind])==r["distinct_source_events"]["single_concordant_valid_"+kind]==a["accepted_"+kind]
    source=get(HERE/"shift_results.json")
    assert source["charts"]==30==sum(v["real_charts"] for v in source["dates"].values())
    for delta,v in source["combined"].items():
        for field,stats in v.items():
            daily=[d["by_offset"][delta][field] for d in source["dates"].values()]
            assert min(item["min"] for item in daily)==stats["min"]
            assert max(item["max"] for item in daily)==stats["max"]
    # A delta can be exactly anywhere. Its unitary DFT magnitude is spatially constant.
    n=96;t=21;x=np.zeros(n,dtype=complex);x[t]=2-1j
    for delta in (16,48):
        a=np.fft.fft(np.roll(x,delta),norm="ortho")
        assert np.allclose(abs(a)**2,5/n)
        assert np.argmax(abs(np.fft.ifft(a,norm="ortho")))==(t+delta)%n
    put(HERE/"verification.json",dict(archive_aligned_geometry_and_classification_admission_match_days=10,
        physical_check_charts=30,physical_check_shifts=2,exact_impulse_intensity=5/n,
        known_recovery_of_pulse_index_with_complex_phase=True,publication="anonymous counts"))


if __name__=="__main__":verify()
