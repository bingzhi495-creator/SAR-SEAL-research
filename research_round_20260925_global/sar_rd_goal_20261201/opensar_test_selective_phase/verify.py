"""Check every fixed-cut object ledger and cross-window identity bound."""
from hashlib import sha256
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent


def run():
    raw=(HERE/"results.json").read_bytes()
    x=json.loads(raw)
    previous=json.loads((PUBLIC/"opensar_test_aperture_phase_transport/results.json").read_bytes())
    file=(PUBLIC/"west_mixed_aperture_selective_confirmation/lock.json").read_bytes()
    lock=json.loads(file)
    assert x["source_lock_sha256"]==sha256(file).hexdigest()
    assert x["source_waveform"]==previous["waveform"] and x["label_receipt"]==previous["label_receipt"]
    assert x["product"]==previous["source_product"] and x["crops"]==previous["test_crops"]==45
    assert x["formal_scored_km2"]==0 and not x["formal_confirmation_scored"]
    assert (x["ships"],x["explicit_nonships"])==(11,16)
    count=0
    for arm, routes in x["paired_across_windows"].items():
        for rule, levels in routes.items():
            for level, paired in levels.items():
                a,b=(x["outcomes"][s][arm][rule][level] for s in ("0","1"))
                assert a["cut"]==b["cut"]==lock["early_points"][arm]["64"][rule][level]["cut"]
                for role, pop in (("ship",11),("nonship",16)):
                    losses=[pop-w["keep_"+role] for w in (a,b)]
                    union=sum(losses)
                    common=paired[role+"_rejected_both"]
                    assert 0<=common<=min(losses)
                    assert 0<=union-common<=pop
                    assert paired[role+"_changed"]==union-2*common
                count+=2
    return dict(verified=True,operating_cases=count,results_sha256=sha256(raw).hexdigest(),
                formal_confirmation_scored=False)


if __name__=="__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
