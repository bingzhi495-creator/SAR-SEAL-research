"""Independently check fixed-cut and paired outcome arithmetic."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent


def check():
    result = (HERE/"results.json").read_bytes()
    x = json.loads(result)
    train = (HERE.parent/"west_mixed_aperture_phase_transport/fit.json").read_bytes()
    previous = json.loads((HERE.parent/"opensar_test_frozen_spectral_readout/results.json").read_bytes())
    assert x["fit_sha256"] == sha256(train).hexdigest()
    assert x["waveform"] == previous["waveform_receipt"] and x["label_receipt"] == previous["label_receipt"]
    assert x["source_product"] == previous["testing_product"] and x["test_crops"] == 45
    assert x["new_fit_updates_on_test"] == x["searched_sea_km2"] == 0 and not x["formal_confirmation_scored"]
    tested = 0
    for group, items in x["tests"].items():
        assert set(items) == {"0","1"}
        for matrices in items.values():
            assert set(matrices) == {"8","16","32","64"}
            for arms in matrices.values():
                assert set(arms)=={"closure","power","rolled"}
                base = arms["power"]["point"]
                for arm, row in arms.items():
                    p, rank = row["point"], row["ranks"]
                    assert p["tp"]+p["fn"]==p["ships"]
                    assert rank["pairs"]==p["ships"]*p["explicit_nonships"]
                    assert 0<=rank["wins"]+rank["ties"]<=rank["pairs"]
                    if rank["pairs"]:
                        assert isclose(rank["auc"],(rank["wins"]+.5*rank["ties"])/rank["pairs"])
                        assert isclose(p["recall"],p["tp"]/p["ships"])
                    else:
                        assert rank["auc"] is None and p["recall"] is None
                    if p["tp"]+p["fp"]:
                        assert isclose(p["precision"],p["tp"]/(p["tp"]+p["fp"]))
                    if arm != "power":
                        for label, key in ((0,"fp"),(1,"tp")):
                            d=row["vs_power"][str(label)]
                            assert p[key] == base[key]+d["gained"]-d["lost"]
                    tested+=1
    return dict(verified=True, compared_points=tested, results_sha256=sha256(result).hexdigest(),
                formal_confirmation_scored=False)


if __name__=="__main__":
    print(json.dumps(check(),indent=2,sort_keys=True))
