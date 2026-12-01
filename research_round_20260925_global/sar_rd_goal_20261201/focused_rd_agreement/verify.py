"""Check attribution extrema against exhaustive assignments and public frozen operating points."""
import argparse
from collections import Counter
from itertools import product
import json
import numpy as np
from agree import DAYS, FOCUS, HERE, POINTS, SCOPES, SRC, STUDENTS, exact_bounds, read


def brute(left,right):
    rows = []
    for p,q in product(product(*left),product(*right)):
        a,b = Counter(p),Counter(q)
        rows.append((len(a),len(b),len(a.keys()&b.keys()),sum(v for k,v in a.items() if k not in b)))
    values = np.asarray(rows)
    return np.stack([values.min(0),values.max(0)],1).tolist()


def main():
    rng = np.random.default_rng(20261203)
    for _ in range(80):
        def draw():
            return [frozenset(rng.choice(5,size=int(rng.integers(1,4)),replace=False))
                    for _ in range(int(rng.integers(0,5)))]
        left,right = draw(),draw()
        expected = brute(left,right)
        got = [[v["min"],v["max"]] for v in exact_bounds(left,right).values()]
        assert expected==got
    audit = read(HERE/"results.json")
    actual = 0
    for day, scopes in [*audit["date_scopes"].items(),("pooled",audit["pooled_scope"])]:
        source = read(SRC / ("pooled.json" if day=="pooled" else f"scores_{day}.json"))
        for scope in SCOPES:
            ledger = scopes[scope]
            assert abs(ledger["area_km2"]-source[scope]["area_km2"])<1e-8
            for point in POINTS:
                for student in STUDENTS:
                    record = ledger["operating_points"][point][student]
                    ships, other = record["ships"],record["nonship_sites"]
                    for name,arm in (("rd",student),("focused",FOCUS)):
                        m = record["models"][name]
                        old = source[scope]["models"][arm]["locked"][point]
                        assert m["tp"]==old["tp"] and m["explicit_nonship"]+m["duplicate"]+m["unmatched"]==old["fp"]
                        assert m["tp"]==ships["both"]+ships[name+"_only"]
                        assert m["distinct_nearest"]==other["both"]+other[name+"_only"]
                        assert m["explicit_nonship"]==m["distinct_nearest"]+m["extra_nonship_reports_vs_nearest_distinct"]
                        assert m["nearest_distance_exact_ties"]==0
                        actual+=1
                    assert sum(ships.values())==ledger["reference"]["ship"]
                    assert sum(other[k] for k in ("both","rd_only","focused_only","neither"))==ledger["reference"]["nonship"]
                    assert record["requires_focused_call_within_200m"]["total"]<=record["models"]["rd"]["total"]
    (HERE/"verification.json").write_text(json.dumps(dict(
        exhaustive_synthetic_ambiguity_cases=80, date_and_pooled_arm_scope_point_reconciliations=actual,
        dates=list(DAYS), checks=["denominator partition","source TP and extra reports",
                                  "nonship distinct vs reports","no exact nearest-distance ties",
                                  "retained gate reports subset", "finite ambiguity extrema"]),indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
