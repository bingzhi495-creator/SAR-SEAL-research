"""Check all public route tables against geometric and budget invariants."""
import json
import math
from pathlib import Path

from route_footprint import DAYS, RADII, MULTIPLIERS


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def verify(day):
    d = load(HERE/f"results_{day}.json")
    original = load(HERE.parent/"scandinavia_candidate_union"/f"results_{day}.json")
    total = d["known_broadcast_vessels"]
    target = d["known_target_80pct"]
    ncore = d["native_core_centers"]
    area = d["exposure_projected_km2"]
    cap = d["baseline_low_proposals"]
    assert total == original["reference_count"] and math.isclose(area,original["area_km2"])
    assert target == math.ceil(.8*total) and cap == int(area//100)
    nrows = 0
    for a in d["arms"].values():
        all_candidates = a["all_candidates"]
        for radius in RADII:
            desc = a["radii_m"][str(radius)]
            first = desc["least_prefix_for_80pct_known_reference"]
            rows = desc["footprints"]
            checks = {min(all_candidates,cap*k) for k in MULTIPLIERS}
            if first is not None:
                checks.add(first)
                assert rows[str(first)]["geometric_references_covered"] >= target
            assert sorted(checks) == sorted(map(int,rows))
            last_counts = (0,0,0)
            for n in sorted(checks):
                r = rows[str(n)]
                footprint = r["ground_union_km2"]
                count = r["selected_native_centers"]
                hits = r["geometric_references_covered"]
                assert hits == r["clipped_polygon_reference_count"] <= total
                assert math.isclose(footprint/area,r["ground_area_fraction"])
                assert math.isclose(count/ncore,r["native_center_fraction"])
                assert n <= count <= ncore and 0 < r["active_bursts"] <= d["acquisition_bursts"]
                assert footprint <= min(area,r["burst_areas_summed_km2"],n*math.pi*radius**2/1e6)+1e-8
                assert all(b >= a for a,b in zip(last_counts,(footprint,count,hits)))
                last_counts = footprint,count,hits
                nrows += 1
    assert d["independent_point_in_clipped_polygon_checks"] == nrows*total
    return nrows


if __name__ == "__main__":
    print({day:verify(day) for day in DAYS})
