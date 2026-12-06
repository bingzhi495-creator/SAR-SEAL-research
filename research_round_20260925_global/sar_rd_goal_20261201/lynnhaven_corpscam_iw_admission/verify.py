"""Verify admitted date, optical area and archive byte counts offline."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE=Path(__file__).resolve().parent


def run():
    body=(HERE/"receipt.json").read_bytes()
    x=json.loads(body)
    index=x["archive_index"]
    selected={d for d,z in index.items() if z["listed"]}
    assert len(index)==x["nominal_2300_candidate_dates"]==124
    assert len(selected)==x["actual_snapshot_dates"]==61
    assert selected==set(x["pairs"])
    assert Counter(d[:4] for d in selected)==x["actual_snapshot_dates_by_year"]
    gaps=[]
    for d,products in x["pairs"].items():
        assert index[d]["listed_bytes"]>0
        snap=datetime.fromisoformat(d+"T23:00:00+00:00")
        for p in products:
            stop=datetime.fromisoformat(p["clock_utc"]["End"].replace("Z","+00:00"))
            difference=(snap-stop).total_seconds()
            assert isclose(p["gap_after_catalogue_end_seconds"],difference,abs_tol=1e-6)
            assert 0<=difference<=180
            gaps.append(difference)
    assert len(gaps)==x["actual_snapshot_product_pairs"]==61
    assert isclose(min(gaps),x["closest_gap_seconds"],abs_tol=1e-6)
    observations=x["real_optical"]
    assert len(observations)==len(x["raw_access"])==3
    for row in observations:
        day=row["day"]
        assert day in selected and row["path"]==index[day]["object_key"]
        assert row["read"]["bytes"]==index[day]["listed_bytes"]
        pix=row["nonblack_census_inner_water_pixels_in_raw_catalogue_footprint"]
        a,b=row["pixel_dimensions_m"]
        assert 0<pix<=row["nonblack_pixel_count"]
        assert isclose(row["corresponding_km2"],pix*a*b/1e6,abs_tol=2e-6)
    dates={p["name"].removesuffix(".SAFE") for r in observations for p in x["pairs"][r["day"]]}
    assert {r["product"] for r in x["raw_access"]}==dates
    for r in x["raw_access"]:
        assert r["asf_exact_metadata_rows"]==1
        hits=r["bounded_access"]
        assert [z["status"] for z in hits]==[401,307,302]
        assert all(z["bytes"]==0 for z in hits)
    assert x["native_raw_waveform_bytes_decoded"]==x["scored_water_km2"]==x["new_scored_captures"]==0
    return dict(verified=True, matched_directory_pairs=61, actual_optical_bytes=sum(r["read"]["bytes"] for r in observations),
                checked_archives=3, results_sha256=sha256(body).hexdigest(), formal_scoring_area_km2=0)


if __name__=="__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
