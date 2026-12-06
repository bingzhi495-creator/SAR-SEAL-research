"""Verify the recorded Fishers Island survey and archive scope offline."""
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def verify():
    body = (HERE/"receipt.json").read_bytes()
    d = json.loads(body)
    survey = d["survey_public_vessel_table"]
    counts = survey["days"]
    assert len(counts)==7 and sum(x["position_rows"] for x in counts.values())==1551
    assert survey["day_field_unique_time_components_utc"]=={"00:00:00.000000":1551}
    assert survey["rows_with_photo_attachment_capability"]==0
    assert (counts["2017-07-30"]["position_rows"],counts["2017-07-30"]["distinct_nonnull_boat_ids"])==(434,429)
    for day in counts.values():
        assert day["position_rows"] == sum(day["type_row_counts"].values())
    cover = d["survey_geometry"]
    assert cover["published_aoi_features"]==2 and cover["aoi_km2_epsg5070"]==30.469625
    raw = d["cdse_raw_discovery"]
    assert raw["season_positive_aoi_geometric_overlap_products"]==17
    hits = raw["same_survey_local_day_catalogue"]
    assert set(hits)==set(counts)
    assert all(not v for key,v in hits.items() if key!="2017-07-30")
    candidates = hits["2017-07-30"]
    assert len(candidates)==3 and all(x["aoi_fraction"]==1 for x in candidates)
    ids = {x["public_catalogue_product"].removesuffix(".SAFE") for x in candidates}
    assert len({q.split("_")[-2] for q in ids})==2
    tested = d["same_day_raw_archive_probes"]
    assert {z["catalogue_product"] for z in tested}==ids
    messages = [record for x in tested for route in x["anonymous_range_archive_probes"].values() for record in route]
    assert len(messages)==9 and all(x["bytes_read"]==0 for x in messages)
    assert not any(x["waveform_decoded"] for x in tested)
    assert not d["public_point_acquisition_utc_verified"] and not d["satellite_match_minutes_verified"]
    assert d["new_eligible_area_km2"]==d["new_eligible_capture_dates"]==0 and not d["source_rows_or_geometries_saved"]
    return dict(verified=True, checked_vessel_rows=1551, survey_days=7, checked_raw_slices=len(ids),
                verified_effective_area_km2=0, source_sha256=sha256(body).hexdigest())


if __name__=="__main__":
    print(json.dumps(verify(),indent=2,sort_keys=True))
