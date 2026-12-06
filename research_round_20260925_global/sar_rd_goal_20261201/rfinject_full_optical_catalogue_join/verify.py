"""Check exact and failed requests, taxonomy, and the metadata-only limits."""
from hashlib import sha256
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_bytes())


def verify():
    stac=load("earth_search.json")
    maxar=load("commercial_public.json")
    view=load("earthview.json")
    retry=load("earthview_ADC5.json")
    manual=load("fujian_manual.json")
    assert stac["total_echo_or_optical_pixel_bytes"]==0 and stac["nominal_water_is_only_preselection"]
    names={s["source"] for s in stac["queries"]}
    assert len(names)==len(stac["queries"])==stac["complete_known_parent_count"]==stac["searched"]==145
    assert not stac["failures"]
    assert not any(x["exact_intersections"] for x in stac["queries"])
    assert all(x["receipt"]["http"]==200 and x["receipt"]["body_bytes"]<=800_000 for x in stac["queries"])
    control=stac["positive_control"]
    assert len(control["exact_intersections"])==control["features"]==12
    assert all(v["collection"]=="sentinel-2-l2a" for v in control["exact_intersections"])
    assert maxar["parent_count"]==145 and maxar["imagery_or_waveform_bytes"]==0 and not maxar["failed"]
    assert {n["children"] for n in maxar["catalogues"]}=={55,12}
    assert len(maxar["event_collections"])==67
    assert len(maxar["joint_envelope_followup"])==5
    assert sum(j["probe"]["count"] for j in maxar["joint_envelope_followup"])==104
    for j in maxar["joint_envelope_followup"]:
        assert j["probe"]["state"]=="checked_all_immediate_children"
        assert not any(j["probe"][k] for k in ("near_time_items","nested_collections_requiring_item_check","failures"))
    assert view["no_pixels_or_echoes_read"] and retry["no_pixels_or_echoes_read"]
    assert len(view["failed"])==1 and view["failed"][0]["source"].endswith("_ADC5")
    assert not retry["failed"] and len(retry["checked"])==1
    skies=view["checked"]+retry["checked"]
    assert len(skies)==5 and all(row["official_raw"] in names for row in skies)
    assert sum(len(row["zones"]) for row in skies)==7
    for row in skies:
        spans=row["byte_receipts"]
        assert len(spans)==row["live_exact_requests"]
        assert row["live_public_bytes"]==sum(s["bytes_read"] for s in spans)<=3_000_000
        assert len({s["etag"] for s in spans})==1 and all(s["status"]==206 for s in spans)
        assert all(x["bracket_known"] and x["timing_hits"]==0 for x in row["zones"].values())
    assert sum(x["name_utc_links"] for row in skies for x in row["zones"].values())==1461
    assert min(x["nearest_seconds_from_radar_interval"] for row in skies for x in row["zones"].values()
               if x["nearest_seconds_from_radar_interval"] is not None)==22236
    assert len(manual["officially_located"])==14 and not manual["not_found_exact"]
    assert manual["raw_known_parents"]==145 and manual["label_or_imagery_objects_read"]==0
    assert manual["public_file_suffix_counts"]=={".npy":24}
    assert manual["same_utc_name_dates"]==["20240517"]
    assert all(v["geographic_parent_matches"]==0 and not v["near_time_with_positive_parent_overlap"]
               for v in manual["officially_located"])
    files=("earth_search.json","commercial_public.json","earthview.json","earthview_ADC5.json","fujian_manual.json")
    print(json.dumps({f:sha256((HERE/f).read_bytes()).hexdigest() for f in files},sort_keys=True))


if __name__=="__main__":
    verify()
