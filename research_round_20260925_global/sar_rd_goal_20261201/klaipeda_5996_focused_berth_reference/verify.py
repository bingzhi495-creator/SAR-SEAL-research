"""Verify same-SAR berth reference and the independent-label boundary."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

base = Path(__file__).resolve().parent
r = json.loads((base/"receipt.json").read_text(encoding="utf-8"))
assert r["same_product_grd_manifest"]["production_inputs"]["Level-0 Product"].endswith("_060221_077BCD_5996")
chart = r["geometry"]
assert chart["official_bathy_negative_depth_polygons"] == 78
assert datetime.fromisoformat(chart["published_berth_layer_edited_utc"]) < datetime(2025,7,24,tzinfo=timezone.utc)
assert chart["community_point_offset_to_official_berth_m"] == {"3":39.655, "80a":1.399, "100":7.902, "143":16.399}
assert chart["official_berth_line_lengths_m"] == {"3":290.438, "80a":314.546, "100":92.444, "143":453.172}
heads = r["grd_metadata_inputs"]
assert set(heads) == {"vv","vh"} and all(x["status"] == 206 and x["bytes"] == 85_000 for x in heads.values())
assets = r["grd_scientific_inputs"]
assert Counter(x["url"].rsplit("/",1)[1] for x in assets) == {"iw-vv.tiff":3,"iw-vh.tiff":3}
assert sum(x["bytes"] for x in assets) == r["grd_science_bytes"] == 7_522_837
for x in assets:
    first,last = map(int,x["content_range"].split()[1].split("/")[0].split("-"))
    assert x["status"] == 206 and last-first+1 == x["bytes"] and len(x["sha256"]) == 64
expected={"3":(239,788,20,18),"80a":(414,1080,122,109),"100":(144,644,0,0),"143":(358,469,77,57)}
for key,(near,far,hot,maximum) in expected.items():
    site=r["berths"][key]
    for pol in ("vv","vh"):
        assert site["detected_amplitude_dn"][pol]["wet_20_80_m"]["pixels"] == near
        assert site["detected_amplitude_dn"][pol]["wet_130_230_m"]["pixels"] == far
    assert site["near_wet_pixels_bright_in_both_polarizations"] == hot
    comps=site["near_joint_bright_components_at_least_3_pixels"]
    assert max((v["pixels"] for v in comps),default=0) == maximum
    if comps:
        assert comps[0]["same_threshold_component_reaches_20m_berth_band"]
    else:
        assert key == "100" and hot == 0
assert r["narrow_optical_search"]["matching_granules"] == 0
assert r["defer_hull_and_empty_water_assignments"]
assert r["independent_ship_centres"] == r["formal_scored_area_km2"] == 0
print("Verified six exact GRD ranges, four berth contrasts, shore connectivity, and zero scoring admission.")
