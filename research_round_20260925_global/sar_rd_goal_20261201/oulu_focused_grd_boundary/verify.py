"""Verify the fixed Oulu GRD receipt offline."""
from datetime import datetime
import json
from pathlib import Path


d = json.loads(Path(__file__).with_name("receipt.json").read_text(encoding="utf-8"))
image = d["rasters"]
lineage = d["lineage"]
assert lineage["6093"]["raw"].endswith("6C9D.SAFE") and lineage["6093"]["slc"].endswith("311A.SAFE")
assert lineage["4E82"]["raw"].endswith("EB0C.SAFE") and lineage["4E82"]["slc"].endswith("C836.SAFE")
t1 = datetime.fromisoformat(lineage["6093"]["times"][1])
t2 = datetime.fromisoformat(lineage["4E82"]["times"][0])
assert round((t2 - t1).total_seconds() * 1000, 3) == 1.504
amount = 0
for pol in ("vv", "vh"):
    assert image["4E82_" + pol]["position_OR_NS_column_row"] == [None, None]
    assert "tile" not in image["4E82_" + pol]
    earlier = image["6093_" + pol]
    amount += earlier["tile"]["bytes"]
    assert earlier["tile"]["status"] == 206
    assert earlier["tile_index"] == 375 and earlier["bounded_core_shape"] == [71, 71]
    stats = earlier["shape_statistics"]
    zones = stats["zones"]
    assert [zones[key]["n"] for key in ("berth_water", "shift_along_quay", "shift_offshore")] == [69, 67, 69]
    assert zones["berth_water"]["maximum"] < min(zones[key]["maximum"] for key in ("shift_along_quay", "shift_offshore"))
    assert stats["berth_above_threshold_n"] == 1 and stats["berth_peak_relative_m"] == [49.6, 20.5]
    assert stats["component_touches_near_shore_or_land"] and stats["component_touches_southeast_corner"]
    assert stats["component_touches_window_edge"]
assert amount == d["compressed_science_bytes"] == 2_463_928
assert d["input_used_ais"] is False
assert d["independently_measured_vessel_centers"] == d["formal_scored_area_km2"] == 0
print("Verified: 4E82 misses both references; earlier 6093 dual-pol tiles, controls and zero scored area.")
