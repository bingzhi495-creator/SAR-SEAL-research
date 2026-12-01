"""Audit empty SAFE windows, calibration footprints, repeated locations, and reference exposure."""
from collections import Counter
import csv
from itertools import combinations
from xml.etree import ElementTree as ET
import sys

import numpy as np
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform, unary_union

from admit import ROOT, OUT, footprint, load, save, safe_coverage
sys.path.insert(0,str(ROOT))
from rc_geolocation import ChipGeometry
from audit_rc_geolocation import geodesic, stats
from audit_source_coverage import audit

EQUAL_AREA = Transformer.from_crs(4326,6933,always_xy=True).transform


def main():
    index = {str(v["patch"]):v["native_shape"] for v in load(ROOT/"chart_detection/charts_private/train/index_private.json")}
    def xml(k):
        return ET.parse(ROOT/f"intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml").getroot()
    cal = load(ROOT/"early_disjoint/calibrate/result.json")["train_pairs"]
    calibration = unary_union([footprint(xml(r["train_chart_id"])) for r in cal])
    early_scenes = load(ROOT/"early_disjoint/admission.json")["training_products"].keys()
    early_safe = unary_union([safe_coverage(p) for p in early_scenes])
    val_products = set(load(ROOT/"intake_local/full_labels/val/patch_to_acquisition.json")["id_to_sar_product"].values())
    dev_safe = unary_union([safe_coverage(p) for p in val_products])
    polygons = {}
    safe_polys = {}
    records = {}
    for row in load(OUT/"expanded_admission.json")["products"]:
        folder = OUT/row["folder"]
        selection = load(folder/"private/selection.json")
        s,keys = selection["product"],selection["chart_ids"]
        charts = {r["properties"]["id"]:shape(r["geometry"]) for r in load(folder/"private/searchable.geojson")["features"]}
        counters,swaths = Counter(),Counter()
        polygons[s]=unary_union([footprint(xml(k)) for k in keys])
        safe_polys[s] = safe_coverage(s)
        height_errors=[]
        residuals=[]
        signal_dir=ROOT/"third_development_signal"/row["folder"]/"private"
        source_shapes=load(signal_dir/"native_shapes.json")
        assert source_shapes=={k:index[k] for k in keys}
        with (folder/"private/source.csv").open(encoding="utf-8-sig",newline="") as f:
            reference=audit([xml(k) for k in keys],list(csv.DictReader(f)))
        for k in keys:
            patch = xml(k)
            g = ChipGeometry.from_metadata(patch,ROOT/"engineering_local/safe_annotations",index[k])
            height_errors.append(abs(g.expected_height()-g.rc_height))
            for obj in patch.findall(".//List_of_ships/Ship/Centroid_Position"):
                r,c=[float(obj.findtext("Scene_"+axis))-1 for axis in ("Line","Sample")]
                lat,lon=[float(obj.findtext(axis)) for axis in ("Latitude","Longitude")]
                residuals.append(geodesic(g.geo(r,c),lat,lon))
            if not charts[k].is_empty:
                continue
            swaths[patch.findtext("SARData/SLCSwath")]+=1
            first=max(0,g.burst_row-1)
            end=min(len(g.first_valid),g.burst_row+511)
            lo=g.first_valid[first:end]
            hi=g.last_valid[first:end]
            any_focused_valid=(lo>=0)&(hi>=lo)&(hi>=g.first_sample-1)&(lo<=g.first_sample+510)
            if not np.any(any_focused_valid):
                counters["no_valid_focused_pixel_in_512x512"]+=1
            else:
                counters["some_valid_focused_pixels_but_no_supported_window_center"]+=1
        records[s]=dict(charts=len(keys),empty_windows=dict(counters),empty_by_swath=dict(swaths),
            native_rc_height_exact=int(np.count_nonzero(np.array(height_errors)==0)),
            max_abs_expected_vs_native_height=max(height_errors),whole_safe_intersects_earlier_training_product_safe=safe_polys[s].intersects(early_safe),
            native_shape_equal_independent_archive_headers=len(keys),xml_focused_centroid_geo_residual_m=stats(residuals),
            xml_source_transfer={k:reference[k] for k in ("published_xml_object_rows","unique_geo_join_rows_at_7_decimals",
                                 "distinct_linked_ids","field_or_join_conflicts","per_chip_source_extra_missing_check")},
            whole_safe_intersects_two_previous_dev_product_safe=safe_polys[s].intersects(dev_safe),
            whole_safe_intersects_early_calibration_chips=safe_polys[s].intersects(calibration),
            published_chips_intersect_early_calibration_chips=polygons[s].intersects(calibration))
    pairwise=[]
    for a,b in combinations(polygons,2):
        pairwise.append(dict(product_a=a,product_b=b,published_intersect=polygons[a].intersects(polygons[b]),
            published_overlap_km2=transform(EQUAL_AREA,polygons[a].intersection(polygons[b])).area/1e6,
            whole_safe_intersect=safe_polys[a].intersects(safe_polys[b])))
    pooled={}
    for scope in ("ne","gshhg"):
        totals,source,confidence=Counter(),Counter(),Counter()
        area=0.
        contributing=0
        for row in load(OUT/"expanded_admission.json")["products"]:
            info=load(OUT/row["folder"]/"reference.json")["sea"][scope]
            area+=info["area_km2"]
            contributing+=info["chips_with_sea"]
            totals.update(info["roles"])
            source.update(info["source"])
            confidence.update(info["confidence"])
        pooled[scope] = dict(acquisition_area_km2=area,roles=dict(totals),source=dict(source),
                             confidence=dict(confidence),chips_with_sea=contributing)
    save(OUT/"geographic_audit.json",dict(by_product=records,pairwise_among_new_products=pairwise,pooled=pooled))


if __name__=="__main__":
    main()
