"""Build the physically searchable ocean exposure and upstream reference audit after admission."""
from collections import Counter, defaultdict
import csv
import argparse
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET

from shapely.geometry import Point, mapping, shape
from shapely.ops import transform, unary_union
from shapely.prepared import prep

from admit import ROOT, OUT, footprint, load, save
sys.path.insert(0,str(ROOT))
from build_source_event_map import collapse
from make_searchable_sea import TO_METERS, export
from rc_geolocation import ChipGeometry
from score_ground import reference_by_product


def count_reference(rows, region):
    event_ids = defaultdict(list)
    for row in rows:
        event_ids[row["detect_id"]].append(row)
    roles, provenance, confidence = Counter(),Counter(),Counter()
    for obs in event_ids.values():
        coord = {(float(r["detect_lon"]),float(r["detect_lat"])) for r in obs}
        assert len(coord)==1
        if region is not None and not region.covers(Point(*coord.pop())):
            continue
        obj,ambiguous = collapse(obs)
        assert not ambiguous
        role = "uncertain"
        if obj["confidence"] in ("HIGH","MEDIUM") and obj["is_vessel"] is not None:
            role = "ship" if obj["is_vessel"] else "nonship"
        roles[role] += 1
        provenance[obj["source"] or "missing"] += 1
        confidence[f"{role}_{obj['confidence']}"] += 1
    return dict(roles=dict(roles),source=dict(provenance),confidence=dict(confidence))


def main(output):
    private = output/"private"
    selection = load(private/"selection.json")
    scene, keys = selection["product"], selection["chart_ids"]
    all_ids = load(ROOT/"intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    assert {k for k,v in all_ids.items() if v==scene} == set(keys)
    records = load(ROOT/"chart_detection/charts_private/train/index_private.json")
    shapes = {str(v["patch"]):v["native_shape"] for v in records if v["scene"]==scene}
    assert set(shapes)==set(keys)
    native, published, pieces, empty = [], [], [], []
    for k in keys:
        xml = ET.parse(ROOT/f"intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml").getroot()
        assert xml.findtext("SARData/SARProduct")==scene
        geom = ChipGeometry.from_metadata(xml,ROOT/"engineering_local/safe_annotations",shapes[k])
        native.append(shapes[k][0])
        published.append(footprint(xml))
        part = unary_union(geom.searchable_polygons())
        if part.is_empty:
            empty.append(k)
        pieces.append(dict(type="Feature",geometry=mapping(part),properties=dict(product=scene,id=k)))
    export(private/"searchable.geojson",pieces)
    subprocess.run([sys.executable,str(ROOT/"make_searchable_sea.py"),
        "--features",str(private/"searchable.geojson"),"--natural-earth",str(ROOT/"geometry_local/ne_10m_land.zip"),
        "--water",str(private/"water_ne.geojson"),"--summary",str(output/"water_area.json"),
        "--gshhg",str(ROOT/"engineering_local/gshhg-shp-2.3.7.zip"),"--gshhg-water",str(private/"water_gshhg.geojson"),
        "--resolution","f"],check=True)
    with (ROOT/"engineering_local/mapping.csv").open(encoding="utf-8-sig",newline="") as f:
        cor = [r for r in csv.DictReader(f) if r["SLC_product_identifier"]==scene]
    assert len(cor)==1
    with (ROOT/"engineering_local/SLCvalidation.csv").open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        fieldnames=reader.fieldnames
        rows=[r for r in reader if r["SLC_product_identifier"]==scene]
    assert rows and {r["scene_id"] for r in rows}=={cor[0]["scene_id"]}
    assert {r["partition"].strip().lower() for r in rows}=={cor[0]["DATA_PARTITION"].lower()}
    with (private/"source.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    raw_union = unary_union(published)
    searchable = unary_union([shape(p["geometry"]) for p in pieces])
    report = dict(product=scene,n_chips=len(keys),native_vh_height_range=[min(native),max(native)],
            range_width=512,empty_searchable_chips=len(empty),source_rows_whole_product=len(rows),
            upstream_partition=cor[0]["DATA_PARTITION"],xview3_scene_id=cor[0]["scene_id"],
            whole_product_reference=count_reference(rows,None),
            published_chip_reference=count_reference(rows,prep(raw_union)),
            published_chip_union_km2=transform(TO_METERS,raw_union).area/1e6,
            before_coast_reference=count_reference(rows,prep(searchable)),sea={})
    for mask in ("ne","gshhg"):
        water,=load(private/f"water_{mask}.geojson")["features"]
        geometry = shape(water["geometry"])
        region = prep(geometry)
        stats = count_reference(rows,region)
        official = Counter(v[0] for v in reference_by_product(private/"source.csv",{scene:region})[scene])
        assert stats["roles"]==dict(official)
        n_sea = sum(geometry.intersection(shape(p["geometry"])).area>0 for p in pieces)
        report["sea"][mask] = dict(**stats,area_km2=water["properties"]["area_km2"],
                                   chips_with_sea=n_sea)
    save(output/"reference.json",report)
    print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    main(parser.parse_args().output)
