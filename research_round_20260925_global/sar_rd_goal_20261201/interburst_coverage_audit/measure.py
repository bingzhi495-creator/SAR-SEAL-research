"""Measure overlap of existing civilian benchmark strips, without opening reference records."""
import hashlib
import json
import os
from itertools import combinations
from pathlib import Path

import shapely

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", "E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
DATA = Path(os.environ.get("SAR_RD_DATA_ROOT", "D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def area_at_least(polygons, k):
    pieces=[]
    for sources in combinations(polygons,k):
        area=sources[0]
        for source in sources[1:]:
            if not area.intersects(source):
                break
            area=area.intersection(source)
        else:
            if area.area>0:
                pieces.append(area)
    return float(shapely.union_all(pieces).area/1e6)


def measure(day, meta, folder, crs):
    polygons=[]
    for group in meta["groups"]:
        path=folder/f"domain_{group}.wkb"
        data=path.read_bytes()
        if "private_file_commitments" in meta and path.name in meta["private_file_commitments"]:
            assert hashlib.sha256(data).hexdigest()==meta["private_file_commitments"][path.name]
        shape=shapely.from_wkb(data)
        assert shape.is_valid and shape.area>0
        polygons.append(shape)
    areas=[area_at_least(polygons,k) for k in (1,2,3)]
    assert abs(areas[0]-meta["combined_exposure_km2"])<1e-6
    # With zero triple-common area the union area equals sum of areas minus pair overlap.
    assert areas[2]==0 and abs(sum(p.area for p in polygons)/1e6-areas[1]-areas[0])<1e-6
    old=read(HERE.parent/"scandinavia_candidate_union"/f"results_{day}.json")
    n=old["reference_count"]
    contacts=old["vessel_burst_pairs"]
    return dict(groups=len(polygons),native_metric_crs=crs,regular_searched_union_km2=areas[0],
        area_at_least_two_distinct_bursts_km2=areas[1],area_at_least_three_bursts_km2=areas[2],
        fraction_with_at_least_two_distinct_bursts=areas[1]/areas[0],known_qualified_references=n,
        published_reference_burst_contacts=contacts,max_known_references_with_two_admitted_contacts=contacts-n,
        signal_agreement=None)


def main():
    april=ROOT/"denmark_rd_blind_search"
    october=ROOT/"october_independent_pass"
    rows={"20240403":measure("20240403",read(april/"blind_search.json"),april/"private/new","EPSG:32633"),
          "20241026":measure("20241026",read(october/"domain.json"),DATA/"october_independent_pass/private","EPSG:3035")}
    (HERE/"coverage.json").write_text(json.dumps(dict(geometry_only=True,judged_new_contacts=False,dates=rows),
        indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
