"""Audit one historical civilian Adriatic acquisition using the ordinary baseline only."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np
from shapely import make_valid
from shapely.geometry import shape
from shapely.ops import unary_union

HERE=Path(__file__).resolve().parent
DATA=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
PROJECT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
sys.path[:0]=[str(PROJECT/"tools_local"),str(HERE.parent/"north_atlantic_source_check"),str(HERE.parent/"independent_public_coastal_pairs")]
import instrument
import screen

WORK=DATA/HERE.name
PRODUCT="s1a-iw-raw-s-vh-20221006t051943-20221006t052016-045317-056af5.zarr"


def save(path,z):
    path.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n",encoding="utf8")


def load_scopes():
    WORK.mkdir(exist_ok=True)
    product=instrument.roots(PRODUCT,WORK)
    with ThreadPoolExecutor(max_workers=8) as pool:
        hs=list(pool.map(lambda i:instrument.header(PRODUCT,i,WORK),range(product["bursts"])))
    footprint=screen.list_raw(PROJECT,DATA)[PRODUCT]
    lookup=json.loads((DATA/"independent_pass_inventory/catalog_cache/ocean.json").read_bytes())
    ocean=unary_union([make_valid(shape(f["geometry"])).intersection(footprint.envelope.buffer(.3)) for f in lookup["features"]])
    pairs,n=instrument.catalogue_matches(PRODUCT,hs,WORK,ocean)
    actual=unary_union([f[1][6] for f in pairs])
    domains=dict(parent=footprint,parent_water=footprint.intersection(ocean),burst_water=actual.intersection(footprint).intersection(ocean))
    return product,hs,pairs,domains,n


def main():
    product,hs,pairs,domains,n=load_scopes()
    result=dict(date="2022-10-06",product=PRODUCT,source_product_id=product["l0"],polarization="VH",
        packet_groups=len(hs),time_overlapping_focused_groups=n,uniquely_associated_focused_groups=len(pairs),
        catalog_crosscheck_min_iou=min(p[1][7] for p in pairs),
        header_time_support_utc=[hs[0]["first"].isoformat(),hs[-1]["last_estimate"].isoformat()],
        end_time_method="Last group first measured packet plus remaining rows multiplied by its PRI",
        catalogue_km2={k:instrument.projected_km2(g) for k,g in domains.items()},
        groups_with_positive_water=sum(p[1][4]>0 for p in pairs),
        numerically_scored_detection_area_km2=None,existing_complete_ship_truth=None)
    save(HERE/"catalogue.json",result)


if __name__=="__main__":
    main()
