"""Lock classical common-water reports, using the unchanged historical thresholds."""
from collections import defaultdict
from pathlib import Path
from math import floor
import hashlib
import sys

import numpy as np
import shapely
from shapely.ops import unary_union

from signals import CACHE, HERE, ROOT, read, write
sys.path.insert(0,str(ROOT / "denmark_rd_blind_search"))
from search import search_tile, suppress


def evaluate():
    all_alarms = defaultdict(list)
    domains, groups = [], {}
    cutoff = read(ROOT/"october_independent_pass/workpoints.json")["vh_cutoffs"]
    for group in (30,33):
        info = read(HERE/f"grid_{group}.json")
        assert info["group"]==group and info["used_references"] is False
        parts, polys = [], []
        for idx, part in enumerate(sorted(info["parts"],key=lambda p:p["suffix"])):
            path = CACHE/str(group)/("sea_"+part["suffix"]+".npz")
            poly, native_area, detail, peaks = search_tile(path,group,idx)
            assert poly.is_valid and abs(poly.area-native_area)/max(1,native_area)<.001
            assert detail["searched_cells"]==part["search_core"]
            parts.append(detail);polys.append(poly)
            for peak in peaks:
                all_alarms[peak[0]].append(peak)
        domain = unary_union(polys)
        assert domain.area>0 and domain.is_valid
        (CACHE/f"domain_{group}.wkb").write_bytes(domain.wkb)
        groups[str(group)] = dict(parts=parts, group_area_km2=domain.area/1.e6)
        domains.append(domain)
    area = unary_union(domains).area/1.e6
    cap = floor(area/100)
    selected, reports, counts = {}, {}, {}
    for channel in ("rd","focused","permuted_rd","constant"):
        src = all_alarms[channel]
        kept = suppress(src)
        threshold = cutoff["focused" if channel=="focused" else "rd"]["strict"]
        methods = {"z4":[p for p in kept if p[1]>=4], "vh_strict":[p for p in kept if p[1]>=threshold],
                   "capped":kept[:cap]}
        counts[channel] = dict(positive_peaks=len(src),after_nms=len(kept),threshold=threshold)
        for point, rows in methods.items():
            key = channel+"_"+point
            selected[key]=np.asarray([(p[2],p[-2],p[-1]) for p in rows],dtype="f8").reshape(-1,3)
            reports[key] = dict(n=len(rows),per_group={str(g):sum(p[2]==g for p in rows) for g in (30,33)},
                                total_per_1000_km2=len(rows)*1000/area)
    dest = CACHE/"blind_positions.npz"
    np.savez(dest.with_suffix(".partial.npz"),**selected)
    dest.with_suffix(".partial.npz").replace(dest)
    write(HERE/"blind.json",dict(date="2024-03-11",groups=groups,union_km2=area,cap=cap,
         crop_selection="prior case availability in nominal footprint",read_broadcast=False,refit=False,
         epsg=3035,method_source="denmark_rd_blind_search/search.py",filtered_peaks=counts,reports=reports,
         position_columns=["group","easting_m","northing_m"],private_npz_sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    return area, reports


if __name__=="__main__":
    print(evaluate(),flush=True)
