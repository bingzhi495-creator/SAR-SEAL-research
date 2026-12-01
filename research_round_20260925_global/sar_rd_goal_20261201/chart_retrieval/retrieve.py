"""Identify each recorded SLC counterpart among all textured same-flight, same-swath SLC charts."""
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT/"focused_ceiling"))
from registration import feature


def descriptor(values, central, rotate):
    if values is None:
        return None
    d = values
    if central:
        offset = d.shape[0] // 4
        d = d[offset:-offset, offset:-offset]
    if rotate:
        d = d[::-1, ::-1]
    d = (d - d.mean()).ravel()
    norm = np.linalg.norm(d)
    return d / norm if norm > 1e-8 else None


def measure(groups, central=False, rotate=False):
    totals = dict(charts=0, valid_query_with_gallery_target=0, top1=0, top5=0,
                  chance_top1_expected_hits=0., chance_top5_expected_hits=0., by_swath={})
    ranks = []
    for group, records in groups.items():
        source = {k:descriptor(s, central, False) for k, s, _ in records}
        gallery = [k for k, v in source.items() if v is not None]
        queries = {k:descriptor(r, central, rotate) for k, _, r in records}
        paired = [k for k in gallery if queries[k] is not None]
        local = []
        if paired:
            sim = np.stack([queries[k] for k in paired]) @ np.stack([source[k] for k in gallery]).T
            for i, k in enumerate(paired):
                local.append(int(np.count_nonzero(sim[i] >= sim[i, gallery.index(k)])))
            totals["chance_top1_expected_hits"] += len(paired) / len(gallery)
            totals["chance_top5_expected_hits"] += len(paired)*min(5, len(gallery)) / len(gallery)
        totals["by_swath"][group] = dict(registered=len(records), textured_gallery=len(gallery),
                                          valid_targets=len(paired), top1=local.count(1))
        totals["charts"] += len(records)
        ranks.extend(local)
    totals.update(valid_query_with_gallery_target=len(ranks), top1=ranks.count(1),
                  top5=sum(r<=5 for r in ranks), median_target_rank=float(np.median(ranks)) if ranks else None)
    return totals


def run(date):
    signal = ROOT/"third_development_signal/additional"/date/"private"
    roster = json.loads((ROOT/"third_development_footprint/additional"/date/"private/selection.json").read_text())
    groups = {}
    for k in sorted(roster["chart_ids"], key=int):
        meta = ET.parse(signal/"native"/("DB_OPENSAR_VD_"+k+".xml")).getroot()
        if meta.findtext("SARData/SARProduct") != roster["product"]:
            raise ValueError("Acquisition mismatch")
        swath = meta.findtext(".//SLCSwath")
        slc = feature(ROOT/"focused_ceiling/private"/date/"slc"/(k+".npy"))
        rd = feature(signal/"images"/(k+".npy"))
        groups.setdefault(swath, []).append((k, slc, rd))
    return {"original":measure(groups), "rotated_180":measure(groups, rotate=True),
            "central":measure(groups, central=True), "central_rotated_180":measure(groups, central=True, rotate=True)}


if __name__ == "__main__":
    data = {date:run(date) for date in ("20200706", "20200719")}
    (OUT/"ranking.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
