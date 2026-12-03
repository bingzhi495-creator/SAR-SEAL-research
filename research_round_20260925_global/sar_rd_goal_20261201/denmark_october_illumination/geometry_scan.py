"""Audit possible public land controls without requesting any waveform bytes."""
import argparse
import json
from pathlib import Path
import sys

from read_public import get, land_anchors, CATALOG

HERE=Path(__file__).resolve().parent


def run(project, remaining):
    sys.path.insert(0,str(project/"tools_local"))
    input_file=HERE.parent/"denmark_public_burst_geometry"/"timing_20241026.json"
    original=json.loads(input_file.read_bytes())["groups"]
    if remaining:
        registered={x["index"] for x in original}
        observed=json.loads((project/"october_focus_reference/burst_audit.json").read_bytes())["groups"]
        candidates=[g for g in observed if g["swath"]=="IW3" and g["index"] not in registered]
    else:
        candidates=original
    opts=dict(dataset="SLC-BURST",processingLevel="BURST",platform="Sentinel-1A",absoluteOrbit=56269,
              start="2024-10-26T05:08:35Z",end="2024-10-26T05:09:13Z",output="geojson",maxResults=150)
    raw=get(CATALOG,384<<10,opts)
    found=[]
    for site in candidates:
        matches=[]
        for f in json.loads(raw)["features"]:
            meta=f["properties"]
            if (meta["polarization"]=="VV" and meta["burst"]["subswath"]==site["swath"] and
                meta["burst"]["relativeBurstID"]==site["relative_burst_id"] and
                site["slc_parent"].removesuffix(".SAFE") in meta["url"]):
                matches.append(f)
        one,=matches
        _,_,summary=land_anchors(one,project,len(raw))
        found.append(dict(group=site["index"],**summary,
                         meets_prior_geometric_minimum=summary["land_grid_count"]>=32 and
                         min(summary["counts_by_fold"])>=4))
    output=HERE/("geometry_scan_additional.json" if remaining else "geometry_scan.json")
    output.write_text(json.dumps(dict(groups=found, waveform_bytes_read=0,
        formal_confirmation_scored=False),indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--remaining",action="store_true")
    a=p.parse_args()
    run(a.project,a.remaining)

