"""Ground-window sensitivity of a fixed map-only civil Kiel water polygon."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def run():
    look = runpy.run_path(str(ROOT/"kiel_a9f3_mainlobe_timing/study.py"))
    clock_dir = ROOT/"kiel_a9f3_physical_clock"
    ds = SimpleNamespace(**runpy.run_path(str(clock_dir/"study.py")))
    pair = runpy.run_path(str(ROOT/"horten_194f_vv_vh_synchronous/pair.py"))
    mpc = SimpleNamespace(**runpy.run_path(str(ROOT/"horten_a8bd_092712_geometry/study.py")))
    clock_raw = (clock_dir/"results.json").read_bytes()
    map_raw = (ROOT/"kiel_a9f3_optical_geometry/receipt.json").read_bytes()
    beam_raw = (ROOT/"kiel_a9f3_mainlobe_timing/results.json").read_bytes()
    map_roi = json.loads(map_raw)["visual_interest_geometry_DOP20_only"]
    mapped = map_roi["vertices_lon_lat"]+[map_roi["centroid_lon_lat"]]
    clock = json.loads(clock_raw)
    beam = json.loads(beam_raw)["calibration"]
    ds.ANCHORS = tuple(map(tuple,mapped))
    root,n = look["original_vh"](ds,clock["focused"],pair)
    x = look["coverage"](mpc,ds,root,clock["native"],beam)
    return {"source_digests":{"map":sha256(map_raw).hexdigest(),"beam":sha256(beam_raw).hexdigest(),
                               "raw_clock":sha256(clock_raw).hexdigest()},
            "ordered_reference_points":"Open civil six DOP20 polygon vertices, then map centroid.",
            "map_only_candidate_km2":map_roi["approx_km2"],
            "focus_bytes_read":n,"raw_echo_bytes_read":0,
            "scope":"Conditional support at seven points, not a continuous coverage or visibility certificate.",
            "seven_point_mainlobe":x["common_all_anchors"],"sampled_mainlobe":x["by_pre_registered_anchor"],
            "formal_independent_water_km2":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    p=cli.parse_args().output
    result=run()
    with p.open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
