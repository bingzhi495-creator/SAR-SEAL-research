"""Verify a second independent public run and fixed geometry invariants."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import measure
import public_inputs


def compare(first, second, path=()):
    if isinstance(first, dict) and isinstance(second, dict) and first.keys() == second.keys():
        return sum((compare(first[k], second[k], (*path,k)) for k in first), [])
    if isinstance(first, list) and isinstance(second, list) and len(first) == len(second):
        return sum((compare(a,b,(*path,i)) for i,(a,b) in enumerate(zip(first,second,strict=True))), [])
    if first == second:
        return []
    if (isinstance(first,float) and isinstance(second,float) and "receipts" not in path and
            math.isclose(first, second, rel_tol=2e-12, abs_tol=2e-12)):
        return [(path, first, second)]
    raise ValueError(f"Replay differs at {path}: {first!r} versus {second!r}")


def independent_replay(ocean):
    with TemporaryDirectory(prefix="public-82c1-rd-verification-") as stage:
        staged = Path(stage) / "replay.json"
        args = [sys.executable, "-B", str(Path(__file__).with_name("measure.py")), str(staged)]
        if ocean is not None:
            args.extend(["--ocean", str(ocean)])
        run=subprocess.run(args,check=False,capture_output=True,text=True)
        if run.returncode:
            raise RuntimeError(run.stderr)
        return staged.read_bytes()


def verify(result, replay):
    original = result.read_bytes()
    measured = json.loads(original)
    repeated=json.loads(replay)
    raw_cmr_transports=[]
    for first,second in zip(measured["receipts"],repeated["receipts"],strict=True):
        if first["url"] != public_inputs.CMR:
            continue
        assert second["url"] == public_inputs.CMR
        raw_cmr_transports.append(dict(concept=first["query"]["concept_id"], source1_sha256=first.pop("sha256"),
                                       source2_sha256=second.pop("sha256"), source1_bytes=first.pop("bytes"),
                                       source2_bytes=second.pop("bytes"),
                                       canonical_geometry_and_time_sha256=first["geometry_and_time_sha256"]))
    # CMR wraps the granule fields in a response that may include changing feed metadata.
    # The identifier, title, first time and geometry digest must reproduce verbatim.
    measured.pop("remote_application_bytes")
    repeated.pop("remote_application_bytes")
    differing=compare(measured,repeated)
    measure.light_time_test()
    lon=np.array([-6.7,-5.9,-5.1,-4.8])
    lat=np.array([51.8,52.0,52.2,52.5])
    xy=measure.equal_area(lon,lat)
    roundtrip=measure.inverse(*xy)
    e=np.max(np.abs(np.stack(roundtrip)-np.stack((lon,lat))))
    if e>2e-12:
        raise ValueError("Equal-area grid projection failed the roundtrip control")
    for geometry in measured["geometry"]:
        windows=geometry["windows"]
        assert windows[0]["group"]==windows[1]["group"]==25 and windows[2]["group"]==19
        assert windows[0]["row_range"][-1] <= windows[1]["row_range"][0]
        for window in windows:
            areas=window["area_km2"]
            assert window["processing"]["rd_finite_nonzero"] == np.prod(window["processing"]["rd_shape"])
            assert areas["range_robust"] <= areas["delay_calibrated_range"]
            assert areas["beam3_all_offsets"] <= areas["beam6_all_offsets"] <= areas["range_robust"]
            assert areas["zero_doppler_time"] <= areas["range_robust"]
        for field, value in geometry["across_three_win_union_km2"].items():
            assert max(w["area_km2"][field] for w in windows)-1e-8 <= value <= sum(w["area_km2"][field] for w in windows)+1e-8
    return dict(aggregate_bytes_identical=replay==original, payload_and_calibration_receipts_identical=True,
                cmr_geometry_and_time_identical=True, cmr_transport=raw_cmr_transports, independent_process_reread=True,
                manifest_result_sha256=sha256(original).hexdigest(), repeat_result_sha256=sha256(replay).hexdigest(),
                tolerated_floating_reductions=len(differing), max_absolute_numerical_change=max((abs(a-b) for _,a,b in differing),default=0.),
                differing_reduction_paths=[p for p,_,_ in differing], separate_nonoverlapping_apertures=True,
                area_union_and_support_set_invariants=True, analytic_radial_motion_range_check=True,
                grid_inverse_roundtrip_max_deg=float(e), formal_holdout_scored=False)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result",type=Path)
    parser.add_argument("verification",type=Path)
    parser.add_argument("--ocean",type=Path)
    parser.add_argument("--replay",type=Path,help="Result from a separate already executed measure.py process")
    args=parser.parse_args()
    value=verify(args.result,args.replay.read_bytes() if args.replay else independent_replay(args.ocean))
    with args.verification.open("x",encoding="utf8",newline="\n") as out:
        out.write(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(value))
