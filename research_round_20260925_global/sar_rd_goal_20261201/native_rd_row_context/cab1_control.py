"""Repeat the prelocked equal-spacing diagnostic on the independent CAB1 date."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import runpy

import numpy as np

from study import HERE, PARENT, ARMS, context_masks, digest, read, save

PILOT = PARENT / "cab1_independent_water_blind"
PRODUCT = PILOT / "scan.py"
FILES = ("cab1_blind_context.json", "cab1_water_context.json")


def run(cache, verify):
    engine = runpy.run_path(str(PRODUCT))
    base = engine["blind"]
    previous_lock = read(PILOT/"prelock.json")
    previous_blind = read(PILOT/"blind.json")
    with ThreadPoolExecutor(4) as workers:
        calibration = workers.submit(engine["cfg"])
        headers = workers.submit(engine["headers"])
        footprint = workers.submit(engine["adm"]["asf_bursts"],engine["NAME"],engine["adm"]["CASES"]["CAB1"]["bounds"])
        ocean = workers.submit(engine["ocean_map"])
        cfg = calibration.result()
        burst = headers.result()
        polygons, _ = footprint.result()
        sea, water_info = ocean.result()
    assert water_info == previous_lock["water_receipt"]
    assert cfg["receipts"] == previous_lock["production_receipts"]
    shape, = (x["geom"] for x in polygons if x["id"] == engine["CONCEPT"])
    plan, proof = base["plan_group"](cfg,burst,sea,shape)
    geometry = previous_lock["geometry"]
    for k in ("object_plan_sha256","support_and_rd_bounds_sha256","supported_cells","object_bytes"):
        assert proof[k] == geometry[k]
    inputs, measured = engine["SCAN"](cfg,engine["GROUP"],plan)
    assert [x["sha256"] for x in measured["objects"]] == [
            x["sha256"] for x in previous_blind["readout"]["objects"]]
    all_final = {}
    for name, rows in inputs.items():
        alerts, count = engine["inherited"]["dedup"](rows)
        count["alarm_list_sha256"] = base["digest"](alerts)
        assert count == previous_blind["blind_arms"][name]
        all_final[name] = alerts
    final = all_final["same_frequency"]
    reverse = base["Transformer"].from_crs(32631,6933,always_xy=True)
    coords = np.asarray([x[-2:] for x in final],float).reshape(-1,2)
    mapped = np.column_stack(reverse.transform(*coords.T))
    cells = np.floor(mapped / base["STEP"]).astype(int)
    assert all(tuple(c) in plan["cells"] for c in cells)
    masks = context_masks(cells,set(plan["cells"]))
    arms = {"inherited":final, **{arm:[a for a,keep in zip(final,~masks[arm]) if keep] for arm in ARMS}}
    lock = save(HERE/FILES[0],dict(supported_cells=proof["supported_cells"],area_km2=proof["ocean_km2"],
                    inherited_n=len(final),common_eligible=int(masks["eligible"].sum()),
                    retained={name:len(z) for name,z in arms.items()},
                    removed={arm:int(masks[arm].sum()) for arm in ARMS},
                    original_blind_sha256=digest(PILOT/"blind.json"),
                    shared_rule_implementation_sha256=digest(HERE/"study.py"),
                    extension_protocol_sha256=digest(HERE/"CAB1_PROTOCOL_ZH.md"),
                    exact_parent_echo_objects=proof["object_count"],exact_parent_echo_bytes=measured["bytes"],
                    expert_water_read_before_lock=False),
                verify)
    observed = engine["associate"](cache,plan,arms,digest(PILOT/"blind.json"))
    previous = read(PILOT/"association.json")
    assert json.loads(json.dumps(observed["arm_proximity"]["inherited"])) == previous["arm_proximity"]["same_frequency"]
    observed.pop("expert_receipts")
    save(HERE/FILES[1],dict(new_context_blind_sha256=lock,water_controls=observed,
                             formal_confirmation_scored=False),verify)
    print({k:int(v.sum()) for k,v in masks.items()},observed["eligible_water_points"],flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if (HERE/FILES[1]).exists()!=args.verify:
        raise ValueError("Check the comparison outputs")
    run(args.cache,args.verify)
