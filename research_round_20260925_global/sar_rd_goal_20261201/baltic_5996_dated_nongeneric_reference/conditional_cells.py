"""Verify dated foundation cell membership using the existing Baltic geometry model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
GEOMETRY = HERE.parent/"baltic_5996_whole_water_steering"
sys.path.insert(0,str(GEOMETRY))
import measure
import sources

PRIMARY = runpy.run_path(str(HERE/"probe.py"))
GROUP = 31


def main(output):
    with ThreadPoolExecutor(max_workers=7) as pool:
        inventory = pool.submit(PRIMARY["notice"],
                                ("in_force_2025_07_24",PRIMARY["NOTICES"]["in_force_2025_07_24"]))
        task_functions = {"production":sources.production,"catalog":sources.catalog,
                          "chart":sources.chart,"geoid":sources.geoid,"eop":sources.earth_orientation}
        pending = {name:pool.submit(f) for name,f in task_functions.items()}
        p = pool.submit(sources.packets,GROUP)
        _, points, legal = inventory.result()
        attrs = {name:future.result() for name,future in pending.items()}
        first, times, addresses, header_receipts = p.result()
    old_bytes = (GEOMETRY/"audit.json").read_bytes()
    old = json.loads(old_bytes)["group_results"][str(GROUP)]
    paired, cmr = attrs["catalog"]
    geom, timing = paired[GROUP]
    assert timing["concept"] == "G3621643842-ASF"
    assert all(geom.covers(q) for q in points)
    point_cells = [tuple(int(np.floor(v / sources.SCALE)) for v in
                         sources.GEO.equal_area(q.x,q.y)) for q in points]
    candidates = set(point_cells)
    assert len(candidates)==len(points)
    on_grid = set()
    old_grid = sources.GEO.grid

    def restricted_grid(*args):
        geometric_grid = old_grid(*args)
        for x in geometric_grid:
            if tuple(x) in candidates:
                on_grid.add(tuple(x))
        return np.array(sorted(on_grid),dtype=geometric_grid.dtype).reshape(-1,2)

    orbit, Time, quats, carrier, gain, ins, production, pr = attrs["production"]
    sea, mapping, cr = attrs["chart"]
    tile, tr = attrs["geoid"]
    orientation, orr = attrs["eop"]
    source_shape = old["full_range_witness"]["shape"]
    assert source_shape == [64,17218]
    assert abs(times[0]-timing["sensing"])<2e-5
    sources.GEO.grid = restricted_grid
    try:
        coverage, selected = measure.calculate(
            GROUP,first,times,addresses,paired[GROUP],(orbit,Time,quats,carrier),
            orientation,(sea,mapping),tile,ins["iw3_azimuth_steering_rate_deg_per_second"],
            0.,gain,source_shape[1])
    finally:
        sources.GEO.grid = old_grid
    assert coverage["guard_range_limits_m"] == old["guard_range_limits_m"]
    result = {
        "geometry_audit_sha256": sha256(old_bytes).hexdigest(),
        "previous_wave_selections_still_apply": True,
        "independent_preexisting_fixed_reference_points":len(points),
        "registered_full_500m_cells_at_reference_positions":len(on_grid),
        "strict_cell_counts_by_existing_condition":coverage["resulting_cells"],
        "range_guard_limits_m":coverage["guard_range_limits_m"],
        "fixed_reference_published_source":legal,
        "native_diagnostic_nominal_sensing_concept":timing["concept"],
        "source_receipts":pr+cmr+[cr,orr]+tr+header_receipts,
        "rerun_new_echo_payload_bytes":0,"coordinates_retained":0,
        "absolute_antenna_uncertainty_resolved":False,
        "full_scene_ship_truth":False,"fixed_object_echo_identity_confirmed":False,
    }
    with output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(result["registered_full_500m_cells_at_reference_positions"],
          {k:coverage["resulting_cells"][k] for k in ("range_phase","code_6_shared","focused_6_shared")},flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    main(cli.parse_args().output)
