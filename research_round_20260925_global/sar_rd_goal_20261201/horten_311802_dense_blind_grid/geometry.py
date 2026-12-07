"""Plan registered 100 m and 200 m blind searches from the same public sea geometry."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "horten_311802_blind_grid_geometry"
GEOMETRY = runpy.run_path(str(BASE / "geometry.py"))
PROTOCOL = HERE / "PROTOCOL_ZH.md"


def apply_to_grid(consumer):
    """Invoke consumer(rows, context) using the registered 100 m grid."""
    return GEOMETRY["apply_to_grid"](consumer, grid_step_m=100, protocol_path=PROTOCOL)


def apply_to_both_grids(consumer):
    """Invoke consumer(rows_100, rows_200, context_100, context_200) once after both plans."""
    sources = GEOMETRY["prepare_sources"]()
    measured = {}
    rows100, context100, dense = GEOMETRY["grid_and_receipt"](sources, 100, PROTOCOL, measured)
    rows200, context200, coarse = GEOMETRY["grid_and_receipt"](sources, 200, measured=measured)
    original = (BASE/"results.json").read_bytes()
    old = json.loads(original)
    fields = ("grid_counts", "area", "physical_plan_sha256", "window_counts", "grid_spacing_m",
              "range_origins_m", "protocol_sha256", "first_echo_utc", "last_echo_utc", "pri_seconds")
    if any(coarse[key] != old[key] for key in fields):
        raise ValueError("The paired 200 m geometry disagrees with the released baseline.")
    rows100_by_id = {row.grid_id: row for row in rows100}
    for left in rows200:
        if left.grid_id not in rows100_by_id:
            raise ValueError("A selected 200 m grid centre is absent from the 100 m lattice.")
        right = rows100_by_id[left.grid_id]
        if (left.start_pri, left.stop_pri, left.planned_mask) != (
                right.start_pri, right.stop_pri, right.planned_mask):
            raise ValueError("A common grid centre changed its window or physical support.")
    unique_pri = lambda rows: {x for row in rows for x in range(row.start_pri,row.stop_pri+1)}
    pulses100, pulses200 = unique_pri(rows100), unique_pri(rows200)
    assert pulses200 <= pulses100
    consumer(rows100, rows200, context100, context200)
    receipt = dict(grids={"100": dense, "200": coarse}, common_qualified_centers=len(rows200),
                   additional_100m_qualified_centers=len(rows100)-len(rows200),
                   equal_common_plan_masks=len(rows200), paired_unique_pri=len(pulses100),
                   extra_unique_100m_pri=len(pulses100-pulses200),
                   original_200m_receipt_sha256=sha256(original).hexdigest(), baseline_200m_reproduced=True,
                   protocol_sha256=sha256(PROTOCOL.read_bytes()).hexdigest(),
                   focus_pixels_bytes=0, raw_science_bytes=0, AIS_bytes=0, formal_scored_area_km2=0)
    return receipt


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("output", type=Path)
    args = arg.parse_args()
    receipt = apply_to_both_grids(lambda _a, _b, _ca, _cb: None)
    body = (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with args.output.open("xb") as output:
        output.write(body)


if __name__ == "__main__":
    main()
