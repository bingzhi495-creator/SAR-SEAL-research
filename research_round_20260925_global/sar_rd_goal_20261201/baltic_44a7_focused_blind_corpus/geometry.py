"""Recreate the ordinary historical water-only spatial plan without reading signals."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PARENT = BASE / "baltic_44a7_cross_group_alarm_union"
STEP_M = 250
BLOCK_CELLS = 16
PIXELS_PER_CELL = 20
DECLARED_LINE_OF_SIGHT_SUPPORT_M_S = 6.0


def make_plan(chart):
    assembly = runpy.run_path(str(PARENT / "study.py"))
    search = runpy.run_path(str(assembly["G1"] / "study.py"))
    extension = runpy.run_path(str(assembly["G4"] / "study.py"))
    prior = runpy.run_path(str(search["EARLIER"] / "study.py"))
    support = {"LOS_SPEED": DECLARED_LINE_OF_SIGHT_SUPPORT_M_S}
    _, _, groups, overlap, original = assembly["plan_sources"](search, extension, prior, support, chart)
    assert (len(groups[1]), len(groups[4]), len(overlap)) == (3310, 6602, 239)
    cells = sorted(groups[1] | groups[4])
    assert len(cells) == 9673
    lattice = {}
    for x, y in cells:
        i, j = x // BLOCK_CELLS, y // BLOCK_CELLS
        lattice.setdefault((i, j), []).append([x % BLOCK_CELLS, y % BLOCK_CELLS])
    result = dict(
        plan_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        source_geometry=original, geometry_crs="EPSG:6933", cell_size_m=STEP_M,
        registered_cells=len(cells), registered_area_km2=len(cells) * STEP_M**2 / 1e6,
        overlap_cell_count=len(overlap), cells_per_lattice_side=BLOCK_CELLS,
        pixels_per_cell_side=PIXELS_PER_CELL,
        lattice_tiles=[
            dict(key=f"tile-{n:03d}", grid_x=i, grid_y=j, local_cells=sorted(lattice[i,j]))
            for n, (i, j) in enumerate(sorted(lattice), 1)],
        ais_read=False, rd_alarms_read=False, raw_echo_read=False,
    )
    group_masks = {
        f"tile-{n:03d}": {
            str(group): sorted([x % BLOCK_CELLS, y % BLOCK_CELLS] for x, y in groups[group]
                               if (x // BLOCK_CELLS, y // BLOCK_CELLS) == (i, j))
            for group in (1, 4)
        }
        for n, (i, j) in enumerate(sorted(lattice), 1)
    }
    return result, group_masks


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("ocean", type=Path)
    cli.add_argument("local_geometry", type=Path)
    cli.add_argument("--local-group-masks", type=Path)
    args = cli.parse_args()
    print("Reconstructing fixed public water cells and prior plan proofs", flush=True)
    geometry, group_masks = make_plan(args.ocean)
    text = json.dumps(geometry, sort_keys=True, separators=(",", ":")) + "\n"
    if args.local_geometry.exists():
        assert args.local_geometry.read_text(encoding="utf8") == text
    else:
        with args.local_geometry.open("x", encoding="utf8") as f:
            f.write(text)
    if args.local_group_masks:
        args.local_group_masks.write_text(json.dumps(group_masks, sort_keys=True) + "\n", encoding="utf8")
    print(dict(cells=geometry["registered_cells"], tiles=len(geometry["lattice_tiles"])), flush=True)
