"""Reproduce the admitted April IW2 water grid entirely in memory."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch


HERE = Path(__file__).resolve().parent


def recover(chart=None):
    """Return fixed 250 m EPSG:6933 support indices without opening echoes or AIS."""
    study = runpy.run_path(str(HERE / "study.py"))
    dependencies = study["modules"]()
    src = dependencies[-1]["src"]
    original_read = src.read
    manifest = HERE / "prelock.json"
    with (patch.object(src, "read", lambda *a, **k: study["retry"](original_read, *a, **k)),
          TemporaryDirectory(prefix="public-ocean-", dir=HERE) as temp):
        if chart is None:
            chart = Path(temp) / "ocean.geojson"
            chart.write_bytes(src.read(src.OCEAN_GIT, 10_200_000, class_="cartographic")[0])
        _, sources, receipts = study["prepare"](dependencies, chart)
    prelock = json.loads(manifest.read_bytes())
    support = {g:entry[1] for g,entry in sources.items()}
    for group, cells in support.items():
        frozen = prelock["groups"][str(group)]
        if (len(cells) != frozen["supported_cells"] or
                receipts[group]["projective_supported_cell_sha256"] != frozen["projective_supported_cell_sha256"] or
                receipts[group]["geometry_sha256"] != frozen["geometry_sha256"]):
            raise ValueError(f"Fixed group {group} geometry or support digest diverged")
    return support


def footprints():
    """Return public ASF nominal WGS84 polygons and bounded transport receipts."""
    study = runpy.run_path(str(HERE / "study.py"))
    _, old, _, geography, _, _, _, _, dan = study["modules"]()
    admission = study["read"](old["ADMIT"] / "admission.json")
    plans = admission["exact_cmr"]
    src = dan["src"]
    original_read = src.read
    with (patch.object(src, "read", lambda *a, **k: study["retry"](original_read, *a, **k)),
          ThreadPoolExecutor(max_workers=len(study["GROUPS"])) as pool):
        jobs = {g:pool.submit(geography["footprint"], dan, plans[str(g)]) for g in study["GROUPS"]}
        return {g:job.result() for g,job in jobs.items()}

def recover_late():
    """Return previously measured 30/33 direct geometry with published count checks."""
    study = runpy.run_path(str(HERE / "study.py"))
    dependencies = study["modules"]()
    transfer = dependencies[6]
    transfer_study = Path(dependencies[2]["TRANSFER"])
    reference = study["read"](transfer_study.with_name("blind_transfer.json"))
    locked = study["read"](transfer_study.with_name("prelock.json"))
    cells = {}
    for group, (name, expected) in transfer["GRID"].items():
        raw = name.read_bytes()
        parents = json.loads(raw)
        if (sha256(raw).hexdigest() != locked["burst_grids"][str(group)]["parent_grid_sha256"] or
                parents["epsg"] != 6933 or parents["cell_size_m"] != 500 or len(parents["centers_6933"]) != expected):
            raise ValueError(f"Published geometry for group {group} changed")
        cells[group] = {((x + dx) // 250, (y + dy) // 250)
                        for x,y in parents["centers_6933"] for dx in (-125,125) for dy in (-125,125)}
        if len(cells[group]) != reference["by_burst"][str(group)]["number_full_native_range_cells"]:
            raise ValueError(f"Published geometry for group {group} lacks complete original support")
    return cells

if __name__ == "__main__":
    sets = recover()
    manifest = HERE / "prelock.json"
    print(json.dumps(dict(by_group_cells={g:len(cells) for g,cells in sets.items()},
                          prelock_sha256=sha256(manifest.read_bytes()).hexdigest()), sort_keys=True))
