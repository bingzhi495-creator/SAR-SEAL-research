"""Count retrospective OOGP vector centres on the public West development water grids."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
URL = "https://zenodo.org/records/18350974/files/OOGPs_v1.0.0.zip?download=1"
EXPECTED = "97bb95ccfa2e4fda7c3089655a81ac8d"
DAYS = ("20200824", "20200910")


def read_catalogue(data):
    response = requests.get(URL, timeout=(15, 35))
    response.raise_for_status()
    archive = response.content
    assert len(archive) == 977565 and hashlib.md5(archive).hexdigest() == EXPECTED
    with ZipFile(io.BytesIO(archive)) as z, tempfile.NamedTemporaryFile(
        dir=data, prefix="oogp_overlap_", suffix=".gpkg", delete=False
    ) as f:
        path = Path(f.name).resolve()
        try:
            f.write(z.read("OOGPs_all_v1.0.0.gpkg"))
        except Exception:
            f.close()
            path.unlink()
            raise

    assert path.parent == data
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as con:
            assert con.execute("SELECT geometry_type_name, srs_id FROM gpkg_geometry_columns").fetchone() == ("POINT",4326)
            rows = con.execute(
                "SELECT Longitude, Latitude, Year_label, Installation_date, Removal_date FROM platforms"
            ).fetchall()
    finally:
        path.unlink()
    assert len(rows) == 9334
    return rows


def classify(rows, flags, day):
    current_month = int(day[:6])
    inventory = Counter()
    for (_, _, years, installed, removed), ok in zip(rows, flags):
        if not ok:
            continue
        year = {int(y) for y in re.findall(r"\b\d{4}\b", years or "")}
        install = int(installed) if installed else None
        remove = int(removed) if removed else None
        sustained = {2019,2020} <= year
        inventory["catalogue_rows"] += 1
        inventory["with_2019_and_2020_annual_labels"] += sustained
        inventory["with_2020_only_of_2019_and_2020"] += 2020 in year and 2019 not in year
        inventory["with_installation_month"] += install is not None
        inventory["with_removal_month"] += remove is not None
        inventory["sustained_and_no_known_conflicting_month"] += sustained and (
            install is None or install < current_month
        ) and (remove is None or remove > current_month)
        inventory["sustained_with_documented_installation_month_before_july"] += sustained and (
            install is not None and install < 202007
        ) and (remove is None or remove > current_month)
    inventory["unique_centres"] = len({tuple(row[:2]) for row, ok in zip(rows, flags) if ok})
    return dict(inventory)


def overlap(data, project):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    os.environ["SAR_RD_DENSE_POLAR_ROOT"] = str(HERE.parent/"dense_polar_channels")
    sys.path[:0] = [str(project/"denmark_sar_teacher/private/geodeps"),
                    str(HERE.parent/"dense_polar_channels"),
                    str(HERE.parent/"within_scene_context"),
                    str(project/"dense_later_replay")]
    from context import masks
    from grid import common
    from affine import Affine

    rows = read_catalogue(data)
    lon, lat = np.asarray([r[:2] for r in rows]).T
    report = {}
    for day in DAYS:
        _, _, _, _, native, dims, forward, _ = common(day)
        x, y = forward.transform(lon, lat)
        col, row = (~(native*Affine.scale(2)))*(x, y)
        safe = np.isfinite(row)&np.isfinite(col)&(row>=0)&(col>=0)&(row<dims[0]//2)&(col<dims[1]//2)
        selected = np.flatnonzero(safe)
        r, c = np.floor(row[safe]).astype(int), np.floor(col[safe]).astype(int)
        paired = np.zeros(len(rows), bool)
        tiles = masks(data, day, "full")
        for i, rr, cc in zip(selected,r,c):
            begin_r, begin_c = rr//512*512, cc//512*512
            tile = tiles.get((begin_r,begin_c))
            if tile is not None:
                paired[i] = tile[rr-begin_r,cc-begin_c]
        evidence = {"paired_cells":sum(int(v.sum()) for v in tiles.values()),
                    "paired_centre_overlap":classify(rows,paired,day)}
        candidate = data/"west_echo_only_route"/f"{day}_echo.npz"
        if candidate.exists():
            with np.load(candidate,allow_pickle=False) as package:
                wet=package["full_mask"]
                assert wet.shape == (dims[0]//2,dims[1]//2)
                echo=np.zeros(len(rows),bool)
                echo[selected]=wet[r,c]
                assert np.all(~paired|echo)
                evidence["echo_only_cells"]=int(wet.sum())
                evidence["echo_only_centre_overlap"]=classify(rows,echo,day)
        report[day] = evidence
    return {"external_publication_date":"2026-01-23","external_archive_md5":EXPECTED,
            "global_rows":len(rows),"centre_overlap":report,
            "publication_verified_as_of_2020":False,"scored_detector_alarms":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    args=parser.parse_args()
    result=overlap(args.data.resolve(),args.project.resolve())
    output=json.dumps(result,indent=2)+"\n"
    (HERE/"overlap.json").write_text(output,encoding="utf-8")
    print(output,flush=True)
