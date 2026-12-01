"""Read native netCDF to check OPeNDAP, and the regulator's date-filtered public incident register."""
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlencode
import sys

import numpy as np
from scipy.io import netcdf_file

from audit import DAYS, archives, get, position_arrays

REGULATOR = "https://nosdra.oilspillmonitor.ng/osm-2019/api/spill-data.php"
NATIVE = "https://tds.coaps.fsu.edu/thredds/fileServer/"


def main(project, data, out):
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    from shapely.geometry import Point, shape
    from shapely.ops import transform
    from pyproj import Transformer
    cache = data/"public_identity_evidence/public_data"
    _, picks = archives(cache)
    result = {}
    for day in DAYS:
        iso = f"{day[:4]}-{day[4:6]}-{day[6:]}"
        selected = min((v[0],v[2]) for k,v in picks.items() if k[0]==day)
        raw = get(NATIVE + selected[1],cache)
        subset = position_arrays(selected[1], cache)
        with netcdf_file(BytesIO(raw),mmap=False) as ds:
            test = {}
            for k in ("time","lat","lon"):
                actual = ds.variables[k][:].copy()
                assert len(actual) == len(subset[k])
                valid = np.isfinite(actual) & (abs(actual)<1000) if k != "time" else np.ones(len(actual),bool)
                test[k] = float(np.max(np.abs(actual[valid].astype(float) - subset[k][valid])))
        assert test["time"] == 0 and max(test["lat"],test["lon"]) < 0.00005
        q = {"dataset":"nosdra","format":"json","field[]":"incidentdate","filter[]":iso}
        rows = json.loads(get(REGULATOR+"?"+urlencode(q),cache))
        assert isinstance(rows,list) and all(r["incidentdate"]==iso for r in rows)
        f = project/"later_acquisitions"/day/"private/water_ne.geojson"
        geo = shape(json.loads(f.read_text(encoding="utf8"))["features"][0]["geometry"])
        tr = Transformer.from_crs(4326,32631,always_xy=True)
        nominal = transform(tr.transform,geo)
        expanded = nominal.buffer(250)
        coords = []
        for row in rows:
            if row.get("longitude") and row.get("latitude"):
                lon, lat = float(row["longitude"]),float(row["latitude"])
                assert -180<=lon<=180 and -90<=lat<=90
                coords.append(Point(*tr.transform(lon,lat)))
        inside = sum(nominal.covers(p) for p in coords)
        guard = sum(expanded.covers(p) for p in coords)
        jiv = sum(bool(r.get("jivdate")) for r in rows)
        types = sum(bool(r.get("typeoffacility")) for r in rows)
        result[day] = dict(native_check=dict(checked_files=1,grade_rank=selected[0],raw_bytes=len(raw),
                                             valid_clock_length=len(subset["time"]),
                                             max_abs_time_error_minutes=test["time"],
                                             max_abs_horizontal_component_error_degrees=max(test["lat"],test["lon"])),
                           incidents=dict(national_rows=len(rows),coordinates_read=len(coords),with_joint_visit_date=jiv,
                                          with_facility_type=types,incident_clock_separately_supplied=sum(
                                              any(k in r and r[k] for k in ("incidenttime", "incidentdatetime")) for r in rows),
                                          in_nominal=inside,in_250m_outer_guard=guard))
    out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
    p.add_argument("--data",type=Path,default=Path("D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
    p.add_argument("--out",type=Path,default=Path(__file__).with_name("verification.json"))
    main(**vars(p.parse_args()))
