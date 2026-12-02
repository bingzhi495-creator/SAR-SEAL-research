"""Compare SAFE-declared observation geometry for all restored ordinary VV/VH pairs."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
CORNER_ROWS = np.array([0., 0., 511., 511., 255.5])
CORNER_COLS = np.array([0., 511., 511., 0., 255.5])
PULSE_ROWS = np.arange(512)


def audit(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project), str(project / "power_rd_projection"),
                    str(project / "early_dual_inputs")]
    from extra_vv import DATES, membership
    from project_power import sensor_parameters
    from rc_geolocation import _annotation
    from restore_vv import selections

    sources = (project / "engineering_local/vv_safe",
               project / "engineering_local/safe_annotations")
    restored = data / "early_native_candidate_pool" / "vv"
    expected = json.loads((HERE / "restore_vv_summary.json").read_text(encoding="utf8"))
    cohort = membership(project)
    roster = selections(project, cohort)
    result = {}
    for day in DATES:
        keys = sorted(roster[day])
        assert len(keys) == expected["date_totals"][day]["native_vv_arrays"]
        if (restored / day).is_dir():
            assert {f.stem for f in (restored / day).glob("*.npy")} == roster[day]
        maximum, changed = defaultdict(float), defaultdict(int)
        beams = set()
        for key in keys:
            date, product, path, shape, _ = cohort[key]
            assert date == day
            header = ET.parse(path).getroot()
            assert header.findtext("SARData/SARProduct") == product
            beams.add(header.findtext("SARData/SLCSwath"))
            p, q = (sensor_parameters(header, folder, shape[0]) for folder in sources)
            g0, g1 = p[0], q[0]
            tags = [_annotation(g.safe_path) for g in (g0, g1)]
            assert [t.findtext(".//adsHeader/polarisation") for t in tags] == ["VV", "VH"]
            lat0, lon0 = g0.safe_geo(CORNER_ROWS, CORNER_COLS)
            lat1, lon1 = g1.safe_geo(CORNER_ROWS, CORNER_COLS)
            groups = {
                "safe_latitude_deg_at_corners_and_center": (lat0, lat1),
                "safe_longitude_deg_at_corners_and_center": (lon0, lon1),
                "declared_valid_start_range_cells": (g0.first_valid, g1.first_valid),
                "declared_valid_end_range_cells": (g0.last_valid, g1.last_valid),
                "pulse_map_samples_for_all_focused_rows": (g0.pulse(PULSE_ROWS), g1.pulse(PULSE_ROWS)),
                "nominal_aperture_pulses": (g0.aperture, g1.aperture),
                "cropped_start_pulses": (g0.cropped_start, g1.cropped_start),
                "azimuth_interval_s": (g0.line_interval, g1.line_interval),
                "slant_range_origin_s": tuple(float(t.findtext(".//imageInformation/slantRangeTime")) for t in tags),
            }
            groups.update(zip(("prf_hz", "range_spacing_m", "wavelength_m",
                               "fm_rate_hz_per_s_for_all_range_bins", "raw_start_s"),
                              zip(p[1:], q[1:], strict=True), strict=True))
            for field, (one, two) in groups.items():
                error = float(np.max(np.abs(np.asarray(one) - np.asarray(two))))
                maximum[field] = max(maximum[field], error)
                changed[field] += int(error != 0)
        result[day] = dict(charts=len(keys), swaths=len(beams),
                           maximum_absolute_difference=dict(maximum),
                           charts_with_nonzero_difference=dict(changed))
    return dict(raw_samples_read=False, labels_read=False,
                geolocation_probes_per_chart=len(CORNER_ROWS), dates=result)


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("project", type=Path)
    options.add_argument("data", type=Path)
    options.add_argument("--output", type=Path, default=HERE / "geometry_qa.json")
    args = options.parse_args()
    result = audit(args.project, args.data)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print({day: {key: value for key, value in row["maximum_absolute_difference"].items() if value}
           for day, row in result["dates"].items()}, flush=True)

