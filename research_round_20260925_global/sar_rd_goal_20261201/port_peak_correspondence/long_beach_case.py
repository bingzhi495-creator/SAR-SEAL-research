"""Reuse verified Long Beach grids and official reference geometry."""
from datetime import datetime
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import shapely
from shapely.geometry import Point

PUBLIC = Path(__file__).resolve().parent.parent
BASE = PUBLIC.parent
ORIGINAL = PUBLIC / "long_beach_clock_check"
REPLAY = BASE / "port_peak_clock_replay"
VIEWS = ("provider", "first_report", "second_report")


def read(path):
    return json.loads(path.read_bytes())


def maps(score_grid, ring_sum):
    receipt = read(ORIGINAL / "lock.json")
    assert receipt["search_masks_identical"]
    with np.load(REPLAY / VIEWS[0] / "water_domain.npz", allow_pickle=False) as domain:
        common, wet = domain["scoreable"], domain["water"]
        axes = domain["center_x"], domain["center_y"]
    rms = ring_sum(wet.astype("i4"))
    values, counts = [], []
    for name in VIEWS:
        with np.load(REPLAY / name / "water_domain.npz", allow_pickle=False) as domain:
            np.testing.assert_array_equal(common, domain["scoreable"])
        with np.load(REPLAY / name / "plane_cache.npz", allow_pickle=False) as view:
            values.append(score_grid(view["rd"], wet, common, rms))
        model = read(ORIGINAL / f"blind_{name}.json")
        assert model == read(REPLAY / "local_receipts" / f"blind_{name}.json")
        assert model["positions_sha256"] == receipt["blind_hashes"][name]
        counts.append(model["alarms"]["rd"]["after_fixed_120m_deduplication"])
    return values, common, axes, VIEWS, counts


def references():
    sys.path.insert(0, str(ORIGINAL))
    import score as prior

    with patch.object(prior, "DATA", REPLAY):
        common, searched, wet, _, area = prior.locked()
    timing = read(ORIGINAL / "timing.json")["windows"]["provider"]["first_mid_last_utc"]
    times = tuple(datetime.fromisoformat(s).timestamp() for s in timing)
    rows, received = prior.scan_for_score(None, common, times[1], prior.association.source.category)
    previous = read(ORIGINAL / "results.json")
    assert received == previous["verified_official_day_replay"]
    tracks, _ = prior.prepare(rows)
    radar = read(ORIGINAL / "source.json")
    epoch = datetime.fromisoformat(radar["start_utc"].replace("Z", "+00:00")).timestamp()
    start, end = (epoch + offset for offset in radar["tx_first_last_s"])
    groups = prior.groups(tracks, times)
    direct = prior.groups(tracks, (start, times[1], end))["direct_short"]
    only = {label: groups[label] for label in ("bracket60", "bracket120")}
    only["direct_whole_aperture"] = direct
    admitted = {}
    for label, points in only.items():
        ll = np.asarray([p for p in points if common.covers(Point(p))]).reshape(-1, 2)
        values = prior.association.project(ll, 4326, 32611) if len(ll) else ll
        keep = shapely.intersects_xy(wet, *values.T) & shapely.intersects_xy(searched, *values.T)
        admitted[label] = ll[keep]
        if label.startswith("bracket"):
            assert int(keep.sum()) == previous["window_specific_all_selected_civil"]["provider"][label]["searched"]
    return 32611, admitted, area["searched_km2"]
