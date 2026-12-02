"""Read the fixed Savannah scene-centre case without opening an alert table."""

from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from scipy.ndimage import convolve

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DATA = PUBLIC.parent
SCENE = "scene_centre"
STUDY = "savannah_time_alignment"
REFERENCE = "savannah_reference_complete"
WINDOW = DATA / STUDY / SCENE
FROM = Transformer.from_crs(32617, 4326, always_xy=True)
TO = Transformer.from_crs(4326, 32617, always_xy=True)
RULES = ("bracket60", "bracket120", "direct_whole_aperture")
CLOCKS = (
    "2025-01-12T03:08:33.136751+00:00",
    "2025-01-12T03:08:33.141090+00:00",
    "2025-01-12T03:08:33.145428+00:00",
)

sys.path.insert(0, str(PUBLIC / "phase_history_rd"))
import sample


def read(path):
    return json.loads(path.read_bytes())


class LocalMetadata:
    """Read only verified small CPHD metadata ranges already on disk."""

    def __init__(self, url):
        folder = DATA / STUDY / "archive_ranges"
        head = read(folder / "0_8191.bin.receipt")
        assert head["url"] == url and head["range"] == [0, 8191]
        assert head["status"] == 206 and head["etag"]
        self.url = url
        self.size = head["total"]
        self.etag = head["etag"]
        self.files = []
        for path in sorted(folder.glob("*.bin")):
            start, end = map(int, path.stem.split("_"))
            # Signal ranges in this study were stored as 2 MiB blocks or tails.
            # Header, XML and 512-row PVP tables are all smaller than 256 KiB.
            if 0 < end - start + 1 < 256 * 1024:
                self.files.append((start, end, path))

    def part(self, offset, length):
        assert 0 < length < 256 * 1024
        for begin, end, path in self.files:
            if begin <= offset and offset + length - 1 <= end:
                receipt = read(path.with_suffix(".bin.receipt"))
                assert receipt["url"] == self.url and receipt["range"] == [begin, end]
                assert receipt["status"] == 206
                assert (receipt["total"], receipt["etag"]) == (self.size, self.etag)
                body = path.read_bytes()
                assert len(body) == end - begin + 1
                assert sha256(body).hexdigest() == receipt["sha256"]
                return body[offset - begin:offset - begin + length]
        raise ValueError(f"Missing ordinary CPHD metadata range at {offset}, length {length}")


def phase_parameters():
    radar = read(PUBLIC / "independent_us_port_reference" / "radar_supplement.json")
    timing = read(PUBLIC / STUDY / "timing.json")["windows"][SCENE]
    assert timing["actual_pulses"] == 64 and timing["first_vector"] == 29934
    assert tuple(timing["first_mid_last_utc"]) == CLOCKS
    source = LocalMetadata(radar["CPHD"])
    meta = sample.metadata(source)
    channel, parameters = sample.pvp_array(source, meta, timing["first_vector"], 64)
    shape = [int(channel.findtext(key)) for key in ("NumVectors", "NumSamples")]
    assert radar["equal_core_name_and_start"] and radar["native_shape"] == shape
    assert meta[4] == radar["native_format"] == "CF8"
    assert meta[1].findtext("Global/Timeline/CollectionStart") == radar["start_utc"]
    times = parameters["TxTime"]
    assert all(np.isfinite(values).all() for values in parameters.values())
    assert np.all(np.diff(times) > 0)
    assert np.all(parameters["FX2"] > parameters["FX1"])
    assert np.all(parameters["SCSS"] > 0)
    assert "SIGNAL" not in parameters or np.all(parameters["SIGNAL"] == 1)
    epoch = datetime.fromisoformat(radar["start_utc"].replace("Z", "+00:00"))
    moments = (times[0], (times[0] + times[-1]) / 2, times[-1])
    observed = tuple((epoch + timedelta(seconds=float(t))).isoformat() for t in moments)
    assert observed == CLOCKS
    return parameters


def inputs():
    """Return the scene-centre plane, projected coordinates and its real short-window PVP."""
    receipt = read(WINDOW / "candidate_lock.json")
    published = read(PUBLIC / STUDY / "lock.json")
    expected = published["windows"][SCENE]
    assert published["all_four_search_masks_equal"] and published["same_domain_as_original"]
    assert receipt["coordinate_projection"] == "EPSG:32617" and receipt["frozen_no_labels"]
    assert (receipt["positions_sha256"], receipt["alarms"]) == (expected["positions_sha256"], expected["alarms"])
    with np.load(WINDOW / "plane.npz", allow_pickle=False) as planes:
        xecf, step = planes["xyz"], float(planes["spacing"])
        power, focus, active = planes["rd"], planes["focused"], planes["active"]
    with np.load(WINDOW / "water_domain.npz", allow_pickle=False) as domain:
        x, y, wet, core = (domain[k] for k in ("center_x", "center_y", "water", "scoreable"))
    assert step == 24. and xecf.shape == (208, 208, 3)
    assert all(a.shape == xecf.shape[:2] for a in (x, y, wet, core, power, focus, active))
    assert np.all(~wet | active)
    assert all(np.isfinite(a[wet]).all() and np.all(a[wet] > 0) for a in (power, focus))
    assert int(core.sum()) == receipt["n_water_centres_with_36_background"] == published["common_scoreable"] == 6147
    frame = np.ones((13, 13), dtype="i2")
    frame[4:9, 4:9] = 0
    np.testing.assert_array_equal(core, wet & (convolve(wet.astype("i2"), frame, mode="constant") >= 36))
    east, north, _ = Transformer.from_crs(4978, 32617, always_xy=True).transform(*np.moveaxis(xecf, -1, 0))
    np.testing.assert_allclose(np.stack((x, y)), np.stack((east, north)), rtol=0., atol=1e-6)
    return (x, y, wet, core, power, receipt), focus, phase_parameters(), FROM, TO


def refs():
    """Read the official complete-day anonymous search references after the new lock."""
    counted = read(PUBLIC / REFERENCE / "counts.json")
    measured = counted["water_measurement"]
    assert counted["complete_day"]["frame_eof"] and measured["searchable_cells"] == 6147
    expected = counted["windows"][SCENE]["reference_by_rule"]
    result = {}
    with np.load(DATA / REFERENCE / "anonymous_complete_searchable.npz", allow_pickle=False) as source:
        for rule in RULES:
            rows = source[f"{SCENE}__{rule}"]
            group = expected[rule]
            assert group["searchable"]["complete"] == group["searchable_and_charted"]["complete"]
            assert rows.shape == (group["searchable"]["complete"], 2) and np.isfinite(rows).all()
            result[rule] = rows
    chart = read(PUBLIC / "savannah_repeat_search" / "results.json")["where"]
    clipped = chart["included_searched_area_inside_chart_and_common_geodesic_km2"]
    assert 0. < clipped <= measured["geodesic_search_km2"]
    return result, float(clipped)

