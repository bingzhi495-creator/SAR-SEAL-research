"""Select 311802 main-lobe pulse windows without reading science samples."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BEAM_FOLDER = PUBLIC / "horten_311802_beam_support_audit"
RANGE_PATH = PUBLIC / "horten_311802_range_clock_audit" / "results.json"
REFERENCE_PATH = PUBLIC / "horten_moss_iw311802_position_interface" / "position_interface.py"
PULSES = 32


@dataclass(frozen=True)
class MainBeamWindow:
    """A geometric plan with zero-based, inclusive indices within the actual echo group."""

    start_pri: int
    stop_pri: int
    support_first_pri: int
    support_last_pri: int
    nominal_receive_utc: tuple


def choose_center_window(pulse_ids, supported, width=PULSES):
    """Select the longest contiguous true segment and its earlier centred window."""
    ids = np.asarray(pulse_ids)
    mask = np.asarray(supported)
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or mask.shape != ids.shape or mask.dtype != np.bool_
            or width <= 0 or np.any(np.diff(ids) <= 0)):
        raise ValueError("Expected increasing integer pulse IDs and aligned Boolean support.")
    valid = ids[mask]
    parts = np.split(valid, np.flatnonzero(np.diff(valid) != 1) + 1)
    longest = max(parts, key=len)
    if len(longest) < width:
        return None
    first = int(longest[0])
    last = int(longest[-1])
    start = first + (len(longest) - width) // 2
    return start, start + width - 1, first, last


def applied_counts(windows):
    """Record how many planned pulse indices are shared without retaining their assignments."""
    if not windows:
        return {"visits": 0, "exact_unique_pri": 0, "maximum_window_sharing": 0}
    idx = np.concatenate([np.arange(lo, hi + 1) for lo, hi in windows])
    _, repeat = np.unique(idx, return_counts=True)
    return {"visits": len(idx), "exact_unique_pri": len(repeat),
            "maximum_window_sharing": int(np.max(repeat))}


def apply_to_main_beam(consumer):
    """Invoke consumer(window, position_at) in memory once per selected reference.

    The official position callback is valid only for this invocation. Complete
    geometry-only preparation in the consumer and fetch science only after this
    function returns. No per-reference selections are returned or written.
    """
    beam = runpy.run_path(str(BEAM_FOLDER / "study.py"))
    references = runpy.run_path(str(REFERENCE_PATH))
    parent_blob = (BEAM_FOLDER / "results.json").read_bytes()
    parent = json.loads(parent_blob)
    normal = json.loads(RANGE_PATH.read_bytes())
    scale = normal["calculation"]["matched_iw1"]
    timing = normal["raw"]["runs"]["matched_iw1"]["fields"]
    packets = parent["packet_clock"]
    production = parent["production_beam"]
    start, stop = [datetime.fromisoformat(packets[k]) for k in ("first", "last")]
    origin = start.replace(minute=0, second=0, microsecond=0)
    sec = lambda clock: (clock - origin).total_seconds()
    targets = parent["geometry"]["all_axes_nominal_sweep"]["3"]
    assert parent["geometry"]["plausible_heights_wgs84_m"] == list(beam["WATER_HEIGHTS"])
    pri = scale["pri_s"]
    full = production["emitted_count"]
    sweep_mid = (sec(start) + sec(stop)) / 2
    delays = timing["rank"] * pri + scale["swst_s"]
    if full != 1409 or abs((stop - start).total_seconds() - (full - 1) * pri) > 20e-6:
        raise ValueError("Recorded boundaries do not support the production 1,409 PRI plan.")
    pulse_ids = np.arange(full)
    nominal = sec(start) + pulse_ids * pri
    allowed = (nominal >= sec(references["START"])) & (nominal <= sec(references["END"]))
    pulse_ids = pulse_ids[allowed]
    nominal = nominal[allowed]
    times = tuple(origin + timedelta(seconds=float(clock)) for clock in nominal)
    if len(times) != parent["geometry"]["extrapolated_nominal_grid_pulses"]:
        raise ValueError("Main-beam geometry schedule differs from the audited sweep.")

    geo = beam["annotation"]()
    if geo["burst"]["sensing_first"] != start or abs(production["rate"] - geo["slope"]) > 1e-8:
        raise ValueError("Independent SLC sensing or scan rate changed.")
    if geo["dc"].tolist() != parent["geometry"]["burst_geometry_dc_coefficients_hz"]:
        raise ValueError("The official Doppler geometry differs from the audited source.")
    orbit, _, orbit_proof = beam["absolute_orbit"](geo, origin)
    if orbit_proof["sha256"] != parent["geometry"]["orbit"]["sha256"]:
        raise ValueError("The public orbit checksum differs from the audited source.")
    look_and_yaw = beam["make_look_and_yaw"](orbit, delays, geo)
    steering = production["rate"] * (nominal - sweep_mid)
    visit = []
    support_sizes = []
    commitments = []

    def receive(position_at):
        xy = np.asarray([position_at(when) for when in times])
        good = beam["common_axis_support"](look_and_yaw, xy, nominal, steering, production["ranges"]["3"])
        choice = choose_center_window(pulse_ids, good)
        if choice is None:
            return
        a, b, low, high = choice
        support_sizes.append(high - low + 1)
        visit.append((a, b))
        commitments.append(choice)
        offset = int(np.searchsorted(pulse_ids, a))
        consumer(MainBeamWindow(a, b, low, high, times[offset:offset + PULSES]), position_at)

    scope = references["apply_to_311802"](receive)
    if scope["unique_references"] != 3:
        raise ValueError("Independent reference count differs from the approved three tracks.")
    size_statistics = ([min(support_sizes), float(np.median(support_sizes)), max(support_sizes)]
                       if support_sizes else [])
    expected_support_reproduced = len(visit) == targets["with_support"] and size_statistics == targets["nominal_pulses"]
    selection = json.dumps(sorted(commitments), separators=(",", ":")).encode("ascii")
    return dict(selected_references=len(visit), independent_references=scope["unique_references"],
                missing_references=scope["unique_references"] - len(visit), common_support_pulses=size_statistics,
                parent_support_reproduced=expected_support_reproduced,
                full_echo_pulses=full, pulse_window_size=PULSES, first_echo_utc=start.isoformat(),
                last_echo_utc=stop.isoformat(), pri_seconds=pri,
                physical_plan_sha256=sha256(selection).hexdigest(),
                parent_beam_sha256=sha256(parent_blob).hexdigest(),
                planned_window_overlap=applied_counts(visit),
                header_science_bytes=0, orbit_receipt=orbit_proof, annotation_receipt=geo["proof"],
                public_reference_receipt=scope)
