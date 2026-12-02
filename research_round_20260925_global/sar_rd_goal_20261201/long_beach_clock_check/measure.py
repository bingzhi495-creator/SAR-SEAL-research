"""Lock three matched Long Beach radar windows using clocks only."""
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DATA = HERE.parents[1] / HERE.name
INTAKE = DATA / "intake"
BASE = (
    "https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/"
    "Port%20of%20Long%20Beach%2C%20California%2C%20United%20States/"
    "8bac2a71-38dd-4392-a6ff-0203bbf68e01/2025-01-28-18-43-26_UMBRA-10/"
    "2025-01-28-18-43-26_UMBRA-10"
)
SECOND = tuple(datetime(2025, 1, 28, 18, 43, sec, tzinfo=timezone.utc) for sec in (30, 31))
LABELS = ("provider", "first_report", "second_report")
COUNTIES = ("06037", "06059")
EPSG = 32611
SPACING = 24.
sys.path[:0] = [str(PUBLIC / "phase_history_rd"), str(PUBLIC / "public_phase_catalogue_followup"),
                str(PUBLIC / "public_xband_phase_history")]
import admit
import catalogue
import plane
import sample
import water


def save(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def admit_scene():
    INTAKE.mkdir(parents=True, exist_ok=True)
    catalogue.CACHE = INTAKE
    stac = json.loads(admit.get(BASE + ".stac.v2.json", INTAKE / "item.json")[0])
    radar = catalogue.pair(BASE, stac)
    radar.pop("geometry_check", None)
    assert radar["equal_core_name_and_start"] and radar["native_shape"] == [59685, 75460]
    assert radar["polarization"] == "V:V"
    save("source.json", radar)
    return radar


def clock_selection(source, meta, target, bounds):
    if target is None:
        return sample.read_window(source, meta)
    _, xml, *_ = meta
    nvec = int(xml.findtext("Data/Channel/NumVectors"))
    start, end = bounds
    estimate = round((target - start) / (end - start) * (nvec - 1))
    offset = max(0, min(nvec - 512, estimate - 256))
    _, table = sample.pvp_array(source, meta, offset, 512)
    t = table["TxTime"]
    assert (np.diff(t) > 0).all()
    gap = abs((t[63:] + t[:-63]) / 2 - target)
    loc = int(np.argmin(gap))
    assert 0 < loc < len(gap) - 1 and gap[loc] <= np.median(np.diff(t)) * .51
    first = offset + loc
    samples, pvp, index = sample.read_window(source, meta, (first + 32) / (nvec - 1))
    assert index == first and pvp["TxTime"][0] <= target <= pvp["TxTime"][-1]
    return samples, pvp, index


def read_maps(radar):
    epoch = datetime.fromisoformat(radar["start_utc"].replace("Z", "+00:00"))
    targets = (None, *((stamp - epoch).total_seconds() for stamp in SECOND))
    source = sample.PublicFile(radar["CPHD"])
    source.session.trust_env = False
    windows, timing = {}, {}
    try:
        meta = sample.metadata(source)
        xyz, active, basis = plane.coordinates(meta[1], SPACING)
        focused, gec = plane.focused_overview(radar["GEC"], xyz)
        grid = active & np.isfinite(focused) & (focused > 0)
        for name, target in zip(LABELS, targets, strict=True):
            already = source.total_read
            samples, pvp, start = clock_selection(source, meta, target, radar["tx_first_last_s"])
            t = pvp["TxTime"]
            middle = float((t[0] + t[-1]) / 2)
            spec = sample.calculate(meta[3], samples, pvp)
            response = plane.transfer(xyz[grid], pvp, spec, meta[3])
            fields = {"focused": focused}
            for arm in (k for k in water.CHANNELS if k != "focused"):
                field = np.full(grid.shape, np.nan)
                field[grid] = np.where(response["valid"], response[arm], np.nan)
                fields[arm] = field
            windows[name] = fields
            timing[name] = dict(first_vector=start, pulses=len(t),
                                first_mid_last_utc=[(epoch + timedelta(seconds=float(s))).isoformat()
                                                    for s in (t[0], middle, t[-1])],
                                requested_utc=(epoch + timedelta(seconds=target)).isoformat() if target is not None else None,
                                offset_from_requested_s=middle - target if target is not None else None,
                                cphd_bytes_read=source.total_read - already,
                                range_direct_relative_error=spec["aq"]["checked_fast_direct_rel_error"])
            print(name, timing[name]["first_mid_last_utc"], flush=True)
        save("timing.json", dict(windows=timing, overview=gec, cphd_bytes_read=source.total_read,
                                 reported_clock_resolution_observed_s=1, location_used_to_select_clock=False,
                                 formal_confirmation_scored=False))
    finally:
        source.close()
    return xyz, basis, grid, windows


def lock():
    radar = admit_scene()
    xyz, basis, active, windows = read_maps(radar)
    for fields in windows.values():
        active &= np.logical_and.reduce([np.isfinite(a) & (a > 0) for a in fields.values()])
    cache = DATA.parent / "long_beach_first_blind"
    cache.mkdir(exist_ok=True)
    receipts, previous = {}, None
    for name, fields in windows.items():
        out = DATA / name
        out.mkdir(exist_ok=True)
        p = out / "plane_cache.npz"
        np.savez_compressed(p, xyz=xyz, basis=basis, spacing=SPACING, active=active, **fields)
        receipt = HERE / f"blind_{name}.json"
        water.lock(Namespace(plane=p, out=receipt, output_dir=out, water_cache=cache,
                             counties=COUNTIES, epsg=EPSG))
        with np.load(out / "water_domain.npz", allow_pickle=False) as z:
            mask = z["scoreable"]
        if previous is not None:
            np.testing.assert_array_equal(mask, previous)
        previous = mask
        stored = json.loads(receipt.read_bytes())
        receipts[name] = stored["positions_sha256"]
        assert all(receipts.values())
        assert receipts[name] == sha256((out / "water_blind.npz").read_bytes()).hexdigest()
    save("lock.json", dict(search_masks_identical=True, geocoded_input_shared=True,
                           scoreable_cells=int(previous.sum()), blind_hashes=receipts,
                           ais_locations_read_before_lock=False, formal_confirmation_scored=False))


if __name__ == "__main__":
    lock()
