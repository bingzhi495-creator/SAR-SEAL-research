"""Read-only ordinary single-object SAR/native-RD pairs and fixed grounding controls."""

import os
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

TRAIN = ("20200407", "20200421", "20200511", "20200514", "20200630")
CALIBRATION = ("20200706", "20200719")
DEVELOPMENT = ("20200724", "20200824", "20200910")
SPLITS = {"train": TRAIN, "calibration": CALIBRATION, "development": DEVELOPMENT}
EXPECTED = {"train": (298, 232), "calibration": (79, 72), "development": (154, 102)}
GEOGRAPHIC_SEPARATION_KM = 2.1
HEIGHT, WIDTH = 64, 64
SOURCE_REDUCTION = 8


def match_control(day, swath, role, xyz):
    """Find a bijective wrong partner within date, sub-swath, and role."""
    indices = np.full(len(day), -1, dtype=int)
    rng = np.random.default_rng(20261203)
    for key in sorted(set(zip(day, swath, role))):
        keep = np.flatnonzero((day == key[0]) & (swath == key[1]) & (role == key[2]))
        dist = cdist(xyz[keep], xyz[keep])
        possible = dist >= GEOGRAPHIC_SEPARATION_KM
        row, col = linear_sum_assignment(rng.random(possible.shape) + (len(keep)+1) * ~possible)
        if possible[row, col].all():
            indices[keep[row]] = keep[col]
    ok = indices >= 0
    chosen = indices[ok]
    assert np.array_equal(np.sort(chosen), np.flatnonzero(ok))
    assert np.all(chosen != np.flatnonzero(ok))
    assert all(np.array_equal(x[ok], x[chosen]) for x in (day, swath, role))
    assert np.all(np.linalg.norm(xyz[ok] - xyz[chosen], axis=1) >= GEOGRAPHIC_SEPARATION_KM)
    return indices


def xyz_km(lat, lon):
    p, t = np.deg2rad(lat), np.deg2rad(lon)
    return 6371.0088 * np.column_stack((np.cos(p)*np.cos(t), np.cos(p)*np.sin(t), np.sin(p)))


def read_data(data, project=None, with_masks=False):
    """Return ordered train/calibration/development groups of float32 64×64 pairs.

    Calibration and development only supply readouts and evaluations. `wrong` is
    local to each split. A value of -1 excludes that row from paired-loss arms.
    Label, acquisition, key, and position metadata never enter model inputs.
    """
    data = Path(data)
    rfile = data / "native_rd_crop_classification" / "derived" / "cohort.npz"
    sfile = data / "native_rd_bag_sar_transfer" / "derived" / "source.npz"
    with np.load(rfile, allow_pickle=False) as a, np.load(sfile, allow_pickle=False) as b:
        key, day, swath, role, lat, lon = (a[k] for k in ("key", "day", "swath", "y", "lat", "lon"))
        assert all(np.array_equal(v, b[k]) for k, v in (("key", key), ("day", day)))
        hidden = np.isin(day, DEVELOPMENT)
        assert np.array_equal(b["y"][~hidden], role[~hidden])
        assert np.array_equal(b["swath"][~hidden], swath[~hidden])
        assert np.all(b["y"][hidden] == -1) and np.all(b["swath"][hidden] == "")
        rd, sar = a["x"], b["x"]
    assert len(set(key)) == len(key) == 531 and set(day) == set(TRAIN + CALIBRATION + DEVELOPMENT)
    assert set(swath) <= {"1", "2", "3"} and set(role) == {0, 1}
    for x in (rd, sar):
        assert x.dtype == np.float32 and x.shape == (len(key), HEIGHT, WIDTH)
        assert np.isfinite(x).all() and np.all(np.max(abs(x), axis=(1, 2)) > 0)
    world = xyz_km(lat, lon)
    pretest = np.isin(day, TRAIN + CALIBRATION)
    geographic = cdist(world, world[pretest]).min(axis=1) >= GEOGRAPHIC_SEPARATION_KM
    groups = {}
    for name, dates in SPLITS.items():
        sel = np.isin(day, dates)
        assert (int(sel.sum()), int(role[sel].sum())) == EXPECTED[name]
        index = match_control(day[sel], swath[sel], role[sel], world[sel])
        item = dict(sar=sar[sel], rd=rd[sel], y=role[sel], day=day[sel], swath=swath[sel],
                    key=key[sel], index=np.flatnonzero(sel), wrong=index, wrong_valid=index >= 0,
                    geographic_external=geographic[sel])
        if with_masks:
            item = attach_masks(item, project)
        groups[name] = item
    assert groups["train"]["wrong_valid"].sum() == 293
    assert groups["development"]["wrong_valid"].sum() == 154
    return groups


def _field(node, name, tags):
    entry = node.find(name)
    if entry is None:
        return None
    try:
        values = np.array([float(entry.findtext(tag)) for tag in tags])
    except (TypeError, ValueError):
        return None
    return values if np.isfinite(values).all() else None


def _interval(lo, hi):
    if hi < lo or hi < 0 or lo > SOURCE_REDUCTION * WIDTH:
        return None
    # Conservatively cover all 8x8 pooled cells that can touch the box endpoints.
    start = np.clip(int(np.floor((lo - 1.) / SOURCE_REDUCTION)), 0, WIDTH)
    ending = np.clip(int(np.floor(hi / SOURCE_REDUCTION)) + 1, 0, WIDTH)
    return (int(start), int(ending)) if ending > start else None


def _other_range(span):
    a, b = span
    width = b - a
    domain_edges = ((0, width), (WIDTH-width, WIDTH))
    legal = [x for x in domain_edges if x[1] <= a or x[0] >= b]
    return max(legal, key=lambda x: abs(sum(x)-a-b), default=None)


def _target_boxes(project, key, day, swath):
    labels = project / "intake_local" / "full_labels" / "train"
    root = ElementTree.parse(labels / f"DB_OPENSAR_VD_{key}.xml").getroot()
    assert root.findtext("SARData/SARProduct").split("_")[5][:8] == day
    assert root.findtext("SARData/SLCSwath") == swath
    target, = root.findall(".//List_of_ships/Ship")
    focus = _field(target, "BoundingBox", ("Top", "Left", "Bottom", "Right"))
    point = _field(target, "Centroid_Position", ("Scene_Line", "Scene_Sample"))
    if focus is None or point is None:
        return None
    top, left, bottom, right = focus
    line, sample = point
    if not (top - 1 <= line <= bottom + 1 and left - 1 <= sample <= right + 1):
        return None
    row = _interval(min(top, line), max(bottom, line))
    col = _interval(min(left, sample), max(right, sample))
    local_rd = _field(target, "BoundingBox_RC_Local", ("Left", "Right"))
    native = None if local_rd is None else _interval(*local_rd)
    source = "author_rc_local" if native is not None else "nominal_focused_range"
    if native is None:
        native = col
    if row is None or col is None or native is None:
        return None
    far_s, far_r = _other_range(col), _other_range(native)
    if far_s is None or far_r is None:
        return None
    return row, col, native, far_s, far_r, source


def attach_masks(group, project=None):
    """Make paired equal-area evaluation masks from a source object box.

    RD uses an author-designated RC range interval when available, otherwise the
    focused box's nominal range columns. All Doppler rows of that interval are
    masked. No object-specific Doppler coordinate is treated as ground truth.
    """
    if project is None:
        project = os.environ.get("SAR_RD_RESEARCH_ROOT")
    if project is None:
        raise ValueError("Pass the ordinary research root to obtain evaluation masks.")
    project = Path(project)
    output = dict(group)
    names = ("sar_target_mask", "sar_fake_mask", "rd_target_mask", "rd_fake_mask")
    masks = {k: np.zeros_like(group["sar"], dtype=bool) for k in names}
    modes = np.full(len(group["key"]), "unsupported", dtype="U24")
    for i, (k, d, s) in enumerate(zip(group["key"], group["day"], group["swath"], strict=True)):
        result = _target_boxes(project, k, d, s)
        if result is None:
            continue
        row, col, native, far_s, far_r, modes[i] = result
        masks[names[0]][i, slice(*row), slice(*col)] = True
        masks[names[1]][i, slice(*row), slice(*far_s)] = True
        masks[names[2]][i, :, slice(*native)] = True
        masks[names[3]][i, :, slice(*far_r)] = True
    for target, fake in zip(names[::2], names[1::2], strict=True):
        a, b = masks[target], masks[fake]
        assert not np.any(a & b)
        assert np.array_equal(a.sum(axis=(1, 2)), b.sum(axis=(1, 2)))
    output.update(masks, mask_valid=modes != "unsupported", rd_mask_source=modes)
    return output
