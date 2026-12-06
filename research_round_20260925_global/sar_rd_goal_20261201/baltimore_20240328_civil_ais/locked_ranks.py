"""Replay the previously fixed public Baltimore rankings entirely in memory."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from hashlib import sha256
from io import BytesIO
import runpy
import sys
from zipfile import ZipFile
import zlib

import numpy as np
from pyproj import Transformer
import scipy
from scipy import ndimage
import shapely

from water_grid import HERE, mapped_water, shift, transform
from sample import calculate, metadata, pvp_array, read_window

PUBLIC = HERE.parent
PAST = PUBLIC / "baltimore_two_look_static"
LOCKER = runpy.run_path(str(PAST / "lock_views.py"))
OPTICAL = runpy.run_path(str(PAST / "optical_score.py"))
TRANSFER = runpy.run_path(str(PUBLIC / "phase_history_rd" / "plane.py"))["transfer"]


def box_sum(a, n):
    p = n // 2
    integral = np.pad(a, ((p+1, p), (p+1, p))).cumsum(0).cumsum(1)
    return integral[n:, n:] + integral[:-n, :-n] - integral[n:, :-n] - integral[:-n, n:]


def ring_sum(a):
    return box_sum(a, 13) - box_sum(a, 5)


def score_grid(a, valid, core, count):
    result = np.full(a.shape, -np.inf)
    vals = 10 * np.log10(a[valid])
    if np.ptp(vals) == 0:
        return result
    p = np.zeros(a.shape)
    p[valid] = vals - np.median(vals)
    n = np.maximum(count, 1)
    mean = ring_sum(p) / n
    variance = np.maximum(ring_sum(p*p) / n - mean*mean, 0)
    usable = core & (variance > 1e-12)
    result[usable] = (p[usable] - mean[usable]) / np.sqrt(variance[usable])
    return result


def replay(spec, radar, outline):
    with ThreadPoolExecutor(3) as pool:
        water_job = pool.submit(mapped_water, radar["water_mask_sources"])
        data = list(pool.map(lambda s: LOCKER["capture"](s, transform["MemoryPhaseFile"], metadata,
                                                        pvp_array, read_window, calculate), spec["sensors"]))
        water, sources = water_job.result()
    assert sources == radar["water_mask_sources"]
    xyz, _, plane = transform["geometry"](data[0][0])
    loc = np.moveaxis(xyz, -1, 0)
    lon, lat, _ = Transformer.from_crs(4978, 4326, always_xy=True).transform(*loc)
    wet_lon, wet_lat, _ = Transformer.from_crs(4978, 4269, always_xy=True).transform(*loc)
    active = plane & shapely.intersects_xy(outline, lon, lat) & shapely.intersects_xy(water, wet_lon, wet_lat)
    verified = active.copy()
    arrays = {}
    for tag, (_, sign, pvp, rd, info), old in zip(("07", "08"), data, radar["sensors"], strict=True):
        for key in ("etag", "whole_bytes", "first_window_vector", "first_central_last_utc", "received_bytes"):
            assert info[key] == old[key]
        sampled = TRANSFER(xyz[active], pvp, rd, sign)
        layer = np.full(plane.shape, np.nan)
        layer[active] = np.where(sampled["valid"], sampled["rd"], np.nan)
        arrays["rd" + tag] = layer
        verified &= np.isfinite(layer) & (layer > 0.)
    assert int(active.sum()) == radar["nominal_water_cells"]
    assert int(verified.sum()) == radar["common_signal_water_cells"]
    ring = ring_sum(verified.astype(np.int32))
    score_ready = verified & (ring >= 36)
    core = verified & shift(verified, 0) & shift(verified, 1) & score_ready & ndimage.binary_erosion(verified)
    sane = {k: score_grid(layer, verified, score_ready, ring) for k, layer in arrays.items()}
    for axis in (0, 1):
        core &= np.isfinite(np.roll(sane["rd08"], 4, axis=axis))
    core &= np.logical_and.reduce([np.isfinite(a) for a in sane.values()])
    assert int(core.sum()) == radar["jointly_comparable_cells"]
    sane.update(two_rd=np.minimum(sane["rd07"], sane["rd08"]),
                two_rd_dx=np.minimum(sane["rd07"], np.roll(sane["rd08"], 4, axis=1)),
                two_rd_dy=np.minimum(sane["rd07"], np.roll(sane["rd08"], 4, axis=0)))
    x,y,_ = Transformer.from_crs(4978, spec["crs"], always_xy=True).transform(*loc)
    coords = np.stack((x,y), axis=-1)
    final = {key: transform["alerts"](np.where(core, sane[key], -np.inf), core, coords)
             for key in LOCKER["ARMS"]}
    archive = BytesIO()
    np.savez_compressed(archive, core=coords[core], **final)
    counts = {key: dict(candidates=len(a), above4=int((a[:, 0] >= 4).sum())) for key, a in final.items()}
    assert counts == radar["different_view_checks"]
    digest = sha256(archive.getbuffer()).hexdigest()
    receipt = {"reconstructed_archive_sha256": digest, "expected_prior_sha256": radar["ranks_sha256"],
               "interval_bytes_with_metadata": [result[-1]["received_bytes"] for result in data],
               "arms": counts, "raw_candidates_persisted": False}
    if digest != radar["ranks_sha256"]:
        receipt["status"] = "ranking_fingerprint_mismatch"
        receipt["serialization_diagnostic"] = alternate_zip_levels(archive, radar["ranks_sha256"])
        return None, receipt
    receipt["status"] = "verified_original_rank_fingerprint"
    return final, receipt


def alternate_zip_levels(archive, expected):
    with ZipFile(archive) as reader:
        payloads = [(entry, reader.read(entry)) for entry in reader.infolist()]
    hashes = {}
    for level in range(10):
        candidate = BytesIO()
        with ZipFile(candidate, "w") as writer:
            for original, data in payloads:
                entry = copy(original)
                entry._compresslevel = level
                with writer.open(entry, "w", force_zip64=True) as output:
                    output.write(data)
        hashes[str(level)] = sha256(candidate.getbuffer()).hexdigest()
    return {"expected_hash_among_levels_0_9": expected in hashes.values(),
            "archive_representation_by_level_sha256": hashes,
            "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "zlib": zlib.ZLIB_RUNTIME_VERSION}


def score(ranks, classifications, crs):
    projector = Transformer.from_crs(4326, crs, always_xy=True)
    answer = {}
    for role, references in classifications.items():
        answer[role] = {"references": len(references), "arms": {}}
        for name, alarms in ranks.items():
            sizes = {"top5": min(5,len(alarms)), "top20": min(20,len(alarms)), "z4": int((alarms[:,0]>=4.).sum())}
            bins = {}
            for label, k in sizes.items():
                selected = alarms[:k, 1:]
                distance = np.asarray([np.min(np.linalg.norm(
                    np.asarray([projector.transform(point.x, point.y) for point in alternative])[:, None, :]
                    - selected[None, :, :], axis=2), axis=0) for alternative in references.values()]).reshape((len(references), k))
                bins[label] = {"alarms": k, "matched": {str(int(radius)): len(OPTICAL["ordered_match"](
                    distance, np.ones(k, dtype=bool), radius)) for radius in (50.,120.)}}
            answer[role]["arms"][name] = bins
    return answer
