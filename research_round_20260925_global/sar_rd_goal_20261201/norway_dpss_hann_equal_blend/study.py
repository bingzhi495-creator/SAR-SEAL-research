"""Validate a single equal-power Hann and DPSS blend on frozen TOPS support."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("norway_guided", PUBLIC / "norway_dpss_guided_window/study.py")
guided = module_from_spec(spec)
spec.loader.exec_module(guided)
primary, read = guided.primary, guided.read
ARMS = ("hann", "equal_blend")


def evaluate(g, register, peaks, tapers, models, old_gate):
    from maps import original
    from projector import geometry, sample_rows
    from scan_maps import cnn, ring_sum, score_grid
    from spectra import LOCAL, measured_range_compression, old
    from gate import guide, KEEP

    cache = old.CACHE / str(g)
    clock = read(LOCAL / f"clock_{g}.json")
    time, pri = np.asarray(clock["centres_s"]), clock["pri_s"]
    np.testing.assert_array_equal(time, read(cache / "clock.json")["centres_s"][2:-2])
    short = np.load(cache / "power.npy", mmap_mode="r", allow_pickle=False)
    centers, empirical = guide(short[2:-2], time, 1 / pri)
    old_stats = old_gate["rates"][str(g)]["empirical"]
    np.testing.assert_allclose([item["slope_hz_s"] for item in empirical],
                               [item["slope_hz_s"] for item in old_stats], rtol=0, atol=1e-9)
    np.testing.assert_allclose([item["midpoint_alias_hz"] for item in empirical],
                               [item["midpoint_alias_hz"] for item in old_stats], rtol=0, atol=1e-9)
    rc, packet = measured_range_compression(g)
    starts = np.arange(0, len(rc) - 127, 16)
    assert len(starts) == len(time) == 81
    _, orbit = original.orbit()
    parts = primary.ground_parts(g, old, original, packet, time, orbit, geometry, register)
    parts = {name: part for name, part in parts.items() if part["core"].any()}
    default = np.load(LOCAL / f"p128_{g}.npy", mmap_mode="r", allow_pickle=False)
    for name, part in parts.items():
        f, r = part["freq"], part["rangecol"]
        half = (r.mean(axis=1) < default.shape[2] / 2).astype(int)
        order = np.argsort(abs(f - centers[half]), axis=1, kind="stable")[:, :KEEP]
        part["ranks"] = np.full(f.shape, -1, dtype=np.int8)
        np.put_along_axis(part["ranks"], order, np.arange(KEEP, dtype=np.int8)[None, :], axis=1)
        part["projected"] = np.full((len(ARMS), len(f), KEEP), np.nan)
        part["confirmed_order_sha256"] = primary.digest(order.astype("<i2").tobytes())
    using_frames = set()
    wins = np.hanning(128).astype(np.float32), *tapers
    for j, start in enumerate(starts):
        selections = {name: np.flatnonzero(part["ranks"][:, j] >= 0) for name, part in parts.items()}
        if not any(len(ids) for ids in selections.values()):
            continue
        using_frames.add(j)
        h, a, b = [primary.spectrum(rc, start, taper) for taper in wins]
        if not np.array_equal(h, default[j]):
            raise ValueError("An original selected Hann periodogram changed.")
        blended = .5 * (h + (a + b) / 2)
        for name, part in parts.items():
            selected = selections[name]
            ranks = part["ranks"][selected, j]
            f, r = part["freq"][selected, j:j+1], part["rangecol"][selected, j:j+1]
            valid = (r >= 0) & (r < rc.shape[1] - 1)
            for i, power in enumerate((h, blended)):
                part["projected"][i, selected, ranks] = sample_rows(power[None], f, r, valid, pri)
    for name, part in parts.items():
        assert np.isfinite(part["projected"]).all()
        fields = part["projected"].mean(axis=2).reshape(len(ARMS), *part["four_subpoints"]).mean(axis=1)
        mask, core = part["valid"], part["core"]
        gxy = np.full(mask.shape + (2,), np.nan)
        gxy[mask] = part["xy"]
        rings = ring_sum(mask.astype("i4"))
        for arm, field in zip(ARMS, fields, strict=True):
            image = np.full(mask.shape, np.nan)
            image[mask] = field
            for method, score in (("classical", score_grid(image, mask, core, rings)),
                                  ("sea_background", cnn(image, core, models))):
                key = f"{method}_{arm}"
                keep = core & (score == ndimage.maximum_filter(score, size=3, mode="constant", cval=-np.inf))
                if method == "classical":
                    keep &= score > 0
                peaks[key].extend((key, float(score[r, c]), g, part["index"], int(r), int(c), *gxy[r, c])
                                  for r, c in zip(*np.nonzero(keep), strict=True))
    print(f"Group {g}: fixed guide projected, {len(using_frames)} distinct 128-pulse windows.", flush=True)
    receipt = dict(geometry_parts={name: dict(order_sha256=part["confirmed_order_sha256"],
                                           cells=int(part["core"].sum())) for name, part in parts.items()},
                hann64_guides_sha256=primary.digest(centers.astype("<f8").tobytes()),
                actual_hann128_exact_spectra=len(using_frames), windows_per_projected_subpoint=KEEP)
    same = read(PUBLIC / "norway_dpss_guided_window/lock.json")["groups"][str(g)]
    if receipt != same:
        raise ValueError("The predeclared Hann 64 guide or the original sixteen-window support changed.")
    return receipt


if __name__ == "__main__":
    with patch.multiple(guided, HERE=HERE, ARMS=ARMS, evaluate=evaluate):
        guided.main()

