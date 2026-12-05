"""Compare three power spectra with the original fixed Norway TOPS window guide."""
import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage
from scipy.signal.windows import dpss


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("norway_all_window_dpss", PUBLIC / "norway_dpss_cross_acquisition/study.py")
primary = module_from_spec(spec)
spec.loader.exec_module(primary)
read, save, ARMS = primary.read, primary.save, primary.ARMS
FILES = ("lock.json", "results.json")
GATE = PUBLIC / "norway_beam_window_gate"


def evaluate(g, register, peaks, tapers, models, old_gate, score_fusion=None, window_aggregation=None):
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
        if window_aggregation is not None:
            part["window_order"] = order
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
        for name, part in parts.items():
            selected = selections[name]
            ranks = part["ranks"][selected, j]
            f, r = part["freq"][selected, j:j+1], part["rangecol"][selected, j:j+1]
            valid = (r >= 0) & (r < rc.shape[1] - 1)
            for i, power in enumerate((h, a, (a + b) / 2)):
                part["projected"][i, selected, ranks] = sample_rows(power[None], f, r, valid, pri)
    for name, part in parts.items():
        assert np.isfinite(part["projected"]).all()
        fields = part["projected"].mean(axis=2).reshape(3, *part["four_subpoints"]).mean(axis=1)
        mask, core = part["valid"], part["core"]
        gxy = np.full(mask.shape + (2,), np.nan)
        gxy[mask] = part["xy"]
        rings = ring_sum(mask.astype("i4"))

        def collect(method, arm, score):
            key = f"{method}_{arm}"
            keep = core & (score == ndimage.maximum_filter(score, size=3, mode="constant", cval=-np.inf))
            if method == "classical":
                keep &= score > 0
            peaks[key].extend((key, float(score[r, c]), g, part["index"], int(r), int(c), *gxy[r, c])
                              for r, c in zip(*np.nonzero(keep), strict=True))

        classical = {}
        for arm, field in zip(ARMS, fields, strict=True):
            image = np.full(mask.shape, np.nan)
            image[mask] = field
            classical[arm] = score_grid(image, mask, core, rings)
            collect("classical", arm, classical[arm])
            if models is not None:
                collect("sea_background", arm, cnn(image, core, models))
        if score_fusion is not None:
            for arm, score in score_fusion(classical).items():
                collect("classical", arm, score)
        if window_aggregation is not None:
            sampled = dict(zip(ARMS, part["projected"], strict=True))
            for arm, reduced in window_aggregation(sampled, part["window_order"]).items():
                image = np.full(mask.shape, np.nan)
                image[mask] = reduced.reshape(part["four_subpoints"]).mean(axis=0)
                collect("classical", arm, score_grid(image, mask, core, rings))
    print(f"Group {g}: fixed guide projected, {len(using_frames)} distinct 128-pulse windows.", flush=True)
    return dict(geometry_parts={name: dict(order_sha256=part["confirmed_order_sha256"],
                                           cells=int(part["core"].sum())) for name, part in parts.items()},
                hann64_guides_sha256=primary.digest(centers.astype("<f8").tobytes()),
                actual_hann128_exact_spectra=len(using_frames), windows_per_projected_subpoint=KEEP)


def run(project, data, output):
    import torch
    from scan_maps import get_network, prior

    sys.path[:0] = [str(GATE), str(PUBLIC / "finnish_independent_sea")]
    from blind import apply_rules
    from gate import assess

    torch.set_num_threads(2)
    tapers, eigenvalues = dpss(128, 1.5, Kmax=2, return_ratios=True)
    tapers = tapers.astype(np.float32)
    original = read(GATE / "lock.json")
    register = read(PUBLIC / "norway_rd_search" / "blind.json")
    models = [get_network("sea_background", s) for s in prior.SEEDS]
    peaks = defaultdict(list)
    groups = {g: evaluate(g, register, peaks, tapers, models, original) for g in primary.GROUPS}
    methods = ("classical", "sea_background")
    cuts = {f"{method}_{arm}": original["scores"][f"{method}_center"]["thresholds"]
            for method in methods for arm in ARMS}
    area = register["union_km2"]
    assert area == original["area_km2"]
    counts, alarms = apply_rules(area, peaks, cuts)
    for method in methods:
        assert counts[f"{method}_hann"] == original["scores"][f"{method}_center"]
    save(output / "lock.json", dict(area_km2=area, groups=groups, scores=counts, receipt_uses_tracks=False,
                                    dpss_eigenvalues=eigenvalues.tolist(), original_hann_counts_verified=True,
                                    protocol_sha256=primary.digest((HERE/"PROTOCOL_ZH.md").read_bytes()),
                                    formal_confirmation_scored=False))
    print("Hann alarm counts reproduced. Shared-window excitations locked before AIS.", flush=True)
    approved = data / "norway_focused_cnn/full_audited_water_reference/historical_vertices.json"
    assert approved.is_file() and not approved.is_symlink()
    assess(project, data, output, alarms)
    prior = read(GATE / "results.json")
    latest = read(output / "results.json")
    for key, row in latest["results"].items():
        if "_hann__" in key:
            assert row == prior["results"][key.replace("_hann__", "_center__")]
    latest["original_hann_ais_scores_verified"] = True
    save(output / "results.json", latest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Preserve the existing guided-window results.")
    primary.modules(args.project, args.data)
    with TemporaryDirectory(prefix="norway_dpss_guided_", dir=HERE) as scratch:
        output = Path(scratch)
        run(args.project, args.data, output)
        if args.verify:
            fingerprints = {}
            for name in FILES:
                fresh = (output / name).read_bytes()
                if fresh != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs in {name}.")
                fingerprints[name] = sha256(fresh).hexdigest()
            save(HERE / "verification.json", dict(byte_exact=fingerprints, formal_confirmation_scored=False))
        else:
            for name in FILES:
                (output / name).replace(HERE / name)


if __name__ == "__main__":
    main()
