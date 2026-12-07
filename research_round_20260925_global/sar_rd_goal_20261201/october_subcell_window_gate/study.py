"""Read the same real October spectra without averaging away the four ground subpoints."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from scipy import ndimage
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "october_tops_window_transfer"))
from transfer_windows import anchor_centers, average, best_windows, read, sample_power, save

GATED = (
    ("empirical16", 0, 0),
    ("empirical_minus_prf", 0, -1),
    ("empirical_plus_prf", 0, 1),
    ("anchored16", 1, 0),
    ("anchored_minus_prf", 1, -1),
    ("anchored_plus_prf", 1, 1),
)
ARMS = ("all85", "common81", "middle16", *(name for name, _, _ in GATED))
CAPS = {"low": 56, "medium": 280}


def window_fields(xyz, power, clock, config, orbit, guides, splits, project, audit=None):
    points = xyz.reshape(-1, 3)
    times = np.asarray(clock["centres_s"])
    pri = clock["pri_s"]
    common = slice(2, -2)
    centre = times[common]
    fields = {name: np.empty(len(points)) for name in ARMS}
    fewer = missing = 0
    for start in range(0, len(points), 768):
        at = slice(start, min(start + 768, len(points)))
        tau, frequency = project(points[at], times, clock["rank_swst_s"], orbit, config["carrier_hz"])
        columns = (tau - config["physical_range_origin_s"]) * config["fs"]
        value, valid = sample_power(power, frequency, columns, pri)
        assert valid.any(axis=1).all()
        baseline = average(value, valid, 0.)
        fields["all85"][at] = baseline
        v, ok = value[:, common], valid[:, common]
        fields["common81"][at] = average(v, ok, baseline)
        target = abs(centre[None, :] - centre.mean())
        fields["middle16"][at] = best_windows(v, ok, target, baseline)
        mean_column = columns.mean(axis=1)
        halves = [(mean_column >= boundary).astype(int) for boundary in splits]
        no_primary = ok.sum(axis=1)
        fewer += np.count_nonzero(no_primary < 16)
        missing += np.count_nonzero(no_primary == 0)
        primary_ids = {}
        for name, index, alias in GATED:
            guide = guides[index]
            if guide is None:
                fields[name][at] = baseline
                continue
            delta = abs(frequency[:, common] - guide[halves[index]] - alias / pri)
            selected = np.argsort(np.where(ok, delta, np.inf), axis=1, kind="stable")[:, :16]
            used = np.take_along_axis(ok, selected, axis=1)
            fields[name][at] = average(np.take_along_axis(v, selected, axis=1), used, baseline)
            if audit is not None:
                ids = np.sort(np.where(used, selected, -1), axis=1)[no_primary > 0]
                if alias == 0:
                    primary_ids[index] = ids
                else:
                    audit[name]["set_changed"] += int(np.count_nonzero(np.any(ids != primary_ids[index], axis=1)))
                audit[name]["assigned"] += len(ids)
                audit[name]["uses_first_eight"] += int(np.count_nonzero(np.any((ids >= 0) & (ids < 8), axis=1)))
                audit[name]["uses_last_eight"] += int(np.count_nonzero(np.any(ids >= len(centre) - 8, axis=1)))
    return ({name: v.reshape(xyz.shape[:2]) for name, v in fields.items()},
            {"original_subpoints": len(points), "common_fewer_than_16": fewer,
             "common_no_range_support": missing})


def make_guides(power, clock, config, orbit, root, guide, c):
    xml = root / (config["instrument_model"] + "_instrument.xml")
    node, = (n for n in ET.parse(xml).iter("swathParams") if n.findtext("swath") == "IW3")
    speed = float(node.findtext("radarParams/azimuthSteeringRate"))
    times = np.asarray(clock["centres_s"])[2:-2]
    prf = 1 / clock["pri_s"]
    slope = 2 * config["carrier_hz"] / c * np.median(np.linalg.norm(orbit(times, 1), axis=1)) * np.deg2rad(speed)
    try:
        empirical, _ = guide(power[2:-2], times, prf)
    except ValueError as exc:
        if str(exc) != "Measured spectral-center trend does not support a physical gate":
            raise
        empirical = None
    anchored, quality = anchor_centers(power[2:-2], times, prf, slope)
    sample_columns = np.arange(300, power.shape[2] - 300, 11)
    splits = []
    for count in (4, 2):
        bands = np.array_split(sample_columns, count)
        far = count // 2
        splits.append(float((bands[far-1][-1] + bands[far][0]) / 2))
    return (empirical, anchored), splits, {
        "empirical_used": empirical is not None, "anchored_used": anchored is not None,
        "same_range_split_columns": splits,
        "official_absolute_rate_hz_s": float(slope), "anchored_quality": quality,
    }


def run(project, data, work):
    sys.path.insert(0, str(PUBLIC / "october_subcell_sampling"))
    from subcells import ex, expand, fine_scores, proposals, PROJ
    from subcells import geometry, centres, geo, read_orbit
    from subcells import roster
    sys.path.insert(0, str(PUBLIC / "norway_beam_window_gate"))
    from gate import guide
    from projector import C

    meta, _ = ex.domain("20241026")
    historic = read(PUBLIC / "october_subcell_sampling" / "results.json")
    scene_root = data / "october_independent_pass" / "private"
    raw_root = data / "october_echo_intake" / "private"
    orbit = read_orbit(scene_root / read(project / "october_independent_pass" / "geocheck.json")["orbit_product"])
    xml = {p.parent.name[-4:]: p for p in (scene_root / "official_xml").glob("*/annotation_vv.xml")}
    mapping, ocean = roster()
    arrays = defaultdict(list)
    receipt = {}
    total = 0
    for record in meta["parts"]:
        g = record["group"]
        raw = raw_root if g == 1 else raw_root / "groups" / str(g)
        clock = read(raw / f"power_clock_{g}.json")
        power = np.load(raw / f"power_{g}.npy", mmap_mode="r", allow_pickle=False)
        packets = read(raw / "timing.json")
        assert power.shape[:2] == (85, 64) and len(clock["centres_s"]) == 85
        poly = shape(mapping[g]["geometry"])
        coast = poly.intersection(ocean)
        first = xml[record["parts"][0]["suffix"]]
        guides, splits, parts = make_guides(power, clock, geo(packets, first, first.parent / "manifest.safe"),
                                   orbit, scene_root, guide, C)
        parts["projections"] = {}
        for i, item in enumerate(record["parts"]):
            key = item["suffix"]
            annotation = xml[key]
            source = scene_root / str(g) / f"sea_{key}.npz"
            # Original static support and averaged RD are read as regression anchors.
            with np.load(source, allow_pickle=False) as z:
                mask, previous = z["mask"], z["power"]
            allowed, xyz, _, _ = centres(annotation, poly, coast, 12,
                intensity_reader=lambda _, rows, columns: np.ones((len(rows), len(columns))))
            assert mask.shape == allowed.shape and allowed[mask].all()
            xyz = xyz[:, mask[allowed]]
            config = geo(packets, annotation, annotation.parent / "manifest.safe")
            audit = {name: {"assigned": 0, "set_changed": 0, "uses_first_eight": 0, "uses_last_eight": 0}
                     for name, _, _ in GATED}
            values, support = window_fields(xyz, power, clock, config, orbit, guides, splits, geometry, audit)
            relative_error = float(np.max(np.abs(values["all85"].mean(axis=0) / previous[mask] - 1)))
            assert relative_error < 2e-12
            ground = np.column_stack(PROJ.transform(*xyz.reshape(-1, 3).T)[:2]).reshape(*xyz.shape[:2], 2)
            fine_xy = expand(ground, mask)
            count = ex.ring_sum(mask.astype("i4"))
            coarse = ndimage.binary_erosion(mask, structure=np.ones((3, 3))) & (count >= 100)
            assert int(coarse.sum()) == item["searched_cells"]
            total += int(coarse.sum())
            boundary = coarse.repeat(2, axis=0).repeat(2, axis=1)
            baseline_core = None
            for name, samples in values.items():
                assert np.isfinite(samples).all() and (samples > 0).all()
                fine = expand(samples, mask)
                score, core = fine_scores(fine, np.isfinite(fine), boundary)
                if baseline_core is None:
                    baseline_core = core
                np.testing.assert_array_equal(core, baseline_core)
                arr = proposals(g, i, score, core, fine_xy, 3)
                arrays[name].append(arr)
            parts["projections"][key] = dict(
                support, coarse_core=int(coarse.sum()), fine_core=int(baseline_core.sum()),
                original_coarse_max_relative_power_difference=relative_error, selection=audit)
        receipt[str(g)] = parts
        print(f"Finished real group {g}: empirical {parts['empirical_used']}, anchor {parts['anchored_used']}",
              flush=True)
    assert total == meta["summed_searched_native_cells"] == 455333
    area = meta["combined_exposure_km2"]
    assert abs(historic["area_km2"] - area) < 1.e-8
    candidates = {}
    counts = {}
    for name in ARMS:
        values = np.concatenate(arrays[name])
        ids = ex.suppress(values, values[:, -1], 240)
        candidates[name] = ex.loc_score(values, ids, values[:, -1])
        counts[name] = {"before": len(values), "after": len(ids),
                        "fixed_z4": int((candidates[name][:, 3] >= 4).sum()),
                        "ordered_sha256": sha256(candidates[name].astype("<f8").tobytes()).hexdigest()}
    old_source = read(PUBLIC / "october_subcell_sampling" / "frozen.json")
    assert counts["all85"]["before"] == old_source["counts"]["subpoint_3"]["before"]
    assert counts["all85"]["after"] == old_source["counts"]["subpoint_3"]["after"]
    assert counts["all85"]["fixed_z4"] == historic["modes"]["subpoint_3"]["z4"]["alarms"]
    lock = work / "lock.json"
    save(lock, dict(registered_caps=CAPS, area_km2=area, coarse_core=total, groups=receipt,
                    counts=counts, reference_used_in_mapping=False, training_updates=0,
                    protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()))
    print("Frozen anonymous sorting receipt saved before loading the historical reference", flush=True)
    refs = ex.ordinary_references("20241026")
    assert len(refs) == historic["references"] == 14
    scores = {name: ex.evaluate(a, refs, CAPS) for name, a in candidates.items()}
    assert scores["all85"] == historic["modes"]["subpoint_3"], "Original fine-grid aggregate differs"
    save(work / "results.json", dict(modes=scores, area_km2=area, references=len(refs),
         all85_exact_aggregate_reproduction=True, coarse_and_fine_common_support=True,
         independent_formal_scored_area_km2=0, whole_sea_precision=None,
         whole_sea_false_alarm_rate=None, lock_sha256=sha256(lock.read_bytes()).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    names = ("lock.json", "results.json")
    if not args.verify and any((HERE / name).exists() for name in names):
        raise FileExistsError("Existing registered study results")
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(args.project)
    os.environ["SAR_RD_DATA_ROOT"] = str(args.data)
    with TemporaryDirectory(prefix="rd_october_subcell_window_", dir=args.data) as t:
        work = Path(t)
        run(args.project, args.data, work)
        if args.verify:
            for name in names:
                assert (HERE / name).read_bytes() == (work / name).read_bytes(), name
            print("Real spectra repeat reproduced both anonymous files byte-for-byte.", flush=True)
        else:
            for name in names:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
