"""Compare locked nested aperture ranks without retaining candidate positions."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_erosion
import shapely

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PULSES = (64, 128, 256)
QUERIES = ("true", "opposite", "shift16")
ARMS = tuple(f"n{width}_{query}" for width in PULSES for query in QUERIES)
RADII = (120, 200, 250)
PROTOCOL = HERE / "PROTOCOL_ZH.md"
CONTROL_BINS = 16
LIMIT = 22 << 20
STEP = 24


def load(name, path):
    spec = spec_from_file_location(name, path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def write(path, result):
    with path.open("x", encoding="utf8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def replay_queries(points, pvp, spectra, values, sign, view, middle):
    """Check each arm against the original per-aperture readout on fixed grid positions."""
    checks = np.linspace(0, len(points) - 1, 113, dtype=int)
    static = np.zeros((1, 3))
    for i, n in enumerate(PULSES):
        interval = middle(n, len(pvp["TxTime"]))
        records = {k: v[interval] for k, v in pvp.items()}
        rd = spectra[n]
        midpoint = records["TxTime"].mean()
        translated = dict(rd, power=np.roll(rd["power"], -CONTROL_BINS, axis=0))
        for j, (sense, spectrum) in enumerate(((sign, rd), (-sign, rd), (sign, translated))):
            ref = view(points[checks], static, midpoint, records, spectrum, sense)[0]
            np.testing.assert_allclose(values[3*i+j, checks], ref, equal_nan=True, atol=1.e-7, rtol=2.e-6)
    return len(checks)


def candidate_bank(values, active, locations, ring_sum, score_grid, alerts):
    row, col = np.nonzero(active)
    span = (slice(max(0, row.min()-7), min(active.shape[0], row.max()+8)),
            slice(max(0, col.min()-7), min(active.shape[1], col.max()+8)))
    target = (row - span[0].start, col - span[1].start)
    size = tuple(s.stop-s.start for s in span)
    physical = np.isfinite(values) & (values > 0)
    valid = np.zeros(size, dtype=bool)
    valid[target] = physical.all(axis=0)
    neighborhood = ring_sum(valid.astype("i4"))
    interior = binary_erosion(valid) & (neighborhood >= 36)
    scored = []
    for arm in values:
        image = np.full(size, np.nan, dtype=np.float32)
        image[target] = arm
        scored.append(score_grid(image, valid, interior, neighborhood))
    core = interior & np.logical_and.reduce([np.isfinite(a) for a in scored])
    if not core.any():
        raise ValueError("Nine arms have no common physically scoreable grid")
    xy = np.full((*size, 2), np.nan)
    xy[target] = locations
    ranks = {name: alerts(np.where(core, score, -np.inf), core, xy)
             for name, score in zip(ARMS, scored, strict=True)}
    stats = dict(physically_valid_by_length={
                     str(n): int(physical[3*i:3*i+3].all(axis=0).sum()) for i, n in enumerate(PULSES)},
                 physically_valid_all_nine_arms=int(valid.sum()), scoreable_common_cells=int(core.sum()))
    return dict(joint_xy=xy[core], **ranks), stats


def phased(research, prior):
    sys.path[:0] = [str(research / "tools_local"), str(research / "denmark_rd_blind_search"),
                    str(PUBLIC / "public_motion_rd_transfer")]
    from pyproj import Transformer
    from measure import MemoryPhaseFile, alerts, companion_footprint, geometry, spectrum_at, view_readout
    from sample import C, calculate, metadata, pvp_array, read_window
    from search import ring_sum, score_grid

    nested = load("north_sea_same_aperture_math", PUBLIC / "north_sea_nested_rd" / "run_nested.py")
    assert nested.PULSES == PULSES and nested.CONTROL_BINS == CONTROL_BINS
    foot = companion_footprint({"catalogue_item": prior["phase_stac"],
                               "gec_catalogue_item": prior["focused_stac"]})

    class Bounded(MemoryPhaseFile):
        def part(self, start, amount):
            if self.total_read + amount > LIMIT:
                raise ValueError("Total phase history read exceeds 22 MiB")
            return super().part(start, amount)

    payload = Bounded(prior["phase"])
    try:
        info = metadata(payload)
        _, xml, _, sign, signal = info
        assert signal == "CI4" and xml.findtext("Global/DomainType") == "FX"
        channel, start_pvp = pvp_array(payload, info, 0, 1)
        vectors = int(channel.findtext("NumVectors"))
        _, end_pvp = pvp_array(payload, info, vectors - 1, 1)
        raw, pvp, first = read_window(payload, info, rank_fraction=.5, pulse_count=max(PULSES))
        assert payload.etag == prior["source_etag"] and vectors == prior["full_vectors"]
        assert first + nested.middle_window(64, len(raw)).start == prior["first_central_vector"]
        spectra, lengths = {}, {}
        for n in PULSES:
            window = nested.middle_window(n, len(raw))
            parameters = {k: v[window] for k, v in pvp.items()}
            spectrum = calculate(sign, raw[window], parameters)
            step_hz = float(np.diff(spectrum["doppler_hz"]).mean())
            lengths[str(n)] = dict(first_vector=first+window.start, pulse_count=len(parameters["TxTime"]),
                                   endpoint_transmit_span_ms=float(np.ptp(parameters["TxTime"])*1e3),
                                   doppler_grid_step_hz=step_hz, offset_16_native_bins_hz=CONTROL_BINS*step_hz,
                                   verified_transform=spectrum["aq"])
            del spectrum["range_compressed"]
            spectra[n] = spectrum
        del raw
        world = Transformer.from_crs(4978, 4326, always_xy=True)
        meters = Transformer.from_crs(4978, 32636, always_xy=True)
        grid, _, plane = geometry(xml)
        lon, lat, _ = world.transform(*np.moveaxis(grid, -1, 0))
        active = plane & shapely.intersects_xy(foot, lon, lat)
        assert int(active.sum()) == prior["nominal_grid_cells"]
        points = grid[active]
        x, y, _ = meters.transform(*points.T)
        del grid, lon, lat, plane
        values = nested.sample(points, pvp, spectra, sign, C, spectrum_at)
        checked = replay_queries(points, pvp, spectra, values, sign, view_readout, nested.middle_window)
        bank, common = candidate_bank(values, active, np.column_stack((x, y)), ring_sum, score_grid, alerts)
        widths = [int(common["physically_valid_by_length"][str(n)]) for n in PULSES]
        assert widths[0] == prior["physically_valid_cells"]
        common["scoreable_common_area_km2"] = common["scoreable_common_cells"] * STEP**2 / 1e6
        description = dict(source=prior["phase"], cphd_stac=prior["phase_stac"],
                           companion_stac=prior["focused_stac"], etag=payload.etag,
                           cphd_bytes_read=payload.total_read, byte_cap=LIMIT,
                           total_vectors=vectors, collection_start_xml=xml.findtext("Global/Timeline/CollectionStart"),
                           transmit_offset_start_end_s=[float(v["TxTime"][0]) for v in (start_pvp, end_pvp)],
                           receive_offset_start_end_s=[float(v["RcvTime"][0]) for v in (start_pvp, end_pvp)],
                           footprint_grid_cells=int(active.sum()), spacing_m=STEP,
                           support=common, pulse_lengths=lengths,
                           truth_not_loaded_for_ranking=True,
                           sample_compare_per_aperture_and_arm=checked,
                           shortlist_counts={name:len(bank[name]) for name in ARMS},
                           all_score_four_count={name:int((bank[name][:,0]>=4).sum()) for name in ARMS},
                           script_sha256=digest(Path(__file__)), protocol_sha256=digest(PROTOCOL),
                           mathematical_sampler_sha256=digest(Path(nested.__file__)),
                           legacy_64_native_start_agrees=True, legacy_64_valid_cell_count_agrees=True)
        return bank, description
    finally:
        payload.close()


def reference_score(bank, before, source):
    from pyproj import Transformer
    ref = load("independent_suez_report", PUBLIC / "suez_grounded_civil_phase" / "score.py")
    lon, lat, source_hash = ref.notice()
    xy = np.asarray(Transformer.from_crs(4326, 32636, always_xy=True).transform(lon, lat))
    result = {}
    for arm in ARMS:
        peaks = bank[arm]
        distances = np.linalg.norm(peaks[:, 1:] - xy, axis=1)
        scores = {}
        for radius in RADII:
            hit = np.flatnonzero(distances <= radius)
            scores[str(radius)] = dict(best_rank=int(hit[0]+1) if len(hit) else None,
                                       top20=int((hit<20).sum()),
                                       z4=int((peaks[hit,0]>=4).sum()),
                                       best_standardized_power=float(peaks[hit[0],0]) if len(hit) else None)
        result[arm] = dict(shortlisted=len(peaks), by_radius_m=scores,
                           closest_candidate_m=float(distances.min()) if len(distances) else None,
                           closest_top20_m=float(distances[:20].min()) if len(distances) else None)
    result = dict(reference_count=1, official_flag_report=ref.NOTICE,
                  reference_document_sha256=source_hash, official_reference_scoreable_grid_distance_m=
                    float(np.min(np.linalg.norm(bank["joint_xy"]-xy,axis=1))),
                  incident_position_semantics="flag-state incident report position, no independently measured hull centroid at acquisition",
                  geographic_reference_loaded_after_bank_lock=True, chronological_lock_sha256=digest(source),
                  candidate_bank_in_memory_sha256=before["candidate_bank_sha256"], arms=result)
    return result


def main(research):
    if (HERE / "lock.json").exists() or (HERE / "score.json").exists():
        raise FileExistsError("Make distinct outputs before an independent rerun")
    prior = json.loads((PUBLIC / "suez_grounded_civil_phase" / "blind.json").read_bytes())
    bank, blind = phased(research, prior)
    memory = BytesIO()
    np.savez_compressed(memory, **bank)
    blind["candidate_bank_sha256"] = sha256(memory.getbuffer()).hexdigest()
    blind["candidate_bank_persisted"] = False
    lock = HERE / "lock.json"
    assert blind["protocol_sha256"] == digest(PROTOCOL)
    write(lock, blind)
    print("Locked candidate metadata and", blind["cphd_bytes_read"], "actual phase bytes.", flush=True)
    assert json.loads(lock.read_bytes())["candidate_bank_sha256"] == sha256(memory.getbuffer()).hexdigest()
    memory.close()
    observation = reference_score(bank, blind, lock)
    write(HERE / "score.json", observation)
    print("Scored one flag report position after lock.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research", type=Path)
    main(parser.parse_args().research)

