"""Recover genuine nested July 19 candidate spectra from the ordinary OpenSAR archive."""
import argparse
import ast
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import cKDTree
import zstandard

from extract import HERE, MEMBER, POLARIZATIONS, WIDTHS, Look, crop_geometry, load, ordinary, retain


DAY = "20200719"


def functions(path, *names):
    # The historical modules also define workflows that use protected inputs.
    # Import just their pure geometry routines without executing module setup.
    definitions = ast.parse(ordinary(path).read_text(encoding="utf-8-sig"))
    selected = [item for item in definitions.body if isinstance(item, ast.FunctionDef) and item.name in names]
    if len(selected) != len(names):
        raise ValueError("A registered geometry routine is missing")
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), globals())


def bind(data, project):
    sys.path[:0] = [str(ordinary(project)), str(ordinary(HERE.parent / "west_seed_consensus"))]
    from early_reference import SCENE_FILES, centre_offsets, inverse_utm, read, recover_grid, utm
    from rc_geolocation import ChipGeometry, _annotation, _epoch
    from scan_publisher_nonship import CHUNK, Snapshot

    globals().update(ChipGeometry=ChipGeometry, _annotation=_annotation, _epoch=_epoch)
    functions(project / "power_rd_projection/project_power.py", "sensor_parameters")
    functions(project / "teacher_direct_rd/mosaic.py", "inverse_bilinear")
    functions(HERE.parent / "west_nested_rd_observability/measure.py", "phase_coordinates", "window_support")
    api = (None,) * 6 + (inverse_bilinear, phase_coordinates, sensor_parameters, window_support)
    product = read(project / SCENE_FILES[DAY])["product"]
    grid = recover_grid(project, data, DAY, product)

    with load(data / "paired_dense_teacher" / f"{DAY}_calls.npz") as source, \
            load(data / "dense_polar_channels" / f"{DAY}_calls.npz") as aligned:
        calls = source["ordinary"]
        np.testing.assert_array_equal(calls, aligned["aligned"])
    assert calls.shape == (3001, 3)
    positions = calls[:, 1:].astype(int)
    np.testing.assert_array_equal(positions, calls[:, 1:])
    coordinates = grid.origin + centre_offsets(*positions.T)
    lat, lon = inverse_utm(coordinates, grid.zone).T

    def forward(a, b):
        return tuple(utm(a, b, grid.zone).T)

    shape = (2, len(calls))
    view = Look({"full": calls}, {}, {}, {}, {}, product, coordinates, lon, lat, forward,
                np.arange(len(calls)), np.zeros(shape, np.int8),
                np.zeros(shape + (3,), bool), np.zeros(shape + (3,), bool),
                np.full(shape, -1, int), np.full(shape, -np.inf),
                np.zeros(shape + (3, 2, 2), np.float32))
    return api, CHUNK, Snapshot, grid.verification, view


def eligible_charts(project, view, api):
    tree = cKDTree(view.xy)
    labels = project / "intake_local/full_labels/train"
    index = json.loads(ordinary(labels / "patch_to_acquisition.json").read_bytes())["id_to_sar_product"]
    vh = project / "engineering_local/safe_annotations"
    geometry = {}
    searchable = 0
    for chart in sorted(int(key) for key, scene in index.items() if scene == view.product):
        path = ordinary(labels / f"DB_OPENSAR_VD_{chart}.xml")
        header = ElementTree.parse(path).getroot()
        swath = header.findtext("SARData/SLCSwath")
        ordinary(vh / view.product / f"IW{swath}.xml")
        geo = ChipGeometry.from_metadata(header, vh, (1, 512))
        height = geo.expected_height()
        geo.rc_height = height
        if not geo.searchable_polygons():
            continue
        searchable += 1
        current = crop_geometry(project, view, tree, chart, swath, height, api)
        if len(current[3]):
            geometry[chart] = current
    assert searchable == 198
    return geometry, searchable


def read_archive(project, view, geometry, chunk, Snapshot, api):
    root = ordinary(project / "intake_local/range_cache/train/range_compressed_rescaled")
    size = int(ordinary(root / "length.txt").read_text())
    for index in range((size + chunk - 1) // chunk):
        ordinary(root / f"{index:05d}.bin")
    source = Snapshot(root)
    assert source.limit == source.total == size == 10395354466
    seen = set()
    covered = Counter()
    with zstandard.ZstdDecompressor().stream_reader(source, closefd=False) as stream, \
            tarfile.open(fileobj=stream, mode="r|", bufsize=2**20) as archive:
        for member in archive:
            match = MEMBER.fullmatch(Path(member.name).name)
            if match is None:
                continue
            mission, polarization, day, swath, chart = match.groups()
            chart = int(chart)
            if chart not in geometry:
                continue
            n, registered_swath, *_ = geometry[chart]
            assert mission == "s1b" and day == DAY and swath == registered_swath
            assert (chart, polarization) not in seen and member.isfile() and 0 < member.size < 16_000_000
            raw = np.load(BytesIO(archive.extractfile(member).read()), allow_pickle=False)
            assert raw.shape == (n, 512) and raw.dtype == np.complex64 and np.isfinite(raw).all()
            retain(view, POLARIZATIONS.index(polarization), raw, chart, geometry[chart], api)
            seen.add((chart, polarization))
            covered[polarization] += 1
            if len(seen) % 50 == 0:
                print(f"{len(seen)}/{2*len(geometry)} ordinary members at {source.offset/1e9:.2f} GB", flush=True)
            if len(seen) == 2*len(geometry):
                break
    assert covered == {key: len(geometry) for key in POLARIZATIONS}
    return dict(archive_bytes=size, archive_bytes_read=source.offset, selected_native_members=dict(covered))


def write_result(data, view, report):
    for rows in (view.present, view.nominal, view.owner, view.received):
        np.testing.assert_array_equal(rows[0], rows[1])
    measured, nominal = view.present[0], view.nominal[0]
    arrays = np.concatenate(view.values, axis=-1)
    assert arrays.shape == (3001, 3, 2, 4) and arrays.dtype == np.float32
    assert np.isfinite(arrays).all() and np.all((0 <= arrays) & (arrays <= 1))
    assert np.all(nominal <= measured) and np.all(measured[:, :-1] >= measured[:, 1:])
    assert measured[:, :2].all() and np.all(arrays[~measured] == 0)
    calls = view.calls["full"]
    cutoff = json.loads(ordinary(HERE.parent / "dense_polar_channels/thresholds.json").read_bytes())["locks"]["aligned"]["cal_recall80"]
    selected = calls[:, 0] >= cutoff
    assert int(selected.sum()) == 265
    output = data / HERE.name
    output.mkdir(exist_ok=True)
    ordinary(output)
    final = output / f"{DAY}_native.npz"
    pending = final.with_suffix(".part")
    if final.exists() or pending.exists():
        raise FileExistsError("Preserve the existing derived archive")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, full_calls=calls, full_features=arrays,
                            full_measured=measured, full_nominal=nominal)
    with load(pending) as reread:
        for key, array in (("full_calls", calls), ("full_features", arrays),
                           ("full_measured", measured), ("full_nominal", nominal)):
            np.testing.assert_array_equal(reread[key], array)
    pending.replace(final)
    report.update(candidates=len(calls), widths=list(WIDTHS), measured=measured.sum(0).tolist(),
                  nominal=nominal.sum(0).tolist(), original_recall_cutoff_candidates=int(selected.sum()),
                  original_recall_cutoff_measured=measured[selected].sum(0).tolist(),
                  original_recall_cutoff_nominal=nominal[selected].sum(0).tolist(),
                  reference_labels_read=False, readback_exact=True, stored_raw_copies=0)
    return report


def run(data, project):
    api, chunk, snapshot, grid_check, view = bind(data, project)
    geometry, total = eligible_charts(project, view, api)
    print(f"{total} physically searchable charts, {len(geometry)} intersect the fixed candidate list", flush=True)
    report = read_archive(project, view, geometry, chunk, snapshot, api)
    report.update(publisher_searchable_charts=total, candidate_intersecting_charts=len(geometry),
                  recovered_grid_check=grid_check)
    print(json.dumps(write_result(data, view, report), indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    run(args.data.absolute(), args.project.absolute())
