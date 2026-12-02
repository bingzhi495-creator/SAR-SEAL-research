"""Verify a completed ordinary blind replay without re-reading AIS or changing the lock."""

import argparse
from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import study


def verify(cache, water_cache):
    here = study.HERE
    locked = study.read(here/"lock.json")
    result = study.read(here/"results.json")
    source = study.read(here/"source.json")
    blind = study.read(here/"blind.json")
    archive = study.read(here/"archive.json")
    assert result["lock_sha256"] == study.digest(here/"lock.json")
    for stem in ("source", "plane", "blind"):
        assert study.digest(here/(stem+".json")) == locked[stem+"_sha256"]
    assert archive["bytes"] == study.AIS_SIZE and archive["completed_zstandard_frame"]
    assert archive["verified_whole_md5"] == "dscND2BYtIfU3opNB2WuiA=="
    assert not result["formal_confirmation_scored"] and not result["full_precision_or_true_false_alarm_density_available"]
    old_inputs = (cache/"plane_cache.npz", cache/"water_domain.npz", cache/"water_blind.npz",
                  cache/"intake"/"newark"/"common_geometry.geojson")
    lock_stamp = (here/"lock.json").stat().st_mtime_ns
    assert all(p.stat().st_mtime_ns <= lock_stamp for p in old_inputs)
    with TemporaryDirectory(prefix="lb25_verify_") as scratch:
        target = Path(scratch)
        study.water.lock(Namespace(plane=old_inputs[0], out=target/"blind.json", output_dir=target,
                                   water_cache=water_cache, counties=study.COUNTIES, epsg=study.EPSG))
        assert study.read(target/"blind.json") == blind
        for name in ("water_domain.npz", "water_blind.npz"):
            assert study.digest(target/name) == study.digest(cache/name)
    chrono, _ = study.date_boundaries(study.read(here/"plane.json"), source)
    assert int(chrono[0]) == int(chrono[-1]) and not chrono[0].is_integer()
    assert result["references"]["direct_short"]["scored"] == 0
    checked = 0
    for group, methods in result["matches"].items():
        for key, matches in methods.items():
            name, mode = key.split("__")
            counts = [matches[str(r)]["matched"] for r in study.RADII]
            assert counts == sorted(counts)
            for m in matches.values():
                assert m["references"] == result["references"][group]["scored"]
                assert m["alarms"] == blind["alarms"][name][mode]
                assert m["matched"] + m["missed"] == m["references"]
                assert m["matched"] + m["unassociated"] == m["alarms"]
                checked += 1
    return dict(water_search_artifacts_reproduced_exactly=True, ordinary_inputs_precede_lock=True,
                published_archive_checksum_replayed=True, anonymous_table_cells_verified=checked,
                formal_confirmation_scored=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("water_cache", type=Path)
    a = p.parse_args()
    study.write(study.HERE/"verification.json", verify(a.cache, a.water_cache))

