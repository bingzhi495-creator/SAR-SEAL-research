"""Replay complete original-map support at the frozen West Africa coherence point."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import sleep
from types import SimpleNamespace

import numpy as np
import requests


HERE = Path(__file__).resolve().parent
COHERENCE = HERE.parent / "west_residual_coherence"
FILES = ("lock.json", "results.json")
ARMS = ("frozen", "released_true", "paired_true", "paired_east")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def extended_masks(curve, east_observed):
    available = (curve > 0).all(axis=2)
    shared = available.all(axis=1) & east_observed
    median = np.median(curve[:, :, 1:], axis=2)
    stable = (median >= 45) & (median * 10 >= curve[:, :, 0] * 9.0)
    added = ~shared & available[:, 0]
    paired = ~shared & available.all(axis=1)
    scope = dict(old_shared=shared, added_original=added, added_paired_map=paired,
                 added_paired_outside_search=paired & ~east_observed)
    return scope, dict(released_true=added & stable[:, 0],
                       paired_true=paired & stable[:, 0], paired_east=paired & stable[:, 1])


def run(project, data, output):
    parent = runpy.run_path(str(COHERENCE / "study.py"))
    inherited_run_path = runpy.run_path
    facility_script = parent["FACILITY"] / "facility.py"

    def load_with_directory_retry(path):
        loaded = inherited_run_path(path)
        if Path(path) != facility_script:
            return loaded
        reader = loaded["read_json"]

        def read_json(url, *args, **kwargs):
            if not url.startswith(("https://api.daac.asf.alaska.edu/services/search/param",
                                   "https://services.arcgis.com/P3ePLMYs2RVChkJx/")):
                return reader(url, *args, **kwargs)
            for attempt in range(4):
                try:
                    return reader(url, *args, **kwargs)
                except requests.exceptions.HTTPError as error:
                    if attempt == 3 or error.response.status_code not in (408, 429, 500, 502, 503, 504):
                        raise
                except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
                    if attempt == 3:
                        raise
                sleep(attempt + 1)

        loaded["read_json"] = read_json
        return loaded

    parent["run"].__globals__["runpy"] = SimpleNamespace(run_path=load_with_directory_retry)
    # The previous independently verified public map receipt provides sizes.
    # Every 206 segment still checks the current size and the full object SHA.
    original_atlas = parent["Atlas"]
    objects = read(COHERENCE / "lock.json")["atlas"]["archive_objects"]

    def atlas_from_verified_manifest(sampler):
        def metadata(key):
            facts = objects["/".join(key)]
            if facts["status"] != 200 or facts["payload_bytes"] <= 0:
                raise ValueError("Invalid previously admitted public map receipt")
            return facts["status"], facts["payload_bytes"]

        view = SimpleNamespace(**{**vars(sampler), "metadata": metadata})
        return original_atlas(view)

    parent["run"].__globals__["Atlas"] = atlas_from_verified_manifest
    target_lock = output / "lock.json"

    def observer(phase, rank, frames, cut, n, area, receipt):
        early = phase == "calibration"
        inherited = read(COHERENCE / FILES[not early])
        for key in ("chosen", "points", "identities", "by_day", "atlas"):
            if receipt[key] != inherited[key]:
                raise ValueError("Original coherence study no longer reproduces: " + key)
        assert receipt["chosen"] == inherited["chosen"] == "long_coh"
        branches, coverage = {a: {} for a in ARMS}, {}
        for day, graph, calls, kept, chosen_ids, curve, east_domain, rejected in frames:
            scopes, rules = extended_masks(curve, east_domain)
            flags = np.zeros(len(calls), dtype=bool)
            flags[chosen_ids] = rejected["long_coh"]
            baseline = kept & ~flags
            branches["frozen"][day] = graph.mark(calls[baseline])
            for arm, mask in rules.items():
                flags = np.zeros(len(calls), dtype=bool)
                flags[chosen_ids] = mask
                branches[arm][day] = graph.mark(calls[baseline & ~flags])
            current = branches["frozen"][day]

            def aggregate(mask):
                used = np.zeros(len(calls), dtype=bool)
                used[chosen_ids] = mask
                return parent["count_status"](current, used)

            coverage[day] = {key: aggregate(val) for key, val in {**scopes, **rules}.items()}
            coverage[day]["all_frozen"] = parent["roles"](current)
            print(phase, day, coverage[day]["added_original"], coverage[day]["released_true"], flush=True)

        api = rank.engine.earlier_score
        points = {arm: api.snapshot(rank.engine.rank_inputs(rows), cut, n, area)
                  for arm, rows in branches.items()}
        assert points["frozen"] == inherited["points"]["long_coh"]
        identities = {a: {d: parent["compare"](branches["frozen"][d], m) for d, m in b.items()}
                      for a, b in branches.items()}
        if early:
            no_loss = not any(x["lost"] for x in identities["released_true"].values())
            lower = points["released_true"]["fp"] < points["frozen"]["fp"]
            chosen = "released_true" if no_loss and lower else "frozen"
            cross = {}
        else:
            chosen = read(target_lock)["chosen"]
            cross = {"lock_sha256": digest(target_lock)}
        target = output / FILES[not early]
        rank.engine.save(target, dict(chosen=chosen, points=points, identities=identities, by_day=coverage,
                                     inherited_sha256=digest(COHERENCE / FILES[not early]),
                                     protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
                                     reference_ships=n, area_km2=area, formal_confirmation_scored=False, **cross))
        print(phase, chosen, {a: (x["tp"], x["fp"]) for a, x in points.items()}, flush=True)
        if early:
            objects.update(read(COHERENCE / "results.json")["atlas"]["archive_objects"])

    with TemporaryDirectory(prefix="west_coh_release_source_", dir=data) as original:
        scratch = Path(original)
        parent["run"](project, data, scratch, downstream=observer)
        for name in FILES:
            if (scratch / name).read_bytes() != (COHERENCE / name).read_bytes():
                raise ValueError("Rebuilt coherence receipt differs: " + name)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        raise ValueError("Check whether support-release receipts already exist")
    with TemporaryDirectory(prefix="west_coh_release_", dir=args.data) as work:
        folder = Path(work)
        run(args.project, args.data, folder)
        for name in FILES:
            made = folder / name
            if args.verify:
                if made.read_bytes() != (HERE / name).read_bytes():
                    raise ValueError("Independent support-release replay differs: " + name)
            else:
                made.replace(HERE / name)
        if args.verify:
            receipt = dict(byte_exact={name: digest(HERE / name) for name in FILES},
                           formal_confirmation_scored=False)
            (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n",
                                                     encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
