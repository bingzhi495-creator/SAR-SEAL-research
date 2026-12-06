"""Reapply the registered full-spectrum and two-flank rules to the same early roster."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from two_flank import HERE, PUBLIC, RIDGE, load, spectrum_scores

EARLY = PUBLIC / "west_early_native_guard_ridge"
EXISTING = PUBLIC / "west_early_full_spectrum_guard"
SOURCE = HERE / "two_flank.py"
FILES = ("lock.json", "results.json")
ARMS = ("pooled_at_094", "ridge", "both_at_094", "both_frozen", "either_frozen")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    a = p.parse_args()
    frozen_lock = json.loads((HERE / "lock.json").read_bytes())["selected"]
    true = frozen_lock["both_flanks"]
    cut = float(true) if true is not None else None
    expected = dict(zip(ARMS, (.94, .70, .94, cut, .50), strict=True))
    old = load(RIDGE)
    base = load(EARLY)
    expected_source = HERE / "study.py"

    def measure(waves, *unused):
        physical = spectrum_scores(waves)
        full, both = physical[:, 3], physical[:, 2]
        ridge = old.measure(waves)[:, 0]
        frozen = both > cut if cut is not None else np.zeros(len(waves), bool)
        return np.column_stack((full, ridge, both, both, (ridge > .70) | frozen))

    def read_module(path, *args, **kwargs):
        if Path(path) == expected_source:
            return {"measure": measure, "ARMS": ARMS}
        return runpy.run_path(path, *args, **kwargs)

    def read_json(raw):
        value = json.loads(raw)
        return {**value, "selected": expected} if value.get("selected") == frozen_lock else value

    def digest(path):
        return sha256((SOURCE if path == expected_source else path).read_bytes()).hexdigest()

    early = json.loads((EXISTING / "results.json").read_bytes())["scope"]
    outputs = [HERE / "early_lock.json", HERE / "early_results.json"]
    if any(f.exists() for f in outputs):
        p.error("Early receipts already exist")
    with TemporaryDirectory(prefix="west_two_flank_early_", dir=a.data) as temp:
        stage = Path(temp)
        with patch.dict(base.run.__globals__, dict(HERE=HERE, INHERITED=HERE, EXPECTED=expected,
                runpy=SimpleNamespace(run_path=read_module), json=SimpleNamespace(loads=read_json, dumps=json.dumps),
                digest=digest)):
            base.run(a.project, a.data, stage)
        lock = json.loads((stage / FILES[0]).read_bytes())
        lock["receipts"]["EARLY_PROTOCOL_ZH.md"] = digest(HERE / "EARLY_PROTOCOL_ZH.md")
        base.save(stage / FILES[0], lock)
        report = json.loads((stage / FILES[1]).read_bytes())
        report["local_lock_sha256"] = digest(stage / FILES[0])
        for day, row in report["scope"].items():
            assert row["observed"] == early[day]["observed"]
            rules = row["excluded_by_frozen_gates"]
            assert rules["pooled_at_094"] == early[day]["excluded_by_frozen_gates"]["full_spectrum"]
            assert rules["ridge"] == early[day]["excluded_by_frozen_gates"]["ridge"]
        base.save(stage / FILES[1], report)
        for original, output in zip(FILES, outputs, strict=True):
            (stage / original).replace(output)


if __name__ == "__main__":
    main()
