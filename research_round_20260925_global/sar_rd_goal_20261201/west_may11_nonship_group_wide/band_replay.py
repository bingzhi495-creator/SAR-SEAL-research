"""Post-selection receipt of anonymous symmetric thresholds for the four accepted peaks."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import study


def bands(values, cut, widths):
    scores = np.asarray(values, dtype=float)
    delta = scores - cut
    return {
        "supported_positions": len(scores),
        "equal_high": int(np.count_nonzero(delta == 0)),
        "strictly_above_high": int(np.count_nonzero(delta > 0)),
        "strictly_below_high": int(np.count_nonzero(delta < 0)),
        "symmetric_bands": {
            str(w): {
                "below_high": int(np.count_nonzero((delta < 0) & (delta >= -w))),
                "at_or_above_high": int(np.count_nonzero((delta >= 0) & (delta <= w))),
                "total": int(np.count_nonzero(np.abs(delta) <= w)),
            } for w in widths
        },
    }


def run(project, data):
    previous_context = study.context
    observations = []

    def capture_context(geometry):
        model = previous_context(geometry)
        previous_groups = model.groups

        def capture(values, high):
            observations.append(bands(values, high, (.25, 1.)))
            return previous_groups(values, high)

        model.groups = capture
        return model

    study.context = capture_context
    try:
        with TemporaryDirectory(prefix="may_symmetric_bands_", dir=study.HERE) as temp:
            fresh = Path(temp)
            study.run(project, data, fresh)
            names = ("lock.json", "results.json")
            if any((fresh / n).read_bytes() != (study.HERE / n).read_bytes() for n in names):
                raise ValueError("Band replay changed locked experiment output")
    finally:
        study.context = previous_context
    if [v["supported_positions"] for v in observations] != [6, 0, 6, 4]:
        raise ValueError("Expected narrow centre/peak and wide centre/peak aggregates exactly")
    primary = study.runpy.run_path(str(study.PREVIOUS / "study.py"))
    base = primary["load_method"]("west_may11_below_high_admission/study.py")
    base.write(study.HERE / "bands.json", {
        "post_selection_description_only": True, "lock_and_result_byte_identical": True,
        "wide_admitted_peaks": observations[-1],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    run(args.project, args.data)
