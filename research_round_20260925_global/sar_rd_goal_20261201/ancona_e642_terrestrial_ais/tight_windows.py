"""Confirm public E642 temporal-edge sensitivities without changing the first audit."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from shapely import covers, points

import probe

RADII = (0, 5, 10, 30)
HERE = Path(__file__).resolve().parent


def tight(rows, begin, end, footprint):
    positions = points([row[3] for row in rows], [row[2] for row in rows])
    eligible = [row for row, keep in zip(rows, covers(footprint, positions), strict=True) if keep]
    return {str(radius): sum(begin - radius <= row[0] <= end + radius for row in eligible)
            for radius in RADII}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    parent, groups = probe.geo(args.data)
    source, _ = probe.fetch_member()
    initial = json.loads((HERE / "result.json").read_bytes())
    if sha256(source).hexdigest() != initial["archive_7z_sha256"]:
        raise ValueError("Archive changed between the paired sensitivities")
    rows, frequencies, _ = probe.selected_rows(source, probe.MID("2022-10-06T00:00:00Z"),
                                               probe.MID("2022-10-07T00:00:00Z"))
    if len(rows) != initial["day_all_message_count"] or sum(frequencies.values()) != sum(initial["annual_message_types"].values()):
        raise ValueError("Input station census changed")
    candidates = [row for row in rows if row[4] in probe.POSITION_TYPES and 200_000_000 <= row[1] < 800_000_000]
    before = probe.MID("2022-10-06T05:19:43.812248Z")
    after = probe.MID("2022-10-06T05:20:16.212228Z")
    group_results = {name: tight(candidates, *group) for name, group in sorted(groups.items())}
    result = {
        "mother": tight(candidates, before, after, parent),
        "bursts_total_position_incidences": {str(k): sum(counts[str(k)] for counts in group_results.values())
                                            for k in RADII},
        "contributing_groups": {k: v for k, v in group_results.items() if v["30"]},
        "input_result_sha256": sha256((HERE / "result.json").read_bytes()).hexdigest(),
        "engineering_score_computed": False,
    }
    for spec, expected in ((result["mother"], initial["parent_utc"]),):
        if any(spec[str(rad)] != expected[f"plus_minus_{rad}_seconds"]["direct_positions"] for rad in (0, 30)):
            raise ValueError("Published baseline tally changed")
    for name, row in group_results.items():
        if any(row[str(rad)] != initial["burst_scope"][name][f"plus_minus_{rad}_seconds"]["direct_positions"] for rad in (0, 30)):
            raise ValueError("Published burst tally changed")
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    output = HERE / "tight_windows.json"
    if output.exists():
        if text.encode() != output.read_bytes():
            raise ValueError("Independent sensitivity repeat changed")
    else:
        output.write_bytes(text.encode())
    print(text, flush=True)


if __name__ == "__main__":
    main()
