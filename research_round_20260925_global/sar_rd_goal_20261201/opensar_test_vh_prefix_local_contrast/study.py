
"""Test a fixed within-scene RD contrast on bounded public author TEST crops."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "opensar_test_vh_prefix_rd"
PROTOCOL_SHA = "22915e5dac3877f19756fcdeddeacf0951e111dd6f33ce2016398ed91d6a5da0"
OFFSETS = {"range_near_64": (0, -64), "range_far_64": (0, 64),
           "slow_time_earlier_128": (-128, 0), "slow_time_later_128": (128, 0)}
TAPER = np.hanning(64).astype(np.float32)
ROLES = {"True": "ship", "False": "explicit_nonship"}


def contrast(array):
    power = np.abs(np.fft.fft(array.astype(np.complex128) * TAPER[:, None], axis=0, norm="ortho"))**2
    center = np.quantile(power[:, 8:25], .95)
    sides = np.median(np.concatenate((power[:, :8], power[:, 25:]), axis=1))
    if center <= 0 or sides <= 0:
        raise ValueError("Unusable observed power ratio")
    return float(10 * np.log10(center / sides))


def inherited_input(data, library, labels, expected):
    partial = []
    for name, body in library["members"](data, partial):
        match = library["FILE"].fullmatch(Path(name).name)
        if match is None:
            raise ValueError("Unexpected test signal")
        chip = match.group(8)
        root = labels[chip]
        if root.findtext("SARData/SARProduct") != expected["mother_product"]:
            raise ValueError("Unexpected test scene")
        array = np.load(BytesIO(body), allow_pickle=False)
        if array.ndim != 2 or array.shape[1] != 512 or array.dtype != np.dtype("<c8") or not np.isfinite(array).all():
            raise ValueError("Unexpected measured signal shape")
        yield chip, root, array
    if len(partial) != 1:
        raise ValueError("Unexpected test prefix closure")


def supported_controls(waveform, pulse, rng, supports):
    return {
        name: (pulse + dt, rng + dr) for name, (dt, dr) in OFFSETS.items()
        if supports(waveform, pulse + dt, rng + dr) and supports(waveform, pulse + dt + 1, rng + dr)
    }


def candidate_centers(chip, label, wave, library):
    support = library["observed_window"]
    tags = tuple(label.findtext("SARData/" + k, "") for k in ("L0_burst_id", "L1_burst_id"))
    group = tags if all(k.isdigit() for k in tags) else None
    for obj in label.findall(".//List_of_ships/Ship"):
        role = ROLES.get(obj.findtext("Is_Vessel"))
        if role is None or obj.findtext("Confidence", "").upper() not in {"HIGH", "MEDIUM"}:
            continue
        local = obj.find("BoundingBox_RC_Local")
        if local is None:
            continue
        a, b, l, r = library["bounds"](local)
        _, _, slc_left, slc_right = library["bounds"](obj.find("BoundingBox"))
        if not (a <= b and l <= r and l == slc_left - 1 and r == slc_right - 1):
            raise ValueError("Expected published range axes")
        pulse, rng = (a + b) // 2 - 1, (l + r) // 2
        if not (a <= pulse - 31 <= pulse + 32 <= b and support(wave, pulse, rng) and support(wave, pulse + 1, rng)):
            continue
        center = obj.find("Centroid_Position")
        key = tuple(float(center.findtext(k)) for k in ("SARData_Line", "SARData_Sample"))
        offsets = supported_controls(wave, pulse, rng, support)
        yield key, dict(role=role, group=group, wave=wave, nominal=(pulse, rng), offsets=offsets,
                        priority=(len(offsets), -int(chip)))


def selected_centers(data, library, labels, expected):
    picked = {}
    crops = 0
    for chip, label, signal in inherited_input(data, library, labels, expected):
        crops += 1
        for key, obs in candidate_centers(chip, label, signal, library):
            current = picked.get(key)
            if current is not None and current["role"] != obs["role"]:
                raise ValueError("Reference role disagreement across duplicate objects")
            if current is None or obs["priority"] > current["priority"]:
                picked[key] = obs
    counts = dict(Counter(o["role"] for o in picked.values()))
    if crops != expected["entirely_read_vh_crops"] or counts != expected["unique_labels_full_nonzero_64_by_33_support"]:
        raise ValueError(f"Prior authenticated support counts disagree: {counts}, {crops}")
    return list(picked.values())


def score(obs, center_shift):
    def read(at):
        pulse, rng = at
        pulse += center_shift
        return contrast(obs["wave"][pulse - 32:pulse + 32, rng - 16:rng + 17])
    controls = {key: read(at) for key, at in obs["offsets"].items()}
    return {
        "role": obs["role"], "group": obs["group"], "nominal": read(obs["nominal"]), "controls": controls,
    }


def exact_concordance(observations, adjusted=False):
    def values(role):
        return np.asarray([
            o["nominal"] - (float(np.mean(list(o["controls"].values()))) if adjusted else 0)
            for o in observations if o["role"] == role
        ])
    ship, nonship = values("ship"), values("explicit_nonship")
    difference = ship[:, None] - nonship[None, :]
    pairs, wins, ties = difference.size, int((difference > 0).sum()), int((difference == 0).sum())
    return dict(ships=len(ship), explicit_nonships=len(nonship), pairs=pairs,
                ship_higher=wins, ties=ties, auc=(wins + .5*ties) / pairs if pairs else None)


def summarize(observations):
    common = [o for o in observations if len(o["controls"]) == len(OFFSETS)]
    groups = {o["group"] for o in observations if o["group"] is not None}
    grouped = {"/".join(g): exact_concordance([o for o in observations if o["group"] == g])
               for g in sorted(groups)}
    comparisons = {}
    for role in ROLES.values():
        comparisons[role] = {}
        for key in OFFSETS:
            differences = [o["nominal"] - o["controls"][key]
                           for o in observations if o["role"] == role and key in o["controls"]]
            comparisons[role][key] = dict(compared=len(differences),
                                          nominal_higher=sum(x > 0 for x in differences),
                                          ties=sum(x == 0 for x in differences),
                                          median_difference_db=float(np.median(differences)) if differences else None)
    return dict(nominal_full=exact_concordance(observations), nominal_complete_controls=exact_concordance(common),
                adjusted_complete_controls=exact_concordance(common, adjusted=True),
                known_burst_concordance=grouped, within_known_burst_pairs=sum(g["pairs"] for g in grouped.values()),
                paired_nominal_vs_shift=comparisons,
                nominal_db_medians={role: float(np.median([o["nominal"] for o in observations if o["role"] == role]))
                                    for role in ROLES.values()})


def run():
    protocol = HERE / "PROTOCOL_ZH.md"
    if sha256(protocol.read_bytes()).hexdigest() != PROTOCOL_SHA:
        raise ValueError("Preregistered support and conditions changed")
    library = runpy.run_path(str(SOURCE / "study.py"))
    expected = json.loads((SOURCE / "receipt.json").read_bytes())
    with ThreadPoolExecutor(2) as pool:
        waveform = pool.submit(library["fetch"], "test_range_compressed_rescaled.tar.zst",
                               library["PREFIX_BYTES"], library["TOTAL_SIGNAL_BYTES"])
        label = pool.submit(library["fetch"], "test_labels.tar.zst", library["LABEL_BYTES"])
        raw_label, label_proof = label.result()
        labels = library["read_labels"](raw_label)
        data, proof = waveform.result()
    if proof != expected["source"] or label_proof != expected["labels"]:
        raise ValueError("The observed archive is not the previously authenticated author test input")
    chosen = selected_centers(data, library, labels, expected)
    trials = {str(shift): summarize([score(record, shift) for record in chosen]) for shift in (0, 1)}
    return dict(preregistered_protocol_sha256=PROTOCOL_SHA, source=proof, labels=label_proof,
                author_test_mother_product=expected["mother_product"], polarization="VH", subswath="IW1",
                crop_count=expected["entirely_read_vh_crops"],
                nominal_support=expected["unique_labels_full_nonzero_64_by_33_support"],
                trials_by_center_shift=trials, detected_ships_scored_on_whole_water=0,
                added_formal_scoring_area_km2=0, training_updates=0)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: {m: v[m] for m in (
        "nominal_full", "nominal_complete_controls", "adjusted_complete_controls", "within_known_burst_pairs")}
        for k, v in result["trials_by_center_shift"].items()}))

