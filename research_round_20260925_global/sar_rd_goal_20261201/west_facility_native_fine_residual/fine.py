"""Cross-half facility cancellation and sub-bin protection using the same real pulses."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "west_facility_current_native_rd"
spec = spec_from_file_location("facility_prior", PRIOR / "study.py")
previous = module_from_spec(spec)
spec.loader.exec_module(previous)
ARMS = ("fine_frequency", "held_facility", "held_shifted_facility")


def detect(signal):
    values = np.asarray(signal, dtype=np.complex128)
    if values.ndim != 2 or values.shape[-1] not in previous.WIDTHS:
        raise ValueError("Unexpected common measured aperture length")
    n, pulses = values.shape
    half = pulses // 2
    taper = np.hanning(half)
    frequency = np.r_[0, -np.arange(4, 13), np.arange(4, 13)] / (4 * half)
    harmonics = np.exp(-2j * np.pi * np.arange(half)[:, None] * frequency)
    windows = values.reshape(n, 2, half)
    numerator = abs((windows * taper) @ harmonics) ** 2
    denominator = (abs(windows) ** 2) @ taper * taper.sum()
    c = np.divide(numerator, denominator[..., None], out=np.zeros_like(numerator),
                  where=denominator[..., None] > 0.)
    close = c[..., 1:]
    return ((close >= .20) & (close >= previous.GAIN * c[..., :1])).all(1).any(1)


def residual(observation, facility, *, shift):
    taper = 1.05
    values = np.asarray(observation, dtype=np.complex128).reshape(2, -1)
    reference = np.asarray(facility, dtype=np.complex128)
    if shift:
        reference = reference * np.exp(2j * np.pi * np.arange(len(reference)) / 8)
    reference = reference.reshape(values.shape)
    scale = np.sum(abs(reference) ** 2, axis=1) * taper
    dot = (reference.conj() * values).sum(1)
    fit = np.divide(dot, scale, out=np.zeros_like(dot), where=scale > 0)
    return (values - fit[::-1, None] * reference).ravel()


def analyze(aligned, facility_in_candidate_frame):
    candidate = aligned[0]
    forms = np.stack((candidate, residual(candidate, facility_in_candidate_frame, shift=False),
                      residual(candidate, facility_in_candidate_frame, shift=True)))
    return np.r_[previous.evidence(aligned[None])[0], detect(forms)]


def run(project, data, output):
    stack = runpy.run_path(str(previous.STACK / "study.py"))
    history = runpy.run_path(str(previous.HISTORY / "study.py"))
    historic = runpy.run_path(str(history["CATALOGUE"]))["catalogue"](project.resolve())
    prox = runpy.run_path(str(previous.SITES / "facility.py"))
    shared = runpy.run_path(str(previous.SOURCE / "study.py"))
    parent_mask = runpy.run_path(str(previous.SAFE / "study.py"))["parent_sample"]
    reader = shared["reader"]()
    protocol = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()

    def observe(phase, r, cfar, frames, cuts, n, area):
        early = phase == "calibration"
        file = previous.FILES[not early]
        prior = json.loads((PRIOR / file).read_bytes())
        catalogue = runpy.run_path(str(previous.PUBLIC / "west_facility_conditional/catalog.py"))
        catalogue["catalogue"].__globals__["get"] = prox["read_json"]
        baseline, station_only, support = {}, {}, {}
        arms = {arm: {} for arm in ARMS}
        cut = cuts["stacked"]
        for day, (graph, score, rejected) in frames.items():
            calls = score["stacked"]
            history_flags, _ = history["history_masks"](
                historic[0], historic[2], {"real":historic[1]}, graph.positions)
            admitted = (calls[:, 0] >= cut) & ~rejected["either"] & ~history_flags["real"][1]
            high = calls[admitted]
            near, pairs, zone, transform, sites, product = previous.compact_sites(
                catalogue, r, project, data, day, high)
            widths, flags, separation = previous.measure(
                r, reader, parent_mask, project, day, pairs, zone, transform, product,
                analyze=analyze, columns=6)
            marks = graph.mark(high)
            baseline[day] = marks
            roles_by_id = {row[3]: row[1] for row in marks}
            roles = np.asarray([roles_by_id[graph.order[tuple(row[1:])]] for row in high[near]])
            original = previous.group_summary(roles, widths, flags[:, :3], separation)
            assert original == prior["by_day"][day]
            static = flags[:, 0]
            drop = near.copy()
            drop[near] = static
            station_only[day] = graph.mark(high[~drop])
            counts = {}
            for i, arm in enumerate(ARMS):
                protects = flags[:, 3 + i]
                drop = near.copy()
                drop[near] = static & ~protects
                arms[arm][day] = graph.mark(high[~drop])
                counts[arm] = dict(protect=dict(Counter(roles[protects].tolist())),
                                   restores=dict(Counter(roles[static & protects].tolist())))
            support[day] = counts
            print(phase, day, counts, flush=True)
        score = shared["score"]
        base = score(r, cfar, baseline, baseline, cut, n, area)
        station = score(r, cfar, station_only, baseline, cut, n, area)
        assert base == prior["baseline"] and station == prior["fixed_rules"]["station_only"]
        result = {a: score(r, cfar, marks, baseline, cut, n, area) for a, marks in arms.items()}
        lock = output / previous.FILES[0]
        record = dict(protocol_sha256=protocol, station_baseline=station, baseline=base, by_day=support,
                      fixed=result, formal_confirmation_scored=False, original_roles_support_and_static_exact=True)
        if early:
            chosen = {a: a if value["point"]["fp"] < base["point"]["fp"] and not any(value["lost"].values())
                      else "history" for a, value in result.items()}
            record.update(selected=chosen, late_opened_before_lock=False)
        else:
            chosen = json.loads(lock.read_bytes())["selected"]
            record.update(selected=chosen, lock_sha256=sha256(lock.read_bytes()).hexdigest(),
                          frozen={a: base if name == "history" else result[a] for a, name in chosen.items()})
        r.engine.save(output / file, record)
        print(phase, chosen, {a: (value["point"]["tp"], value["point"]["fp"])
                              for a, value in result.items()}, flush=True)

    with TemporaryDirectory(prefix="west_facility_fine_stack_", dir=data) as sc:
        stack["run"](project, data, Path(sc), observer=observe)
        assert all((Path(sc) / name).read_bytes() == (previous.STACK / name).read_bytes() for name in previous.FILES)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in previous.FILES):
        raise FileExistsError("Existing receipts do not match selected mode")
    with TemporaryDirectory(prefix="west_facility_fine_", dir=args.data) as sc:
        work = Path(sc)
        run(args.project, args.data, work)
        for name in previous.FILES:
            item = work / name
            if args.verify:
                assert item.read_bytes() == (HERE / name).read_bytes(), name
            else:
                item.replace(HERE / name)
    if args.verify:
        proof = dict(byte_exact={name: sha256((HERE / name).read_bytes()).hexdigest()
                                 for name in previous.FILES}, formal_confirmation_scored=False)
        (HERE / "verification.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
