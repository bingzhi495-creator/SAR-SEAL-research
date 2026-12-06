"""Fit short and long spectral readouts on identical author object identities."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from xml.etree import ElementTree as ET

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SOURCE = PUBLIC / "rd_disjoint_spectral_rank"
UPSTREAM = PUBLIC / "west_mixed_spectral_frozen/model.py"
ARMS = ("brightness", "zero", "average")
REGIMES = {"short_64": 64, "matched_128": 128}


def feature_sets(wave):
    """Compare time-resolved and averaged spectra on true 64- or 128-pulse windows."""
    if (wave.shape not in {(64, 33), (128, 33)} or not np.iscomplexobj(wave)
            or not np.isfinite(wave).all()):
        raise ValueError("Expected a finite complex 64×33 or 128×33 window")
    length = len(wave)
    center = (length - 64) // 2
    signal = wave[center:center+64]
    power = abs(np.fft.fft(signal * np.hanning(64)[:, None], axis=0, norm="ortho")) ** 2
    inner = np.quantile(power[:, 8:25], .95)
    outer = np.median(np.concatenate((power[:, :8], power[:, 25:]), axis=1))
    floor = max(float(power.max()) * 1e-12, 1e-300)
    brightness = 10 * np.log10((inner + floor) / (outer + floor))
    guard = length // 32
    time = (length - 2 * guard) // 3
    phases = wave[guard:-guard].reshape(3, time, 33).astype(np.complex128)
    power = abs(np.fft.fft(phases * np.hanning(time)[None, :, None], axis=1, norm="ortho")) ** 2

    def features(views):
        core = views[:, :, 8:25].mean(axis=2)
        outside = np.concatenate((views[:, :, :8], views[:, :, 25:]), axis=2).mean(axis=2)
        excess = np.maximum(core - outside, 0)
        norm = excess.sum(axis=1, keepdims=True)
        spectra = np.divide(excess, norm, out=np.full_like(excess, 1/time), where=norm > 0)
        concentration = [float(np.sum(f*f)) for f in spectra]
        similarity = [float(np.sqrt(spectra[a]*spectra[b]).sum()) for a,b in ((0,1),(1,2),(0,2))]
        integrated = core.sum(axis=1)
        floor = max(float(integrated.max()) * 1e-12, 1e-300)
        envelopes = [float(np.log((integrated[k]+floor)/(integrated[1]+floor))) for k in (0,2)]
        return np.array([brightness, *concentration, *similarity, *envelopes])

    return {"brightness": np.array([brightness]), "zero": features(power),
            "average": features(np.broadcast_to(power.mean(axis=0), power.shape))}


def strict_signal(path, label, obj, safe_root):
    from rc_geolocation import ChipGeometry

    signal = np.load(path, mmap_mode="r", allow_pickle=False)
    if signal.ndim != 2 or signal.dtype != np.complex64 or signal.shape[1] != 512:
        raise ValueError("Expected an ordinary author's VH array")
    geometry = ChipGeometry.from_metadata(label, safe_root, signal.shape)
    c = obj.find("Centroid_Position")
    row = float(c.findtext("Scene_Line")) - 1
    col = float(c.findtext("Scene_Sample")) - 1
    t, r = np.floor(np.array([geometry.pulse(row), col])+.5).astype(int)
    slow, fast = np.arange(t-64,t+64), np.arange(r-16,r+17)
    if not geometry.valid(slow[:, None], fast[None, :]).all():
        return None, False
    x = np.asarray(signal[slow[0]:slow[-1]+1, fast[0]:fast[-1]+1])
    if x.shape != (128, 33) or not np.isfinite(x).all():
        return None, True
    for view in (x, x[32:96]):
        nonzero = view != 0
        if not (nonzero.any(axis=0).all() and nonzero.any(axis=1).all()):
            return None, True
    return x.copy(), True


def training(project, data, isolation):
    sys.path.insert(0, str(PUBLIC / "native_rd_crop_classification"))
    from prepare import census, native_locations

    expected = json.loads((UPSTREAM.parent / "fit_verification.json").read_bytes())
    _, admission = census(project)
    candidates = native_locations(project, data)
    picked = {}
    for chart in sorted(admission, key=int):
        detail = admission[chart]
        if chart not in candidates or any(key[-1] == detail["day"] for key in isolation["HELD"]):
            continue
        source = ET.parse(project / "intake_local/full_labels/train" / f"DB_OPENSAR_VD_{chart}.xml").getroot()
        product = source.findtext("SARData/SARProduct")
        key = isolation["acquisition"](product)
        if key in isolation["HELD"]:
            raise ValueError("Evaluation acquisition leaked past the initial date filter")
        obj, = source.findall(".//List_of_ships/Ship")
        signal, geometry = strict_signal(candidates[chart], source, obj, project / "engineering_local/safe_annotations")
        if not geometry:
            continue
        witness = (product, detail["event"])
        priority = (detail["margin"], -int(chart))
        if witness not in picked or priority > picked[witness][0]:
            picked[witness] = (priority, key, product, detail["swath"], detail["label"], signal)
    groups = defaultdict(list)
    original_eligible = defaultdict(list)
    for _, key, product, swath, role, signal in picked.values():
        original_eligible[key].append((product,swath,role,{}))
        if signal is not None:
            groups[key].append((product, swath, role, signal))
    if isolation["product_receipt"](original_eligible) != expected["training_by_acquisition"] or len(groups) != 8:
        raise ValueError("Failed to reconstruct the original eight-acquisition cohort before finite observation checks")
    audit = isolation["product_receipt"](groups)
    return groups, audit


def fit_width(raw_groups, width, api, isolation):
    groups = {}
    for key, rows in raw_groups.items():
        groups[key] = []
        for product, swath, role, waveform in rows:
            start = (128-width)//2
            features = feature_sets(waveform[start:start+width])
            groups[key].append((product, swath, role, features))
    all_rows = [row for rows in groups.values() for row in rows]
    models = {}
    audit = {}
    for arm in ARMS:
        folds = []
        for key, test in groups.items():
            train = [row for parent, rows in groups.items() if parent != key for row in rows]
            _, model = api["fit"](train, arm)
            folds.extend(zip(api["score"](test, arm, model), [row[2] for row in test]))
        scores, roles = np.asarray(folds).T
        cut = api["recall80"](roles, scores)
        weight, model = api["fit"](all_rows, arm)
        models[arm] = (model, cut)
        gauge = (scores >= cut)
        audit[arm] = dict(threshold=cut, fit_sha256=sha256(weight.astype("<f8").tobytes()).hexdigest(),
                          fitted_identities=isolation["populations"](all_rows), folded_acquisitions=len(groups),
                          selected_from_oof_ships=int((gauge & (roles == 1)).sum()),
                          selected_from_oof_explicit_nonships=int((gauge & (roles == 0)).sum()))
    return models, audit


def predictions(project, data):
    isolation = runpy.run_path(str(UPSTREAM))
    api = runpy.run_path(str(SOURCE / "study.py"))
    raw_groups, audit = training(project, data, isolation)
    models, details = {}, {}
    for name, width in REGIMES.items():
        models[name], details[name] = fit_width(raw_groups, width, api, isolation)
    if details["short_64"]["brightness"] != details["matched_128"]["brightness"]:
        raise ValueError("Nested windows changed the common 64-pulse brightness control")
    return models, dict(training_by_acquisition=audit, models=details,
                        same_labels_and_acquisitions=True, formal_confirmation_scored=False)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("project", "data", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    _, ledger = predictions(args.project, args.data)
    args.output.write_bytes((json.dumps(ledger, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
