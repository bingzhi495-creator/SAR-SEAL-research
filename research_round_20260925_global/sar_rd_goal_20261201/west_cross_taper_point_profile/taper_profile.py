"""Withheld-pulse rectangular-minus-Hann point response on original West candidates."""

import argparse
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
WIDTH = 64
NFFT = 512
SAMPLES = np.arange(WIDTH)
GRID = np.arange(-24, 25)
TAPER = np.hanning(WIDTH)
ARMS = ("original", "hann_peak", "shifted_profile", "true_profile")


def normalized(power):
    return power / power.sum(axis=-1, keepdims=True)


def profile(signal):
    window = abs(np.fft.fft(signal * TAPER, n=NFFT, axis=-1)[..., GRID])**2
    square = abs(np.fft.fft(signal, n=NFFT, axis=-1)[..., GRID])**2
    h = normalized(window)
    return h[..., 24], normalized(square) - h


PERFECT = profile(np.ones(WIDTH))[1]
SHIFTED = tuple(profile(np.exp(2j * np.pi * f * SAMPLES / WIDTH))[1] for f in (1, -1))


def features(x):
    """Evaluate spectral shape after moving to the training-only Hann peak."""
    a, b = x.reshape(-1, 2, WIDTH).transpose(1, 0, 2)
    all_folds = []
    for source, held, shift in ((a, b, SHIFTED[0]), (b, a, SHIFTED[1])):
        frequency = np.argmax(abs(np.fft.fft(source * TAPER, n=NFFT, axis=-1)), axis=-1) / NFFT
        peak, diff = profile(held * np.exp(-2j * np.pi * frequency[:, None] * SAMPLES))
        null = -np.mean((diff - shift)**2, axis=-1)
        correct = -np.mean((diff - PERFECT)**2, axis=-1)
        all_folds.append(np.column_stack((peak, null, correct)))
    return np.mean(all_folds, axis=0)


def native_api(project):
    path = sys.path[:]
    loaded = set(sys.modules)
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    native = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_complete_rd_fallback/extract_native.py")))
    sys.path[:] = path
    for name in set(sys.modules) - loaded:
        source = getattr(sys.modules[name], "__file__", None)
        if source and any(Path(source).is_relative_to(root) for root in (PUBLIC, project)):
            del sys.modules[name]
    return native


def measure(native, day, calls):
    if day == "20200719":
        return np.full((len(calls), 3), np.nan)
    points = calls[:, 1:].astype(int)
    files, _ = native.radar.raw_paths(day)
    choices, geometry = native.choose_native_crops(day, points, files)
    by_chip = defaultdict(list)
    for i, (key, coords, _, _, _) in choices.items():
        by_chip[key].append((i, coords))
    result = np.full((len(points), 3), np.nan)
    for key, candidates in by_chip.items():
        _, n, _, vh, _ = files[key]
        prm = geometry[key][1]
        raw = np.load(vh, mmap_mode="r", allow_pickle=False)
        indices, coords = zip(*candidates)
        coords = np.asarray(coords)
        _, nominal = native.radar.window_support((prm,), *coords.T, n)
        good = nominal[:, 1]
        trace = native.samples_on_track(raw, prm, coords[good], 128)
        block = trace.reshape(-1, 2, WIDTH)
        ok = np.isfinite(block).all(axis=(1, 2)) & ((np.abs(block)**2).sum(axis=2) > 0).all(axis=1)
        result[np.asarray(indices)[good][ok]] = features(trace[ok])
    return result


def design(calls, value, arm):
    return np.column_stack((calls[:, 0], value[:, arm]))


def fit(r, project, data, native):
    bank = r.engine.open_bank(data, project, "20200724", "train")
    cal = r.engine.original(data, "20200724", "full")
    assert not (set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, cal[:, 1:])))
    selected, roles, _ = r.engine.labelled(data, project, "20200724", bank.calls)
    known = roles > 0
    calls, roles = bank.calls[selected[known]], roles[known]
    values = measure(native, "20200724", calls)
    good = np.isfinite(values).all(axis=1)
    y = roles[good] == 2
    models = []
    for arm in range(3):
        x = design(calls[good], values[good], arm)
        scale = StandardScaler().fit(x)
        clf = LogisticRegression(C=1., class_weight="balanced", max_iter=300).fit(scale.transform(x), y)
        models.append((scale, clf))
    return models, {"20200724": {"ship": int(y.sum()), "explicit_nonship": int((~y).sum()),
                                 "calibration_center_overlap": 0}}


def frames(r, cfar, project, data, day, models, native):
    calls = r.engine.original(data, day, "full")
    values = measure(native, day, calls)
    graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None),
                              day in ("20200719", "20200724"))
    good = np.isfinite(values).all(axis=1)
    out = np.full_like(values, np.nan)
    if good.any():
        for arm, (scale, clf) in enumerate(models):
            out[good, arm] = clf.decision_function(scale.transform(design(calls[good], values[good], arm)))
    print(day, len(calls), int(good.sum()), flush=True)
    return graph, calls, out


def run(project, data, destination):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    native = native_api(project)
    spec = spec_from_file_location("_taper_replay", PUBLIC / "west_rd_path_prominence/path_prominence.py")
    replay = module_from_spec(spec)
    spec.loader.exec_module(replay)
    replay.ARMS = replay.scene.ARMS = ARMS
    replay.HERE = HERE
    replay.fit = lambda r, project, data: fit(r, project, data, native)
    replay.frames = lambda r, cfar, project, data, day, models: frames(r, cfar, project, data, day, models, native)
    replay.run(project, data, destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.verify:
        from hashlib import sha256

        files = ("lock.json", "results.json")
        with TemporaryDirectory(prefix="verify_taper_profile_") as temp:
            dst = Path(temp)
            run(args.project, args.data, dst)
            assert all((dst / name).read_bytes() == (HERE / name).read_bytes() for name in files)
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact": {name: sha256((HERE / name).read_bytes()).hexdigest() for name in files},
        }, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(args.project, args.data, HERE)
