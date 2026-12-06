"""Cross-read a blindly selected local slant center using disjoint native pulse halves."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import runpy
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import fft, fftshift
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
SHIFTS = np.array([0, -8, 8, -16, 16])
MIRRORED = np.array([0, 2, 1, 4, 3])
ARMS = ("attached_center", "held_true", "held_mirror", "same_look_max")
EXPECTED = dict(zip((EARLY[1], *LATE), (79, 123, 335), strict=True))


def load(relative):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / relative)))


def write(path, value):
    path.write_bytes((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def guard(x):
    reference = x.mean(axis=(1, 2), keepdims=True)
    scaled = np.clip(x / reference, 10**-2.4, 10**2.4)
    background = np.quantile(np.concatenate((scaled[:, :, :11], scaled[:, :, 22:]), axis=2), .75, axis=(1, 2))
    center = np.pad(scaled[:, :, 13:20], ((0, 0), (1, 1), (0, 0)), mode="wrap")
    hot = sliding_window_view(center, (3, 3), axis=(1, 2)).mean(axis=(-2, -1)).max(axis=(1, 2))
    return 10*np.log10(hot/background)


def score(crops):
    split = crops.astype(np.complex128).reshape(-1, 2, 64, 65)
    usable = np.isfinite(split).all(axis=(1, 2, 3)) & np.any(split[:, :, 1:-1] != 0, axis=(2, 3)).all(axis=1)
    power = abs(fftshift(fft(split[usable]*np.hanning(64)[None, None, :, None], axis=2, norm="ortho"), axes=2))**2
    if not len(power):
        return np.empty((0, 4)), np.empty((0, 3), bool), usable
    v = np.stack([guard(power[:, :, :, 16+s:49+s].reshape(-1, 64, 33)).reshape(-1, 2)
                  for s in SHIFTS], axis=2)
    choice = np.argmax(v, axis=2)
    i, j = np.arange(len(v))[:, None], np.arange(2)[None, :]
    two = np.stack([v[:, :, 0], v[i, 1-j, choice], v[i, 1-j, MIRRORED[choice]], v[i, j, choice]], axis=2)
    indicators = np.column_stack((choice[:, 0] == choice[:, 1], (choice == 0).all(axis=1),
                                  (choice == 0).any(axis=1)))
    return two.mean(axis=1), indicators, usable


def clusters(ext, reader, r, project, data, day, high, api):
    world, lon, lat, zone = reader.ground_positions(r, project, data, day, high[:, 1:].astype(int))
    product = api[4](project / api[1].get(day, f"later_acquisitions/{day}/reference.json"))["product"]
    tree = cKDTree(world)
    roster = ext.load(data / "native_rd_chart_rerank/derived" / f"{day}_chart.npz")
    mapper = api[10].from_crs(4326, 32600 + zone, always_xy=True).transform
    request = set()
    with roster:
        for chart in roster["ids"].astype(int):
            clat, clon = api[2](project, int(chart), product).T
            corners = np.column_stack(mapper(clon, clat))
            midpoint = corners.mean(axis=0)
            radius = np.linalg.norm(corners-midpoint, axis=1).max()+105
            if tree.query_ball_point(midpoint, radius):
                request.add(int(chart))
    zeros = np.zeros((len(high), 3), bool)
    view = SimpleNamespace(values=np.full((len(high), len(ARMS)), np.nan), indicators=zeros, 
                           room=np.full(len(high), -np.inf), owner=np.full(len(high), np.iinfo(np.int64).max),
                           observed=np.zeros(len(high), bool), product=product, tree=tree, mapper=mapper,
                           lon=lon, lat=lat, request=request)
    return view


def retain(reader, ext, project, view, chart, swath, raw, api):
    header = ext.source_header(project, chart, view.product, swath)
    safes = project / "engineering_local" / "safe_annotations"
    ext.ordinary(safes / view.product / f"IW{swath}.xml")
    parameters = api[8](header, safes, len(raw))
    geo = parameters[0]
    corners = np.column_stack(view.mapper(geo.longitudes, geo.latitudes))
    midpoint = corners.mean(axis=0)
    radius = np.linalg.norm(corners-midpoint, axis=1).max()+100
    ids = np.array(view.tree.query_ball_point(midpoint, radius), dtype=int)
    row, col = api[6](geo, view.lat[ids], view.lon[ids])
    inside = (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
    ids, row, col = ids[inside], row[inside], col[inside]
    if not len(ids):
        return
    center = np.rint(geo.pulse(row)+.5).astype(int)
    x = np.rint(api[7](parameters, center-.5, row, col)[0]).astype(int)
    valid = geo.valid(center, x)
    ids, row, center, x = ids[valid], row[valid], center[valid], x[valid]
    tt, xx, _, _, present = reader.window_parts(geo, center, x, 128, 65)
    room = np.minimum.reduce((row, 511-row, center-64, len(raw)-center-64, x-32, 511-32-x))
    better = (room > view.room[ids]) | ((room == view.room[ids]) & (chart < view.owner[ids]))
    take = np.flatnonzero(present & better)
    for start in range(0, len(take), 16):
        choice = take[start:start+16]
        crop = raw[tt[choice, :, None], xx[choice, None, :]]
        full = np.isfinite(crop).all(axis=(1, 2)) & np.any(crop[:, 1:-1] != 0, axis=(1, 2))
        at = choice[full]
        value, indicators, good = score(crop[full])
        eligible = ids[at[good]]
        view.values[ids[at]] = np.nan
        view.values[eligible] = value
        view.indicators[eligible] = indicators
        view.observed[ids[at]] = True
        view.room[ids[at]] = room[at]
        view.owner[ids[at]] = chart


def stream(reader, ext, project, view, api, days):
    chunk, snapshot, zstandard = api[-3:]
    base = ext.ordinary(project / "intake_local/range_cache/train/range_compressed_rescaled")
    length = int(ext.ordinary(base / "length.txt").read_text())
    for i in range((length + chunk - 1)//chunk):
        ext.ordinary(base / f"{i:05d}.bin")
    source = snapshot(base)
    if source.total != source.limit:
        raise ValueError("Ordinary publisher snapshot incomplete")
    expected = sum(len(view[day].request) for day in days)
    seen, payload = set(), 0
    with zstandard.ZstdDecompressor().stream_reader(source, closefd=False) as contents:
        with tarfile.open(fileobj=contents, mode="r|", bufsize=2**20) as archive:
            for member in archive:
                found = ext.MEMBER.fullmatch(Path(member.name).name)
                if found is None:
                    continue
                _, pol, day, swath, key = found.groups()
                chart = int(key)
                if pol != "vh" or day not in days or chart not in view[day].request:
                    continue
                if chart in seen or not member.isfile() or not 0 < member.size < 16_000_000:
                    raise ValueError("Publisher snapshot did not have a unique suitable VH member")
                item = archive.extractfile(member).read()
                payload += len(item)
                raw = np.load(BytesIO(item), allow_pickle=False)
                if raw.dtype != np.complex64 or raw.ndim != 2 or raw.shape[1] != 512 or not np.isfinite(raw).all():
                    raise ValueError("Invalid real waveform")
                retain(reader, ext, project, view[day], chart, swath, raw, api)
                seen.add(chart)
                if len(seen) == expected:
                    break
    if len(seen) != expected:
        raise ValueError(f"Missing public sources: {len(seen)}/{expected}")
    return {"ordinary_member_count": len(seen), "member_payload_bytes": payload,
            "sequential_compressed_scan_bytes": source.offset, "new_raw_files_written": 0}


def markings(frames, arm=None, cutoff=None):
    result = {}
    for day, (graph, high, scores) in frames.items():
        take = np.ones(len(high), bool) if cutoff is None else (~np.isfinite(scores[:, arm]) | (scores[:,arm]>=cutoff))
        result[day] = graph.mark(high[take])
    return result


def seen(rows):
    return {x[2] for x in rows if x[1] == "tp"}


def counts(rows):
    role = Counter(x[1] for x in rows)
    return {"ships": role.get("tp", 0), "extras": sum(role.get(k, 0) for k in ("duplicate", "unmatched", "explicit_nonship")),
            "roles": dict(role)}


def freeze(early):
    original = markings(early)
    base = {d: seen(rows) for d, rows in original.items()}
    output = {}
    for i, arm in enumerate(ARMS):
        s = early[EARLY[1]][2][:, i]
        finite = np.unique(s[np.isfinite(s)])
        candidate = [None,*finite.tolist(),float(np.nextafter(finite[-1],np.inf))] if len(finite) else [None]
        eligible = []
        for bound in candidate:
            here = markings(early, i, bound)
            if all(base[d] <= seen(v) for d, v in here.items()):
                cost = sum(counts(rows)["extras"] for rows in here.values())
                eligible.append((cost, bound is not None, bound))
        best = min(eligible)
        output[arm] = {"frozen_guard_gate": best[2], "early_aggregate_extra": best[0],
                       "allowable_guard_candidates": len(eligible), "threshold_options": len(candidate)}
    return output, {d: counts(rows) for d, rows in original.items()}


def late_points(rows, strict):
    all_rows = [r for daily in rows.values() for r in daily]
    score = sorted((float(x[0]) for x in all_rows if x[1] == "tp"), reverse=True)
    cut = score[131] if len(score) >= 132 else None
    comparable = [x for x in all_rows if x[0]>=cut] if cut is not None else []
    equal = counts(comparable) if cut is not None else None
    return {"original_high_by_day": {d: counts(v) for d, v in rows.items()}, "high": counts(all_rows),
            "strict": counts([x for x in all_rows if x[0]>=strict]), "first_reaching_132": equal}


def reassociate(r, cfar, data, project, candidates, view, days):
    result = {}
    for day in days:
        whole, high = candidates[day]
        score = view[day].values if day in view else np.full((len(high), 4), np.nan)
        result[day] = cfar.attach(r, data, project, day, "full", (whole, high, score), day in EARLY)
    return result


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(PUBLIC/"west_short_cnn_scene"),*(str(project / p) for p in (
        "tools_local", "power_rd_projection", "local_rd_input", ""))]
    ext = load("west_native_window_transfer/extract.py")
    # The archived stream and engine have different flat audit/measure modules.
    before = sys.path[:]
    original_modules = set(sys.modules)
    api = ext.bind(project)
    for name in set(sys.modules)-original_modules:
        earlier = getattr(sys.modules[name],"__file__",None)
        if earlier and any(Path(earlier).is_relative_to(root) for root in (PUBLIC, project)):
            del sys.modules[name]
    sys.path[:] = before
    import vh_reader as reader
    cfar = load("west_joshi_rd_cfar_baseline/cfar.py")
    r = load("rd_native_spectral_filter/rd_filter.py")
    original = r.engine.audit.read(PUBLIC/"paired_dense_teacher"/"thresholds.json")["locks"]["ordinary"]
    assert original["cal_recall80"] == r.CUT
    candidates = {}
    for day in (*EARLY,*LATE):
        whole = r.engine.original(data, day, "full")
        candidates[day] = whole, whole[whole[:, 0]>=r.CUT]
    view = {d:clusters(ext,reader,r,project,data,d,candidates[d][1],api) for d in (EARLY[1],*LATE)}
    raw_early = stream(reader,ext,project,view,api,(EARLY[1],))
    early = reassociate(r,cfar,data,project,candidates,view,EARLY)
    frozen, cal_exact = freeze(early)
    assert sum(x["ships"] for x in cal_exact.values())==71 and sum(x["extras"] for x in cal_exact.values())==316
    write(output/"lock.json", {"protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                             "calibration_original":cal_exact, "locked_gates":frozen,
                             "all_days_original_candidate_counts":{d:len(v[0]) for d,v in candidates.items()},
                             "ordinary_archive_early":raw_early, "late_roles_read_before_gate_lock":False})
    print("July gates locked:", frozen, "early complete", int(view[EARLY[1]].observed.sum()), flush=True)
    raw_late = stream(reader,ext,project,view,api,LATE)
    late = reassociate(r,cfar,data,project,candidates,view,LATE)
    baseline = late_points(markings(late),original["cal_strict"])
    assert baseline["high"]["ships"]==136 and baseline["high"]["extras"]==631
    late_result = {arm:late_points(markings(late,i,frozen[arm]["frozen_guard_gate"]),original["cal_strict"])
                   for i,arm in enumerate(ARMS)}
    diagnostics = {}
    for day,(graph,high,x) in late.items():
        markers = np.asarray([row[1] for row in graph.mark(high)])
        ready = np.isfinite(x).all(axis=1)
        known = ready & np.isin(markers,["tp","explicit_nonship"])
        values = view[day].indicators[ready]
        diagnostics[day]={"supported_roles":dict(Counter(markers[ready])),
                          "fallback_roles":dict(Counter(markers[~ready])),
                          "same_shifts_both_halves":int(values[:,0].sum()), "both_zero":int(values[:,1].sum()),
                          "one_or_both_zero":int(values[:,2].sum()),
                          "same_supported_known_auc":{arm:float(roc_auc_score(markers[known]=="tp",x[known,i]))
                                                      for i,arm in enumerate(ARMS)}}
    coverage = {d:{"reference_128x65":EXPECTED[d],"ordinary_rectangle":int(v.observed.sum()),
                   "both_halves_usable":int(np.isfinite(v.values).all(axis=1).sum())} for d,v in view.items()}
    write(output/"results.json", {"same_score_no_move_no_new_proposals":True,"original":baseline,
                                 "late":late_result,"late_site_diagnostics":diagnostics,
                                 "coverage":coverage,"late_ordinary_archive":raw_late,
                                 "trained_new_model_or_scored_confirmation":False})
    print("Coverage",coverage,"Late high",{a:m["high"] for a,m in late_result.items()},flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if args.verify:
        with TemporaryDirectory(prefix="verify_slant_gate_",dir=HERE) as work:
            fresh=Path(work)
            run(args.project,args.data,fresh)
            files=("lock.json","results.json")
            if any((fresh/n).read_bytes()!=(HERE/n).read_bytes() for n in files):
                raise ValueError("Independent repeat differs")
        write(HERE/"verification.json", {"byte_identical_independent_replay":True,
              "sha256":{n:sha256((HERE/n).read_bytes()).hexdigest() for n in (*files,"study.py")}})
    else:
        run(args.project,args.data,HERE)


if __name__ == "__main__":
    main()
