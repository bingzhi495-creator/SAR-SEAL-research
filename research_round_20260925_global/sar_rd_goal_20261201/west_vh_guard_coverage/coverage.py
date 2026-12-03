"""Try a single-polarization 128 by 33 guard on ordinary scene proposals."""
import argparse
import json
from hashlib import sha256
from math import ceil
from pathlib import Path
import re
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SAMPLES = np.arange(-16, 17)
PULSES = np.arange(-64, 64)
TAPER = np.hanning(128)[None, :, None]
DATES = ("20200719", "20200724", "20200824", "20200910")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def score_signals(samples, guard):
    p = abs(np.fft.fftshift(np.fft.fft(samples * TAPER, axis=1, norm="ortho"), axes=1)) ** 2
    mean = p.mean(axis=(1, 2))
    good = np.isfinite(p).all(axis=(1, 2)) & (mean > 0)
    out = np.full(len(p), np.nan)
    rela = np.maximum(p[good] / mean[good, None, None], 1e-12)
    normalized = (np.clip(10 * np.log10(rela), -24., 24.) / 24.).astype(np.float32)
    out[good] = guard(normalized)[1]
    return out


def source_dir(project, day):
    if day == DATES[0]:
        return project / "third_development_signal/additional/20200719/private/native"
    return project / "later_acquisitions" / day / "private/native"


def geometry_on_ground(r, project, data, day, points):
    if day in DATES[:2]:
        _, grid = r.engine.references(project, data, day)
        origin, zone = grid.origin, grid.zone
    else:
        origin = r.engine.audit.origin(data, day, r.engine.original(data, day, "full"))
        zone = 31
    from early_reference import inverse_utm, utm
    world = r.engine.audit.points(np.c_[np.zeros(len(points)), points], origin)
    lat, lon = inverse_utm(world, zone).T
    return world, lon, lat, zone, utm


def complete_views(geo, raw_rows, cent, col):
    tt = cent[:, None] + PULSES
    xx = col[:, None] + SAMPLES
    n = len(tt)
    out = (tt[:, 0] >= 0) & (tt[:, -1] < raw_rows) & (xx[:, 0] >= 0) & (xx[:, -1] < 512)
    for start in range(0, n, 48):
        sl = slice(start, start + 48)
        out[sl] &= geo.valid(tt[sl, :, None], xx[sl, None, :]).all(axis=(1, 2))
    return out


def measure(r, project, data, day, positions, guard):
    world, lon, lat, zone, utm = geometry_on_ground(r, project, data, day, positions)
    tree = cKDTree(world)
    native = r.native.radar
    margin = np.full(len(world), -np.inf)
    observations = np.full(len(world), np.nan)
    source_chips = 0
    pattern = re.compile(native.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
    for fp in sorted(source_dir(project, day).glob("*-vh-*-VD_*_rescaled.npy")):
        name = pattern.fullmatch(fp.name)
        if name is None:
            raise ValueError("unexpected ordinary VH name")
        xml = fp.with_name(f"DB_OPENSAR_VD_{name[7]}.xml")
        head = ElementTree.parse(xml).getroot()
        product = head.findtext("SARData/SARProduct")
        assert product.split("_")[5][:8] == day
        raw = np.load(fp, mmap_mode="r", allow_pickle=False)
        assert raw.ndim == 2 and raw.shape[1] == 512 and raw.dtype == np.complex64
        par = native.sensor_parameters(head, native.SAFE[1], len(raw))
        geo = par[0]
        corner = utm(geo.longitudes, geo.latitudes, zone)
        middle = corner.mean(axis=0)
        ids = np.asarray(tree.query_ball_point(middle, np.linalg.norm(corner - middle, axis=1).max() + 100), dtype=int)
        source_chips += 1
        if not ids.size:
            continue
        row, col = native.inverse_bilinear(geo, lat[ids], lon[ids])
        inside = (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
        ids, row, col = ids[inside], row[inside], col[inside]
        if not ids.size:
            continue
        center = np.rint(geo.pulse(row) + .5).astype(int)
        column, _, _ = native.phase_coordinates(par, center - .5, row, col)
        col = np.rint(column).astype(int)
        room = np.minimum.reduce([row, 511-row, center-64, len(raw)-center-64, col-16, 495-col])
        prefer = room > margin[ids]
        prefer &= complete_views(geo, len(raw), center, col)
        ids, center, col, room = ids[prefer], center[prefer], col[prefer], room[prefer]
        for i in range(0, len(ids), 32):
            sl = slice(i, i + 32)
            samples = raw[center[sl, None, None]+PULSES[None, :, None],
                          col[sl, None, None]+SAMPLES[None, None, :]].astype(np.complex128)
            vals = score_signals(samples, guard)
            ok = np.isfinite(vals)
            observations[ids[sl][ok]] = vals[ok]
            margin[ids[sl][ok]] = room[sl][ok]
    assert source_chips > 0
    return observations, source_chips


def prepare(r, cfar, project, data, day, scopes, guard):
    originals = {scope:r.engine.original(data, day, scope) for scope in scopes}
    positions, inv = np.unique(np.vstack([a[:, 1:] for a in originals.values()]).astype(int),
                               axis=0, return_inverse=True)
    obs, n_chips = measure(r, project, data, day, positions, guard)
    result = {}
    start = 0
    for scope, a in originals.items():
        indexes = inv[start:start+len(a)]
        np.testing.assert_array_equal(a[:, 1:], positions[indexes])
        scores = obs[indexes]
        graph, _, _ = cfar.attach(r, data, project, day, scope, (a, a, scores), day in DATES[:2])
        result[scope] = graph, a, scores
        start += len(a)
    print(day, "complete", int(np.isfinite(obs).sum()), "/", len(obs), "from", n_chips, flush=True)
    return result, n_chips


def rank(r, frames, mode="original", veto=None, admit=None):
    out = {}
    for day, (graph, calls, guard) in frames.items():
        known = np.isfinite(guard)
        high = calls[:, 0] >= r.CUT
        if mode in ("original", "guard"):
            keep = known & high
            rows = calls[keep].copy()
            if mode == "guard":
                rows[:, 0] = guard[keep]
        else:
            keep = high if veto is None else high & (~known | (guard >= veto))
            if admit is not None:
                keep |= (~high & known & (guard >= admit))
            rows = calls[keep]
        out[day] = graph.mark(rows)
    return r.engine.rank_inputs(out)


def capacity(graph, calls, allowed):
    """Maximum object associations, allowing optimal candidate-to-reference matching."""
    row, col = [], []
    for i, coord in enumerate(calls[allowed, 1:]):
        refs, _ = graph.neighbors[graph.order[tuple(coord)]]
        row.extend([i] * len(refs))
        col.extend(refs)
    matrix = csr_matrix((np.ones(len(row)), (row, col)),
                        shape=(int(allowed.sum()), len(graph.events)))
    return int(np.count_nonzero(maximum_bipartite_matching(matrix, perm_type="column") >= 0))


def matched(r, cfar, ranked, hits, n, area):
    _, cut = cfar.prefix_metrics(ranked, hits)
    return r.engine.earlier_score.snapshot(ranked, cut, n, area)


def quant(values, ticks):
    return sorted(set(float(x) for x in np.quantile(values, ticks)))


def preserve(candidate, original):
    return all(candidate["days"][d].get("tp", 0) >= v["tp"] for d, v in original["days"].items())


def freeze(r, cfar, frames):
    season, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    api = r.engine.earlier_score
    original = rank(r, frames, "veto")
    base = api.snapshot(original, r.CUT, season, area)
    assert [base["days"][d]["tp"] for d in DATES[:2]] == [22, 49]
    common = api.snapshot(rank(r, frames), r.CUT, season, area)["tp"]
    target = ceil(.8 * common)
    conditional = {name: matched(r, cfar, rank(r, frames, name), target, season, area)
                   for name in ("original", "guard")}
    assert all(x is not None for x in conditional.values())

    def full_recall(veto=None, admit=None):
        rows = rank(r, frames, "veto", veto, admit)
        cut = r.CUT if admit is None else min(x[0] for marks in rows.values() for x in marks)
        return api.snapshot(rows, cut, season, area)

    high = np.concatenate([g[np.isfinite(g) & (a[:, 0]>=r.CUT)] for _, a, g in frames.values()])
    low = np.concatenate([g[np.isfinite(g) & (a[:, 0]<r.CUT)] for _, a, g in frames.values()])
    veto_trials = [(None, base)] + [(k, full_recall(k)) for k in quant(high, np.linspace(0, 1, 21))]
    gate, vetted = min(((k,v) for k,v in veto_trials if preserve(v,base)),
                       key=lambda x:(x[1]["fp"], x[0] is not None, x[0] or 0.))
    promotions = [(None, vetted)]
    for k in quant(low, (.90,.95,.975,.99,1)):
        p = full_recall(gate, k)
        if p["fp"] <= base["fp"] and preserve(p, base):
            promotions.append((k,p))
    rescue, frozen = min(promotions, key=lambda x:(-x[1]["tp"],x[1]["fp"],x[0] is not None))
    return dict(original=base, high_support_ships=common, target=target, condition=conditional,
                veto=gate, veto_calibration=vetted, admit=rescue, combined_calibration=frozen,
                protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"), formal_confirmation_scored=False,
                late_reference_read_before_freeze=False)


def evaluate(r, cfar, frames, lock, n, area):
    api = r.engine.earlier_score
    cap = {}
    for day, (graph, candidates, guard) in frames.items():
        ready = np.isfinite(guard)
        high = candidates[:, 0] >= r.CUT
        cap[day] = dict(proposals=len(candidates), high=int(high.sum()), measured=int(ready.sum()),
                        measured_high=int((high & ready).sum()), optimal_high=capacity(graph,candidates,high),
                        optimal_measured_high=capacity(graph,candidates,high & ready),
                        optimal_measured_all=capacity(graph,candidates,ready),
                        optimal_original_all=capacity(graph,candidates,np.ones(len(candidates),bool)))
    base = api.snapshot(rank(r, frames, "veto"), r.CUT, n, area)
    vetted = api.snapshot(rank(r, frames, "veto", lock["veto"]), r.CUT, n, area)
    combined = rank(r, frames, "veto", lock["veto"], lock["admit"])
    combined_cut = min(x[0] for rows in combined.values() for x in rows) if lock["admit"] is not None else r.CUT
    full = api.snapshot(combined, combined_cut, n, area)
    visible = sum(x["optimal_measured_high"] for x in cap.values())
    comparison = {}
    for name in ("original", "guard"):
        rows = rank(r, frames, name)
        stat = api.summarize(rows,n,area)
        comparison[name] = dict(
            pooled_ap=cfar.prefix_metrics(rows, 1)[0],
            locked=api.snapshot(rows,lock["condition"][name]["threshold"],n,area),
            matched_80=matched(r,cfar,rows,ceil(.8*visible),n,area),
            matched_100=matched(r,cfar,rows,100,n,area),
            hindsight_area=api.snapshot(rows, stat["area"],n,area))
    return dict(area_km2=area, reference_ships=n, capacity=cap, original=base, veto=vetted,
                combined=full, conditional=comparison)


def run(project, data, output):
    sys.path[:0] = [str(project / s) for s in ("tools_local","power_rd_projection","")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    guard = runpy.run_path(str(PUBLIC/"native_rd_parent_teacher/models.py"))["guard_scores"]
    assert tuple(r.wind["EARLY"]) + tuple(r.wind["LATE"]) == DATES
    early, sources = {}, {}
    for day in DATES[:2]:
        groups, sources[day] = prepare(r, cfar, project, data, day, ("full",), guard)
        early[day] = groups["full"]
    lock = freeze(r, cfar, early)
    lock["distinct_ordinary_chips_before_late"] = sources.copy()
    r.engine.save(output/"lock.json", lock)
    print("Frozen on July only",lock["high_support_ships"],lock["veto"],lock["admit"],flush=True)
    late = {}
    for day in DATES[2:]:
        late[day], sources[day] = prepare(r, cfar, project, data, day, tuple(r.engine.SCOPES), guard)
    results = {scope:evaluate(r, cfar, {day:x[scope] for day,x in late.items()},lock,ships,area)
               for scope,(area,ships) in r.engine.SCOPES.items()}
    assert (results["full"]["original"]["tp"],results["full"]["original"]["fp"]) == (136,631)
    r.engine.save(output/"results.json",dict(lock_sha256=digest(output/"lock.json"),scopes=results,
                  source_chips= sources, formal_confirmation_scored=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="west_vh_guard_verify_") as d:
            check = Path(d)
            run(a.project, a.data, check)
            files = ("lock.json", "results.json")
            assert all((check/s).read_bytes() == (HERE/s).read_bytes() for s in files)
            hashes = {s:digest(HERE/s) for s in files}
            (HERE/"verification.json").write_text(json.dumps(dict(
                byte_replay=hashes, ordinary_vh_only=True, formal_confirmation_scored=False
            ), indent=2)+"\n", encoding="utf-8")
            print("Identical lock and results", *hashes.values())
    else:
        assert not (HERE/"lock.json").exists()
        run(a.project, a.data, HERE)

