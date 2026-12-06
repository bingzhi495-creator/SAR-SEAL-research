"""Measure fixed short and long raw Sentinel‑1 apertures at a dated civilian buoy."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import numpy as np

from steer import powers

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "adriatic_e1_buoy_native"
sys.path.insert(0, str(OLD))
import study as old

m = old.m
TRACKED = "signed_tracked"
OPPOSITE = "opposite_tracked"
CENTER = "signed_center"
APERTURES = ("leading64", "inherited64", "trailing64", "continuous256")
RAW_LIMIT = 12_000_000
GRD_LIMIT = 12_000_000


def coordinates(window, site, h, orbit, aux, packets):
    t = np.asarray([(m.instrument.utc(q) - m.DAY).total_seconds() for q in packets[window]])
    cfg = m.physical(site["grid"], h["packet"], h["swath"], aux)
    dt, fs, origin, fc, _ = cfg
    xyz = site["xyz"].reshape(-1, 3)
    col, freq = map(np.array, zip(*(m.coordinates(xyz, v, orbit, dt, fs, origin, fc)
                                    for v in t), strict=True))
    mid_col, mid_f = m.coordinates(xyz, (t[0] + t[-1]) / 2., orbit, dt, fs, origin, fc)
    return dict(time=t, col=col, freq=freq, mid_col=mid_col, mid_f=mid_f)


def candidate_fields(signal, params, first_column, pri, fft_baseline):
    col, mid_col = params["col"] - first_column, params["mid_col"] - first_column
    values = powers(signal, col, params["freq"], params["time"], mid_col, params["mid_f"])
    window = np.hanning(len(signal))
    aperture = signal * window[:, None]
    rc_energy = float(np.sum(np.abs(aperture)**2))
    if fft_baseline:
        rd = np.abs(np.fft.fftshift(np.fft.fft(aperture, axis=0, norm="ortho"), axes=0))**2
        en = abs(rd.sum() - rc_energy) / rc_energy
        if en > 1e-12:
            raise ValueError("Range/Doppler energy mismatch")
        j = np.floor(mid_col).astype(int)
        v = mid_col - j

        def field(f):
            n = len(signal)
            x = f * pri * n + n / 2
            k = np.floor(x).astype(int)
            a = x - k
            lo = (1 - a) * rd[k % n, j] + a * rd[(k + 1) % n, j]
            hi = (1 - a) * rd[k % n, j + 1] + a * rd[(k + 1) % n, j + 1]
            return (1 - v) * lo + v * hi

        avg = rd.mean(0)
        values.update(legacy_signed=field(params["mid_f"]), legacy_opposite=field(-params["mid_f"]),
                      legacy_frequency_mean=(1 - v) * avg[j] + v * avg[j + 1])
    else:
        en = None
    return values, en


def pooled(fields, support):
    values = {key: np.asarray(value).reshape(15, 15) for key, value in fields.items()}
    bg = {key: float(np.median(value[support & m.RING])) for key, value in values.items()}
    core = support[6:9, 6:9]
    readings = {key: np.array([value[7, 7], value[6:9, 6:9][core].max()])
                for key, value in values.items()}
    if any(bg[key] <= 0 or np.any(value <= 0) for key, value in readings.items()):
        raise ValueError("Degenerate response or background")
    contrast = {key: (10 * np.log10(value / bg[key])).tolist() for key, value in readings.items()}
    return contrast, readings, bg


def summarize(rows):
    contrast = [r[0] for r in rows]
    pooled = {}
    for arm in contrast[0]:
        a = np.array([r[arm] for r in contrast])
        pooled[arm] = [{ "anchor_db": float(a[0, i]),
                         "displaced_range_db": [float(a[1:, i].min()), float(a[1:, i].max())],
                         "anchor_minus_displaced_median_db": float(a[0, i] - np.median(a[1:, i])),
                         "anchor_exceeds_displaced": int(np.sum(a[0, i] > a[1:, i])) }
                       for i in range(2)]
    powers0, bg = rows[0][1:]
    gain = lambda a, b: (10 * np.log10(np.asarray(a) / np.asarray(b))).tolist()
    delta = {arm: np.array(contrast[0][TRACKED]) - contrast[0][arm]
             for arm in (CENTER, "range_only", OPPOSITE)}
    margins = dict(above_ring_db=pooled[TRACKED][1]["anchor_db"],
                   above_max_displaced_db=pooled[TRACKED][1]["anchor_db"] -
                                          pooled[TRACKED][1]["displaced_range_db"][1],
                   above_opposite_db=float(delta[OPPOSITE][1]))
    return dict(local_readouts=pooled, attribution_gate=bool(margins["above_ring_db"] >= 6. and
                margins["above_max_displaced_db"] >= 3. and margins["above_opposite_db"] >= 3.),
                central_3x3_attribution_margins_db=margins,
                tracked_absolute_anchor_gain_db=gain(powers0[TRACKED], powers0[CENTER]),
                tracked_ring_gain_db=gain(bg[TRACKED], bg[CENTER]),
                tracked_relative_anchor_gain_db={arm: x.tolist() for arm, x in delta.items()})


def setup():
    _, _, pairs, domains, _ = m.load_scopes()
    points = old.geometries()
    g, = [a for a in pairs if a[1][6].covers(points[0])]
    h, ann, _ = g
    if h["i"] != 17 or h["swath"] != "IW2":
        raise ValueError("Prior radar support changed")
    meta = json.loads((old.STATIC / "metadata.json").read_bytes())
    grids = [m.Grid(v) for v in meta]
    sites = old.site_grids(points, grids, domains["burst_water"], ann[6])
    orbit = m.orbit()
    name, = {s["grid"].entry["aux_instrument"] for s in sites}
    aux = ET.parse(m.PRIVATE / (name + "_instrument.xml"))
    return h, sites, orbit, aux


def lock_geometry(h, sites, orbit, aux, workspace):
    ch, width = h["ch"]
    previous = json.loads((OLD / "lock.json").read_bytes())
    base = previous["chunk_row"] * ch
    grid_digest = sha256(np.asarray([s["llh"] for s in sites], dtype="<f8").tobytes()).hexdigest()
    if (base, ch) != (776, 97) or grid_digest != previous["ground_coordinate_sha256"]:
        raise ValueError("Prior common geometry or physical aperture changed")
    indices = [slice(base-ch, base-ch+64), slice(base, base+64), slice(base+ch, base+ch+64),
               slice(base-96, base+160)]
    url = m.instrument.RESOLVE + m.PRODUCT + "/burst_17/"
    dest = workspace / "burst17"
    dest.mkdir()
    packets = m.packets(url, dest, max(w.stop for w in indices))
    start, stop = min(w.start for w in indices), max(w.stop for w in indices)
    subset = packets[start:stop]
    keys = ("swst", "rank", "samples_per_line", "range_decimation", "tx_pulse_length",
            "tx_pulse_start_freq", "tx_ramp_rate", "swath_number", "pri")
    p = h["packet"]
    assert all(q["signal_type_name"] == "echo" and q["sync_marker_valid"] and not q["error_flag"] and
               all(q[k] == p[k] for k in keys) for q in subset)
    assert np.all(np.diff([q["pri_count"] for q in subset]) == 1)
    relative = [(m.instrument.utc(q)-m.DAY).total_seconds() for q in subset]
    assert np.max(np.abs(np.diff(relative)-p["pri"])) <= 2e-5
    fs = m.physical(sites[0]["grid"], p, h["swath"], aux)[1]
    n = int(round(fs * p["tx_pulse_length"]))
    geometry = [[coordinates(w, s, h, orbit, aux, packets) for s in sites] for w in indices]
    lo = int(np.floor(min(d["col"].min() for g in geometry for d in g)))
    hi = int(np.floor(max(d["col"].max() for g in geometry for d in g))) + 1
    if not 0 <= lo <= hi < h["shape"][1] - n + 1:
        raise ValueError("Common distance windows exceeded ground support")
    blocks = {}
    for row in range(start // ch, (stop-1) // ch + 1):
        address = (m.instrument.TREE + m.PRODUCT + f"/burst_17/echo/c/{row}?recursive=false&limit=100")
        tree = json.loads(m.get(address, dest / f"tree_{row}.json"))
        sizes = {int(r["path"].split("/")[-1]): int(r["size"]) for r in tree if r["type"] == "file"}
        blocks[row] = {i: sizes[i] for i in range(lo // width, (hi+n-1)//width + 1)}
    total_bytes = sum(n for by_depth in blocks.values() for n in by_depth.values())
    if not 0 < total_bytes <= RAW_LIMIT:
        raise ValueError("Bounded echo plan exceeded")
    spec = {name: dict(pulses=w.stop - w.start, first_bin=w.start, elapsed_ms=1000*(g[0]["time"][-1]-g[0]["time"][0]),
                       max_range_walk_bins=float(max(np.max(np.ptp(d["col"],axis=0)) for d in g)),
                       max_frequency_sweep_hz=float(max(np.max(np.ptp(d["freq"],axis=0)) for d in g)))
            for name, w, g in zip(APERTURES, indices, geometry, strict=True)}
    record = dict(mother_product=m.PRODUCT, native_burst=h["i"], swath=h["swath"], planned_echo_bytes=total_bytes,
                  compression_chunk_shape=h["ch"], common_ground_sha256=grid_digest,
                  geometry_sha256=sha256(np.concatenate([x[key].ravel() for g in geometry for x in g
                    for key in ("time", "col", "freq", "mid_col", "mid_f")]).astype("<f8").tobytes()).hexdigest(),
                  scene_seed_64_lock_sha256=old.digest(OLD/"lock.json"),
                  protocol_sha256=old.digest(HERE / "PROTOCOL_ZH.md"), estimated_range_columns=hi-lo+1,
                  apertures=spec, planned_raw_block_sizes=blocks,
                  wet_ring_count=[int(np.sum(s["water"] & m.RING)) for s in sites],
                  formal_confirmation_scored=False)
    return record, geometry, indices, blocks, url, dest, lo//width, fs, n


def compare(work):
    h, sites, orbit, aux = setup()
    r = h["packet"]
    ch, width = h["ch"]
    orig, get = m.PRIVATE, m.get
    transmitted, receipts = Counter(), {}

    def verified(url, path, br=None, size=None):
        is_echo = url.startswith(old.PUBLIC_RESOLVE) and "/echo/c/" in urlsplit(url).path
        is_focused = "?adriatic_tile=" in url
        label = "echo" if is_echo else "focused" if is_focused else "metadata"
        if is_echo or is_focused:
            cap = RAW_LIMIT if is_echo else GRD_LIMIT
            if not (work / "lock.json").exists() or not 0 < size <= cap - transmitted[label]:
                raise ValueError("Signal read exceeded its prelocked bound")
        out = get(url, path, br, size)
        transmitted[label] += len(out)
        receipts[url] = dict(kind=label, bytes=len(out), sha256=sha256(out).hexdigest())
        return out

    m.PRIVATE = work
    m.get = verified
    packet_get = m.packets.__globals__["get"]
    m.packets.__globals__["get"] = verified
    try:
        record, geometry, indices, blocks, url, dest, first, fs, n = lock_geometry(h, sites, orbit, aux, work)
        old.write(work / "lock.json", record)
        print(f"Locked raw packet ranges and {sum(map(len,blocks.values()))} compressed echo blocks.", flush=True)
        received = []
        for row, sizes in blocks.items():
            bucket_row = []
            for col, size in sizes.items():
                body = m.get(url + f"echo/c/{row}/{col}", dest / f"echo_{row}_{col}.zst", size=size)
                raw = m.zstandard.ZstdDecompressor().decompress(body, max_output_size=ch*width*8)
                bucket_row.append(np.frombuffer(raw, "<c8").reshape(ch, width))
            received.append(np.concatenate(bucket_row, axis=1))
        assert transmitted["echo"] == record["planned_echo_bytes"]
        raw = np.concatenate(received, axis=0)
        assert np.isfinite(raw).all() and np.any(raw.real) and np.any(raw.imag)
        t = np.arange(n)/fs
        chirp = np.exp(2j*np.pi*(r["tx_pulse_start_freq"]*t + .5*r["tx_ramp_rate"]*t**2))
        chirp /= np.linalg.norm(chirp)
        rc = m.fftconvolve(raw, chirp[::-1].conj()[None,:], axes=1, mode="valid")
        err = max(abs(rc[i,j]-np.vdot(chirp, raw[i,j:j+n])) for i,j in
                  ((0,0),(len(raw)-1,rc.shape[1]-1))) / np.max(abs(rc))
        if not err < 3e-6:
            raise ValueError("Independent direct range filter check failed")
        for site in sites:
            g = site["grid"]
            g.folder = work / g.entry["product"]
            g.folder.mkdir(exist_ok=True)
        focused = [site["grid"].reader()(site["overview"]) for site in sites]
        water = [site["water"] & (f > 0) for site, f in zip(sites, focused, strict=True)]
        if any(not w[7, 7] or np.sum(w & m.RING) < 12 for w in water):
            raise ValueError("Insufficient matched radar and focused ring")
        scored, fft_error = {}, None
        first_row = min(blocks)*ch
        for name, g, w in zip(APERTURES, geometry, indices, strict=True):
            window = rc[w.start-first_row:w.stop-first_row]
            rows = []
            for params, focus, support in zip(g, focused, water, strict=True):
                results, en = candidate_fields(window, params, first*width, r["pri"], name == "inherited64")
                if en is not None:
                    fft_error = en
                    results["focused"] = focus
                rows.append(pooled(results, support))
            scored[name] = summarize(rows)
        past = json.loads((OLD / "results.json").read_bytes())["measured"]
        for arm in ("signed", "opposite", "frequency_mean", "focused"):
            ours = scored["inherited64"]["local_readouts"][arm if arm == "focused" else "legacy_"+arm]
            checks = [past[arm][k] for k in ("center", "central_3x3_peak")]
            for got, expected in zip(ours, checks, strict=True):
                assert got["anchor_exceeds_displaced"] == expected["anchor_exceeds_displaced"]
                np.testing.assert_allclose(got["anchor_db"], expected["anchor_db"], rtol=0., atol=2e-5)
                np.testing.assert_allclose(got["displaced_range_db"], expected["displaced_range_db"], rtol=0., atol=2e-5)
                np.testing.assert_allclose(got["anchor_minus_displaced_median_db"],
                                           expected["anchor_minus_displaced_median_db"], rtol=0., atol=2e-5)
        repeated = sum(scored[k]["attribution_gate"] for k in APERTURES[:3])
        candidate = bool(scored["continuous256"]["attribution_gate"] and repeated >= 2)
        old.write(work / "results.json", dict(lock_sha256=old.digest(work / "lock.json"),
                  apertures=scored, inherited_short_fft_reproduced=True,
                  same_support_offset_count=4, supported_short_windows=repeated,
                  sustained_candidate_evidence=candidate,
                  maximum_range_dot_error=float(err), inherited_fft_parseval_error=fft_error,
                  read_bytes=transmitted, source_receipts=receipts, formal_confirmation_scored=False))
    finally:
        m.PRIVATE, m.get = orig, get
        m.packets.__globals__["get"] = packet_get


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    files = ("lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in files):
        raise ValueError("Inconsistent prior result state")
    with TemporaryDirectory(prefix="e1_long_aperture_", dir=m.PRIVATE.parent.parent) as scratch:
        work = Path(scratch)
        compare(work)
        if args.verify:
            if any((HERE/name).read_bytes() != (work/name).read_bytes() for name in files):
                raise ValueError("Independent re-read differed")
            old.write(HERE / "verification.json", dict(byte_exact={name: old.digest(work/name) for name in files},
                      formal_confirmation_scored=False))
        else:
            for f in files:
                (work / f).replace(HERE / f)


if __name__ == "__main__":
    main()
