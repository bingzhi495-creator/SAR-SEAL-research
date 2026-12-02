"""Confirm the three declared windows from raw per-vector times alone."""
from datetime import datetime, timedelta
import json

import numpy as np

from measure import HERE, LABELS, SECOND, sample, save


def case(t, params):
    fd = params["FX2"] > params["FX1"]
    normal = fd & (params["SCSS"] > 0) & (params.get("SIGNAL", np.ones(len(t))) == 1)
    normal &= np.logical_and.reduce([np.isfinite(v).reshape(len(t), -1).all(1) for v in params.values()])
    engine = np.lib.stride_tricks.sliding_window_view(normal, 64).all(1)
    clock = np.lib.stride_tricks.sliding_window_view(t, 64)
    return engine & (np.diff(clock, axis=1) > 0).all(1), clock


def verify():
    radar = json.loads((HERE / "source.json").read_bytes())
    epoch = datetime.fromisoformat(radar["start_utc"].replace("Z", "+00:00"))
    declared = (None, *((record - epoch).total_seconds() for record in SECOND))
    source = sample.PublicFile(radar["CPHD"])
    try:
        meta = sample.metadata(source)
        xml = meta[1]
        nv = int(xml.findtext("Data/Channel/NumVectors"))
        base = int(xml.findtext("Channel/Parameters/RefVectorIndex"))
        lo, hi = radar["tx_first_last_s"]
        windows = {}
        for label, clock in zip(LABELS, declared, strict=True):
            center = base if clock is None else round((clock - lo) / (hi - lo) * (nv - 1))
            start = max(0, min(nv - 512, center - 256))
            _, params = sample.pvp_array(source, meta, start, 512)
            valid, actual = case(params["TxTime"], params)
            shown = np.flatnonzero(valid)
            starts = start + shown
            ranges = actual[shown][:, [0, -1]]
            middles = ranges.mean(axis=1)
            error = abs(starts + 31.5 - base) if clock is None else abs(middles - clock)
            which = int(error.argmin())
            a, b = ranges[which]
            m = middles[which]
            indices = (float(a), float(m), float(b))
            times = [(epoch + timedelta(seconds=s)).isoformat() for s in indices]
            if clock is not None:
                assert a <= clock <= b
            windows[label] = dict(first_vector=int(starts[which]), first_mid_last_utc=times,
                                  requested_second_in_window=None if clock is None else bool(a <= clock <= b))
        save("clock_preflight.json", dict(windows=windows, bytes_read=source.total_read,
                                        only_pvp_and_headers=True, formal_confirmation_scored=False))
    finally:
        source.close()
    print("Three short windows verified from measured PVP", flush=True)


if __name__ == "__main__":
    verify()
