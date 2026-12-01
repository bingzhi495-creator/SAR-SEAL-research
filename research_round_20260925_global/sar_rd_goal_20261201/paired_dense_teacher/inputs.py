"""Pair the earlier public focused and RD training crops by their original grid and pixels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EARLY = ("20200719", "20200724")


def signature(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).digest()


def training_block(day, row, col):
    key = f"{day}/{row // 512}/{col // 512}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % 3 != 0


def prepare(data):
    cache = data / HERE.name
    cache.mkdir(exist_ok=True, parents=True)
    report = {}
    for day in EARLY:
        with np.load(data / "dense_polar_channels" / f"{day}_patches.npz") as old:
            reference, masks = old["vh"], old["mask"]
        by_hash = {signature(v): j for j, v in enumerate(reference)}
        if len(by_hash) != len(reference):
            raise ValueError("Non-unique RD windows, cannot recover training order by content.")
        rows = np.empty_like(reference)
        used = np.zeros(len(reference), dtype=bool)
        src = data / "ossdd_dense_detector" / day
        tiles = json.loads((src / "grid.json").read_text(encoding="utf-8"))["files"]
        for name in tiles:
            with np.load(src / name) as z:
                sr, sc, h, w = z["core"]
                ro, co = z["offset"]
                if not training_block(day, ro + sr, co + sc):
                    continue
                rd, focus = (np.pad(z[k], 8) for k in ("rd", "focused"))
            for i in range(0, h, 128):
                for j in range(0, w, 128):
                    ih, jw = min(128, h-i), min(128, w-j)
                    bounds = np.s_[sr+i:sr+i+ih+16, sc+j:sc+j+jw+16]
                    sample = rd[bounds]
                    pad = ((0, 144-sample.shape[0]), (0, 144-sample.shape[1]))
                    crop = np.pad(sample, pad)
                    key = by_hash.get(signature(crop))
                    if key is None:
                        continue
                    assert not used[key] and np.array_equal(crop, reference[key])
                    used[key] = True
                    rows[key] = np.pad(focus[bounds], pad)
        assert used.all() and np.isfinite(rows).all()
        exact = None
        if day == EARLY[0]:
            with np.load(data / "ossdd_dense_adaptation/patches.npz") as original:
                exact = np.array_equal(original["focused"], rows)
                assert exact and np.array_equal(original["mask"], masks)
        np.save(cache / f"focused_{day}.npy", rows)
        report[day] = dict(paired_windows=int(used.sum()), valid_supervision_cells=int(masks.sum()),
                           exactly_recovered_all_original_rd_windows=True,
                           independent_first_day_focused_windows_exact=exact)
    (HERE / "admission.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    prepare(parser.parse_args().data)
