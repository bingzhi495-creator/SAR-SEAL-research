"""Recover 16-cell halos while verifying every common July input and target."""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import os
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", HERE.parent))
POLAR = HERE.parent / "dense_polar_channels"
sys.path.insert(0, str(POLAR))
from train_scan import EARLY, LATER, SEEDS, adapt, get, put, retained, scan, split
CONTEXT = 16
WINDOW = 128
ARMS = ("moco", "random")


def keys():
    return [key for arm in ARMS for key in (arm, *(f"{arm}_{seed}" for seed in SEEDS))]


def prepare(data):
    local = data / HERE.name
    local.mkdir(exist_ok=True, parents=True)
    scan.geolibs()
    check = {}
    for day in EARLY:
        src = data / "dense_polar_channels" / day
        with np.load(src.parent / f"{day}_patches.npz") as previous:
            old = {k: previous[k] for k in ("vv", "vh", "mask", "target")}
        _, entries, _, _ = adapt.read_truth(day, data)
        by_tile = defaultdict(list)
        for role, _, row, col in entries:
            by_tile[adapt.tile_name(row, col)].append((role, row, col))
        images = np.zeros((len(old["mask"]), 2, WINDOW+2*CONTEXT, WINDOW+2*CONTEXT), np.float32)
        index = 0
        for name in get(src / "grid.json")["files"]:
            with np.load(src/name) as z:
                ro, co = z["offset"]
                sr, sc, height, width = z["core"]
                row, col = ro+sr, co+sc
                if split(day, row, col) != "train":
                    continue
                rr, cc = np.ogrid[row:row+height, col:col+width]
                valid = z["domain"][sr:sr+height, sc:sc+width] & adapt.inside(rr, cc)
                ships = np.zeros_like(valid)
                unknown = np.zeros_like(valid)
                for role, r, c in by_tile[name]:
                    if role == "ship":
                        ships[r-row, c-col] = True
                    elif role == "uncertain":
                        unknown[r-row, c-col] = True
                known = valid & ((adapt.around(unknown)>10) | ships)
                fields = [np.pad(z[k], CONTEXT) for k in ("vv", "vh")]
                for i in range(0, height, WINDOW):
                    for j in range(0, width, WINDOW):
                        ih, jw = min(WINDOW, height-i), min(WINDOW, width-j)
                        mask = known[i:i+ih,j:j+jw]
                        if not mask.any():
                            continue
                        assert (row+i-CONTEXT)%4 == (col+j-CONTEXT)%4 == 0
                        assert np.array_equal(old["mask"][index],np.pad(mask,((0,WINDOW-ih),(0,WINDOW-jw))))
                        assert np.array_equal(old["target"][index,:ih,:jw]==1, ships[i:i+ih,j:j+jw])
                        for band, field in enumerate(fields):
                            a = field[sr+i:sr+i+ih+2*CONTEXT, sc+j:sc+j+jw+2*CONTEXT]
                            images[index,band,:a.shape[0],:a.shape[1]] = a
                            # At partial end windows the original cache zeros after its shorter halo.
                            old_image = old[("vv","vh")[band]][index]
                            assert np.array_equal(old_image[:ih+16,:jw+16], images[index,band,8:8+ih+16,8:8+jw+16])
                        index += 1
        assert index == len(images)
        np.save(local/f"{day}_images.npy", images)
        check[day] = dict(windows=index, source_order=["vv","vh"], all_common_samples_agree=True,
                          target_centres_and_supervision_masks_reproduced=True,
                          grid_origin_modulo_four=[0,0], context_cells=CONTEXT)
    put(HERE/"input_checks.json",check)


def schedule(centers, seed):
    rng = np.random.default_rng(seed)
    first = np.column_stack((rng.choice(len(centers[0]),(96,2)),
                             rng.choice(np.flatnonzero(centers[0]),(96,2))))
    selected = first.copy()
    rng = np.random.default_rng(np.random.SeedSequence([seed,20200724,1]))
    for step in range(96):
        for slot in (1,3):
            target = centers[0][first[step,slot]]
            allowed = centers[1]>0 if slot==3 else np.ones(len(centers[1]),bool)
            delta = np.abs(centers[1]-target)
            options = np.flatnonzero(allowed & (delta==delta[allowed].min()))
            selected[step,slot] = len(centers[0]) + rng.choice(options)
    signature = hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest()
    expected = get(POLAR/"training.json")["fits"][f"aligned_{seed}"]["sample_schedule_sha256"]
    assert signature == expected
    return selected, signature


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    prepare(parser.parse_args().data)
