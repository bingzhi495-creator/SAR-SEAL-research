"""Fit size-matched, stationary composite controls on open GFW training folds."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
SEED = 20261203


def features(x, already_ranked=False):
    size=x.shape[-1]
    assert size in (8,32) and x.shape[1:] == (2, size, size)
    if not already_ranked:
        x = ((rankdata(x.reshape(-1, 2, size*size), axis=2, method="average") - .5) * (2/(size*size)) - 1
             ).astype("f4").reshape(x.shape)
    values = []
    for width in ((4,12) if size==32 else (2,4)):
        start = (size - width) // 2
        center = x[:, :, start:start+width, start:start+width].reshape(len(x), 2, -1)
        values.extend([center.mean(2), np.quantile(center, .9, axis=2), (center > .8).mean(2)])
    variation = [np.abs(np.diff(x, axis=k)).mean((2, 3)) for k in (2, 3)]
    values.append((variation[0] + variation[1]) / 2)
    pairs = np.stack(values, axis=-1)
    return np.c_[pairs.mean(1), np.abs(pairs[:, 0] - pairs[:, 1])]


def additional(data,size):
    from archive import Archive, Public
    from check import zarr_vector, decode
    os.environ["SAR_EXTERNAL_NONSHIP_CACHE"] = str(data / "external_nonship_sources/public_cache")
    out = data / HERE.name / ("composite_features.npz" if size==32 else "composite_8.npz")
    if out.is_file():
        with np.load(out, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    with Public() as session:
        archive = Archive(session, "https://ndownloader.figshare.com/files/45487107", 1634513691)
        prefix = "infra_tiles_v8.zarr"
        labels = zarr_vector(archive, prefix + "/label").astype(str)
        train = zarr_vector(archive, prefix + ".index/train/all/train").astype(int)
        meta = json.loads(archive.member(prefix + "/tiles_s1/.zarray"))
        assert meta["shape"] == [47138,100,100,2] and meta["chunks"] == [10,100,100,2]
        rng = np.random.default_rng(SEED)
        selected = defaultdict(list)
        for code, n in (("oil", 48), ("wind", 48), ("noise", 96)):
            pool = np.sort(train[labels[train] == code])
            for order, i in enumerate(rng.choice(pool, n, replace=False)):
                selected[i//10].append((i%10, code, order))

        def read(item):
            number, rows = item
            x = decode(meta, archive.member(f"{prefix}/tiles_s1/{number}.0.0.0"))
            assert x.dtype == np.uint8
            sl=slice((100-size)//2,(100+size)//2)
            return [(code, order, x[i,sl,sl].transpose(2,0,1)) for i,code,order in rows]

        groups = defaultdict(list)
        with ThreadPoolExecutor(max_workers=5) as workers:
            for rows in workers.map(read, selected.items()):
                for code, order, x in rows:
                    groups[code].append((order, x))
        selected_bytes = sum(archive.member_end[f"{prefix}/tiles_s1/{i}.0.0.0"]
                             - archive.start - archive.members[f"{prefix}/tiles_s1/{i}.0.0.0"].header_offset
                             for i in selected)
        result = {k: features(np.stack([x for _,x in sorted(rows, key=lambda r:r[0])]))
                  for k,rows in groups.items()}
        result["read_stats"] = np.array([len(selected),selected_bytes])
        np.savez(out, **result)
        return result


def fit(x, y):
    weights = np.zeros(x.shape[1])
    bias = 0.
    for _ in range(96):
        residual = expit(x @ weights + bias) - y
        weights -= .15 * (x.T @ residual / len(x) + .01 * weights)
        bias -= .15 * residual.mean()
    return weights, bias


def main(data, project, size):
    cache = data / HERE.name
    cache.mkdir(parents=True, exist_ok=True)
    for path in (project/"gfw_candidate_transfer/private/deps", project/"gfw_candidate_transfer",
                 HERE.parent/"external_nonship_sources"):
        sys.path.insert(0, str(path))
    comp = additional(data,size)
    from source import load_source
    x, y, xh, yh, summary = load_source()
    rng = np.random.default_rng(SEED)
    inds = np.r_[rng.choice(np.flatnonzero(y == 1),192,replace=False),
                 rng.choice(np.flatnonzero(y == 0),96,replace=False)]
    sl=slice((32-size)//2,(32+size)//2)
    x = features(x[inds,: ,sl,sl], already_ranked=size==32)
    held = features(xh[:,:,sl,sl], already_ranked=size==32)
    mean = x.mean(0)
    scale = np.maximum(x.std(0),.05)
    weights = {"mean":mean,"scale":scale}
    report = {"seed": SEED, "updates":96, "features":14, "common_single_scene_ship":192,
              "common_single_scene_noise":96, "extra_composite_oil_wind":[48,48],
              "extra_composite_noise":96, "read_image_chunks":int(comp["read_stats"][0]),
              "read_image_archive_bytes":int(comp["read_stats"][1]),
              "single_scene_holdout_by_orbit":summary["holdout"], "arms":{}}
    for key, extra in (("facility",np.vstack((comp["oil"],comp["wind"]))),("noise",comp["noise"])):
        yy = np.r_[y[inds], np.zeros(len(extra))]
        assert yy.sum() == 192 and len(yy) == 384 and np.isfinite(extra).all()
        w,b = fit((np.vstack([x,extra])-mean)/scale,yy)
        prediction = (held-mean)/scale@w+b
        weights[key] = np.r_[w,b]
        report["arms"][key] = {"n":len(yy), "held_auc":float(roc_auc_score(yh,prediction)),
                              "held_ap":float(average_precision_score(yh,prediction))}
    tag="" if size==32 else "_8"
    report["window_pixels"]=size
    np.savez(cache/f"weights{tag}.npz", **weights)
    (HERE/f"source{tag}.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf8")
    print(json.dumps(report["arms"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--size", type=int, choices=[8,32], default=32)
    args = parser.parse_args()
    main(args.data, args.project, args.size)
