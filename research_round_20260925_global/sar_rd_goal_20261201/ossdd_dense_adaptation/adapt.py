"""Adapt a published focused-SAR center detector on one historical acquisition."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "ossdd_dense_detector"
sys.path.insert(0, str(SOURCE))
import scan

DAY = "20200719"
LATE = "20200724"
MODE = ("rd", "focused")
START = ("position", "shift", "random")
SETS = ("train", "cal")
BLOCK, EDGE, WIN, CONTEXT = 512, 32, 128, 8
SEEDS = (271, 619)
STEPS = 96


def get(path):
    return json.loads(path.read_text(encoding="utf8"))


def put(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def split(row, col):
    name = f"{DAY}/{row // BLOCK}/{col // BLOCK}".encode()
    code = int.from_bytes(hashlib.sha256(name).digest()[:4], "big")
    return "cal" if code % 3 == 0 else "train"


def inside(row, col):
    r, c = row % BLOCK, col % BLOCK
    return (r >= EDGE) & (c >= EDGE) & (r < BLOCK-EDGE) & (c < BLOCK-EDGE)


def tile_name(r, c):
    return f"{(r//BLOCK)*BLOCK}_{(c//BLOCK)*BLOCK}.npz"


def read_truth(day, data):
    folder = data / "ossdd_dense_detector" / day
    events, kept, aff, inverse = scan.referenced(day, folder)
    forward = scan.geometry(day)[-2]
    entries = []
    for role, point in kept:
        lon = np.degrees(np.arctan2(point[1], point[0]))
        lat = np.degrees(np.arctan2(point[2], np.hypot(point[0], point[1])))
        c, r = np.floor((~aff) * forward.transform(lon, lat)).astype(int)
        entries.append((role, point, int(r), int(c)))
    return events, entries, aff, inverse


def around(mask):
    return ndimage.distance_transform_edt(~mask) if np.any(mask) else np.full(mask.shape, np.inf)


def prepare(data):
    cache = data / HERE.name
    folder = data / SOURCE.name / DAY
    grid = get(folder / "grid.json")
    _, entries, _, _ = read_truth(DAY, data)
    per_tile = {}
    roles = {k: Counter() for k in (*SETS, "guard")}
    for role, _, r, c in entries:
        group = split(r, c) if inside(r, c) else "guard"
        roles[group][role] += 1
        per_tile.setdefault(tile_name(r, c), []).append((role, r, c))
    counts = {s: Counter() for s in SETS}
    records = {k: [] for k in (*MODE, "target", "mask")}
    for name in grid["files"]:
        with np.load(folder / name) as z:
            r0, c0 = z["offset"]
            sr, sc, h, w = z["core"]
            r, c = r0+sr, c0+sc
            rr, cc = np.ogrid[r:r+h, c:c+w]
            group = split(r, c)
            domain = z["domain"][sr:sr+h, sc:sc+w] & inside(rr, cc)
            counts[group]["tiles"] += 1
            counts[group]["tiles_with_retained_sea"] += int(domain.any())
            counts[group]["cells"] += int(domain.sum())
            if group != "train" or not domain.any():
                continue
            ship = np.zeros((h, w), bool)
            uncertain = np.zeros_like(ship)
            for role, row, col in per_tile.get(name, []):
                if role == "ship":
                    ship[row-r, col-c] = True
                if role == "uncertain":
                    uncertain[row-r, col-c] = True
            known = domain & ((around(uncertain) > 10) | ship)
            target = np.exp(-around(ship)**2/(2*1.5**2)).astype("f4")
            # Retain eight context cells for each output crop, the exact CNN radius.
            channels = {k: np.pad(z[k], CONTEXT) for k in MODE}
            for i in range(0, h, WIN):
                for j in range(0, w, WIN):
                    ih, jw = min(WIN, h-i), min(WIN, w-j)
                    mask = known[i:i+ih, j:j+jw]
                    if not mask.any():
                        continue
                    def filled(source, size):
                        return np.pad(source, ((0, size-source.shape[0]), (0, size-source.shape[1])))
                    records["mask"].append(filled(mask, WIN))
                    records["target"].append(filled(target[i:i+ih, j:j+jw], WIN))
                    for k in MODE:
                        source = channels[k][sr+i:sr+i+ih+2*CONTEXT, sc+j:sc+j+jw+2*CONTEXT]
                        records[k].append(filled(source, WIN+2*CONTEXT))
    arrays = {k: np.stack(v) for k, v in records.items()}
    pos = (arrays["target"] == 1) & arrays["mask"]
    assert int(pos.sum()) == roles["train"]["ship"]
    np.savez(cache/"patches.npz", **arrays)
    for group in SETS:
        counts[group]["area_km2"] = counts[group]["cells"] * .0004
    selected_cells = sum(v["cells"] for v in counts.values())
    put(HERE/"split.json", dict(date=DAY, block_size_m=10240, guard_m_per_edge=640,
        raw_searchable_cells=grid["cells"], raw_area_km2=grid["area_km2"],
        guard_removed_cells=grid["cells"]-selected_cells, roles=roles, domains=counts,
        training_windows=len(pos), with_ships=int(pos.any((1,2)).sum()),
        window_known_ship_centers=int(pos.sum()), valid_training_loss_cells=int(arrays["mask"].sum())))


def gpu_setup():
    import torch
    assert torch.cuda.is_available()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch


def train(data):
    from dense import CenterModel
    import torch.nn.functional as F
    torch = gpu_setup()
    cache = data/HERE.name
    with np.load(cache/"patches.npz") as z:
        x = {k: torch.from_numpy(z[k][:, None]).cuda() for k in MODE}
        known = torch.from_numpy(z["mask"][:, None]).cuda()
        targets = torch.from_numpy(z["target"][:, None]).cuda()
        positive = np.flatnonzero(((z["target"] == 1) & z["mask"]).any((1,2)))
    logs = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        ids = np.column_stack([rng.choice(len(known), (STEPS, 2)), rng.choice(positive,(STEPS,2))])
        for init in START:
            for signal in MODE:
                started = time.perf_counter()
                torch.manual_seed(seed)
                model = CenterModel().cuda().train()
                if init != "random":
                    state = torch.load(data/SOURCE.name/f"{init}_{seed}.pt", map_location="cpu")
                    model.load_state_dict(state)
                opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
                losses = []
                for ix in ids:
                    heat, mask = targets[ix], known[ix]
                    logit = model(x[signal][ix])[:, :, CONTEXT:-CONTEXT, CONTEXT:-CONTEXT]
                    p = logit.sigmoid()
                    center = (heat == 1) & mask
                    neg = F.softplus(logit)*p.square()*(1-heat)**4
                    pos = F.softplus(-logit)*(1-p).square()*center
                    loss = ((neg*mask).sum()+pos.sum())/center.sum().clamp_min(1)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.detach()))
                assert np.isfinite(losses).all()
                label = f"{init}_{signal}_{seed}"
                torch.save(model.state_dict(), cache/(label+".pt"))
                counts = Counter(ids.reshape(-1).tolist())
                logs[label] = dict(first8=float(np.mean(losses[:8])), last8=float(np.mean(losses[-8:])),
                    unique_patches=len(counts), positive_exposures=int(sum(int(((targets[i] == 1) & known[i]).sum())*n
                        for i,n in counts.items())), seconds=round(time.perf_counter()-started,2))
                print(label, logs[label], flush=True)
    put(HERE/"training.json", dict(hardware=torch.cuda.get_device_name(), parameters=sum(v.numel() for v in model.parameters()),
        updates=STEPS,batch_size=4,patch=WIN,seeds=SEEDS,initializations=START,signals=MODE,
        max_gpu_mb=round(torch.cuda.max_memory_allocated()/2**20,2),fit=logs))


def predict(day, data):
    from dense import CenterModel, peak_indices, suppress
    torch = gpu_setup()
    cache, folder = data/HERE.name, data/SOURCE.name/day
    paths = {"source": [data/SOURCE.name/f"position_{s}.pt" for s in SEEDS]}
    paths.update({f"{a}_{k}": [cache/f"{a}_{k}_{s}.pt" for s in SEEDS] for a in START for k in MODE})
    nets = {}
    for name, files in paths.items():
        group = []
        for f in files:
            model = CenterModel().cuda().eval()
            model.load_state_dict(torch.load(f, map_location="cpu"))
            group.append(model)
        nets[name] = group
    shards = {f"{arm}__{k}":[] for arm in paths for k in MODE}
    processed, cells = 0, 0
    started = time.perf_counter()
    for name in get(folder/"grid.json")["files"]:
        with np.load(folder/name) as z, torch.inference_mode():
            r0,c0 = z["offset"]
            sr,sc,h,w = z["core"]
            r,c = r0+sr,c0+sc
            if day==DAY and split(r,c)!="cal":
                continue
            domain = z["domain"]
            mask = np.zeros_like(domain)
            qr,qc = np.ogrid[r:r+h,c:c+w]
            mask[sr:sr+h,sc:sc+w] = domain[sr:sr+h,sc:sc+w] & (inside(qr,qc) if day==DAY else True)
            processed+=1
            cells+=int(mask.sum())
            for k in MODE:
                xx = torch.from_numpy(z[k][None,None]).cuda()
                for arm, group in nets.items():
                    field = torch.stack([m(xx) for m in group]).mean(0)[0,0].cpu().numpy()
                    a,b=peak_indices(field,domain)
                    sel=mask[a,b]
                    a,b=a[sel],b[sel]
                    shards[f"{arm}__{k}"].append(np.column_stack([field[a,b],r0+a,c0+b]))
    predictions={}
    for k, values in shards.items():
        candidates=np.concatenate(values)
        calls=[("sea",float(s),0,0,int(r),int(c),c*20.,r*20.) for s,r,c in candidates]
        predictions[k]=np.asarray([(v[1],v[4],v[5]) for v in suppress(calls)],dtype="f8").reshape(-1,3)
    np.savez_compressed(cache/(day+".npz"),**predictions)
    report=dict(tiles=processed,cells=cells,area_km2=cells*.0004,calls={k:len(v) for k,v in predictions.items()},
                seconds=round(time.perf_counter()-started,2))
    expected=get(HERE/"split.json")["domains"]["cal"]["cells"] if day==DAY else get(folder/"grid.json")["cells"]
    assert cells==expected
    if day==LATE:
        with np.load(folder/"calls.npz") as old:
            assert all(np.array_equal(predictions["source__"+k],old[k+"_position"]) for k in MODE)
        report["both_source_arrays_identical_to_original"]=True
    put(HERE/("scan_"+day+".json"),report)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["prepare","train","predict"])
    p.add_argument("data",type=Path)
    p.add_argument("--day",choices=[DAY,LATE],default=DAY)
    args=p.parse_args()
    (args.data/HERE.name).mkdir(parents=True, exist_ok=True)
    if args.mode=="prepare":
        prepare(args.data)
    elif args.mode=="train":
        train(args.data)
    else:
        predict(args.day,args.data)
