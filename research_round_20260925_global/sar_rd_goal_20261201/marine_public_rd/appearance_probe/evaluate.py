"""Fixed, reference-centred ordering on two historical KuRALS SeaBoat sequences."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import zipfile
import zlib

import numpy as np
from scipy.stats import rankdata
import torch

HERE = Path(__file__).resolve().parent
MARINE = HERE.parent
ROOT = MARINE.parent
sys.path.insert(0,str(MARINE))
from geometry_control import centre, parse_boxes
from inspect_sea import Archive, array_from_member, index
sys.path.insert(0,str(ROOT/"gfw_candidate_transfer"))
from source import Net, predict


def source_models(weights):
    rows = json.loads((ROOT/"external_focused_objects/admission.json").read_text(encoding="utf8"))
    held = []
    for row in rows:
        if row["source_holdout"]:
            with np.load(weights/row["slc"]/"windows.npz",allow_pickle=False) as data:
                held.append(data["x"])
    images = np.concatenate(held)
    models, verification = {}, {}
    for mode in ("labelled","permuted"):
        models[mode] = []
        for seed in (11,29,47):
            model = Net()
            checkpoint = weights/f"model_{mode}_{seed}.pt"
            model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
            models[mode].append(model.eval())
        scores = np.mean([predict(m,images) for m in models[mode]],axis=0)
        with np.load(weights/f"scores_{mode}.npz",allow_pickle=False) as saved:
            deviation = float(np.max(np.abs(scores-saved["source"])))
        if deviation > .00001:
            raise RuntimeError("Source scores do not reproduce the archived holdout")
        verification[mode] = dict(source_heldout_windows=len(images),max_probability_error=deviation)
    return models, verification


def read_frame(remote,pack,ends,seq,fid,number,cache):
    info = pack.getinfo(seq+"/range_doppler_numpy/"+fid+".npy")
    dest = cache/f"{number}_{fid}_{info.CRC:08x}.npz"
    if dest.is_file():
        with np.load(dest,allow_pickle=False) as data:
            image = data["rd"]
    else:
        image = array_from_member((remote,info,ends[info.filename]))
        with dest.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f,rd=image)
        dest.with_suffix(".tmp").replace(dest)
    if image.shape!=(64,800) or not np.isfinite(image).all() or image.min()<0 or image.max()>1.0000001:
        raise ValueError("Unexpected released RD map")
    return image


def make_windows(image,box):
    row,col = centre(box)
    top = int(np.clip(row-16,0,image.shape[0]-32))
    shifted = top != row-16
    valid_column = np.any(image>0,axis=0)
    windows, summaries = [], []
    for offset in (0,-128,-64,64,128):
        left = col+offset-16
        if left<0 or left+32>image.shape[1] or not valid_column[left:left+32].all():
            if offset==0:
                reason = "boat_window_outside_grid" if left<0 or left+32>image.shape[1] else "boat_window_contains_unsupported_range_columns"
                return None,shifted,reason
            continue
        patch = image[top:top+32,left:left+32]
        focus = np.zeros((32,32),dtype=bool)
        focus[row-top-1:row-top+2,14:19] = True
        if focus.sum()!=15:
            raise ValueError("Released boat rectangle over the row boundary")
        rank = (rankdata(patch,method="average").reshape(patch.shape)-.5)*2/patch.size-1
        inp = patch[focus]
        bg = patch[~focus]
        summaries.append([inp.max()-np.median(bg),np.mean(inp**2)-np.median(bg**2)])
        windows.append(rank.astype(np.float32))
    if len(windows)<2:
        return None,shifted,"no_supported_same_row_control"
    return (np.stack(windows),np.asarray(summaries)),shifted,None


def paired(frames):
    wins, ties, losses, top = 0,0,0,0
    concordance, gaps = [], []
    for scores in frames:
        known, others = scores[0],scores[1:]
        concordance.append(float(np.mean((known>others).astype(float)+.5*(known==others))))
        gap = float(known-np.median(others))
        gaps.append(gap)
        wins += gap>0
        ties += gap==0
        losses += gap<0
        top += bool((known>others).all())
    return dict(frames=len(frames),frame_equal_pair_concordance=float(np.mean(concordance)),
                above_control_median=wins,tied_control_median=ties,below_control_median=losses,
                strictly_above_all_controls=top,median_within_frame_score_difference=float(np.median(gaps)))


def sequence(remote,pack,ends,seq,number,models,cache):
    prefix = seq+"/range_doppler_numpy/"
    ids = sorted((k[len(prefix):-4] for k in pack.namelist() if k.startswith(prefix) and k.endswith(".npy")),key=int)
    key = seq+"/annotations/box/range_doppler_light.json"
    box_info = pack.getinfo(key)
    local_box = MARINE/"private"/f"public_sea_box_{number}.json"
    body = local_box.read_bytes() if local_box.is_file() else pack.read(key)
    if len(body)!=box_info.file_size or zlib.crc32(body)!=box_info.CRC:
        raise RuntimeError("Box annotations disagree with the archive")
    boxes = parse_boxes(body,ids)
    positions = np.floor(np.linspace(0,len(ids)-1,20)+.5).astype(int)
    def sample(pos):
        image = read_frame(remote,pack,ends,seq,ids[pos],number,cache)
        return make_windows(image,boxes[pos])
    groups, summary, control_counts, shifted = [], [], [], 0
    omissions = Counter()
    with ThreadPoolExecutor(3) as pool:
        for outcome, clipped, reason in pool.map(sample,positions):
            shifted += clipped
            if outcome is not None:
                inputs, statistics = outcome
                groups.append(inputs)
                summary.append(statistics)
                control_counts.append(len(inputs)-1)
            else:
                omissions[reason] += 1
    if not groups:
        raise RuntimeError("No supported matched observations")
    inputs = np.concatenate(groups)
    split = np.cumsum([len(g) for g in groups])[:-1]
    measures = {}
    for name, members in models.items():
        scores = np.mean([predict(m,inputs) for m in members],axis=0)
        measures[name] = paired(np.split(scores,split))
    args = ("central_peak_amplitude_minus_background_median","central_mean_squared_amplitude_minus_background_median_power")
    for i,name in enumerate(args):
        measures[name] = paired([s[:,i] for s in summary])
    return dict(available_frames=len(ids),sampled_frames=len(positions),frames_with_supported_boat_and_controls=len(groups),
                excluded_frames=len(positions)-len(groups),exclusions=dict(omissions),sampled_Doppler_windows_shifted_at_boundary=int(shifted),
                control_count_distribution={str(k):v for k,v in sorted(Counter(control_counts).items())},measures=measures)


def run(weights,cache):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    models, verification = source_models(weights)
    cache.mkdir(parents=True,exist_ok=True)
    output = dict(verification=verification,identification="Ranking of released, known-location boat windows against same-frame unverified locations")
    with Archive() as remote,zipfile.ZipFile(remote) as pack:
        roster = index(pack)
        sequences = sorted(s for s in roster if s.endswith("_SeaBoat"))
        if [roster[s] for s in sequences] != [92,111]:
            raise ValueError("Unexpected maritime frame totals")
        members = sorted(pack.infolist(),key=lambda v:v.header_offset)
        ends = {a.filename:b.header_offset for a,b in zip(members,members[1:])}
        ends[members[-1].filename] = pack.start_dir
        for i,s in enumerate(sequences):
            output[("early","late")[i]] = sequence(remote,pack,ends,s,i,models,cache)
    output["scope"] = "Two sequences on one historical date, retrospective source training, incompatible physical axes, assisted centring. Untagged control identity and independent search accuracy are unknown."
    (HERE/"results.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--cache",type=Path,default=MARINE/"private"/"appearance_frames")
    args = parser.parse_args()
    run(args.weights,args.cache)
