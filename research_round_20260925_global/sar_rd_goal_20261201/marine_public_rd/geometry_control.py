"""Check repeat geometry of the two public SeaBoat weak-reference sequences."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import zipfile
import zlib

import numpy as np
from scipy.signal import correlate2d

from inspect_sea import Archive, array_from_member, index


HERE = Path(__file__).resolve().parent
SHAPE = (64, 800)
BOX_SHAPE = (3, 5)


def mask(box):
    (top, left), (bottom, right) = box
    if not (0 <= top <= bottom < SHAPE[0] and 0 <= left <= right < SHAPE[1]):
        raise ValueError("Reference box outside the released grid")
    result = np.zeros(SHAPE, dtype=bool)
    result[top:bottom+1, left:right+1] = True
    return result


def centre(box):
    return tuple((a+b)//2 for a,b in zip(*box))


def parse_boxes(body, ids):
    records = json.loads(body)
    if set(records) != set(ids):
        raise ValueError("Sea box and spectrum file identifiers differ")
    boxes = []
    for fid in ids:
        entry = records[fid]
        values = np.asarray(entry["boxes"])
        if entry["label"] != "Boat" or values.shape != (2, 2) or values.dtype.kind not in "iu":
            raise ValueError("Unexpected public SeaBoat annotation")
        if tuple(values[1] - values[0] + 1) != BOX_SHAPE:
            raise ValueError("Unexpected geometry for the archived label")
        boxes.append(tuple(tuple(int(v) for v in corner) for corner in values))
    return boxes


def read_sequence(remote, pack, ends, seq, number):
    datadir = HERE/"private"
    key = seq+"/annotations/box/range_doppler_light.json"
    meta = pack.getinfo(key)
    cache = datadir/f"public_sea_box_{number}.json"
    if not cache.exists():
        cache.write_bytes(pack.read(key))
    body = cache.read_bytes()
    if len(body) != meta.file_size or zlib.crc32(body) != meta.CRC:
        raise ValueError("Cached box annotation fails public ZIP checks")
    prefix = seq+"/range_doppler_numpy/"
    ids = sorted((name[len(prefix):-4] for name in pack.namelist()
                  if name.startswith(prefix) and name.endswith(".npy")),key=int)
    boxes = parse_boxes(body, ids)
    positions = [0, len(boxes)//2, len(boxes)-1]

    def get_foreground(task):
        pos, kind = task
        member = seq+"/annotations/"+kind+"/"+ids[pos]+"/range_doppler.npy"
        info = pack.getinfo(member)
        cached = datadir/f"sea_boat_class_{number}_{pos}_{kind}_{info.CRC:08x}.npz"
        if cached.exists():
            with np.load(cached, allow_pickle=False) as data:
                return data["foreground"]
        weak = array_from_member((remote, info, ends[member]))
        if weak.shape != (5,*SHAPE) or not np.isin(weak,(0,1)).all() or not (weak.sum(axis=0)==1).all():
            raise ValueError("Unexpected one-hot annotation")
        if weak[1:4].any() or not weak[4].any():
            raise ValueError("Unexpected foreground channels in single-class sea sequence")
        foreground = weak[4].astype(bool)
        np.savez_compressed(cached,foreground=foreground)
        return foreground

    checks = []
    with ThreadPoolExecutor(3) as pool:
        tasks = [(pos, kind) for pos in positions for kind in ("sparse","dense")]
        weak = dict(zip(tasks,pool.map(get_foreground,tasks)))
    for pos in positions:
        reference = mask(boxes[pos])
        sparse, dense = weak[pos,"sparse"], weak[pos,"dense"]
        checks.append(dict(sparse_pixels=int(sparse.sum()),dense_pixels=int(dense.sum()),
                           sparse_contains_center=bool(sparse[centre(boxes[pos])]),
                           sparse_inside_box=not bool((sparse & ~reference).any()),
                           dense_equals_full_box=bool(np.array_equal(dense,reference)),
                           dense_symmetric_difference=int((dense != reference).sum())))
    return boxes, checks, len(body)


def describe(boxes):
    counts = Counter(boxes)
    return dict(frames=len(boxes), boat_references_per_frame={"1":len(boxes)},
                distinct_rectangle_centres=len(counts), most_frequent_count=max(counts.values()),
                consecutive_pairs=len(boxes)-1,
                consecutive_equal=sum(a==b for a,b in zip(boxes[1:],boxes[:-1])),
                previous_frame_reference_vs_next=score((mask(b) for b in boxes[:-1]),boxes[1:]),
                frame_fraction_outside_first_instance_of_each_geometry=(len(boxes)-len(counts))/len(boxes))


def score(predictions, boxes):
    overlaps, areas, hits, identical = [], [], 0, 0
    for pred,box in zip(predictions,boxes,strict=True):
        truth = mask(box)
        areas.append(int(pred.sum()))
        intersection = int(np.count_nonzero(truth & pred))
        union = int(np.count_nonzero(truth | pred))
        overlaps.append(intersection/union)
        hits += bool(pred[centre(box)])
        identical += np.array_equal(pred,truth)
    iou = np.array(overlaps)
    if len(set(areas))!=1:
        raise ValueError("Changing template area")
    return dict(frames=len(boxes), predicted_pixels_per_frame=areas[0],
                mean_weak_box_iou=float(iou.mean()),frames_iou_at_least_0p5=int((iou>=.5).sum()),
                frames_any_overlap=int((iou>0).sum()), truth_center_in_predicted_mask=int(hits),
                exact_whole_box_matches=int(identical))


def direction(source, target):
    freq = np.zeros(SHAPE,dtype=np.int32)
    for box in source:
        freq += mask(box)
    # Fix the released box size and pick the greatest total source foreground coverage.
    # Equal scores use increasing Doppler row, then range column. No target input is used.
    surface = correlate2d(freq,np.ones(BOX_SHAPE,dtype=np.int32),mode="valid")
    candidates = surface==surface.max()
    top,left = np.unravel_index(np.argmax(surface),surface.shape)
    fixed = mask(((top,left),(top+BOX_SHAPE[0]-1,left+BOX_SHAPE[1]-1)))
    majority = 2*freq >= len(source)
    # Match acquisition progress without accessing target reference bins.
    timed = np.floor(np.linspace(0,len(source)-1,len(target)) + .5).astype(int)
    source_set = set(source)
    possible = int(sum(bool((freq[mask(box)]>0).any()) for box in target))
    return dict(frozen_source_only_location_score=score([fixed]*len(target),target),
                tied_source_only_maximizing_locations=int(candidates.sum()),
                source_fixed_mask_at_least_half_of_frames=score([majority]*len(target),target),
                nearest_source_frame_by_normalized_frame_index=score((mask(source[i]) for i in timed),target),
                geometry_reuse_diagnostic=dict(target_boxes_identical_to_any_source=int(sum(b in source_set for b in target)),
                                               target_boxes_overlapping_any_source=possible))


def main():
    with Archive() as remote, zipfile.ZipFile(remote) as pack:
        sequences = sorted(k for k in index(pack) if k.endswith("_SeaBoat"))
        if [index(pack)[s] for s in sequences] != [92,111]:
            raise ValueError("The two historical sea series changed")
        members = sorted(pack.infolist(), key=lambda v:v.header_offset)
        ends = {a.filename:b.header_offset for a,b in zip(members,members[1:])}
        ends[members[-1].filename] = pack.start_dir
        records = [read_sequence(remote,pack,ends,s,j) for j,s in enumerate(sequences)]
    early,late = [v[0] for v in records]
    checks = [item for _,rows,_ in records for item in rows]
    dense_matches = all(v["dense_equals_full_box"] for v in checks)
    checked = dict(sampled=len(checks),
                   dense_equals_inclusive_json_rectangle=sum(v["dense_equals_full_box"] for v in checks),
                   dense_disagreement_pixels_sum=sum(v["dense_symmetric_difference"] for v in checks),
                   sparse_foreground_contained_in_box=sum(v["sparse_inside_box"] for v in checks),
                   sparse_contains_json_box_center=sum(v["sparse_contains_center"] for v in checks),
                   foreground_pixels_dense=sorted({v["dense_pixels"] for v in checks}),
                   foreground_pixels_sparse=sorted({v["sparse_pixels"] for v in checks}))
    result = dict(dataset="KuRALS-PD two same-day maritime sequences",radar_observations_read_by_this_control=0,
                  box_annotation_bytes=sum(sizes for _,_,sizes in records),reference_shape=SHAPE,box_shape=BOX_SHAPE,
                  geometry_order="Doppler row, range column; inclusive corners",
                  protocol="Choose the 3 by 5 constant rectangle maximizing source foreground overlap; row-major tie break. Secondary source majority at >=0.5. An additional template follows the source frames at the same fractional progress, rounded half-up. No target position fitting.",
                  split={"early":describe(early),"late":describe(late)},released_weak_label_checks=checked,
                  cross_sequence_box_results={"early_to_late":direction(early,late),"late_to_early":direction(late,early)} if dense_matches else None,
                  comparison_to_publication="All 203 released SeaBoat JSON rectangles and get_box() in the authors' fixed code have 3 Doppler rows by 5 range columns. Section 3.4 of the paper describes half-lengths of 5 Doppler and 3 range bins for PD. This check uses the released labels.",
                  scope="Sparse and dense foreground counted in Boat channel. Interpretable only as agreement with author weak-reference bins. Independent vessel counts, segmentation outlines and complete-background error are unavailable.",
                  source_code="https://github.com/lihua199710/KuRALS/blob/abc63a685402178568c29031a3e65c8a95e98109/kurals/dataset_process/kuralspd_processing.py",
                  source_split="https://github.com/lihua199710/KuRALS/blob/abc63a685402178568c29031a3e65c8a95e98109/kurals/loaders/dataset.py",
                  paper="https://doi.org/10.3390/rs18010173")
    (HERE/"geometry_control.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
