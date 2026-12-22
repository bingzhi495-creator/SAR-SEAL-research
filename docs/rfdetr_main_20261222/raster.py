"""Export RF-DETR's native ship candidates without copying dense masks to the CPU."""
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as codec


def _compress(indices, n):
    # An extra boundary before each mask starts the initial background run.
    # A positive first pixel therefore emits a zero run, as required by COCO.
    starts = np.arange(n + 1, dtype=indices.dtype) * 640000
    cuts = np.searchsorted(indices, starts)
    boundaries = np.insert(indices, cuts, starts)
    runs = np.diff(boundaries).astype(np.uint32)
    offsets = (cuts + np.arange(n + 1)).tolist()
    masks = [dict(size=[800, 800], counts=runs[i:j]) for i, j in zip(offsets, offsets[1:])]
    encoded = codec.frPyObjects(masks, 800, 800)
    return [dict(size=r["size"], counts=r["counts"].decode("ascii")) for r in encoded]


def _raster(selected):
    # Retain the original interpolation layout and threshold, including exact zero.
    n = len(selected)
    flat = torch.empty((n, 800, 800), dtype=torch.bool, device=selected.device)
    values = F.interpolate(selected[:, None], (800, 800), mode="bilinear", align_corners=False)
    torch.gt(values[:, 0].transpose(1, 2), 0, out=flat)
    del values
    flat = flat.view(n, -1)
    changes = torch.empty_like(flat)
    changes[:, 0] = flat[:, 0]
    torch.ne(flat[:, 1:], flat[:, :-1], out=changes[:, 1:])
    del flat
    indices = torch.nonzero(changes.view(-1), as_tuple=True)[0].cpu().numpy()
    return _compress(indices, n)


@torch.no_grad()
def records(raw, rows, *, max_planes=128):
    """Return one stock record per row, preserving batch order and duplicate IDs.

    max_planes caps the number of 800x800 masks in one interpolation. On CUDA
    allocation failure, retry smaller chunks without changing device or precision.
    """
    b = len(rows)
    logits, masks = raw["pred_logits"], raw["pred_masks"]
    if logits.shape != (b, 164, 2) or masks.shape != (b, 164, 144, 144) or max_planes < 1:
        raise ValueError("Unexpected RF-DETR batch dimensions or invalid chunk size")
    if not b:
        return []
    if not torch.isfinite(masks).all():
        raise ValueError("Non-finite mask logits")
    probs = logits.sigmoid().flatten(1)
    joint = probs.argsort(dim=1, descending=True, stable=True)[:, :100]
    scores = probs.gather(1, joint).tolist()
    joint = joint.tolist()
    selected, result = [], []
    for i, row in enumerate(rows):
        iid = row["image_id"]
        ranks, coco = [], []
        for j, slot in enumerate(joint[i]):
            if slot % 2 == 0:
                selected.append(i * 164 + slot // 2)
                ranks.append(j + 1)
                coco.append(dict(image_id=iid, category_id=1, score=scores[i][j]))
        result.append(dict(image_id=iid, raw_query_count=164, native_count=100,
                           unmapped_slot1_count=100-len(ranks), native_ranks=ranks, coco=coco))

    source = masks.flatten(0, 1)
    ids = torch.tensor(selected, dtype=torch.long, device=masks.device)
    candidates = iter(d for block in result for d in block["coco"])
    start = 0
    while start < len(selected):
        end = min(start + max_planes, len(selected))
        try:
            encoded = _raster(source.index_select(0, ids[start:end]))
        except torch.cuda.OutOfMemoryError:
            if end - start <= 1:
                raise
            max_planes = (end - start) // 2
            continue
        if len(encoded) != end - start:
            raise RuntimeError("COCO encoder returned an unexpected number of masks")
        for mask in encoded:
            next(candidates)["segmentation"] = mask
        start = end
    return result
