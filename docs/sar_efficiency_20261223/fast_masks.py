"""Batch the rotation views of each prompt and encode local mask runs directly.

Use one caller per process, as in sar_rebuild_20261223/online.py. Set the
refined.arms and query_masks.matrix options in the caller. The default four
views preserve the scoring recipe. Check finite-precision changes when moving
from independent forward passes to a larger cuDNN batch.
"""
from contextlib import contextmanager
from pathlib import Path
import sys
import numpy as np
from pycocotools import mask
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sar_gain_20261223'))
from raster import boundary, fields
import refined as h


def _local_rle(data, x, y):
    """Encode a binary crop as 800 x 800 COCO RLE without a full-image scan."""
    height, width = data.shape
    if not (0 <= x <= 800-width and 0 <= y <= 800-height):
        raise ValueError("Mask origin outside image")
    if height == 800 or data.size > 128*1024:
        # Full-height crops can join across columns. Dense crops are cheaper
        # to encode with the normal C implementation regardless of height.
        if not data.any():
            return None
        canvas = np.zeros((800, 800), np.uint8, order='F')
        canvas[y:y+height, x:x+width] = data
        result = mask.encode(canvas)
    else:
        # Add one zero before and after each column. A change at row j
        # denotes a run boundary at offset (x+i)*800 + y+j in the full image.
        padded = np.empty((width, height+2), bool)
        padded[:, 0] = padded[:, -1] = False
        padded[:, 1:-1] = data.T
        changes = np.flatnonzero(padded[:, 1:] != padded[:, :-1])
        if not len(changes):
            return None
        cols, rows = np.divmod(changes, height+1)
        boundaries = (x+cols)*800 + y+rows
        runs = np.empty(len(boundaries)+1, np.int64)
        runs[0] = boundaries[0]
        runs[1:-1] = np.diff(boundaries)
        runs[-1] = 640000 - boundaries[-1]
        if not runs[-1]:
            runs = runs[:-1]
        result = mask.frPyObjects(dict(size=[800, 800], counts=runs.tolist()), 800, 800)
    return dict(size=[800, 800], counts=result['counts'].decode('ascii'))


@contextmanager
def compact_rle():
    """Limit the alternate encoder to the enclosed query_masks.one call."""
    original = h.d.encode
    try:
        h.d.encode = _local_rle
        yield
    finally:
        h.d.encode = original


def _rotated_batch(items, rotations, device):
    raw, wh, geometry = map(np.stack, zip(*items))
    gray = torch.from_numpy(raw).to(device).float().unsqueeze(1) / 255.
    wh = torch.from_numpy(wh).to(device)
    side = torch.from_numpy(geometry[:, 2].copy()).to(device)
    z = fields.features(gray, torch.zeros_like(wh), wh, side, 160)
    # The two signed box-distance channels exchange roles after odd turns.
    swapped = torch.cat((z[:, :2], z[:, 3:4], z[:, 2:3], z[:, 4:]), 1)
    batch = torch.cat([(swapped if i & 1 else z).rot90(i, (2, 3)) for i in rotations])
    return batch.contiguous(memory_format=torch.channels_last), geometry


def _infer(heads, batch, rotations):
    n = len(rotations)
    fields_out, quality_out = [], []
    for model in heads:
        with torch.autocast(device_type=batch.device.type, dtype=torch.bfloat16,
                            enabled=batch.is_cuda):
            logits, quality = model(batch)
        views = logits.sigmoid().chunk(n)
        aligned = torch.stack([v.rot90(-i % 4, (2, 3)) for i, v in zip(rotations, views)])
        # Retain the original half-precision rounding before averaging heads.
        fields_out.append(aligned.mean(0).half())
        quality_out.append(quality.sigmoid().reshape(n, -1, 11).mean(0))
    prob = torch.stack(fields_out).mean(0, dtype=torch.float32).half().cpu().numpy()
    quality = torch.stack(quality_out).mean(0, dtype=torch.float32).cpu().numpy()
    if not np.isfinite(prob).all() or not np.isfinite(quality).all():
        raise FloatingPointError("Nonfinite segmentation output")
    return prob, quality


@torch.inference_mode()
def fields_for(heads, edge, gray, boxes, *, rotations=(0, 1, 2, 3)):
    """Fill the refined buffers. Passing fewer heads or turns is an ablation."""
    rotations = tuple(rotations)
    if not rotations or len(set(rotations)) != len(rotations) or any(
            i not in range(4) for i in rotations):
        raise ValueError("Expected distinct quarter turns")
    if not heads or any(net.training for net in (*heads, edge)):
        raise ValueError("Use at least one head and set every network to eval mode")
    n = len(boxes)
    h.fields = np.empty((n, 2, 160, 160), np.float16)
    h.quality = np.empty((n, 11), np.float32)
    h.geo = np.empty((n, 3), np.float32)
    h.orig = np.empty((n, 2), np.int64)
    h.native = np.empty((n, 2, 128, 128), np.float16)
    if not n:
        return
    device = next(heads[0].parameters()).device
    examples = list(fields.examples(gray, boxes, 160, .93))
    step = min(32, 64 // len(rotations))
    for start in range(0, n, step):
        stop = min(n, start+step)
        batch, h.geo[start:stop] = _rotated_batch(examples[start:stop], rotations, device)
        h.fields[start:stop], h.quality[start:stop] = _infer(heads, batch, rotations)
        tiles = []
        for i in range(start, stop):
            b = boxes[i]
            pos = np.rint((np.asarray(b[:2])+b[2:4])*.5-64).astype(int)
            h.orig[i] = pos
            local = h.geo[i].copy()
            local[:2] -= pos
            tiles.append((boundary.native(gray, pos), boundary.sample_fields(h.fields[i], local)))
        h.native[start:stop] = boundary.predict(edge, tiles)
