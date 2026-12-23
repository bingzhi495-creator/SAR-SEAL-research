"""Native-pixel, image-only test of supervised CAT or archived Mask R-CNN.

The single view reuses the timed zero-degree prefix of the four rotations. --check
uses one test image and original HRSID parameters on CPU without writing files.
"""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cat_train as train
from cat_train import canvas, cv2, decode, digest, image_bytes, mask, np, save, torch

ROSTERS = {
    'ssdd': (232, '5f8cd0cfaefbc816f8e14cd72ac12fcc197ae0905a6d9e6919ba46838b9e5079'),
    'rsdd': (740, 'b5ab1c02e5863ff7199d8b82f0ffc7bbce7d93d9c92bc70ee8aee5ffb9813a4d'),
    'scene': (781, 'd253ccca34609a3133b65ea45fb21872d73c4640bdc000e061890f3a25b16ef3'),
}


def nms(rows):
    # Stable score order resolves ties by view 0/90/180/270, then model order.
    rows.sort(key=lambda r: -r['score'])
    keep = []
    for row in rows:
        if keep:
            ov = mask.iou([row['segmentation']], [k['segmentation'] for k in keep], [0]*len(keep))
            if float(ov.max()) > .60:
                continue
        keep.append(row)
        if len(keep) == 100:
            break
    return keep


@torch.no_grad()
def infer(net, gray, iid, timed):
    from mmdet.structures import DetDataSample
    if timed:
        torch.cuda.synchronize()
    t0 = perf_counter()
    field, (y, x, h, w) = canvas(gray)
    rows = []
    for k in range(4):
        image = torch.from_numpy(np.ascontiguousarray(np.rot90(field, k))).expand(3, -1, -1)
        sample = DetDataSample(metainfo=dict(img_id=iid, ori_shape=(800, 800), img_shape=(800, 800),
                                           scale_factor=(1., 1.), flip=False, flip_direction=None))
        result, = net.test_step(dict(inputs=[image], data_samples=[sample]))
        assert tuple(result.img_shape[:2]) == tuple(result.ori_shape[:2]) == (800, 800)
        ins = result.pred_instances.cpu().numpy()
        assert np.isfinite(ins.scores).all() and np.all((ins.scores >= 0) & (ins.scores <= 1))
        assert len(ins) <= net.test_cfg.rcnn.max_per_img
        if net.roi_head.bbox_head.num_classes == 1:
            assert not np.any(ins.labels)
        # Restore each mask before applying the output cap or multi-view NMS.
        # Predictions entirely on zero padding do not survive the crop.
        for j in np.argsort(-ins.scores, kind='stable'):
            if int(ins.labels[j]) != 0:
                continue
            assert ins.masks[j].shape == (800, 800)
            tile = np.rot90(ins.masks[j], -k)[y:y+h, x:x+w]
            if not tile.any():
                continue
            rle = mask.encode(np.asfortranarray(tile, dtype='u1'))
            rle['counts'] = rle['counts'].decode('ascii')
            rows.append(dict(image_id=iid, category_id=1, score=float(ins.scores[j]), segmentation=rle))
        if k == 0:
            single = rows[:100]
            if timed:
                torch.cuda.synchronize()
            first = perf_counter()-t0
    merged = nms(rows)
    if timed:
        torch.cuda.synchronize()
    return (single, merged), (first, perf_counter()-t0)


def validate(rows, item):
    assert len(rows) <= 100
    last = 1.
    for r in rows:
        m = r['segmentation']
        assert r['category_id'] == 1 and r['image_id'] == item['id']
        assert 0 <= r['score'] <= last
        last = r['score']
        assert m['size'] == [item['height'], item['width']] and isinstance(m['counts'], str)
        assert int(mask.area(m)) > 0


def stats(seconds, count):
    return dict(seconds=sum(seconds), fps=len(seconds)/sum(seconds), detections=count,
                median_ms=float(np.median(seconds)*1000), p95_ms=float(np.quantile(seconds, .95)*1000))


def run(a):
    net, origin = train.setup(a)
    if not a.check:
        assert a.fit and a.out and torch.cuda.is_available()
        receipt = a.fit/'train.json'
        meta = json.loads(receipt.read_bytes())
        pin = digest(receipt)
        assert (meta['model'], meta['domain'], meta['train']) == (a.model, a.domain, train.PINS[a.domain])
        assert meta['init'] == origin['init'] and meta['source'] == digest(Path(train.__file__))
        assert meta['parameters'] == origin['parameters'] and meta['versions'] == origin['versions']
        weight = a.fit/'model.pt'
        assert digest(weight) == meta['weights'] and meta['weights'] != meta['init']
        net.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True), strict=True)
        net.cuda()
    net.eval()
    folder = a.local/a.domain
    roster = folder/'test_images.json'
    expected, reference = ROSTERS[a.domain]
    assert digest(roster) == reference
    items = json.loads(roster.read_bytes())
    assert len(items) == len({r['id'] for r in items}) == len({r['file_name'] for r in items}) == expected
    assert all('segmentation' not in r and 'annotations' not in r for r in items)
    keys = {a.model: 1, a.model+'4': 4}
    if a.check:
        row = items[0]
        gray = decode(image_bytes(folder, row), row)
        results, _ = infer(net, gray, row['id'], False)
        for k, rows in zip(keys, results):
            validate(rows, row)
            print('CPU CHECK', a.domain, k, gray.shape, len(rows), flush=True)
        return
    a.out.mkdir(parents=True)
    chain = hashlib.sha256()
    times, counts = {k: [] for k in keys}, {k: 0 for k in keys}
    with ExitStack() as stack:
        streams = {k: stack.enter_context((a.out/(k+'.jsonl')).open('x', encoding='utf8', newline='\n'))
                   for k in keys}
        for j, row in enumerate(items, 1):
            raw = image_bytes(folder, row)
            chain.update(hashlib.sha256(raw).digest())
            gray = decode(raw, row)
            if j == 1:
                for _ in range(4):
                    infer(net, gray, row['id'], True)
            results, durations = infer(net, gray, row['id'], True)
            for k, rows, duration in zip(keys, results, durations):
                times[k].append(duration)
                validate(rows, row)
                counts[k] += len(rows)
                streams[k].write(json.dumps(dict(image_id=row['id'], coco=rows),
                                            separators=(',', ':'), allow_nan=False)+'\n')
            if j % 50 == 0:
                print('TEST', a.domain, a.model, j, counts, flush=True)
    assert digest(roster) == reference and digest(receipt) == pin
    timings = {k: stats(times[k], counts[k]) for k in keys}
    outputs = {k: digest(a.out/(k+'.jsonl')) for k in keys}
    report = dict(domain=a.domain, split='test', profile=a.model, model=a.model, seed=meta['seed'],
        images=expected, roster=reference, jpg=chain.hexdigest(), source=digest(Path(__file__)),
        loader=meta['source'], fit=pin, weights=meta['weights'], train=meta['train'], **origin,
        params=origin['parameters'], device=torch.cuda.get_device_name(), steps=meta['steps'],
        batch=1, warmup=4, size=800, native_pixels=True, max_dets=100, views=keys,
        merge='per-view model postprocessing; 4 views use greedy mask NMS > 0.60 on restored masks',
        timing='synchronized 0-degree prefix and total 4-view pass from decoded gray to RLE, excluding file I/O',
        timings=timings, fps={k: timings[k]['fps'] for k in keys}, outputs=outputs)
    save(a.out/'receipt.json', report)
    print('VERIFIED', a.domain, a.model, timings, outputs, flush=True)


if __name__ == '__main__':
    parser = train.common()
    parser.add_argument('--fit', type=Path)
    run(parser.parse_args())
