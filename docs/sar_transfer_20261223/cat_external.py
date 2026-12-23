"""Image-only zero-shot CAT Mask R-CNN inference for SSDD and Instance-RSDD.

Use Python from the original CAT environment with -I -B. Supply --repo pointing
to the audited CATNet revision, --weights containing the HRSID aug 6x checkpoint,
and --root with DOMAIN/test_images.json plus DOMAIN/images/*.jpg.
No target-domain training, threshold search, labels, or timing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PRE = HERE.parent / 'sar_compare_20261223'
REPLAY = '21b66baed799e8c8003361e45efbcccddfad35d303ea18aa55fcff16d6bca2d7'
PINS = {
    'ssdd': (232, '94a3451d6770835dbd6678dd17cde27f4bddfc19e04c42c38ad43bf546462ad2',
             '1a58a2770a376e47dde1b6886b6ac012e74b35e983599581c75f9d8ab7e6e617'),
    'rsdd': (740, '7fc68717108ad0784242d54f3935b1a5888dc06e9e5424ae75e46805bb34d7cf',
             '1803f9a8dc345c1ede2ed89454a003a64ed4a334e574e7972fe412c97c5aa1fb'),
}
if not __debug__ or hashlib.sha256((PRE/'cat_replay.py').read_bytes()).hexdigest() != REPLAY:
    raise RuntimeError('Enable assertions and use the audited CAT replay source')
sys.path.insert(0, str(PRE))
import cat_replay as cat
from cat_replay import cv2, digest, mask, np


def predict_one(net, im, iid):
    from mmdet.apis import inference_detector
    result = inference_detector(net, im)
    h, w = im.shape[:2]
    assert tuple(result.ori_shape[:2]) == (h, w)
    # The release resizes with long side <= 1200 and short side <= 1000.
    scale = min(1200.0/max(h,w), 1000.0/min(h,w))
    resized = tuple(int(v*scale + .5) for v in (h,w))
    assert tuple(result.img_shape[:2]) == resized
    ins = result.pred_instances.cpu().numpy()
    assert len(ins) <= 1000 and not np.any(ins.labels)
    assert np.isfinite(ins.scores).all()
    output = []
    for j in np.argsort(-ins.scores, kind='stable')[:100]:
        array = ins.masks[j]
        assert array.shape == (h,w)
        rle = mask.encode(np.asfortranarray(array, dtype=np.uint8))
        rle['counts'] = rle['counts'].decode('ascii')
        output.append(dict(image_id=iid, category_id=1, score=float(ins.scores[j]), segmentation=rle))
    return output, len(ins)


def verify(path, rows):
    count = 0
    with path.open('rb') as f:
        for image in rows:
            d = json.loads(next(f))
            assert d['image_id'] == image['id'] and len(d['coco']) <= 100
            last = 1.0
            for r in d['coco']:
                assert r['image_id'] == image['id'] and r['category_id'] == 1
                assert 0 <= r['score'] <= last
                last = r['score']
                m = r['segmentation']
                assert m['size'] == [image['height'], image['width']]
                assert isinstance(m['counts'], str) and list(mask.decode(m).shape) == m['size']
                count += 1
        assert not f.read()
    return count


def run(root, domain, net, details):
    base = root/domain
    roster = base/'test_images.json'
    expected, pin, jpg = PINS[domain]
    assert digest(roster) == pin
    items = json.loads(roster.read_bytes())
    assert len(items) == len({r['id'] for r in items}) == len({r['file_name'] for r in items}) == expected
    assert all(Path(r['file_name']).name == r['file_name'] and r['file_name'].lower().endswith('.jpg')
               for r in items)
    folder = root/('test_'+domain+'_cat')
    folder.mkdir()
    path = folder/'cat.jsonl'
    chain = hashlib.sha256()
    count = empty = over = 0
    with path.open('x', encoding='utf8', newline='\n') as f:
        for j, row in enumerate(items, 1):
            data = (base/'images'/row['file_name']).read_bytes()
            chain.update(hashlib.sha256(data).digest())
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            assert im.shape == (row['height'], row['width'], 3)
            preds, n_before = predict_one(net, im, row['id'])
            count += len(preds)
            over += int(n_before > 100)
            empty += int(not preds)
            f.write(json.dumps(dict(image_id=row['id'], coco=preds),
                               separators=(',',':'), allow_nan=False)+'\n')
            if j % 100 == 0:
                print(domain, j, count, flush=True)
    assert chain.hexdigest() == jpg and digest(roster) == pin
    assert verify(path, items) == count
    record = dict(domain=domain, profile='cat', outputs={'cat':digest(path)}, images=expected,
                  roster=pin, jpg=chain.hexdigest(), source=digest(Path(__file__)),
                  replay=REPLAY, revision=cat.REV, weights_sha256=cat.WEIGHTS['cat'][1],
                  parameters=details['parameters'], versions=details['versions'],
                  resize=details['resize'], keep_ratio=details['keep_ratio'], rcnn=details['rcnn'],
                  max_dets=100, detections=count, empty_images=empty, truncated_images=over,
                  training='Published HRSID aug 6x weights, no target-domain adaptation')
    cat.save(folder/'receipt.json', record)
    print('VERIFIED', domain, count, empty, over, record['outputs']['cat'], flush=True)


def main(a):
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.40)
    net, details = cat.setup(a)
    assert details['parameters'] == 54614130
    cat.load(a, net, 'cat')
    net.cuda().eval()
    for domain in a.domains:
        run(a.root, domain, net, details)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('repo','weights','root'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--domains', nargs='+', choices=list(PINS), default=list(PINS))
    main(parser.parse_args())
