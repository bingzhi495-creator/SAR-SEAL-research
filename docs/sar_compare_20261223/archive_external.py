"""Read two immutable local MMDetection exports without unpickling.

Only two pinned protocol-2 files are accepted. GLOBAL and REDUCE are parsed
as data, never imported or invoked. Decode only the 1D label and score views
of the old little-endian CPU storages. COCO arrays remain private. Keep
the empty predicted masks and the original per-image order.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
import pickletools
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rfdetr_prompt_20261222"))
import evaluate as ev
import numpy as np
from pycocotools import mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CHECK = ev.require
PINS = {
    "solo": ("SAR_seg_result_solo", "779ee6c836ea3ca895ba9e24146de5e0922e74ef00e17057ed665066ec4d686a",
             "20240306_102121", "3551b4cfebd06095421261d8c16a1bde6e2dc8f5c0b7a4d8e7c65f663573db81",
             800, 50, 16813, 6, 0),
    "yolact": ("SAR_yolact", "ebe73eca898ae02f229a0818823bc6979e5f39ebb5d423a472818b3b6f540d0b",
               "20240315_141003", "911c9feb9c3a5e64084d2e4bb5a05d16f04c6f3ddba39922e80ac35310b169b3",
               550, 55, 21117, 1, 6065),
}
KEYS = ("AP", "AP50", "AP75", "APs", "APm", "APl")


class Symbol:
    def __init__(self, name):
        self.name = name


class View:
    def __init__(self, storage, offset, shape, stride):
        self.storage = storage
        self.offset = offset
        self.shape = shape
        self.stride = stride

    def decode(self, expected):
        # Legacy torch storage consists of five metadata records, an unsigned
        # 64-bit count, then the flat values. Tensor stride need not be one.
        pos, ids = 0, []
        for _ in range(5):
            for op, arg, offset in pickletools.genops(self.storage[pos:]):
                if op.name == "GLOBAL":
                    ids.append(arg)
            CHECK(op.name == "STOP", "Unterminated storage metadata")
            pos += offset + 1
        CHECK(ids == [expected], "Unexpected storage dtype")
        dtype = {"torch LongStorage": "<i8", "torch FloatStorage": "<f4"}[expected]
        count = int.from_bytes(self.storage[pos:pos+8], byteorder="little")
        flat = np.frombuffer(self.storage[pos+8:], dtype=dtype)
        CHECK(len(flat) == count and 0 <= self.offset <= count
              and len(self.shape) == 1 and self.stride in ((1,), (5,)), "Unexpected tensor")
        step = self.stride[0]
        result = flat[self.offset:self.offset+self.shape[0]*step:step]
        CHECK(result.shape == self.shape, "Short tensor")
        return result


def parse(raw):
    stack, memo, marks = [], {}, []
    for op, v, position in pickletools.genops(raw):
        kind = op.name
        if kind == "PROTO":
            CHECK(v == 2 and position == 0, "Expected protocol 2")
        elif kind == "MARK":
            marks.append(len(stack))
        elif kind == "EMPTY_LIST":
            stack.append([])
        elif kind == "EMPTY_DICT":
            stack.append({})
        elif kind == "EMPTY_TUPLE":
            stack.append(())
        elif kind in ("BINUNICODE", "BININT", "BININT1", "BININT2", "BINFLOAT"):
            stack.append(v)
        elif kind == "NEWFALSE":
            stack.append(False)
        elif kind in ("BINPUT", "LONG_BINPUT"):
            memo[v] = stack[-1]
        elif kind in ("BINGET", "LONG_BINGET"):
            stack.append(memo[v])
        elif kind == "APPEND":
            item = stack.pop()
            stack[-1].append(item)
        elif kind in ("APPENDS", "SETITEMS", "TUPLE"):
            n = marks.pop()
            items = stack[n:]
            del stack[n:]
            if kind == "APPENDS":
                stack[-1].extend(items)
            elif kind == "SETITEMS":
                CHECK(len(items) % 2 == 0, "Unpaired mapping")
                stack[-1].update(ev.unique(list(zip(items[::2], items[1::2]))))
            else:
                stack.append(tuple(items))
        elif kind in ("TUPLE1", "TUPLE2", "TUPLE3"):
            n = int(kind[-1])
            items = stack[-n:]
            del stack[-n:]
            stack.append(tuple(items))
        elif kind == "GLOBAL":
            stack.append(Symbol(v))
        elif kind == "REDUCE":
            args = stack.pop()
            label = stack.pop().name
            if label == "_codecs encode":
                CHECK(len(args) == 2 and args[1] == "latin1", "Unexpected encoding")
                stack.append(args[0].encode("latin1"))
            elif label == "torch.storage _load_from_bytes":
                CHECK(len(args) == 1 and type(args[0]) is bytes, "Unexpected storage")
                stack.append(args[0])
            elif label == "torch._utils _rebuild_tensor_v2":
                stack.append(View(*args[:4]))
            elif label == "collections OrderedDict":
                CHECK(not args, "Unexpected metadata")
                stack.append(None)
            else:
                raise ValueError("Unexpected symbol")
        elif kind == "STOP":
            CHECK(len(stack) == 1 and not marks and position + 1 == len(raw), "Incomplete archive")
            return stack[0]
        else:
            raise ValueError("Unexpected opcode")
    raise ValueError("Unterminated archive")


def extract(root, key, db):
    folder, pin, code, log_pin, size, epoch, count, empty, zero = PINS[key]
    raw = (root / folder / "latest.pkl").read_bytes()
    log = (root / folder / code / (code + ".log")).read_bytes()
    CHECK(sha256(raw).hexdigest() == pin and sha256(log).hexdigest() == log_pin, "Archive mismatch")
    lines = [line.decode("ascii") for line in log.splitlines()[-2:]]
    CHECK("Epoch(val) [%d][1962/1962]" % epoch in lines[-1], "Wrong final validation record")
    last = re.search(r"segm_mAP_copypaste: ([0-9. ]+)", lines[-2])
    CHECK(last is not None and len(last[1].split()) == 6, "Wrong log metric")
    logged = {k: float(v) * 100 for k, v in zip(KEYS, last[1].split())}
    names = {im["file_name"]: im["id"] for im in db["images"]}
    seen, predictions, labels, nempty = set(), [], Counter(), 0
    data = parse(raw)
    for r in data:
        iid = r["img_id"]
        CHECK(iid == names[Path(r["img_path"]).name] and iid not in seen, "Image identity mismatch")
        CHECK(r["ori_shape"] == (800, 800) and r["img_shape"] == (size, size), "Wrong image shape")
        seen.add(iid)
        p = r["pred_instances"]
        scores = p["scores"].decode("torch FloatStorage")
        seg = p["masks"]
        # The six empty SOLO records carry shape-(0,) float label tensors.
        lb = "torch FloatStorage" if key == "solo" and not seg else "torch LongStorage"
        cats = p["labels"].decode(lb)
        CHECK(len(cats) == len(scores) == len(seg) == p["bboxes"].shape[0] <= 100, "Invalid counts")
        CHECK(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
              and (np.diff(scores) <= 0).all(), "Score order or range changed")
        labels.update(map(int, cats))
        nempty += not seg
        for s, m in zip(scores, seg):
            CHECK(m["size"] == [800, 800], "RLE shape")
            enc = m["counts"].decode("ascii")
            ev.check_rle(enc)
            predictions.append(dict(image_id=iid, category_id=1, score=float(s),
                                    segmentation=dict(size=[800, 800], counts=enc)))
    CHECK(seen == set(names.values()) and len(predictions) == count and nempty == empty, "Incomplete export")
    CHECK(labels == {0: count} and [(x["id"], x["name"]) for x in db["categories"]] == [(1, "ship")],
          "Class mapping is ambiguous")
    empty_masks = int((mask.area([x["segmentation"] for x in predictions]) == 0).sum())
    CHECK(empty_masks == zero, "Empty masks changed")
    record = dict(archive_sha256=pin, log_sha256=log_pin, input_side=size,
                  original_side=800, images=len(seen), detections=count, empty_images=nempty,
                  empty_masks=empty_masks, observed_label_counts=dict(labels), log_epoch=epoch,
                  log_metrics=logged, image_names_and_ids_verified=True)
    return predictions, record


def evaluate(db, rows):
    with redirect_stdout(StringIO()):
        source = COCO()
        source.dataset = deepcopy(db)
        source.createIndex()
        dt = source.loadRes(deepcopy(rows))
        evaluation = COCOeval(source, dt, "segm")
        evaluation.params.imgIds = sorted(source.imgs)
        evaluation.params.catIds = [1]
        evaluation.params.maxDets = [1, 10, 100]
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    prec = evaluation.eval["precision"][:, :, 0, 0, -1]
    CHECK(prec.shape == (10, 101) and prec.min() >= 0, "Invalid precision")
    m = {k: float(v * 100) for k, v in zip(KEYS, evaluation.stats[:6])}
    m.update(AP90=float(prec[8].mean()*100), AP95=float(prec[9].mean()*100),
             AR100=float(evaluation.stats[8]*100))
    CHECK(all(0 <= v <= 100 for v in m.values()), "Missing metric")
    return m


def main(a):
    db, groups = ev.ground_truth(a.gt, "test")
    a.out.mkdir(parents=True, exist_ok=True)
    a.summary.parent.mkdir(parents=True, exist_ok=True)
    CHECK(not a.summary.exists(), "Summary already exists")
    report = dict(split="test", images=len(groups), annotations=len(db["annotations"]),
                  groups=len(set(groups.values())), gt_sha256=ev.JPG_TEST, roster_sha256=ev.SPLITS["test"][3],
                  metric="COCO segm", units="percent", max_dets=[1, 10, 100],
                  parser_sha256=ev.digest(Path(__file__)), verifier_sha256=ev.digest(Path(ev.__file__)),
                  pycocotools=version("pycocotools"), numpy=np.__version__, results={},
                  scope="Legacy local MMDetection exports. Sole observed label 0 mapped to the sole official "
                        "class ship=1. All scores and masks retained, including zero-area predictions. "
                        "The image names and IDs match. Training split, original image bytes and exact checkpoint "
                        "association of later exports are unverified. Log values are diagnostics only.")
    for key in PINS:
        rows, rec = extract(a.archive, key, db)
        output = a.out / (key + ".json")
        raw = json.dumps(rows, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
        if not output.exists():
            with output.open("xb") as f:
                f.write(raw)
        CHECK(output.read_bytes() == raw, "Existing output differs")
        parsed = json.loads(output.read_bytes(), object_pairs_hook=ev.unique)
        CHECK(parsed == rows, "COCO readback failed")
        metrics = evaluate(db, parsed)
        deltas = {k: metrics[k] - rec["log_metrics"][k] for k in KEYS}
        rec.update(coco_sha256=sha256(raw).hexdigest(), metrics=metrics,
                   delta_vs_logged_points=deltas, log_agrees_at_reported_precision=all(
                       abs(x) <= 0.05000001 for x in deltas.values()))
        report["results"][key] = rec
        print(key, metrics, rec["log_agrees_at_reported_precision"], flush=True)
    CHECK(ev.digest(a.gt) == ev.JPG_TEST and all(ev.digest(a.out / (k + ".json")) == v["coco_sha256"]
          for k, v in report["results"].items()), "Input or output changed")
    with a.summary.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print("VERIFIED", ev.digest(a.summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "gt", "out", "summary"):
        p.add_argument("--" + arg, type=Path, required=True)
    main(p.parse_args())
