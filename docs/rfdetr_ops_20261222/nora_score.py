"""Score frozen NORA exports against all DEV705 annotations with standard COCO masks."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nora_grid import STOCK, GT, checked, require, argparse, json, np, ProcessPoolExecutor
from importlib.metadata import version
from contextlib import redirect_stdout
from io import StringIO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def score(task):
    name, path, sha, root, expected = task
    labels = checked(root/GT, "393b3da233991dc5fafc98b4ddeaa341b042d9571434ef8ce53c3f2fdada5628")
    gt = COCO()
    gt.dataset = json.loads(labels)
    rows = [json.loads(line) for line in checked(path/STOCK, sha).splitlines()]
    dets = [d for row in rows for d in row["coco"]]
    require(len(dets) == expected, "All mapped candidates")
    with redirect_stdout(StringIO()):
        gt.createIndex()
        require(len(rows) == len(gt.imgs) == 705 and len(gt.anns) == 1782
                and set(gt.imgs) == {row["image_id"] for row in rows}, "All images and labels")
        ev = COCOeval(gt, gt.loadRes(dets), "segm")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    require(ev.params.maxDets == [1, 10, 100] and abs(ev.params.iouThrs[8]-.9) < 1e-12,
            "Original COCO thresholds")
    p = ev.eval["precision"][8, :, 0, 0, -1]
    s = dict(zip(("AP", "AP50", "AP75", "APs", "APm", "APl"), 100*ev.stats[:6]))
    s.update(AP90=100*float(np.mean(p[p >= 0])), AR100=100*ev.stats[8])
    return name, s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    data = json.loads((args.folder/"predictions.json").read_bytes())
    tasks = [(name, args.folder/name, sha, args.root, data["counts"]["mapped"])
             for name, sha in data["predictions"].items()]
    data.update(coco={}, annotations=1782, pycocotools=version("pycocotools"))
    with ProcessPoolExecutor(args.workers) as pool:
        for name, s in pool.map(score, tasks):
            data["coco"][name] = s
            print(name, *[round(s[k], 6) for k in ("AP", "AP75", "AP90")], flush=True)
    (args.folder/"score.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
