"""One paired FIT pass. Only the last mask readout is supervised.

The frozen detector uses its inference group throughout. Hungarian matches,
uncertain points and target samples are produced once per image from the
original EMA model. Each branch gets the same tensors in the same order.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import (PINS, LAYOUT, checked, decode_pil_image_bytes, encode, json,
                    load, manifest, np, parser, sha, time, torch, F)
from collections import defaultdict
from copy import deepcopy
import math
from pycocotools.coco import COCO
from rfdetr.models.matcher import HungarianMatcher
from rfdetr.models.criterion import (calculate_uncertainty, dice_loss, get_uncertain_point_coords_with_randomness,
                                     point_sample, sigmoid_ce_loss, _sample_target_masks_at_points)
from docs.rfdetr_geofield_20261221.rf_geofield import attach_geofield


ARMS = ("local", "image", "uniform", "last", "local3")
LR = 0.0003
ORDER = 20261221
ACCUM = 4


def branches(head, arms):
    modules = {}
    for name in arms:
        if name == "last":
            modules[name] = deepcopy(head.blocks[-1]).requires_grad_(True)
        else:
            copy = deepcopy(head)
            modules[name] = attach_geofield(copy, "local" if name == "local3" else name,
                                            kernel=3 if name == "local3" else 5)
    return modules


class Tap:
    """Keep only the input and output of block 4 and its projected queries."""
    def __init__(self, head):
        self.head = head
        self.handles = (head.blocks[-1].register_forward_hook(self.block),
                        head.query_features_proj.register_forward_hook(self.query))
        self.waiting = False

    def block(self, mod, x, y):
        self.before, self.after, self.waiting = x[0], y, True

    def query(self, mod, x, y):
        if self.waiting:
            self.q, self.waiting = y, False

    def logits(self, name, branch, indices=None):
        val = branch(self.before if name == "last" else self.after)
        q = self.q if indices is None else self.q[:, indices]
        return torch.einsum("bchw,bnc->bnhw", self.head.spatial_features_proj(val), q) + self.head.bias

    def close(self):
        for handle in self.handles:
            handle.remove()


def fit_rows(root):
    folder = root/LAYOUT
    raw = checked(folder/"_annotations.coco.json", "e95cf26cc60a2c6fb651e907541380a256f2df7b1e153244a6c0f803b0b19f8f")
    db = COCO()
    db.dataset = json.loads(raw)
    db.createIndex()
    meta = json.loads(checked(folder.parent/"NATIVE_FIT_LAYOUT_MANIFEST_PRIVATE.json",
                              "a7e4d2a7ff9e8ff238adbf94a1d0397553d8746e2558c316db4e417f86f8fec9"))
    rows = {r["image_id"]:r for r in meta["images"]}
    assert len(rows) == 2937 and set(rows) == set(db.imgs) and len(db.anns) == 9260
    assert set(rows).isdisjoint(r["image_id"] for r in manifest(root, "dev"))
    assert set(r["image_id"] for r in manifest(root, "fit")) <= set(rows)
    return db, [rows[k] for k in np.random.default_rng(ORDER).permutation(sorted(rows))]


def sample(root, db, row):
    iid = row["image_id"]
    assert db.imgs[iid]["file_name"] == row["native_basename"]
    image, _ = decode_pil_image_bytes(checked(root/LAYOUT/row["native_basename"], row["encoded_sha256"]), draft_size=None)
    labels = db.imgToAnns[iid]
    assert image.size == (800,800) and all(a["iscrowd"] == 0 and a["category_id"] == 1 for a in labels)
    if not labels:
        return image, None
    mask = torch.from_numpy(np.stack([db.annToMask(a) for a in labels]))[:, None].float()
    center = F.interpolate(mask, size=(576,576), mode="nearest-exact")[:, 0].bool()
    legacy = F.interpolate(mask, size=(576,576), mode="nearest")[:, 0].bool()
    keep = legacy.flatten(1).any(1) & center.flatten(1).any(1)
    if not keep.any():
        return image, None
    box = torch.tensor([a["bbox"] for a in labels],dtype=torch.float32)[keep] / 800.
    box[:, :2] += box[:, 2:]*.5
    return image, dict(masks=center[keep].cuda(), boxes=box.cuda(), labels=torch.zeros(len(box),dtype=torch.long,device="cuda"))


@torch.no_grad()
def supervision(matcher, pred, target):
    indices = matcher(pred, [target], group_detr=1)
    ids = indices[0][0].cuda()
    ref = pred["pred_masks"][0, ids, None]
    coords = get_uncertain_point_coords_with_randomness(ref, calculate_uncertainty, 1296, 3, 0.75)
    gt = _sample_target_masks_at_points([target], indices, coords)
    assert len(ids) == len(target["boxes"]) and gt.shape == (len(ids),1296)
    return ids, coords, gt


def train(args):
    base = args.work/str(args.seed)
    replay = json.loads((base/"dev/base/replay.json").read_bytes())
    assert replay["checkpoint"] == PINS[args.seed][1]
    model, prepare = load(args)
    head = model.segmentation_head
    branches_ = branches(head, args.arms)
    tap = Tap(head)
    matcher = HungarianMatcher(cost_class=2, cost_bbox=5, cost_giou=2, cost_mask_ce=5, cost_mask_dice=5,
                               mask_point_sample_ratio=16)
    db, rows = fit_rows(args.root)
    root = base/("smoke" if args.smoke else "train")
    root.mkdir(exist_ok=False)
    if args.smoke:
        rows = rows[:12]
    states = {}
    optim = {}
    for name, op in branches_.items():
        ps = [p for p in op.parameters() if p.requires_grad]
        states[name] = dict(trainable=sum(p.numel() for p in ps), registered=sum(p.numel() for p in op.parameters()),
                            loss=[], updates=0)
        optim[name] = torch.optim.AdamW(ps, lr=LR, weight_decay=.0001)
    print("start", states, flush=True)
    torch.manual_seed(ORDER)
    t = time.perf_counter()
    count = skipped = seen = updates = 0
    nsteps = math.ceil(len(rows)/ACCUM)
    for pos in range(0,len(rows),ACCUM):
        lr = LR * min(1,(updates+1)/30) * (.05+.95*(1+math.cos(math.pi*max(0,updates-29)/max(1,nsteps-30)))/2)
        totals = defaultdict(float)
        batch = []
        for r in rows[pos:pos+ACCUM]:
            im, target = sample(args.root,db,r)
            if target is None:
                skipped += 1
            else:
                batch.append((im, target))
        if not batch:
            continue
        for im, target in batch:
            with torch.no_grad():
                pred = model(prepare(im))
                assert tap.q.shape == (1,164,256)
                ids, coords, gt = supervision(matcher, pred, target)
                count += len(ids)
            for name, op in branches_.items():
                if not seen:
                    with torch.no_grad():
                        assert torch.equal(tap.logits(name,op), pred["pred_masks"]), name
                logits = tap.logits(name, op, ids)[0,:,None]
                p = point_sample(logits, coords, align_corners=False).squeeze(1)
                loss = 5*(sigmoid_ce_loss(p,gt,len(ids))+dice_loss(p,gt,len(ids))) / len(batch)
                loss.backward()
                totals[name] += loss.detach()
            seen += 1
        for name, op in branches_.items():
            opt = optim[name]
            norm = torch.nn.utils.clip_grad_norm_(op.parameters(),.1,error_if_nonfinite=True)
            if updates == 0:
                states[name]["first_grad_norm"] = float(norm)
            if updates == 1 and name in ("local","local3","image"):
                states[name]["second_basis_grad_norm"] = float(op.basis.grad.norm())
            opt.param_groups[0]["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            states[name]["loss"].append(float(totals[name]))
            states[name]["updates"] += 1
        updates += 1
        if updates in (1, 3, 10) or updates % 50 == 0 or pos+ACCUM>=len(rows):
            print(updates,seen,count,round(time.perf_counter()-t,2),
                  {n:round(v["loss"][-1],5) for n,v in states.items()},flush=True)
    tap.close()
    assert not any(p.grad is not None for p in model.parameters())
    for n, op in branches_.items():
        if n != "last":
            states[n]["gamma_shape"] = op.gamma_shape.item()
            states[n]["gamma_pos"] = op.gamma_pos.item()
        path = root/(n+".pt")
        torch.save(op.state_dict(),path)
        states[n]["state_sha256"] = sha(path.read_bytes())
    report = dict(seed=args.seed, checkpoint=PINS[args.seed][1], arms=states,
                  ordered_fit_sha256=sha(encode([r["image_id"] for r in rows])), order_seed=ORDER,
                  images=len(rows), supervised_images=seen, empty=skipped, matched_instances=count,
                  points_per_instance=1296, peak_lr=LR, accum=ACCUM, steps=updates,
                  seconds=time.perf_counter()-t, peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
    (root/"train.json").write_bytes(encode(report))
    print("finished",seen,skipped,count,updates,report["seconds"],flush=True)


if __name__=="__main__":
    p = parser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    train(p.parse_args())
