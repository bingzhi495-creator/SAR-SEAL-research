"""Evaluate the saved heads, holding the original candidate list fixed."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import (PINS, STOCK, checked, emit, encode, images, json, load, native,
                    np, parser, sha, time, torch)
from train import Tap, branches


def restore(args, model):
    folder = args.work/str(args.seed)/"train"
    info = json.loads((folder/"train.json").read_bytes())
    assert info["checkpoint"] == PINS[args.seed][1] and info["images"] == 2937
    arms = branches(model.segmentation_head, info["arms"])
    for name, op in arms.items():
        path = folder/(name+".pt")
        checked(path, info["arms"][name]["state_sha256"])
        op.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        op.eval().requires_grad_(False)
    return arms


def installed(head, original, arms, name):
    if name == "base":
        head.blocks[-1] = original
    elif name == "last":
        head.blocks[-1] = arms[name]
    else:
        head.blocks[-1] = torch.nn.Sequential(original, arms[name]).eval()


def measure(args, model, prep, arms):
    """Serial device-synchronized forward latency. Excludes IO and raster export."""
    from itertools import islice
    samples = [prep(im) for _,im in islice(images(args, "dev"), 8)]
    head = model.segmentation_head
    original = head.blocks[-1]
    record = {k:[] for k in ["base", *arms]}
    stats = {k:dict() for k in record}
    for name in record:
        installed(head, original, arms, name)
        for x in samples:
            model(x)
    torch.cuda.synchronize()
    fixed = torch.cuda.memory_allocated()
    for name in record:
        installed(head, original, arms, name)
        torch.cuda.reset_peak_memory_stats()
        model(samples[0])
        torch.cuda.synchronize()
        # Account only for the currently deployed parameters & buffers and one input.
        resident = sum(t.numel()*t.element_size() for t in (*model.parameters(),*model.buffers()))
        inp = sum(t.numel()*t.element_size() for t in (samples[0].tensors, samples[0].mask))
        peak = torch.cuda.max_memory_allocated()
        stats[name].update(peak_allocated_all_loaded_MiB=peak/2**20,
                           transient_MiB=(peak-fixed)/2**20,
                           model_plus_one_input_and_transient_MiB=(peak-fixed+resident+inp)/2**20)
    rng = np.random.default_rng(5202)
    for i in range(48):
        for name in rng.permutation(list(record)):
            installed(head, original, arms, name)
            torch.cuda.synchronize()
            start = time.perf_counter()
            model(samples[i%8])
            torch.cuda.synchronize()
            record[name].append((time.perf_counter()-start)*1000)
    for name, times in record.items():
        stats[name].update(n=len(times), median_ms=float(np.median(times)), mean_ms=float(np.mean(times)),
                           p90_ms=float(np.percentile(times,90)))
    head.blocks[-1] = original
    report = dict(device=torch.cuda.get_device_name(0), torch=torch.__version__, seed=args.seed,
                  warmup=8, distinct_images=8, batch=1, forward_only=True, arms=stats)
    print(report,flush=True)
    (args.work/str(args.seed)/"timing.json").write_bytes(encode(report))


def variation(op, x):
    z = op.w1(torch.nn.functional.silu(op.gn(op.w0(x))))
    kp = torch.einsum("bmhw,mn->bnhw", op.wk(z), op.basis).softmax(dim=1)
    return torch.stack([(kp-kp.mean((2,3),keepdim=True)).abs().sum(1).mean()/2,
                        (kp-1/(op.k**2)).abs().sum(1).mean()/2, kp.max(1).values.mean()])


@torch.no_grad()
def run(args):
    model, prepare = load(args)
    arms = restore(args, model)
    split = args.split
    if split == "timing":
        return measure(args,model,prepare,arms)
    folder = args.work/str(args.seed)/split
    if split == "fit":
        torch.set_num_threads(1)
        model.cpu()
        arms = {"local":arms["local"].cpu()}
    if split == "rsdd":
        torch.backends.cuda.matmul.allow_tf32 = True
    head = model.segmentation_head
    original = head.blocks[-1]
    order = (["base"] if split=="rsdd" else [])+list(arms)
    capture = args.seed==5202 and split in ("fit","dev")
    for name in order:
        (folder/name).mkdir(parents=True,exist_ok=False)
        if capture and name=="local":
            (folder/name/"RAW_LOGITS").mkdir()
    tap = Tap(head)
    clock = time.perf_counter()
    counts = 0
    tv = []
    stock = []
    for i,(row,image) in enumerate(images(args,split),1):
        sample = prepare(image)
        if split=="fit":
            sample = sample.to("cpu")
        raw = model(sample)
        ids, ranks, scores = native(raw)
        counts += len(ids)
        if split=="dev":
            tv.append(variation(arms["local"], tap.after))
        if split in ("fit","dev"):
            stock.append((row["image_id"],ranks,[scores[q] for q in ids]))
        for name in order:
            masks = raw["pred_masks"] if name=="base" else tap.logits(name,arms[name])
            emit(folder/name, raw, row, image.size[::-1], i, masks, capture and name=="local")
            # Check an actual installed full detector against the shared pass.
            if i==1:
                installed(head, original, arms, name)
                real = model(sample)
                assert torch.equal(real["pred_masks"], masks), name
                for key in ("pred_logits","pred_boxes"):
                    assert torch.equal(real[key],raw[key])
                head.blocks[-1] = original
        if i%50==0 or i in (1,10):
            print(split,i,counts,round(time.perf_counter()-clock,2),flush=True)
    tap.close()
    if split in ("dev","fit"):
        ref = folder/"base"/STOCK if split=="dev" else args.fit_reference/STOCK
        if split=="fit":
            checked(ref,"eecbed34d336916d750a5487b19149d5e3302b5886b26b655457d0652f0db19b")
        for item, line in zip(stock, ref.read_bytes().splitlines(),strict=True):
            b = json.loads(line)
            assert item == (b["image_id"], b["native_ranks"], [r["score"] for r in b["coco"]])
    assert i == {"fit":109, "dev":705, "rsdd":74}[split]
    report = dict(seed=args.seed, split=split, images=i, mapped=counts, seconds=time.perf_counter()-clock,
                  predictions={name:sha((folder/name/STOCK).read_bytes()) for name in order},
                  installed_forward_exact_on_first=order)
    if tv:
        report["local_kernel"] = dict(zip(["mean_tv_to_image_mean","mean_tv_to_uniform","mean_max_weight"],
                                         torch.stack(tv).mean(0).tolist()))
    (folder/"export.json").write_bytes(encode(report))
    print(report,flush=True)


if __name__=="__main__":
    p = parser()
    p.add_argument("--split",choices=["fit","dev","rsdd","timing"],required=True)
    p.add_argument("--fit-reference",type=Path)
    run(p.parse_args())
