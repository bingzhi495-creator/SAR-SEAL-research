"""CPU shape and parameter audit for the SAR architecture figures.

Run with Python, PyTorch and torchvision from a checkout that includes docs/.
Only selected definitions from local project sources are executed. Use a
trusted checkout. No trained weights, external model files or data are used.
"""
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50, resnet101

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
DESIGN = DOCS / "sar_design_20261222"
NIGHT = DOCS / "sar_night_20261223"
REBUILD = DOCS / "sar_rebuild_20261223"
GAIN = DOCS / "sar_gain_20261223"
EFF = DOCS / "sar_efficiency_20261223"
PRIORITY = DOCS / "sar_priority_20261224"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def tree(path):
    return ast.parse(path.read_text(encoding="utf-8-sig"))


def selected(path, names, **dependencies):
    # Do not import the training and deployment scripts or change sys.path.
    wanted = set(names.split())
    code = tree(path)
    nodes = []
    for item in code.body:
        if isinstance(item, (ast.ClassDef, ast.FunctionDef)):
            name = item.name
        elif isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name):
            name = item.targets[0].id
        else:
            continue
        if name in wanted:
            nodes.append(item)
            wanted.remove(name)
    check(not wanted, f"{path.name} missing definitions {wanted}")
    env = dict(torch=torch, nn=nn, F=F, math=math, resnet50=resnet50,
               resnet101=resnet101, **dependencies)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path.name, "exec"), env)
    return SimpleNamespace(**{key: env[key] for key in names.split()})


def shape(x):
    if isinstance(x, dict):
        return {key: shape(val) for key, val in x.items()}
    if isinstance(x, (list, tuple)):
        return [shape(v) for v in x]
    return list(x.shape)


def count(net):
    return sum(p.numel() for p in net.parameters())


def probe(net, inputs, watch):
    net.eval().requires_grad_(False)
    traces = {}
    handles = []

    def observe(name):
        def hook(module, args, out):
            traces[name] = {"in": shape(args), "out": shape(out)}
        return hook

    for key in watch.split():
        handles.append(net.get_submodule(key).register_forward_hook(observe(key)))
    try:
        out = net(*inputs)
    finally:
        for h in handles:
            h.remove()
    check(len(traces) == len(handles), "One or more requested modules were skipped")
    check(all(torch.isfinite(t).all().item() for t in (out if isinstance(out, tuple) else (out,))),
          "Non-finite network output")
    return dict(parameters=count(net), by_module={k: count(m) for k, m in net.named_children()},
                inputs=shape(inputs), modules=traces, outputs=shape(out))


def read(folder, name):
    return json.loads((folder / "results" / name).read_text(encoding="utf-8-sig"))


def check_recipes(parts, seeds, views, profiles):
    plan = read(EFF, "plan.json")["models"]
    runs = read(PRIORITY, "followup.json")["runs"]
    timings = {f: read(PRIORITY, f)["results"] for f in ("speed.json", "extra_speed.json")}
    choices = [ast.literal_eval(k.value) for call in ast.walk(tree(PRIORITY / "infer.py"))
               if isinstance(call, ast.Call) and call.args and isinstance(call.args[0], ast.Constant)
               and call.args[0].value == "--variant" for k in call.keywords if k.arg == "choices"]
    check(len(choices) == 1 and set(choices[0]) == set(runs), "Unexpected infer.py variants")
    expected = {
        "ref": ("pair", "ref", None, None),
        "extra": ("pair", "extra", None, None),
        "filtered": ("pair", "extra", "combined", None),
        "full": ("pair", "extra", "combined", "large_rim"),
        "speed": ("mono", "extra", "combined", "large_rim"),
        "native": ("native", "extra", "combined", "large_rim"),
        "overlap": ("pair", "extra", "overlap", None),
    }
    p = {k: record["parameters"] for k, record in parts.items()}
    wide = p["ScaleNet_R50"] + p["Support_iso"]
    main = {}
    expected_plan = {
        "pair": ("pair", "all", "adapt_diagonal"),
        "mono": ("mono", "all", "adapt_diagonal"),
        "dual2": ("mono", "dual2", "plain"),
        "native": ("mono", "native", "plain"),
    }
    check(set(plan) == set(expected_plan), "Unexpected plan keys")
    for key, cfg in plan.items():
        check((cfg["arm"], cfg["profile"], cfg["geometry"]) == expected_plan[key],
              f"Plan mapping mismatch for {key}")
        pair = cfg["arm"] == "pair"
        counts = dict(detector=p["ScaleNet_R50"] + pair * p["ScaleNet_R101"],
                      masks=(1 + pair) * p["Support_iso"], edge=p["Boundary_edge"],
                      query=len(seeds) * p["CandidateQuery_11"])
        check(counts == cfg["parameters"], f"Plan parameter mismatch for {key}")
        sides, turns = profiles[cfg["profile"]]
        main[key] = dict(arm=cfg["arm"], geometry=cfg["geometry"], profile=cfg["profile"],
                         sides=sides, rotations=turns, parts=counts, parameters=sum(counts.values()))
    routes = selected(PRIORITY / "route.py", "needs_low")
    variants = {}
    for name, cfg in runs.items():
        recipe = cfg["arm"]
        check((recipe, cfg["route"], cfg["shore"], cfg["complete"]) == expected[name],
              f"Configuration mismatch for {name}")
        total = main[recipe]["parameters"] + wide
        records = [f for f, items in timings.items() if name in items]
        for f in records:
            check(total == timings[f][name]["params"], f"Parameter mismatch in {f} for {name}")
        groups = [views.OLD] + ([views.LOW] if routes.needs_low(cfg["route"]) else [])
        variants[name] = dict(**cfg, large_ship_groups=groups, parameters=total,
                              verified_against=records)
    return dict(recipes=main, large_ship_parameters=wide, variants=variants)


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    base = selected(DESIGN / "det_cnn.py", "conv Mix")
    detector = selected(DESIGN / "scale_net.py", "ScaleNet", **vars(base))
    deep = selected(GAIN / "scale101.py", "build", recipe=SimpleNamespace(old=detector))
    data = selected(REBUILD / "query_data.py", "K SIDE")
    query = selected(REBUILD / "query_net.py", "layer CandidateQuery SEEDS")
    phase = selected(DESIGN / "phase.py", "unit resize Axial Merge DualGrid")
    head = selected(NIGHT / "ship_head.py", "Support", phase=phase)
    edge = selected(NIGHT / "boundary.py", "conv CrossScale differences Boundary SIZE VARIANTS")
    views = selected(PRIORITY / "views.py", "OLD LOW")
    baseline = selected(DESIGN / "det_cnn_predict.py", "SCALES")
    profiles = selected(EFF / "fast_detector.py", "PROFILES", baseline=baseline).PROFILES

    parts = {}
    for key, factory, sides in [
            ("ScaleNet_R50", detector.ScaleNet, baseline.SCALES + views.OLD + views.LOW),
            ("ScaleNet_R101", lambda: deep.build("deep"), baseline.SCALES)]:
        net = factory()
        record = probe(net, (torch.zeros(1, 1, 800, 800),),
                       "texture.0 texture.1 texture.2 texture enc.conv1 enc.maxpool "
                       "enc.layer1 enc.layer2 enc.layer3 enc.layer4 lat.0 lat.1 lat.2 lat.3 "
                       "offer.0 offer.1 offer.2 offer.3 local merge.0 merge fill align centers bounds")
        record["blocks"] = [len(getattr(net.enc, f"layer{i}")) for i in range(1, 5)]
        record["outputs_by_side"] = {}
        for side in sides:
            out = record["outputs"] if side == 800 else shape(net(torch.zeros(1, 1, side, side)))
            check(out == [[1, c, side // d, side // d] for c, d in ((2, 4), (4, 4), (1, 2))],
                  f"Unexpected output size for {key} at {side}")
            record["outputs_by_side"][side] = out
        parts[key] = record
        del net
    # One synthetic candidate, six invalid neighbours. Only the self token is valid.
    d = dict(image=torch.zeros(1, data.SIDE, data.SIDE, dtype=torch.uint8),
             geom=torch.zeros(1, 3), neighbors=torch.zeros(1, data.K, dtype=torch.long),
             relation=torch.zeros(1, data.K, 6), valid=torch.zeros(1, data.K, dtype=torch.bool))
    parts["CandidateQuery_11"] = probe(query.CandidateQuery("11"),
                                      (d, torch.zeros(1, dtype=torch.long)),
                                      "encoder.0 encoder.1 encoder.2 encoder.3 encoder query memory key score")
    parts["Support_iso"] = probe(head.Support("iso"), (torch.zeros(1, 5, 160, 160),),
                                 "raw context enc.conv1 enc.layer1 enc.layer2 enc.layer3 enc.layer4 "
                                 "seed pre up.0 up.1 up.2 up.3 up.4 vertex cell quality project mask")
    parts["Boundary_edge"] = probe(edge.Boundary("edge"),
                                   (torch.zeros(1, 1, 128, 128), torch.zeros(1, 3, 128, 128)),
                                   "entry context.0 context.1 context.4 context decode")
    check(parts["CandidateQuery_11"]["outputs"] == [1], "Unexpected query shape")
    check(parts["Support_iso"]["outputs"] == [[1, 2, 160, 160], [1, 11]], "Unexpected mask shape")
    check(parts["Boundary_edge"]["outputs"] == [1, 2, 128, 128], "Unexpected boundary shape")
    audit = check_recipes(parts, query.SEEDS, views, profiles)
    return dict(scope="CPU eval, zero inputs, random initialization, batch 1. "
                      "Shape and parameter checks only. No data, weights or benchmark.",
                torch=torch.__version__, torchvision=torchvision.__version__,
                query_seeds=query.SEEDS, **audit, networks=parts)


if __name__ == "__main__":
    report = run()
    target = HERE / "probe.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(target.name, "OK", {name: v["parameters"] for name, v in report["variants"].items()})
