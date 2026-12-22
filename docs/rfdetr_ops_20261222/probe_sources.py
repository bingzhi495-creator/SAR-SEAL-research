"""Read selected, version-checked UNet++ definitions and probe on CPU.
Only runs synthetic checks. Does not import the old training entry points.
"""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


PINS = {
    "LIE.py": "f8780b6ffd4dcf1dad9304010c087438d073876d05f39543be09b73d2cdc1733",
    "guess.py": "fc1c8bc717c9d59b5bc1cd8794f628bf91dbece2474a16bc447c982becbec606",
    "dsconv.py": "b4b612edf9f87cf29dc48bb675d501658fdec5dbee1ea363a7f02d86d197e5f0",
    "KD/teacher_model.py": "1ab7c8973bf534d5221cfe4030fc445e9475894e8643426c0d840b3761bf89aa",
    "KD/new_student_model.py": "73c3fa1dbd27fdc578618ffd40d307c9f1015da0d62c266343e78cce30816dea",
    "KD/head_student.py": "86d1dcd4365f3a50d0545dbcccf2fa5795f841f74c0c5cc88c3d6bca060e8330",
    "KD/train_KD.py": "13e53b7218cc45a67489304849f648c4fb2ad71b34ebb4445dedc5e7f1a7d955",
    "model_full.py": "c210b318be29aca7d26516e9f47c8849e2c6a76642d4049fe7b133726ee809b9",
    "model_old_zuobiao.py": "578ac95cc6516559c0d4b36654feabe4294eab02117a54470a030922585b833a",
    "archive/old_code/root_legacy_models/model_new3.py":
        "761527fefab4362f7f2a18d7c1b32e23bf855917abe0466468b2fb3af461acb5"
}


def sources(root):
    src = {}
    for name, expected in PINS.items():
        raw = (root/name).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Source version mismatch in {name}")
        src[name] = ast.parse(raw, filename=name)
    return src


def definitions(src, name, names, **externals):
    selected = [n for n in src[name].body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                and n.name in names]
    assert {n.name for n in selected} == set(names)
    env = dict(torch=torch, nn=nn, F=F, np=np, **externals)
    exec(compile(ast.Module(body=selected, type_ignores=[]), name, "exec"), env)
    return env


def check(x):
    assert torch.isfinite(x).all()
    return list(x.shape)


def probe(root):
    torch.manual_seed(20261222)
    torch.set_num_threads(2)
    src = sources(root)
    results = dict(source_sha256=PINS, device="cpu", torch=str(torch.__version__),
                   seed=20261222, evaluation="synthetic only")
    for f in ("LIE.py", "guess.py"):
        classes = ["TargetSensitiveConv", "LIEModule"]
        d = definitions(src, f, classes + (["gaussian_kernel"] if f=="guess.py" else []))
        layer = d["LIEModule"](3, 3).eval()
        x = torch.rand(1, 3, 144, 144, requires_grad=True)
        a, b = layer(x)
        (a.square().mean()+b.square().mean()).backward()
        check(x.grad)
        assert x.grad.abs().max() > 0 and layer.local_sum.weight.grad is None
        assert (layer.tsc.gaussian_kernel.grad is not None) == (f=="LIE.py")
        try:
            d["LIEModule"](3, 8)(x.detach())
        except RuntimeError as err:
            if "channels" not in str(err):
                raise
        else:
            raise AssertionError("Mismatched channels unexpectedly accepted")
        results[f] = dict(outputs=[check(a), check(b)], kernel_trainable=layer.tsc.gaussian_kernel.requires_grad,
                          kernel_grad=layer.tsc.gaussian_kernel.grad is not None,
                          unused=[n for n,p in layer.named_parameters() if p.requires_grad and p.grad is None],
                          unequal_channels_3_to_8="rejected")
    h = definitions(src, "KD/head_student.py", ["AddCoords", "CoordConv"])
    s = definitions(src, "KD/new_student_model.py",
                    ["channel_shuffle", "ShuffleUnit", "ShuffleUnitV1", "Down", "Up", "OutConv", "UNet"],
                    CoordConv=h["CoordConv"])
    net = s["UNet"](3, 1).eval()
    called = []
    handles = [m.register_forward_hook(lambda mod, inp, out: called.append(type(mod).__name__))
               for m in net.modules() if isinstance(m,(s["ShuffleUnit"], s["ShuffleUnitV1"]))]
    with torch.no_grad():
        y = net(torch.rand(1, 3, 400, 400))
    for handle in handles:
        handle.remove()
    assert called == ["ShuffleUnitV1"]*10
    results["student"] = dict(output=check(y), calls=called)
    unit = s["ShuffleUnitV1"](256,256).eval()
    t = torch.randn(1,256,144,144,requires_grad=True)
    y = unit(t)
    y.square().mean().backward()
    check(t.grad)
    assert t.grad.abs().max() > 0
    results["student"]["isolated_unit"] = check(y)
    ds = definitions(src, "dsconv.py", ["DSConv","DSC"])
    teacher = definitions(src, "KD/teacher_model.py",
                          ["ChannelAttention","SpatialAttention","CBAM_block","EncoderConv",
                           "ContinusParalleConv","batch_former"])
    with torch.no_grad():
        z = torch.rand(1,128,16,16)
        semantic = teacher["CBAM_block"](128,256).eval()(z)
        v = teacher["ContinusParalleConv"](128,256,False).eval()(z)
        xy = [ds["DSConv"](256,256,9,1,i,True).eval()(v) for i in (0,1)]
        fused = teacher["EncoderConv"](768,256).eval()(torch.cat([semantic]+xy,dim=1))
        results["teacher_stage2_components"] = dict(input=check(z), output=check(fused))
        # Reduced dimensions to isolate the module's batch handling.
        block = teacher["batch_former"](100,5).eval()
        q = torch.rand(2,8,10,10)
        response = block(q)
        check(response)
        assert torch.equal(response[0],q[0]) and not torch.equal(response[1],q[1])
        results["batch_former"] = dict(first_half_unchanged=True, second_half_changed=True)
        for axis in (0,1):
            m = ds["DSConv"](8,8,9,1,axis,True).eval()
            inp = torch.rand(2,8,16,16)
            full = m(inp)
            one = m(inp[1:])[0]
            perturbed = inp.clone()
            perturbed[0].zero_()
            changed = m(perturbed)
            check(full)
            check(one)
            check(changed)
            results[f"DSConv_morph{axis}"] = dict(
                second_output_max_abs_change_when_only_first_zeroed=float((full[1]-changed[1]).abs().max()),
                second_output_max_abs_difference_vs_single=float((full[1]-one).abs().max()))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = probe(a.root)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k!="source_sha256"},indent=2))
