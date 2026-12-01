"""Fine-tune the frozen-SAR linear probe against explicit nonships in TRAIN only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from weak_rank import build_trunk, extract_features, load_bags, preprocess, spectrum, Bag
from source_roles import read_roles, source_object


def main(args):
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference = read_roles(args.roles)
    old = torch.load(args.models / "sar_probe.pt", map_location="cpu", weights_only=True)
    lo, hi = old["power_db_clip"]
    center, scale = old["feature_center"], old["feature_scale"]
    trunk = build_trunk(args.sar_weights, device)
    head = nn.Linear(512, 1).to(device)
    head.load_state_dict(old["weights"])
    checkpoint = json.loads(args.rank_result.read_text())
    ids = set(checkpoint["groups"]["train"]["input_patch_ids"])
    original = load_bags(args.intake / "train", ids)[0]
    b_feats = extract_features(trunk, [preprocess(b, lo, hi) for b in original], device)
    b_feats = [((v-center)/scale).to(device) for v in b_feats]
    by_id = {}
    for sub in (args.intake/"train", args.intake/"publisher_nonship"/"train"):
        for path in sorted(sub.glob("*-vh-*-VD_*_rescaled.npy")):
            by_id.setdefault(int(re.search(r"-VD_(\d+)_rescaled",path.name)[1]), path)
    seen = set()
    targets, tensors, counts = [], [], Counter()
    for idx, path in sorted(by_id.items()):
        label = ET.parse(path.parent / f"DB_OPENSAR_VD_{idx}.xml")
        product = label.findtext("./SARData/SARProduct")
        swath = label.findtext("./SARData/SLCSwath")
        signal = np.load(path, allow_pickle=False)
        for obj in label.findall(".//List_of_ships/Ship"):
            ref = source_object(obj, product, swath, reference)
            if not ref or ref["confidence"] != "HIGH" or ref["is_vessel"] is None:
                continue
            ident = (product, ref["detect_id"])
            box = obj.find("BoundingBox_RC_Local")
            if ident in seen or box is None:
                continue
            t0, t1, x0, x1 = (int(box.findtext(k)) for k in ("Top","Bottom","Left","Right"))
            t, x = (t0+t1)//2-32, (x0+x1)//2-16
            if not (0<=t and t+64<=signal.shape[0] and 0<=x and x+32<=signal.shape[1]):
                continue
            local = signal[t:t+64,x:x+32]
            if np.count_nonzero(local)<.9*local.size:
                continue
            seen.add(ident)
            targets.append(int(ref["is_vessel"]))
            counts[product] += 1
            bag = Bag(product,idx,["center"],spectrum(local)[None])
            tensors.append(preprocess(bag,lo,hi))
    all_feats = extract_features(trunk,torch.cat(tensors).split(128),device)
    x = ((torch.cat(all_feats)-center)/scale).to(device)
    y = torch.tensor(targets,dtype=torch.float32,device=device)
    pos, neg = np.where(np.array(targets)==1)[0], np.where(np.array(targets)==0)[0]
    if min(len(pos),len(neg))==0:
        raise ValueError("Explicit positive and nonship TRAIN labels required")
    opt = torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.01)
    loss_trace = []
    for _ in range(120):
        with torch.no_grad():
            scores = head(x[neg]).flatten().cpu().numpy()
            hard = neg[np.argsort(-scores)[:max(1,len(neg)//2)]]
        subset = np.r_[rng.choice(pos,8),rng.choice(neg,4),rng.choice(hard,4)]
        supervised = F.binary_cross_entropy_with_logits(head(x[subset]).flatten(),y[subset])
        bags = [b_feats[i] for i in rng.integers(len(original),size=8)]
        logits = head(torch.cat(bags)).flatten().split([len(b) for b in bags])
        ranking = torch.stack([torch.logsumexp(v,dim=0)-v[0] for v in logits]).mean()
        loss = supervised + .5*ranking
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_trace.append(loss.item())
    out = dict(old)
    out.update(weights=head.cpu().state_dict(),method="sar_hard",extra_train_steps=120)
    torch.save(out,args.models/"sar_hard.pt")
    report = {"high_source_vessels":len(pos),"high_source_nonships":len(neg),
              "all_train_patches_checked":len(by_id),"train_patch_ids":sorted(by_id),
              "explicit_events_per_train_scene":dict(counts),
              "updates":120,"seed":17,"first10_loss":float(np.mean(loss_trace[:10])),
              "last10_loss":float(np.mean(loss_trace[-10:]))}
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(report["high_source_vessels"],report["high_source_nonships"],counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("intake","roles","models","rank_result","sar_weights","output"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
