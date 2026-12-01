"""Multiclass objectness, class targets, and a ship-only inference path with the original proposal budget."""

from types import MethodType,SimpleNamespace
from pathlib import Path
import sys
import math
import torch
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"focused_adapt"))
from train_focused import build_model,set_ignore_labels


def three_class(teacher=None):
    net,_,_=build_model(SimpleNamespace(model="faster",min_size=448,max_size=640))
    if teacher:
        net.load_state_dict(torch.load(teacher,map_location="cpu",weights_only=True))
    original=net.roi_heads.box_predictor
    rng=torch.get_rng_state()
    head=FastRCNNPredictor(original.cls_score.in_features,3)
    torch.set_rng_state(rng)
    with torch.no_grad():
        head.cls_score.weight.copy_(original.cls_score.weight[[0,1,0]])
        head.cls_score.bias.copy_(original.cls_score.bias[[0,1,0]])
        head.cls_score.bias[[0,2]]-=math.log(2)
        head.bbox_pred.weight.copy_(original.bbox_pred.weight.reshape(2,4,-1)[[0,1,1]].reshape_as(head.bbox_pred.weight))
        head.bbox_pred.bias.copy_(original.bbox_pred.bias.reshape(2,4)[[0,1,1]].flatten())
        # Check the initial ship probability on nontrivial feature vectors.
        probe=torch.linspace(-.25,.25,original.cls_score.in_features)[None,:]
        delta=abs(head.cls_score(probe).softmax(1)[0,1]-original.cls_score(probe).softmax(1)[0,1]).item()
        if delta>2.e-6:
            raise ValueError("Changed initial vessel probability")
    net.roi_heads.box_predictor=head
    ar=net.rpn.assign_targets_to_anchors
    ah=net.roi_heads.assign_targets_to_proposals
    def assign_rpn(self,anchors,targets):
        known=[{"boxes":t["boxes"][t["labels"]>0]} for t in targets]
        out,boxes=ar(anchors,known)
        for a,t,l in zip(anchors,targets,out):
            set_ignore_labels(a,t["boxes"][t["labels"]<0],l)
        return out,boxes
    def assign_roi(self,proposals,boxes,labels):
        known=[b[l>0] for b,l in zip(boxes,labels)]
        m,out=ah(proposals,known,[l[l>0] for l in labels])
        for p,b,l,o in zip(proposals,boxes,labels,out):
            set_ignore_labels(p,b[l<0],o)
        return m,out
    net.rpn.assign_targets_to_anchors=MethodType(assign_rpn,net.rpn)
    net.roi_heads.assign_targets_to_proposals=MethodType(assign_roi,net.roi_heads)
    decode=net.roi_heads.postprocess_detections
    def ship_only(self,logits,regression,proposals,image_shapes):
        rest=torch.logsumexp(logits[:,[0,2]],dim=1)
        binary=torch.stack((rest,logits[:,1]),1)
        return decode(binary,regression.reshape(-1,3,4)[:,:2].reshape(-1,8),proposals,image_shapes)
    net.roi_heads.postprocess_detections=MethodType(ship_only,net.roi_heads)
    return net,delta
