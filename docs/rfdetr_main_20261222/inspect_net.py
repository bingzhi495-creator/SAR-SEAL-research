"""Read actual RF-DETR module dimensions from a FIT sample."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"rfdetr_geofield_20261221/real"))
from engine import parser, load, torch
from train import sample, fit_rows


def size(x):
    if isinstance(x,(list,tuple)):
        return [size(i) for i in x]
    if isinstance(x,dict):
        return {k:size(i) for k,i in x.items() if k.startswith("pred")}
    return list(x.shape) if hasattr(x,'shape') else str(type(x))


if __name__=='__main__':
    a=parser().parse_args()
    model,prep=load(a)
    db,rows=fit_rows(a.root)
    batch=prep(sample(a.root,db,rows[0])[0])
    for k,m in model.named_modules():
        if k in ('backbone.0.encoder','backbone.0.projector','transformer.decoder.layers.1',
                 'transformer.decoder.layers.3','transformer','segmentation_head.blocks.0',
                 'segmentation_head.blocks.3','segmentation_head.spatial_features_proj',
                 'class_embed','bbox_embed','segmentation_head.query_features_proj'):
            m.register_forward_hook(lambda module,x,y,key=k: print(key,type(module).__name__,size(x),size(y)))
    with torch.no_grad():
        print('prediction',size(model(batch)))
    print('transformer',len(model.transformer.decoder.layers),type(model.backbone[0].cross_attn_projector))
    print('patch',[(k,type(m).__name__) for k,m in model.named_modules()
                    if 'patch_embeddings' in k or k.endswith('encoder.layer.4')])
