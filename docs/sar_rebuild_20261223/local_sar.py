"""Replay six completed HRSID UNet++ runs without opening test annotation data.

Private output only. Use the image-only manifest, original JPG archives,
historical model code, training receipts, weight files and six YAML configs.
Inspect the project implementation before using --project.
"""
import argparse
import importlib
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, __version__ as PIL_VERSION
import scipy
from scipy import ndimage
import torch
import yaml
from pycocotools import mask as mu

DOCS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOCS/'rfdetr_prompt_20261222'))
from data import Archive, roster, digest, read, save, NAMES, IMAGES, TRAIN
from evaluate import JPG_TEST

TAGS = {
    'sbrf': ('sbrf_unetpp400_r118_full_screen', 'model_sbrf', 'SBRFUNetPlusPlus'),
    'freq_edge': ('frequency_boundary_unetpp400_full', 'model_sfic_frequency_boundary', 'ScatteringBoundaryUNetPlusPlus'),
    'unet_clean': ('clean_unetpp400', 'model_unetpp_clean', 'CleanUNetPlusPlus'),
    'freq': ('frequency_unetpp400_full', 'model_sfic_frequency', 'ScatteringResidualUNetPlusPlus'),
    'unet_edge': ('boundary_unetpp400_full', 'model_sfic_boundary', 'BoundaryUNetPlusPlus'),
    'sbrf_control': ('sbrf_generic_control_unetpp400_r118_full_screen', 'model_sbrf', 'SBRFGenericControlUNetPlusPlus'),
}
BATCH = 4
SIDE = 400
RULE = dict(threshold=0.5, native_side=SIDE, connectivity=4, component_score='mean sigmoid at native resolution',
            pixel_resize='2x nearest after threshold', order='descending, stable row-major tie',
            min_area=1, nms=False, per_image=100, tta=False)


def setup(project, tag):
    key, module, cls = TAGS[tag]
    path = project/'configs'/('baseline_hrsid_'+key+'.yaml')
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    model = cfg['model']
    assert cfg['evaluation']['threshold'] == RULE['threshold']
    assert model['module'] == module and model['class_name'] == cls
    weights = (project/model['checkpoint']).resolve()
    hist_path = (project/cfg['training']['output_history_json']).resolve()
    assert weights.parent == (project/'runs/checkpoints').resolve()
    assert hist_path.parent == (project/'runs/logs').resolve()
    log = read(hist_path)
    metadata = log['run_metadata']
    ref = metadata['model']
    assert all(ref[k] == model[k] for k in ['module','class_name','kwargs'])
    assert metadata['train_dataset']['json_file']['sha256'] == TRAIN
    assert metadata['dataset']['json_file']['sha256'] == JPG_TEST
    assert metadata['train_dataset']['transform']['name'] == 'get_transform'
    assert log['epochs'] == 50 and log['seed'] == 42 and not log['loaded_checkpoint']
    assert [e['epoch'] for e in log['history']] == list(range(1,51))
    assert all(e['num_batches'] == 1821 for e in log['history'])
    assert ref['checkpoint']['sha256'] == digest(weights)
    impl = importlib.import_module(module)
    assert Path(impl.__file__).resolve() == (project/(module+'.py')).resolve()
    net = getattr(impl,cls)(**ref['kwargs'])
    net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    assert ref['checkpoint']['sha256'] == digest(weights)
    info = dict(tag=tag, module=module, model=cls, kwargs=ref['kwargs'],
                parameters=sum(p.numel() for p in net.parameters()),
                weights_sha256=ref['checkpoint']['sha256'], training_log_sha256=digest(hist_path),
                config_at_training=metadata['config']['sha256'], current_config=digest(path),
                config_unchanged=metadata['config']['sha256']==digest(path),
                train_json_sha256=TRAIN, seed=log['seed'], epochs=log['epochs'], batches_per_epoch=1821)
    return net.eval().cuda(), info


def encode(binary):
    obj = mu.encode(np.asfortranarray(binary, dtype=np.uint8))
    obj['counts'] = obj['counts'].decode('ascii')
    return obj


def components(image_id, prob):
    # Original eval_instance.extract_predicted_instances uses ndimage.label
    # with the default 4-neighbor structure, and a mean foreground score.
    assert prob.shape == (SIDE,SIDE) and np.isfinite(prob).all()
    fg = prob >= RULE['threshold']
    labels, num = ndimage.label(fg)
    regions = ndimage.find_objects(labels)
    assert len(regions) == num
    scores = []
    for k, win in enumerate(regions,1):
        mask = labels[win] == k
        scores.append((float(prob[win][mask].mean()),k))
    rows = []
    for score,k in sorted(scores, key=lambda r:-r[0])[:RULE['per_image']]:
        assert .5 <= score <= 1
        mask = np.repeat(np.repeat(labels==k,2,0),2,1)
        rows.append(dict(image_id=image_id, category_id=1, score=score, segmentation=encode(mask)))
    return rows, dict(image_id=image_id, native=encode(fg), components=int(num))


def image(db, key):
    archive, member = db.db[key]
    with Image.open(BytesIO(archive.read(member))) as raw:
        assert raw.size == (800,800)
        im = raw.convert('RGB').resize((SIDE,SIDE),Image.Resampling.BILINEAR)
    return np.asarray(im,dtype=np.uint8)


def stream(a,tag,db,files,base):
    output = a.out/(tag+'.json')
    native = a.out/(tag+'.native.json')
    receipt = a.out/(tag+'.receipt.json')
    assert not any(p.exists() for p in [output,native,receipt])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net, info = setup(a.project,tag)
    rows,fields = [],[]
    print('START',tag,info['parameters'],flush=True)
    with torch.inference_mode():
        for i in range(0,len(files),BATCH):
            chunk = files[i:i+BATCH]
            batch = np.stack([image(db,fn) for _,fn in chunk])
            x = torch.from_numpy(batch).permute(0,3,1,2).contiguous().float().div_(255).cuda()
            pred = net(x)
            logits = pred['mask_logits'] if isinstance(pred,dict) else pred
            assert tuple(logits.shape) == (len(chunk),1,SIDE,SIDE)
            probs = torch.sigmoid(logits).cpu().numpy()[:,0]
            for (iid,_),prob in zip(chunk, probs):
                parts,field = components(iid,prob)
                rows.extend(parts)
                fields.append(field)
            if i % 400 == 0:
                print(tag,i+len(chunk),'peak MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    assert [f['image_id'] for f in fields] == [i for i,_ in files]
    save(output,rows)
    save(native,fields)
    assert digest(Path(__file__)) == base['source_sha256']
    info.update(base, coco_sha256=digest(output), semantic_sha256=digest(native), detections=len(rows),
                empty_images=sum(f['components']==0 for f in fields),
                truncated_images=sum(f['components']>100 for f in fields),
                peak_allocated_mib=int(torch.cuda.max_memory_allocated()/2**20),
                peak_reserved_mib=int(torch.cuda.max_memory_reserved()/2**20))
    save(receipt,info)
    print('CLOSED',tag,len(fields),len(rows),info['coco_sha256'],flush=True)


def main(a):
    assert __debug__ and a.out.is_dir()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(6*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.manual_seed(42)
    files = list(roster(a.root,a.work,'test',a.manifest).items())
    names = {fn for _,fn in files}
    train,val = [set(roster(a.root,a.work,s).values()) for s in ('train','val')]
    assert len(train|val)==3642 and not names.intersection(train|val)
    archives = read(DOCS/'sar_gain_20261223/results/locked_plan.json')['image_zip']
    assert all(digest(a.root/f)==pin for f,pin in archives.items())
    sys.path.insert(0,str(a.project))
    modules={k[1]+'.py' for k in TAGS.values()}
    base = dict(images=len(files), manifest_sha256=IMAGES, roster=NAMES['test'], split='test',
                image_zip=archives, source_sha256=digest(Path(__file__)), batch=BATCH, rule=RULE,
                device=torch.cuda.get_device_name(), versions=dict(torch=torch.__version__,scipy=scipy.__version__,
                pillow=PIL_VERSION,numpy=np.__version__),
                project_sources={f:digest(a.project/f) for f in sorted(modules|{'dataset1.py','eval_instance.py'})},
                training_images=len(train|val), overlap_with_test=0, overlap_with_project_val=len(val))
    db = Archive(a.root)
    try:
        for tag in a.tags:
            stream(a,tag,db,files,base)
    finally:
        db.close()
    print('FINISHED',a.tags,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('project','work','root','manifest','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--tags',nargs='+',choices=list(TAGS),default=list(TAGS))
    main(cli.parse_args())
