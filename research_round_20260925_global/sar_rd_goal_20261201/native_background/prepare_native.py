"""Select empty-annotation training charts independently of detector output, and extract only their two RC arrays."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
from xml.etree import ElementTree as ET

import zstandard

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scan_publisher_nonship import Snapshot


def read(p):return json.loads(p.read_text(encoding='utf8'))


def selection(root):
    p=root/'intake_local/full_labels/train'; products=read(p/'patch_to_acquisition.json')['id_to_sar_product']
    old=set(str(i) for i in read(root/'focused_adapt/train_status.json')['included_train_patch_ids'])
    old.update(str(r['id']) for r in read(root/'phase_adapt/train_private/records_private.json'))
    old.update(str(i) for i in read(root/'phase_train_calibration.json')['training_chart_ids'])
    groups=defaultdict(list)
    for k,s in products.items():
        if k in old:continue
        xml=ET.parse(p/f'DB_OPENSAR_VD_{k}.xml').getroot()
        if xml.findtext('SARData/SARProduct')!=s:raise ValueError('Acquisition mismatch')
        if not xml.findall('.//List_of_ships/Ship') and xml.findtext('ProcessingData/StatisticsReport/Number_of_ships')=='0':groups[s].append(k)
    if len(groups)!=10:raise ValueError('Missing training acquisition')
    n=min(24,min(map(len,groups.values())))
    chosen={}
    for s,ids in sorted(groups.items()):
        chosen.update({k:s for k in sorted(ids,key=lambda k:hashlib.sha256(('native-background-43:'+k).encode()).digest())[:n]})
    if not n or set(chosen)&old:raise ValueError('Invalid scope')
    return chosen,dict(n_per_acquisition=n,selected=len(chosen),previously_used_union=len(old),excluded_shared_ids=len(set(chosen)&old),
                      eligible_empty_by_acquisition={s:len(v) for s,v in groups.items()})


def run(a):
    chosen,stats=selection(a.root);a.private.mkdir(exist_ok=True,parents=True)
    (a.private/'cohort.json').write_text(json.dumps(chosen),encoding='utf8')
    a.summary.write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    loc=a.root/'intake_local/range_cache/train/range_compressed_rescaled';snap=Snapshot(loc)
    if snap.limit!=snap.total:raise ValueError('Complete verified public archive required')
    found=set();target={(p,k) for p in ('vv','vh') for k in chosen}
    for p in ('vv','vh'):(a.private/('rc_'+p)).mkdir(exist_ok=True)
    with zstandard.ZstdDecompressor().stream_reader(snap,closefd=False) as raw, tarfile.open(fileobj=raw,mode='r|') as tar:
        for member in tar:
            match=re.fullmatch(r's1[a-z]-iw-raw-s-(vh|vv)-.*-VD_(\d+)_rescaled\.npy',Path(member.name).name)
            if not match or not member.isfile() or match[2] not in chosen:continue
            pol,k=match.groups();pair=(pol,k)
            if pair in found:raise ValueError('Repeated raw chart/polarization')
            f=a.private/('rc_'+pol)/(k+'.npy');tmp=f.with_suffix('.part');tmp.write_bytes(tar.extractfile(member).read());tmp.replace(f);found.add(pair)
            if len(found)%100==0:print('raw paired inputs',len(found),flush=True)
            if found==target:break
    if found!=target:raise ValueError('Incomplete acquisition')
    stats['paired_rc_members']=len(found);a.summary.write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','private','summary'):p.add_argument(k,type=Path)
    run(p.parse_args())
