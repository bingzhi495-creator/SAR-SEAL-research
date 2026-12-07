"""Test orbit-side contrast on one preselected DeepOWT profile archive member."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'external_nonship_sources'))
from archive import Archive, Public

RECORD='https://zenodo.org/api/records/18735421'
FIELDS=['unit_id','acquisition_date','orbit_direction']
PROFILE='swath_profile_horizontal_max'


def bounded(session,url,limit):
    with session.get(url,timeout=(10,30),stream=True) as response:
        response.raise_for_status()
        value=response.raw.read(limit+1,decode_content=True)
    if len(value)>limit:
        raise ValueError('Response exceeded its bound')
    return value


def score(values, orientation):
    signal=np.asarray(values,dtype=float)
    if signal.ndim!=1 or len(signal)%2!=1 or len(signal)<37 or not np.isfinite(signal).all():
        return np.nan,np.nan
    center=len(signal)//2
    left=signal[center-18:center-4].max()
    right=signal[center+5:center+19].max()
    middle=signal[center-2:center+3].max()
    if orientation=='ASCENDING':
        return left-right,middle
    if orientation=='DESCENDING':
        return right-left,middle
    raise ValueError('Unknown DeepOWT orbit-direction token')


def summary(rows):
    return dict(events=len(rows),distinct_units=int(rows.unit_id.nunique()),
                signed_difference_median_db=round(float(rows.side.median()),3) if len(rows) else None,
                correct_side_exceeds_mirror_by_2_db=int((rows.side>=2).sum()),
                mirror_exceeds_correct_side_by_2_db=int((rows.side<=-2).sum()),
                center_level_median_db=round(float(rows.central.median()),3) if len(rows) else None)


def main():
    with Public() as s:
        row=json.loads(bounded(s,RECORD,80_000))
        files={item['key']:item for item in row['files']}
        labels=files['swath_profile_time_series_validation.parquet']
        raw=bounded(s,labels['links']['self'],700_000)
        if labels['checksum']!='md5:'+md5(raw).hexdigest():
            raise ValueError('Author label file checksum mismatch')
        annotated=pq.read_table(BytesIO(raw),columns=FIELDS+['label']).to_pandas()
        spec=files['swath_profile_time_series.zip']
        archive=Archive(s,spec['links']['self'],spec['size'])
        parts=sorted((m.compress_size,k) for k,m in archive.members.items()
                     if re.search(r'part_\d+_swath_profile_time_series\.parquet$',k))
        if len(parts)!=128 or sum(x[0]<=parts[0][0] for x in parts)!=1:
            raise ValueError('Archive shard selection changed')
        compressed,name=parts[0]
        body=archive.member(name,29*1024**2)
        observed=pq.read_table(BytesIO(body),columns=FIELDS+[PROFILE]).to_pandas()
    selected=observed.loc[~observed.duplicated(FIELDS,keep=False)].merge(
        annotated.loc[~annotated.duplicated(FIELDS,keep=False)],on=FIELDS,validate='one_to_one')
    paired=np.asarray([score(x,d.upper()) for x,d in zip(selected[PROFILE],selected.orbit_direction,strict=True)])
    selected['side']=paired[:,0]
    selected['central']=paired[:,1]
    valid=selected.dropna(subset=['side','central'])
    results={k:summary(v) for k,v in valid.groupby('label')}
    orbit={k:{direction:summary(sub) for direction,sub in g.groupby('orbit_direction')}
           for k,g in valid.groupby('label')}
    place_rows=[]
    for _,g in valid.groupby('unit_id'):
        t=g[g.label=='deployed turbine']
        w=g[g.label=='water']
        if t.orbit_direction.nunique()==2 and w.orbit_direction.nunique()==2:
            place_rows.append(dict(turbine=summary(t),water=summary(w),
                                   difference_of_medians_db=round(float(t.side.median()-w.side.median()),3)))
    return dict(release='https://zenodo.org/records/18735421',archive_member=name,
                archive_range_bytes=archive.bytes,compressed_member_bytes=compressed,
                member_uncompressed_sha256=sha256(body).hexdigest(),
                definition_sha256=sha256((HERE/'PROTOCOL_ZH.md').read_bytes()).hexdigest(),
                manually_annotated_rows=len(annotated), measured_profiles=len(observed),
                keyed_profiles=len(selected), symmetric_valid_rows=len(valid),
                class_counts_before_support=dict(Counter(selected.label)),class_summary=results,
                per_orbit=orbit,paired_anonymous_location_count=len(place_rows),
                per_shared_location=sorted(place_rows,key=lambda r:r['difference_of_medians_db']),
                source_profile_type='Sentinel-1 IW VH focused column maximum, 10 m bin',
                scored_rd_candidates=0,new_formal_area_km2=0)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('receipt',type=Path)
    args=p.parse_args()
    args.receipt.write_text(json.dumps(main(),indent=2,allow_nan=False)+'\n',encoding='utf-8')
