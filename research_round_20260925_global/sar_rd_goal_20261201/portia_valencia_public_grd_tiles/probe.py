"""Read focused VH pixels at the published fixed PORTIA hydrophone, never at an inferred vessel position."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from urllib.parse import urlsplit
import json


HERE = Path(__file__).resolve().parent
spec = spec_from_file_location('ballard_open_cog', HERE.parent/'ballard_lock_coincident_grd_tiles'/'probe.py')
cog = module_from_spec(spec)
spec.loader.exec_module(cog)


def focused_window(record, geometry):
    mission,orbit,take=record['parent_grd'].split('_')[0],*record['parent_grd'].split('_')[-2:]
    start_t,stop_t=record['parent_grd'].split('_')[-4:-2]
    start=datetime.strptime(start_t,'%Y%m%dT%H%M%S')-timedelta(seconds=6)
    end=datetime.strptime(stop_t,'%Y%m%dT%H%M%S')+timedelta(seconds=6)
    x,y=geometry
    data,stac=cog.read(cog.STAC,48*1024,params={'collections':'sentinel-1-grd','limit':12,
        'bbox':f'{x-.003},{y-.003},{x+.003},{y+.003}', 'datetime':f'{start.isoformat()}Z/{end.isoformat()}Z'})
    item,=[item for item in json.loads(data)['features'] if item['id']==record['parent_grd']]
    path=urlsplit(item['assets']['vh']['href'])
    if path.scheme!='s3' or path.hostname!='sentinel-s1-l1c' or path.query or f'{mission}_IW_GRDH' not in path.path or f'_{orbit}_{take}_' not in path.path:
        raise ValueError('Unexpected public VH measurement')
    window=cog.decode_tile('https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com'+path.path)
    if window['fixed_local_window_shape']!=[25,25] or not (0 < window['local_nonzero_amplitude_count'] <=625):
        raise ValueError('No supported 25-pixel head-projected window')
    return {'grd_product':record['parent_grd'],'stac_bytes':stac['bytes'],'window':window}


def main():
    parent=HERE.parent
    original=json.loads((parent/'portia_valencia_public_raw_admission'/'receipt.json').read_text())
    candidates=json.loads((parent/'portia_valencia_all_iw_sources'/'receipt.json').read_text())
    point=tuple(original['static_hydrophone_public_point_from_code'])
    cog.POINT=point
    sites={name[:-5][-4:]:row['public_grd'] for name,row in candidates['additional_public_alternatives_for_local_burst_time_overlaps'].items()}
    with ThreadPoolExecutor(max_workers=2) as parallel:
        reads=dict(zip(sites,parallel.map(lambda value:focused_window(value,point),sites.values()),strict=True))
    summary={'position_source':'published fixed hydrophone location, not vessel position','polarization':'VH',
             'per_scene_compressed_tile_cap_bytes':4000000,'focused_windows':reads,'raw_bytes':0,
             'admitted_vessel_identities':0,'admitted_native_rd_scene_count':0,'admitted_area_km2':0}
    (HERE/'receipt.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
