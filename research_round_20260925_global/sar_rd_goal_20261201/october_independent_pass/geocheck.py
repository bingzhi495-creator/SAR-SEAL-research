"""Assess same-date geometric consistency and blind static-ground alignment."""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import spearmanr
from shapely.geometry import shape
from shapely.ops import unary_union
import xml.etree.ElementTree as ET

from map_pass import CACHE,DATA,EPOCH,GPS_AT_REF,INVENTORY,REFS,bind_orbit,centres,geo,intensity,iso,project,publish,read,read_orbit


def xyz(lon,lat,h):
    a,b=np.deg2rad([lon,lat]);e2=6.6943799901413165e-3
    n=6378137/np.sqrt(1-e2*np.sin(b)**2)
    return np.array([(n+h)*np.cos(b)*np.cos(a),(n+h)*np.cos(b)*np.sin(a),(n*(1-e2)+h)*np.sin(b)])


def stats(x):
    return dict(n=len(x),median=float(np.median(x)),abs_p95=float(np.percentile(np.abs(x),95)),abs_max=float(np.max(np.abs(x))))


def run():
    orbit_name=bind_orbit();orb=read_orbit(CACHE/orbit_name)
    products=sorted(REFS.glob('S1A_IW_GRDH_1SDV_*/annotation_vv.xml'))
    assert len(products)==3
    ranges=[];times=[];counts={};position_diff=[]
    for file in products:
        parsed=ET.parse(file);n=0
        for r in parsed.findall('.//orbitList/orbit'):
            t=(iso(r.findtext('time'))-EPOCH).total_seconds()
            if abs(t)<120:
                loc=np.array([float(r.findtext('position/'+k)) for k in 'xyz'])
                position_diff.append(np.linalg.norm(orb(t)-loc))
        for r in parsed.findall('.//geolocationGridPoint'):
            t=(iso(r.findtext('azimuthTime'))-EPOCH).total_seconds()
            if not 0<=t<=32:continue
            ground=xyz(*[float(r.findtext(k)) for k in ('longitude','latitude','height')]);look=orb(t)-ground
            ranges.append(np.linalg.norm(look)-299792458./2*float(r.findtext('slantRangeTime')))
            root=brentq(lambda z:np.dot(orb(z)-ground,orb(z,1)),t-1,t+1)
            times.append(1000*(root-t));n+=1
        counts[file.parent.name[-4:]]=n
    assert len(ranges)>50 and np.isfinite(times).all()
    features=read(REFS/'matched_bursts.geojson')['features']
    feature=next(f for f in features if f['properties']['index']==1);polygon=shape(feature['geometry'])
    sea=unary_union([shape(f['geometry']).buffer(0).intersection(polygon) for f in read(INVENTORY/'ocean.json')['features']]);land=polygon.difference(sea)
    raw=DATA/'october_echo_intake/private';power=np.load(raw/'power_1.npy',mmap_mode='r',allow_pickle=False)
    packets=read(raw/'timing.json');t=np.array([v['coarse_time']+v['fine_time']-GPS_AT_REF for v in packets]);starts=np.arange(0,len(t)-63,16)
    c=read(raw/'power_clock_1.json');times_native=(t[starts]+t[starts+63])/2
    assert np.allclose(c['centres_s'],times_native,rtol=0,atol=1e-6)
    clock=dict(pri_s=packets[0]['pri'],rank_swst_s=packets[0]['pri']*packets[0]['rank']+packets[0]['swst'],centres_s=times_native)
    controls=[]
    for file in products:
        name=file.parent.name;url='https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/'+name+'/measurement/iw-vv.tiff'
        data=centres(file,polygon,land,12,measurement_url=url,intensity_reader=intensity)
        if data is None:continue
        mask,points,focused,_=data
        if not mask.any():continue
        # Deterministic bounded grid sample in original raster order; no label or intensity selection.
        ids=np.linspace(0,int(mask.sum())-1,min(4096,int(mask.sum())),dtype=int)
        values,support=project(power,{'xyz':points[:,ids]},clock,geo(packets,file,file.parent/'manifest.safe'),True,orbit=orb)
        good=support>0;ref=focused[mask][ids][good]
        paired=np.stack((ref,*values[:,good]))
        assert np.isfinite(paired).all() and (paired>0).all()
        if len(ref)>1 and all(np.std(r)>0 for r in paired):
            cor={k:float(spearmanr(ref,r).statistic) for k,r in zip(('true','reversed_doppler','permuted_bins','marginal_power'),values[:,good])}
        else:cor=None
        controls.append(dict(product=name[-4:],sampled=len(ids),range_supported=int(good.sum()),spearman=cor))
    publish('geocheck.json',dict(orbit_product=orbit_name,utc_reference=EPOCH.isoformat(),ground_ties_by_slice=counts,
         slant_range_difference_m=stats(ranges),zero_doppler_time_difference_ms=stats(times),archive_vs_precise_position_m=stats(position_diff),
         chronological_first_complete_iw3_static_land=controls,used_ship_references=False))


if __name__=='__main__':run()
