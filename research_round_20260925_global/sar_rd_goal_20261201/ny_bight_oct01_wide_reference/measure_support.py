"""Freeze measured stripmap readout and support, then check independent AIS in memory."""
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, uniform_filter
import shapely
from shapely.geometry import box, shape, Polygon
from shapely.ops import transform
from numpy.polynomial.polynomial import polyval, polyval2d

import admit
from admit import HERE, URL, ETAG, SIZE, FALLBACK_OCEAN, publish, area, project, aggregate
from sample import C, PublicFile, metadata, read_window, calculate

SPACING = 48.0
FRACTIONS = (.18, .50, .82)
PULSES = 64
LIMIT = 5_600_000
ECC = .0066943799901413165
SEMI = 6378137.
SHORT_RADIUS = .01


class Capped(PublicFile):
    def part(self,start,amount):
        if self.total_read+amount>LIMIT:
            raise ValueError('Bounded CPHD read exceeded')
        part=super().part(start,amount)
        if (self.size,self.etag)!=(VERIFY['cphd_total_bytes'],VERIFY['etag']):
            raise ValueError('Live CPHD metadata identity changed')
        return part


def ecef(lon,lat):
    lon,lat=map(np.deg2rad,(lon,lat))
    n=SEMI/np.sqrt(1-ECC*np.sin(lat)**2)
    return np.stack((n*np.cos(lat)*np.cos(lon),n*np.cos(lat)*np.sin(lon),n*(1-ECC)*np.sin(lat)),axis=-1)


def geo(e):
    x,y,z=np.moveaxis(e,-1,0)
    b=SEMI*np.sqrt(1.-ECC)
    hyp=np.hypot(x,y)
    theta=np.arctan2(z*SEMI,hyp*b)
    lat=np.arctan2(z+ECC/(1-ECC)*b*np.sin(theta)**3,hyp-ECC*SEMI*np.cos(theta)**3)
    return np.rad2deg(np.arctan2(y,x)),np.rad2deg(lat)


def surface(x,y,origin,basis):
    points=np.stack((x,y),axis=-1)@basis+origin
    return ecef(*geo(points))


def poly2(element):
    z=np.zeros((int(element.get('order1'))+1,int(element.get('order2'))+1))
    for term in element.findall('Coef'):
        z[int(term.get('exponent1')),int(term.get('exponent2'))]=float(term.text)
    return z


def axis(element,times):
    params=[]
    for component in ('X','Y','Z'):
        node=element.find(component)
        values=np.zeros(int(node.get('order1'))+1)
        for term in node.findall('Coef'):
            values[int(term.get('exponent1'))]=float(term.text)
        params.append(polyval(times,values))
    return np.column_stack(params)


def antenna(xml,pulse,prefix):
    ch=xml.find('Channel/Parameters/Antenna')
    pid=ch.findtext(prefix+'APATId')
    cid=ch.findtext(prefix+'APCId')
    pattern=xml.find(f"Antenna/AntPattern[Identifier='{pid}']")
    center=xml.find(f"Antenna/AntPhaseCenter[Identifier='{cid}']")
    frame=xml.find(f"Antenna/AntCoordFrame[Identifier='{center.findtext('ACFId')}']")
    if any(float(center.findtext(f'APCXYZ/{k}')) for k in ('X','Y','Z')):
        raise ValueError('Nonzero antenna phase-centre offset needs a separate model')
    if any(pattern.findtext(attr)!='false' for attr in ('EBFreqShift','MLFreqDilation')):
        raise ValueError('Unexpected frequency-dependent pattern model')
    if any(float(v.text) for a in ('DCXPoly','DCYPoly') for v in pattern.findall('EB/'+a+'/Coef')):
        raise ValueError('Nonzero electronic steering needs a separate model')
    u,v=(axis(frame.find(name),pulse[prefix+'Time']) for name in ('XAxisPoly','YAxisPoly'))
    ortho=max(float(np.max(abs(np.linalg.norm(u,axis=1)-1))),float(np.max(abs(np.linalg.norm(v,axis=1)-1))),
              float(np.max(abs((u*v).sum(1)))))
    if ortho>.005:
        raise ValueError('Antenna axis fit violates the fixed orthogonality tolerance')
    u=u/np.linalg.norm(u,axis=1)[:,None]
    v=v-(u*v).sum(1)[:,None]*u
    v=v/np.linalg.norm(v,axis=1)[:,None]
    return u,v,np.cross(u,v),poly2(pattern.find('Array/GainPoly')),poly2(pattern.find('Element/GainPoly')),ortho


def beam_gain(points,position,terms):
    u,v,w,array,element,_=terms
    ray=points[:,None,:]-position
    ray/=np.linalg.norm(ray,axis=2,keepdims=True)
    aa,bb,cc=(np.einsum('pni,ni->pn',ray,f) for f in (u,v,w))
    good=(cc>0)&(abs(aa)<=SHORT_RADIUS)&(abs(bb)<=SHORT_RADIUS)
    value=polyval2d(aa,bb,array)+polyval2d(aa,bb,element)-array[0,0]-element[0,0]
    return np.where(good,value,-np.inf)


def window_spectrum(x,y,points,active,p,view,xml,sign):
    w=points[active]
    actual=np.empty((3,len(w)))
    gains=np.full(len(w),-np.inf)
    valid=np.zeros(len(w),bool)
    times=p['TxTime']-np.mean(p['TxTime'])
    times=times/(times@times)
    tx,rx,srp=(p[k] for k in ('TxPos','RcvPos','SRPPos'))
    ref=np.linalg.norm(tx-srp,axis=1)+np.linalg.norm(rx-srp,axis=1)
    t=2.*view['relative_range_m']/C
    freq=view['doppler_hz']
    d=t[1]-t[0]
    df=freq[1]-freq[0]
    t_model=antenna(xml,p,'Tx')
    r_model=antenna(xml,p,'Rcv')
    for a in range(0,len(w),512):
        part=slice(a,a+512)
        q=w[part]
        tau=(np.linalg.norm(tx-q[:,None,:],axis=2)+np.linalg.norm(rx-q[:,None,:],axis=2)-ref)/C
        valid[part]=(tau.min(axis=1)>=t[0]+d)&(tau.max(axis=1)<=t[-1]-d)
        gains[part]=(beam_gain(q,tx,t_model)+beam_gain(q,rx,r_model)).min(axis=1)
        delay=(tau.mean(axis=1)-t[0])/d
        i=np.floor(delay).astype(int).clip(0,len(t)-2)
        j=(delay-i).clip(0,1)
        ef=sign*view['centered_carrier_hz']*(tau@times)
        for k,qf in enumerate((ef,-ef,ef+16*df)):
            phase=((qf-freq[0])/df)%len(freq)
            lead=np.floor(phase).astype(int)%len(freq)
            follow=(lead+1)%len(freq)
            dy=phase-np.floor(phase)
            data=view['power']
            actual[k,part]=(1-dy)*((1-j)*data[lead,i]+j*data[lead,i+1])+dy*((1-j)*data[follow,i]+j*data[follow,i+1])
    finite=(np.isfinite(actual)&(actual>0)).all(axis=0)
    masks={}
    arrays=np.full((3,*active.shape),np.nan,dtype='f4')
    arrays[:,active]=actual
    for name,flag in [('range',valid),('minus3',valid&finite&(gains>=-3)),('minus6',valid&finite&(gains>=-6))]:
        masks[name]=np.zeros_like(active)
        masks[name][active]=flag
    masks['usable']=binary_erosion(masks['minus3'])&(np.rint(13**2*uniform_filter(masks['minus3'].astype(float),13,mode='constant')
                                -5**2*uniform_filter(masks['minus3'].astype(float),5,mode='constant'))>=36)
    return masks,arrays,dict(max_axis_orthogonality_error=max(t_model[-1],r_model[-1]))


def live_polygon(value):
    with PublicFile(VERIFY['public_cphd']).session as client:
        client.trust_env=False
        with client.get(value,timeout=(6,12),stream=True,allow_redirects=False) as response:
            response.raise_for_status()
            data=response.raw.read(65537)
        if len(data)>65536:
            raise ValueError('Oversize exact footprint metadata')
        return shapely.force_2d(shape(json.loads(data)['geometry']))


def prepare_grid(xml):
    scene=xml.find('SceneCoordinates')
    vector=lambda node: np.array([float(node.findtext(k)) for k in ('X','Y','Z')])
    origin=vector(scene.find('IARP/ECF'))
    basis=np.stack([vector(scene.find('ReferenceSurface/Planar/'+axis)) for axis in ('uIAX','uIAY')])
    if not np.allclose(basis@basis.T,np.eye(2),rtol=0,atol=2e-5):
        raise ValueError('Unexpected production plane basis')
    common=live_polygon(VERIFY['stac']['CPHD']).intersection(live_polygon(VERIFY['stac']['GEC']))
    piece=box(*common.buffer(.002).bounds)
    raw=FALLBACK_OCEAN.read_bytes()
    if sha256(raw).hexdigest()!='f9696a1337c746a0f6c8c13bc60d0f230d2ef8d105198d5657726c8f8e763fc2':
        raise ValueError('Published admission water geometry changed')
    shore=shapely.make_valid(shape(json.loads(raw)['features'][0]['geometry'])).intersection(piece)
    water=project(project(shore,common).buffer(-20),common,backward=True).intersection(common)
    if abs(area(water,common)-302.63467065077447)>1e-8:
        raise ValueError('Mapped water and overlap differ from earlier independent admission')
    to_plane=lambda lon,lat: tuple(np.moveaxis((ecef(lon,lat)-origin)@basis.T,-1,0))
    plane=transform(to_plane,water)
    x0,y0,x1,y1=plane.bounds
    x=np.arange(np.floor(x0/SPACING)*SPACING+SPACING/2,x1,SPACING)
    y=np.arange(np.floor(y0/SPACING)*SPACING+SPACING/2,y1,SPACING)
    X,Y=np.meshgrid(x,y)
    pts=surface(X,Y,origin,basis)
    active=np.ones(X.shape,dtype=bool)
    for a,b in [(0,0),(-.25,-.25),(-.25,.25),(.25,-.25),(.25,.25)]:
        lon,lat=geo(surface(X+a*SPACING,Y+b*SPACING,origin,basis))
        active &= shapely.intersects_xy(water,lon,lat)
    return common,water,X,Y,pts,active,origin,basis


def mask_polygon(X,Y,mask,common,water,origin,basis):
    x,y=X[mask],Y[mask]
    if not len(x):
        return Polygon()
    h=SPACING/2
    rects=shapely.box(x-h,y-h,x+h,y+h)
    plane=shapely.coverage_union_all(rects)
    outer=transform(lambda u,v: geo(surface(np.asarray(u),np.asarray(v),origin,basis)),plane)
    return shapely.make_valid(outer).intersection(water).intersection(common)


def delay_support(p, samples):
    first, spacing = p["SC0"], p["SCSS"]
    low = np.max(np.maximum(first, p["FX1"]))
    high = np.min(np.minimum(first + (samples - 1) * spacing, p["FX2"]))
    base = np.maximum(np.ceil((low - first) / spacing - 1e-10).astype(int), 0)
    end = np.minimum(np.floor((high - first) / spacing + 1e-10).astype(int), samples - 1)
    bins = int(min(end - base + 1))
    limits = [float(max(p["TOA1"])), float(min(p["TOA2"]))]
    if bins < 64:
        return {"shared_frequency_bins": bins, "shared_toa_s": limits, "validated_delay_bins": 0}
    delay = np.fft.fftshift(np.fft.fftfreq(bins, float(np.median(spacing))))
    kept = (delay >= limits[0]) & (delay <= limits[1])
    return {"shared_frequency_bins": bins, "shared_toa_s": limits,
            "sampled_delay_s": [float(delay[0]), float(delay[-1])],
            "validated_delay_bins": int(kept.sum())}


def run():
    global VERIFY
    VERIFY=json.loads((HERE/'radar.json').read_bytes())
    source=Capped(VERIFY['public_cphd']); source.session.trust_env=False
    try:
        meta=metadata(source)
        xml,sign=meta[1],meta[3]
        geom,water,X,Y,points,active,origin,basis=prepare_grid(xml)
        channel=xml.find('Channel/Parameters/DwellTimes')
        cod_id=channel.findtext('CODId'); dwell_id=channel.findtext('DwellId')
        cod=polyval2d(X,Y,poly2(xml.find(f"Dwell/CODTime[Identifier='{cod_id}']/CODTimePoly")))
        dwell=polyval2d(X,Y,poly2(xml.find(f"Dwell/DwellTime[Identifier='{dwell_id}']/DwellTimePoly")))
        copy=sha256((HERE/'PROTOCOL_ZH.md').read_bytes()); copy.update(Path(__file__).read_bytes())
        timeline=pd.Timestamp(xml.findtext('Global/Timeline/CollectionStart'))
        offset=VERIFY['tx']['offset_fitted_only_at_center_seconds']
        windows=[]
        for fraction in FRACTIONS:
            raw,p,first=read_window(source,meta,rank_fraction=fraction,pulse_count=PULSES)
            begin,end=p['TxTime'][0],p['TxTime'][-1]
            interval=tuple((timeline+pd.to_timedelta(t+offset,unit='s')).to_pydatetime(warn=False) for t in (begin,end))
            evidence=delay_support(p,raw.shape[1])
            note=dict(planned_fraction=fraction,start_vector=int(first),actual_pulses=PULSES,
                      actual_tx_clock_utc=[q.isoformat() for q in interval],delay_support=evidence)
            if evidence['validated_delay_bins'] < 64:
                usable=np.zeros_like(active)
                copy.update(usable.tobytes())
                note.update(status='insufficient_shared_delay_support',support_cells={'usable':0})
            else:
                view=calculate(sign,raw,p)
                data,arms,ant=window_spectrum(X,Y,points,active,p,view,xml,sign)
                usable=data['usable']
                copy.update(usable.tobytes())
                copy.update(arms[:,usable].tobytes())
                check=(begin>=cod-dwell/2)&(end<=cod+dwell/2)
                note.update(status='processed',range_doppler_shape=list(view['power'].shape),
                            azimuth_slow_interval_hz=float(np.diff(view['doppler_hz'])[0]),physical_transform=view['aq'],
                            transmit_receive_antenna=ant,support_cells={k:int(v.sum()) for k,v in data.items()},
                            minus3_local_support_and_vendor_dwell_cells=int((usable&check).sum()))
            del raw
            windows.append((usable,interval,note))
            print('Measured fixed window and support:',fraction,note['status'],note['support_cells'],evidence,flush=True)
        combined=np.any([r[0] for r in windows],axis=0)
        exact_mask=mask_polygon(X,Y,combined,geom,water,origin,basis)
        windows_shapes=[(mask_polygon(X,Y,m,geom,water,origin,basis),dt) for m,dt,_ in windows]
        locked=dict(sha256=copy.hexdigest(),protocol_sha256=sha256((HERE/'PROTOCOL_ZH.md').read_bytes()).hexdigest(),
                    echo_object_etag=source.etag,waveform_bytes=PULSES*6300*4*len(FRACTIONS),measured_body_bytes=source.total_read,
                    mapped_water_centers=int(active.sum()),unique_three_window_support_cells=int(combined.sum()),
                    union_geographic_approx_km2=area(exact_mask,geom),union_nominal_grid_km2=float(combined.sum()*SPACING**2/1e6),
                    windows=[w[2] for w in windows],absolute_illumination_calibrated=False,formal_scored=False)
        publish('measured_support.json',locked)
        print('Blind readout and union sealed:',locked['unique_three_window_support_cells'],flush=True)
    finally:
        source.close()
    # Replay the exact original source only after writing the blind support digest.
    md=admit.locked_footer()
    whole=tuple(pd.Timestamp(VERIFY['tx']['orbit_aligned_first_middle_last_utc'][i]).to_pydatetime(warn=False) for i in (0,2))
    times,t_receipt=admit.time_stage(md,whole)
    network=admit.Transport(t_receipt['accepted_bytes']+admit.FOOTER+8,admit.COST)
    rows,geometry_counts,_=admit.points_by_row(md,times,geom,network)
    tracks,_=admit.tracks_by_row(md,rows,network)
    comparison=aggregate(tracks,geom,water,whole)
    expected=json.loads((HERE/'result.json').read_bytes())['aggregate_references']
    if comparison!=expected:
        raise ValueError('Official mapped reference counts changed on exact replay')
    full_clock=aggregate(tracks,geom,exact_mask,whole)
    separate=[aggregate(tracks,geom,mask,clock) for mask,clock in windows_shapes]
    unique=mov=0
    for key,packet in tracks.items():
        matched=[aggregate({key:packet},geom,mask,clock)['tight_union'] for mask,clock in windows_shapes]
        unique+=int(any(n['civil_water'] for n in matched))
        mov+=int(any(n['civil_water_speed_ge_1kn'] for n in matched))
    official=dict(lock_sha256=locked['sha256'],original_mapped_reference_reproduced=True,
                  time_replay_bytes=t_receipt['accepted_bytes'],geometry_identity_replay_bytes=network.receipt(),
                  whole_aperture_time_on_window_union=full_clock,per_short_window_time_by_window=separate,
                  unique_full_tight_in_any_same_short_window=unique,unique_moving_full_tight_in_any_same_short_window=mov,
                  includes_complete_official_dataset_scope=True,formal_scored=False,individual_records_written=0)
    publish('measured_reference.json',official)
    print('Actual same short-window coverage unique / moving:',unique,mov,flush=True)


if __name__=='__main__':
    run()
