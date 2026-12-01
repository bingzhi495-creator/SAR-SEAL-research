"""Bind this historical release's orbit and VV calibration to its own acquisition."""
from datetime import datetime,timezone,timedelta
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlencode
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import CubicHermiteSpline

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=Path('D:/SAR_PUBLIC_RD_CONTINUATION_20261201')
CACHE=DATA/'october_independent_pass/private'
REFS=DATA/'october_focus_reference/private'
EPOCH=datetime(2024,10,26,5,8,38,tzinfo=timezone.utc)
GPS_AT_REF=(EPOCH-datetime(1980,1,6,tzinfo=timezone.utc)).total_seconds()+18
sys.path.insert(0,str(ROOT))
from acquire_positive import PublicSession,write_atomic


def get(url):
    with PublicSession() as s:
        r=s.get(url,timeout=(12,45));r.raise_for_status()
        return r.content


def iso(s):
    return datetime.fromisoformat(s.replace('UTC=','').replace('Z','+00:00')).replace(tzinfo=timezone.utc)


def read_orbit(path):
    rows=ET.parse(path).findall('.//OSV')
    rows=[r for r in rows if abs((iso(r.findtext('UTC'))-EPOCH).total_seconds())<=180]
    times=np.array([(iso(r.findtext('UTC'))-EPOCH).total_seconds() for r in rows])
    pos=np.array([[float(r.findtext(k)) for k in ('X','Y','Z')] for r in rows]);vel=np.array([[float(r.findtext(k)) for k in ('VX','VY','VZ')] for r in rows])
    assert len(times)>=30 and np.all(np.diff(times)>0) and times[0]<-120 and times[-1]>120
    return CubicHermiteSpline(times,pos,vel,extrapolate=False)


def bind_orbit():
    CACHE.mkdir(parents=True,exist_ok=True)
    if (CACHE/'orbit_name.txt').is_file():
        name=(CACHE/'orbit_name.txt').read_text().strip()
        read_orbit(CACHE/name)
        return name
    base='https://s1-orbits.s3.us-west-2.amazonaws.com/'
    keys=[]
    for month in ('202410','202411'):
        document=ET.fromstring(get(base+'?'+urlencode({'list-type':2,'prefix':'AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_'+month})))
        assert document.findtext('{*}IsTruncated')=='false'
        for tag in document.findall('{*}Contents/{*}Key'):
            key=tag.text
            m=re.search(r'_V(\d{8}T\d{6})_(\d{8}T\d{6})\.EOF$',key)
            if m:
                t0,t1=[datetime.strptime(x,'%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc) for x in m.groups()]
                if t0<EPOCH-timedelta(minutes=3) and t1>EPOCH+timedelta(minutes=3):keys.append(key)
    if not keys:raise ValueError('No public precise orbit covering the actual pass')
    key=sorted(keys)[-1]; name=Path(key).name
    write_atomic(CACHE/name,get(base+key));read_orbit(CACHE/name)
    write_atomic(CACHE/'orbit_name.txt',(name+'\n').encode())
    return name


def auxiliary(name):
    path=CACHE/(name+'_instrument.xml')
    if not path.is_file():
        q='https://sar-mpc.eu/api/v1/?'+urlencode({'product_name':name,'format':'json'})
        hit,=[r for r in json.loads(get(q))['results'] if r['product_name']==name]
        data=get(hit['remote_url']);assert len(data)==hit['size'] and 'md5:'+hashlib.md5(data).hexdigest()==hit['hash']
        with ZipFile(BytesIO(data)) as z:
            member,=[n for n in z.namelist() if '/data/' in n and n.endswith('.xml')]
            write_atomic(path,z.read(member))
    return ET.parse(path)


def geo(packets,annotation,manifest):
    xml=ET.parse(annotation)
    assert xml.findtext('.//adsHeader/polarisation')=='VV'
    name,=set(re.findall(r'S1A_AUX_INS_V\d{8}T\d{6}_G\d{8}T\d{6}',manifest.read_text()))
    ins=auxiliary(name)
    selected,=[r for r in ins.iter('internalCalibrationParams') if r.findtext('swath')=='IW3' and r.findtext('polarisation')=='VV']
    rep,=[r for r in xml.findall('.//replicaInformation') if r.findtext('swath')=='IW3']
    assert rep.findtext('referenceReplica/chirpSource')=='Nominal'
    fs=4*37.53472224e6*5/16
    p=packets[0]
    assert all(all(v[k]==p[k] for k in ('rank','pri','swst','swath_number','range_decimation','samples_per_line','tx_pulse_length')) for v in packets)
    assert p['swath_number']==12 and p['range_decimation']==9
    dl=[r for r in xml.findall('.//downlinkInformation') if r.findtext('swath')=='IW3']
    assert dl and all(abs(float(r.findtext('downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation'))-fs)<1e-4 and
                      abs(float(r.findtext('downlinkValues/pri'))-p['pri'])<1e-12 and int(r.findtext('downlinkValues/rank'))==p['rank'] for r in dl)
    suppression=float(ins.findtext('.//deltaTSuppr'))
    origin=p['rank']*p['pri']+p['swst']+suppression-float(rep.findtext('referenceReplica/timeDelay'))-float(selected.findtext('swstBias'))
    return dict(fs=fs,physical_range_origin_s=origin,carrier_hz=float(xml.findtext('.//radarFrequency')),instrument_model=name)


if __name__=='__main__':
    print(bind_orbit())
