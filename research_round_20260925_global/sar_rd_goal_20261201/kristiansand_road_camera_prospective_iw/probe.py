"""Repeat the public plan, catalogue, native prefixes and one current HLS sample. No imagery is retained."""
from urllib.parse import urljoin
import io
import subprocess
from statistics import median
from PIL import Image
from shapely.geometry import shape
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit
from datetime import datetime,timezone
from hashlib import sha256
import requests,json,re
from bs4 import BeautifulSoup
from shapely.geometry import Point, box
p=Path(__file__).resolve().parent
def imp(path):
 s=spec_from_file_location('prior',path); m=module_from_spec(s); s.loader.exec_module(m); return m
plan=imp(p.parent/'ravenna_december_iw_prospective_join'/'probe.py')
points={'port outer public water':(8.0045,58.1395),'inner ferry basin':(7.9895,58.1433)}
plan.POINTS=tuple(Point(*q) for q in points.values()); plan.PORT_BOX=box(7.98,58.13,8.08,58.18)
def read_page(u,cap=900000,params=None):
 with requests.Session() as s:
  s.auth=lambda req:req
  with s.get(u,params=params,stream=True,timeout=(5,14)) as r:
   b=r.raw.read(cap,decode_content=True); h={k:r.headers[k] for k in ('Content-Type','Date','Last-Modified','Age','Content-Length') if k in r.headers}
   return b,{'status':r.status_code,'bytes':len(b),'sha256':sha256(b).hexdigest(),'url':r.url,'headers':h,'at_utc':datetime.now(timezone.utc).isoformat()}
def pages(u):
 try:
  b,m=read_page(u,650000); q=BeautifulSoup(b,'html.parser')
  x=q.find_all(['script','iframe','source','img','video']); a=[]
  for z in x:
   link=z.get('src') or z.get('data-src'); 
   if link and (z.name in ['iframe','source','video'] or re.search('cam|player|manifest|stream|mp4',link,re.I)): a.append((z.name,link))
  pattern=r'https?[^"\s<>\\]+(?:\.m3u8|vimeo\.com|youtube\.com|1009184)[^"\s<>\\]*'
  return m|{'visible_fetch_links':a[:35],'direct_text_media':re.findall(pattern,b.decode('utf8','replace'))[:15]}
 except Exception as e: return {'error':type(e).__name__,'url':u}
urls={'public_road':'https://www.vegvesen.no/trafikk/vaerveikamera/3000858','daily_port':'https://www.portofkristiansand.no/maritimt-og-trafikk/kai-og-terminaler/webkamera','port_player':'https://cdn.stream.schibsted.media/embed/latest/iframe.html?id=1009184&next=false&play=true&provider=fvn&sharing=true','school_oslo':'https://www.oslohavn.no/en/menu/webcam/','news_landing':'https://play.fvn.no/video/1009184/livekamera-over-kristiansand-havn'}
def read(u,cap,params=None,headers=None):
 for env in (True,False):
  try:
   with requests.Session() as s:
    s.auth=lambda r:r
    s.trust_env=env
    with s.get(u,params=params,headers=headers,stream=True,timeout=(4,9)) as r:
     b=r.raw.read(cap+1,decode_content=True)
     h={k:r.headers.get(k) for k in ('Content-Type','Date','Last-Modified','Age','Content-Range','Content-Length') if r.headers.get(k) is not None}
     return b,{'status':r.status_code,'bytes':len(b),'within_cap':len(b)<=cap,'url':r.url,'sha256':sha256(b).hexdigest(),'at_utc':datetime.now(timezone.utc).isoformat(),'headers':h}
  except (requests.RequestException,OSError) as e: last=type(e).__name__
 return b'',{'url':u,'error':last}
NBS='https://nbstds.met.no/thredds/'
INTERSECT="OData.CSC.Intersects(area=geography'SRID=4326;POINT(8.0045 58.1395)')"
CO='https://catalogue.dataspace.copernicus.eu/odata/v1/Products'
def cat(s,take):
 f=f"Collection/Name eq 'SENTINEL-1' and startswith(Name,'{s}_IW_RAW') and contains(Name,'{take}') and {INTERSECT}"
 b,m=read(CO,32000,{'$filter':f,'$select':'Name,ContentDate,GeoFootprint','$top':15})
 if m.get('status')!=200: return m
 resp=json.loads(b); rows=resp['value']
 pts=(Point(8.0045,58.1395),Point(7.9895,58.1433))
 out=[]
 for r in rows:
  g=shape(r['GeoFootprint'])
  if r['Name'].split('_')[-2]!=take: continue
  n=r['Name']; row={'name':n,'utc':r['ContentDate'],'two_listener_points':[g.covers(q) for q in pts]}
  date=n.split('_')[5][:8]
  if date=='20261205':
   path=f"nbsArchive/{n[:3]}/{date[:4]}/{date[4:6]}/{date[6:]}/IW/{n.removesuffix(chr(46)+'SAFE')}.zip"
   q,r=read(NBS+'fileServer/'+path,512,headers={'Range':'bytes=0-511','Accept-Encoding':'identity'})
   row['native_prefix']=r|{'zip_magic':q.startswith(b'PK\x03\x04')}
  out.append(row)
 return m|{'rows':out,'has_next':'@odata.nextLink' in resp}
def playlists(master_url):
 u=master_url
 b,m=read(u,50000); lines=b.decode('utf8','replace').splitlines()
 vids=[v for v in lines if v and not v.startswith('#')]
 m['variant_count']=len(vids); out={'master':m}
 if not vids: return out
 url=urljoin(u,vids[0]); q,n=read(url,80000); lines=q.decode('utf8','replace').splitlines()
 pdts=[v.split(':',1)[1] for v in lines if v.startswith('#EXT-X-PROGRAM-DATE-TIME:')]
 segs=[x for x in lines if x and not x.startswith('#')]
 durations=[float(v.split(':',1)[1].split(',')[0]) for v in lines if v.startswith('#EXTINF:')]
 n.update({'program_date_time_anchors':pdts,'segment_count':len(segs),'target_duration_sec':next((v.split(':')[1] for v in lines if v.startswith('#EXT-X-TARGETDURATION:')),None),'window_sum_secs':sum(durations),'endlist':'#EXT-X-ENDLIST' in lines,'playlist_type_tag':[x for x in lines if x.startswith('#EXT-X-PLAYLIST-TYPE')]})
 out['first_public_variant']=n
 return out
def decode_sample(source):
    body,m=read(source,80000)
    lines=body.decode().splitlines()
    segments=[x for x in lines if x and not x.startswith('#')]
    assert len(segments)>=4
    u=urljoin(source,segments[-3])
    raw,mv=read(u,1_800_000)
    if mv.get('status') != 200:
        u=urljoin(source,segments[-4])
        raw,mv=read(u,1_800_000)
    assert mv.get('status')==200 and 0<len(raw)<=1_800_000
    f=subprocess.run(['ffprobe','-v','error','-show_format','-show_streams','-of','json','pipe:'],input=raw,capture_output=True,check=True,timeout=12)
    stuff=json.loads(f.stdout)
    p0=subprocess.run(['ffmpeg','-v','error','-i','pipe:','-an','-frames:v','1','-f','image2pipe','-vcodec','png','-threads','1','pipe:'],input=raw,capture_output=True,check=True,timeout=12)
    with Image.open(io.BytesIO(p0.stdout)) as im:
     q=im.convert('L')
     w,h=im.size
     diag={'size':[w,h],'grayscale_median':median(q.get_flattened_data()),'luma_fraction_ge_64':sum(q.histogram()[64:])/(w*h)}
    streams=[{k:t[k] for k in ('codec_name','codec_type','width','height','start_time','duration','tags') if k in t} for t in stuff['streams']]
    out={'variant':m,'variant_marker_names':[s.split(':')[0] for s in lines if s.startswith('#') and not s.startswith('#EXTINF')], 'variant_sequence':[s for s in lines if s.startswith('#EXT-X-MEDIA-SEQUENCE:')], 'media_segment':mv,'container_fields':{k:stuff['format'][k] for k in ('format_name','start_time','duration','tags') if k in stuff['format']},'stream_fields':streams,'frame_quantities':diag}
    return out


def run():
    with ThreadPoolExecutor(9) as pool:
        jobs={name:pool.submit(pages, url) for name,url in urls.items()}
        jobs.update({f'Plan{i}':pool.submit(plan.read_plan,key) for i,key in enumerate(plan.KML)})
        jobs.update({take:pool.submit(cat,'S1C',take) for take in ('015447','015480','0156C5','015700')})
        observations={name:job.result() for name,job in jobs.items()}
    page=observations['news_landing']
    master_url=next(x for x in page['direct_text_media'] if x.endswith('.m3u8'))
    manifests=playlists(master_url)
    observations['video_manifests']=manifests
    observations['decoded_media']=decode_sample(manifests['first_public_variant']['url'])
    return observations

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
