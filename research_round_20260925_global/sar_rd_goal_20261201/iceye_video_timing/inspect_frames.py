"""Recover public ICEYE VID raster/film timing metadata without decoding pixels."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import html
import json
from math import atan2, cos, degrees, radians, sin, sqrt
from pathlib import Path
import re
import struct
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import CubicHermiteSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"independent_look_availability"))
from probe import ICEYE, ICEYE_ITEMS, bounded, read_metadata

FRAME_KEYS = {"FRAME_DURATION","FRAME_MID_TIME","FRAME_POS","FRAME_VEL"}
FRAME_MARKERS = re.compile(rb"FRAME_(?:DURATION|MID_TIME|POS|VEL)",re.I)


class Ranges:
    def __init__(self,url,cap):
        self.url,self.cap=url,cap
        self.reads=[]
        self.size=None
        self.bytes_read=0

    def take(self,start,stop):
        expected=stop-start
        if not 0<expected<=self.cap-self.bytes_read:
            raise ValueError("Remote metadata byte budget exceeded")
        block,receipt=bounded(self.url,start=start,stop=stop)
        match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",receipt["content_range"] or "")
        assert receipt["http_status"]==206 and match and tuple(int(x) for x in match.groups()[:2])==(start,stop-1)
        size=int(match[3])
        assert self.size is None or self.size==size
        self.size=size
        assert len(block)==expected
        self.bytes_read+=expected
        self.reads.append(dict(start=start,stop_exclusive=stop,bytes_read=expected))
        return block

    def receipt(self):
        return dict(url=self.url,object_bytes=self.size,metadata_bytes_read=self.bytes_read,ranges=self.reads)


def clock(s):
    value=re.sub(r"\.(\d{1,5})Z$",lambda m:"."+m[1].ljust(6,"0")+"Z",s)
    return datetime.fromisoformat(value.replace("Z","+00:00")).timestamp()


def frame_paths(value, prefix=()):
    result=[]
    if isinstance(value,dict):
        for key,item in value.items():
            path=(*prefix,key)
            if key.upper() in FRAME_KEYS or re.search(r"frame.{0,10}(time|pos|vel|dur)",key,re.I):
                result.append(".".join(path))
            result+=frame_paths(item,path)
    elif isinstance(value,list):
        for i,item in enumerate(value):
            result+=frame_paths(item,(*prefix,str(i)))
    return result


def tiff_timing(asset):
    remote=Ranges(asset,192<<10)
    start=remote.take(0,16)
    endian="<" if start[:2]==b"II" else ">"
    identify=struct.unpack_from(endian+"H",start,2)[0]
    assert identify in (42,43)
    big=identify==43
    size=8 if big else 4
    pointer="Q" if big else "I"
    nfmt="Q" if big else "H"
    entryfmt="HH"+pointer
    lengthfmt=struct.calcsize(endian+nfmt)
    item_bytes=struct.calcsize(endian+entryfmt)+size
    data_size={1:1,2:1,3:2,4:4,5:8,6:1,7:1,8:2,9:4,10:8,11:4,12:8,13:4,16:8,17:8,18:8}
    pending=[struct.unpack_from(endian+pointer,start,8 if big else 4)[0]]
    seen=set()
    result=[]
    properties=None
    sample_metadata=[]
    markers=[]
    while pending:
        offset=pending.pop(0)
        if not offset or offset in seen:
            continue
        seen.add(offset)
        qty=struct.unpack(endian+nfmt,remote.take(offset,offset+lengthfmt))[0]
        assert qty<250
        page=remote.take(offset+lengthfmt,offset+lengthfmt+qty*item_bytes+size)
        pending.append(struct.unpack_from(endian+pointer,page,qty*item_bytes)[0])
        summary={"ifd_offset":offset,"tags":[]}
        for i in range(qty):
            begin=i*item_bytes
            code,kind,count=struct.unpack_from(endian+entryfmt,page,begin)
            item=page[begin+item_bytes-size:begin+item_bytes]
            total=count*data_size[kind]
            element=dict(tag=code,tiff_type=kind,element_count=count)
            summary["tags"].append(element)
            if code in {256,257,277,254} and count==1:
                scalar={3:"H",4:"I",16:"Q"}[kind]
                element["scalar"]=struct.unpack_from(endian+scalar,item)[0]
            if not (kind in (2,7) or code in (330,34665,34853,40965,700,34377,34675,42112)):
                continue
            if total<=size:
                payload=item[:total]
            else:
                address=struct.unpack(endian+pointer,item)[0]
                payload=remote.take(address,address+total)
            if code in (330,34665,34853,40965):
                pos_type={4:"I",13:"I",16:"Q",18:"Q"}[kind]
                pending.extend(struct.unpack(endian+str(count)+pos_type,payload))
            hits=sorted(set(m.decode().upper() for m in FRAME_MARKERS.findall(payload)))
            if hits:
                markers.append(dict(ifd=offset,tag=code,keys=hits))
            if code!=42112:
                continue
            xml=ET.fromstring(payload.rstrip(b"\0"))
            element["xml_sha256"]=hashlib.sha256(payload).hexdigest()
            element["gdal_global_keys"]=sorted({m.attrib["name"] for m in xml if "sample" not in m.attrib})
            element["gdal_sample_key_counts"]=dict(Counter(m.attrib["name"] for m in xml if "sample" in m.attrib))
            if len(result)==0:
                prop=xml.find("Item[@name='ICEYE_PROPERTIES']")
                properties=json.loads(html.unescape(prop.text))
                sample_metadata=[(int(m.attrib["sample"]), m.text) for m in xml if m.attrib.get("name")=="NAME"]
        result.append(summary)
    assert properties is not None
    return (dict(remote=remote.receipt(),tiff_version=identify,directories=result,
                 frame_tag_hits=markers,frame_keys_nested_in_iceye_properties=frame_paths(properties),
                 opaque_bands_in_root=[n for _,n in sorted(sample_metadata)]), properties)


def boxes(blob):
    offset=0
    while offset+8<=len(blob):
        size,raw=struct.unpack_from(">I4s",blob,offset)
        skip=8
        if size==1:
            size=struct.unpack_from(">Q",blob,offset+8)[0];skip=16
        elif size==0:
            size=len(blob)-offset
        if size<skip or offset+size>len(blob):
            raise ValueError("Invalid MP4 box bounds")
        yield raw.decode("latin-1"),blob[offset+skip:offset+size]
        offset+=size


def scales(blob):
    if blob[0]==0:
        return struct.unpack_from(">IIII",blob,4)
    return struct.unpack_from(">QQIQ",blob,4)


def edit_list(blob):
    if not blob:
        return []
    entry=">IiHH" if blob[0]==0 else ">QqHH"
    stride=struct.calcsize(entry)
    count=struct.unpack_from(">I",blob,4)[0]
    return [struct.unpack_from(entry,blob,8+i*stride) for i in range(count)]


def mp4_timing(asset):
    remote=Ranges(asset,96<<10)
    top=[]
    current=0
    root={}
    while remote.size is None or current<remote.size:
        raw=remote.take(current,current+8)
        size,kind=struct.unpack(">I4s",raw)
        header=8
        if size==1:
            size=struct.unpack(">Q",remote.take(current+8,current+16))[0]
            header=16
        elif size==0:
            size=remote.size-current
        assert header<=size<=remote.size-current
        name=kind.decode("ascii")
        top.append(dict(name=name,offset=current,size=size))
        if name=="moov":
            root["moov"]=remote.take(current+header,current+size)
        current+=size
    moov=list(boxes(root["moov"]))
    _,_,mts,mdur=scales(dict(moov)["mvhd"])
    tracks=[]
    for tag,body in moov:
        if tag!="trak":
            continue
        trak=dict(boxes(body))
        media=dict(boxes(trak["mdia"]))
        handler=media["hdlr"][8:12].decode("ascii")
        m0,m1,ts,dur=scales(media["mdhd"])
        table=dict(boxes(dict(boxes(media["minf"]))["stbl"]))
        def timing(name):
            if name not in table:
                return None
            block=table[name]
            n=struct.unpack_from(">I",block,4)[0]
            return [struct.unpack_from(">Ii" if (name=="ctts" and block[0]==1) else ">II",block,8+i*8)
                    for i in range(n)]
        dts,cts=timing("stts"),timing("ctts")
        assert sum(n*t for n,t in dts)==dur
        if cts:
            assert sum(n for n,_ in cts)==sum(n for n,_ in dts)
        edit=edit_list(dict(boxes(trak["edts"])).get("elst",b"")) if "edts" in trak else []
        durations=np.array([d for n,d in dts for _ in range(n)])
        offsets=np.array([d for n,d in cts for _ in range(n)]) if cts else 0
        sample_pts=(np.r_[0,np.cumsum(durations[:-1])]+offsets)/ts
        simple_edit=edit in ([],[(mdur,0,1,0)])
        formats=struct.unpack_from(">I4s",table["stsd"],8)[1].decode("ascii")
        tracks.append(dict(handler=handler,codec=formats,media_timescale=ts,media_duration=dur,
                           media_duration_playback_s=dur/ts,sample_count=sum(n for n,_ in dts),
                           decoding_intervals_stts=dts,composition_offsets_ctts=cts,
                           media_creation_field_raw=m0,media_modification_field_raw=m1,
                           edit_list=edit,sample_table_boxes=sorted(table),
                           playback_sample_pts_s=np.sort(sample_pts).tolist() if simple_edit else None))
    metadata=[]
    suffix=[(name,b) for name,b in moov if name in ("udta","meta","uuid")]
    for key, val in suffix:
        metadata.append(dict(box=key,bytes=len(val),has_old_gdal_frame_marker=bool(FRAME_MARKERS.search(val)),
                             printable_labels=[t.decode("latin1") for t in re.findall(rb"[ -~]{7,}",val)][:20]))
    return dict(remote=remote.receipt(),top_level_boxes=top,movie_timescale=mts,movie_playback_length_s=mdur/mts,
                tracks=tracks,metadata_boxes=metadata)


def angle(a,b):
    return degrees(atan2(np.linalg.norm(np.cross(a,b)),np.dot(a,b)))


def sight_model(p):
    states=p["iceye:orbit_states"]
    start=clock(p["start_datetime"])
    end=clock(p["end_datetime"])-start
    epochs=[clock(s["time"])-start for s in states]
    expected=p["iceye:coordinate_frame"]
    assert epochs[0]<0<end<epochs[-1] and expected=="ecef"
    orbit=CubicHermiteSpline(epochs,[s["position"] for s in states],[s["velocity"] for s in states],extrapolate=False)
    center=p["proj:centroid"]
    lon,lat=radians(center["lon"]),radians(center["lat"])
    height=p["iceye:average_scene_height"]
    a=6378137.
    e2=6.6943799901413165e-3
    radius=a/sqrt(1-e2*sin(lat)**2)
    g=np.array([(radius+height)*cos(lat)*cos(lon),(radius+height)*cos(lat)*sin(lon),
                ((1-e2)*radius+height)*sin(lat)])
    up=np.array([cos(lat)*cos(lon),cos(lat)*sin(lon),sin(lat)])
    horizontal=np.stack(([-sin(lon),cos(lon),0],np.cross(up,[-sin(lon),cos(lon),0])),axis=0)
    def sight(t):
        d=orbit(t)-g
        return d/np.linalg.norm(d,axis=-1,keepdims=True)
    def angles(t):
        look=sight(t)
        hc=look@horizontal.T
        bearing=np.degrees(np.arctan2(hc[...,0],hc[...,1]))%360
        incidence=np.degrees(np.arccos(np.clip(look@up,-1,1)))
        return bearing,incidence
    band=p["iceye:looks_azimuth_bandwidth"]
    overlap=p["iceye:looks_azimuth_overlap"]/100.
    full=p["iceye:processing_bandwidth_azimuth"]
    n=p["sar:looks_azimuth"]
    tile=band*(1+(n-1)*(1-overlap))
    fractions=(.5+np.arange(n)*(1-overlap))/(tile/band)
    f=p["sar:center_frequency"]
    time=np.linspace(0,end,4097)
    doppler=-2*f/299792458*np.sum(sight(time)*orbit(time,1),axis=1)
    oriented=(doppler-doppler[0])/(doppler[-1]-doppler[0])
    assert np.all(np.diff(oriented)>0)
    u=fractions*end
    inverse=np.interp(fractions,oriented,time)
    fraction_left=fractions-.5*band/tile
    fraction_right=fractions+.5*band/tile
    look_lo=np.interp(fraction_left,oriented,time)
    look_hi=np.interp(fraction_right,oriented,time)
    support_angles=[angle(a,b) for a,b in zip(sight(look_lo),sight(look_hi))]
    ca,cb=angles(u)
    da,db=angles(inverse)
    end_bearing,end_incidence=angles(np.array([0.,end]))
    a0,a1=sight(np.array([0.,end]))
    return dict(orbit_state_count=len(epochs),published_orbit_first_utc=states[0]["time"],
        published_orbit_last_utc=states[-1]["time"],
        aperture_start_to_end_los_3d_angle_deg=angle(a0,a1),
        aperture_endpoint_bearings_deg=end_bearing.tolist(),aperture_endpoint_incidence_deg=end_incidence.tolist(),
        published_aperture_3d_angle_deg=p["iceye:synthetic_aperture_angle"],
        published_acquisition_start_utc=p["start_datetime"],published_aperture_span_s=end,
        published_acquisition_end_utc=p["end_datetime"],
        packaging_created_utc=p["created"],
        bandwidth_tiling_hz=tile,published_processing_azimuth_bandwidth_hz=full,
        fractional_tiling_mismatch=(tile-full)/full,
        station_doppler_endpoint_span_hz=abs(doppler[-1]-doppler[0]),
        conditional_only_no_calibrated_frame_mapping=True,maximum_difference_between_candidate_timings_s=float(max(abs(u-inverse))),
        uniform_time_with_fractional_tiling=dict(relative_center_s=u.tolist(),azimuth_deg=ca.tolist(),incidence_deg=cb.tolist()),
        uniform_doppler_with_fractional_tiling=dict(relative_center_s=inverse.tolist(),azimuth_deg=da.tolist(),
            incidence_deg=db.tolist(), implied_support_duration_s=(look_hi-look_lo).tolist(),
            implied_support_3d_angle_deg=support_angles))


def run(region):
    scene,link=read_metadata(ICEYE+ICEYE_ITEMS[region])
    aid=scene["assets"]
    tif,p=tiff_timing(aid["vid-cog"]["href"])
    mp4=mp4_timing(aid["vid-mp4"]["href"])
    vid,proof=read_metadata(aid["vid-json"]["href"])
    assert all(p[k]==vid["properties"][k] for k in ("start_datetime","datetime","end_datetime","platform"))
    return region,dict(stac=link,video_json=proof,video_tiff=tif,video_mp4=mp4,
        frame_keys_in_video_sidecar=frame_paths(vid),scene_orbit_geometry=sight_model(p),
        media_pixels_decoded=False,independent_ship_motion_scored=False)


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        result=dict(pool.map(run,("Rotterdam","Durban")))
    (HERE/"availability.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
