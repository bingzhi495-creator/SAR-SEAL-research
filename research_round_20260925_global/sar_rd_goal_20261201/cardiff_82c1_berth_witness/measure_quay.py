"""Bounded public IW3 echo and fixed wet-quay diagnostic. No vessel scoring."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np
from pyproj import Transformer
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from shapely.geometry import Point, Polygon
from shapely.ops import transform
import zstandard

from probe import request

C = 299_792_458.
FS = 4*37.53472224e6*5/16
F0 = 5.405e9
OSM = "https://api.openstreetmap.org/api/0.6/way/28278079/full"


def dock_check(points):
    body, receipt = request(OSM,40_000)
    root=ElementTree.fromstring(body)
    nodes={x.attrib["id"]:(float(x.attrib["lon"]),float(x.attrib["lat"])) for x in root.findall("node")}
    way,=root.findall("way")
    if way.attrib["id"]!="28278079" or not any(t.attrib=={"k":"name","v":"Roath Dock"} for t in way.findall("tag")):
        raise ValueError("Independent water map is inconsistent")
    projection=Transformer.from_crs(4326,32630,always_xy=True).transform
    poly=transform(projection,Polygon([nodes[x.attrib["ref"]] for x in way.findall("nd")]))
    projected = [Point(*projection(*x)) for x in points]
    if not poly.is_valid or not all(poly.covers(x) for x in projected):
        raise ValueError("The fixed points are outside the recorded dock water polygon")
    return [round(poly.boundary.distance(pt),6) for pt in projected],receipt


def bistatic(orbit,x,tx):
    send=orbit(tx)
    first=np.linalg.norm(send-x,axis=-1)
    traveled=2*first/C
    for _ in range(4):
        second=np.linalg.norm(orbit(tx+traveled)-x,axis=-1)
        traveled=(first+second)/C
    return traveled*C/2


def columns_for_points(earth, orbit, clocks, pkt, chunk_w, chirp):
    origin=pkt["rank"]*pkt["pri"]+pkt["swst"]
    txes=clocks-pkt["rank"]*pkt["pri"],clocks-origin
    paths=np.array([[bistatic(orbit,point,tx) for tx in txes] for point in earth])
    indices=(2*paths/C-origin)*FS
    return (int(np.floor(indices.min()-4))//chunk_w,
            int(np.ceil(indices.max()+chirp+4))//chunk_w,
            indices, paths)


def main():
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("continuation",type=Path)
    arg.add_argument("out",type=Path)
    cfg=arg.parse_args()
    srcpath=cfg.continuation/"celtic_82c1_georeferenced_rd"
    sys.path.insert(0,str(srcpath))
    import public_inputs as source
    here=Path(__file__).resolve().parent
    lock_path=here/"signal_prelock.json"
    lock_bytes=lock_path.read_bytes()
    lock=json.loads(lock_bytes.decode("utf-8-sig"))
    base=source.BASE+"burst_3/"
    points=np.array([lock["wet_quay_proxy_wgs84"],lock["wet_dock_control_wgs84"]])
    with ThreadPoolExecutor(max_workers=4) as pool:
        orbit=pool.submit(source.orbit)
        header=pool.submit(source.read,base+"zarr.json?cardiff_prefix=3700000",3_700_000,prefix=3_700_000)
        array=pool.submit(source.read,base+"echo/zarr.json",6000)
        map_water=pool.submit(dock_check,points)
        (orb,orb_proof),(packet_bytes,packet_proof),(echo_meta,meta_proof),(wet,map_proof)=[x.result() for x in (orbit,header,array,map_water)]
    meta=json.loads(echo_meta)
    rows,cols=meta["shape"]
    sh,sw=meta["chunk_grid"]["configuration"]["chunk_shape"]
    if (rows,cols,sh,sw,meta["data_type"],meta["codecs"][1]["name"])!=(1410,19726,89,2466,"complex64","zstd"):
        raise ValueError("Unexpected group 3 range metadata")
    packs=source.packets(packet_bytes,rows)
    first=packs[0]
    invariant=("pri","swst","rank","range_decimation","tx_pulse_length","tx_pulse_start_freq","tx_ramp_rate","samples_per_line")
    if (first["range_decimation"],first["swath_number"])!=(9,12):
        raise ValueError("Unexpected native IW3 decimation")
    if any(not p["sync_marker_valid"] or p["error_flag"] or p["signal_type_name"]!="echo"
           or p["pri_count"]!=first["pri_count"]+j or any(p[k]!=first[k] for k in invariant)
           for j,p in enumerate(packs)):
        raise ValueError("Group does not contain continuous, consistent native echoes")
    t=np.array([p["coarse_time"]-source.GPS_AT_EPOCH+p["fine_time"] for p in packs])
    if np.max(np.abs(np.diff(t)-first["pri"]))>1/65536:
        raise ValueError("Unstable packet spacing")
    height_expand=np.array([-5.,0.,5.])
    coord=Transformer.from_crs(4326,4978,always_xy=True)
    sites=np.array([np.array(coord.transform(*p,z)) for p in points for z in height_expand])
    zeros=np.array([brentq(lambda x:np.dot(orb(x)-pt,orb(x,1)),17.,22.) for pt in sites])
    npulse=lock["pulse_count"]
    ranges=np.arange(rows-npulse+1)
    aperture=int(np.argmin(np.abs((t[ranges]+t[ranges+npulse-1])/2-zeros[1])))
    selected=t[aperture:aperture+npulse]
    lowrow,highrow=aperture//sh,(aperture+npulse-1)//sh
    chirp=int(round(first["tx_pulse_length"]*FS))
    lowcol,highcol,indices,path=columns_for_points(sites,orb,selected,first,sw,chirp)
    jobs=[(r,c) for r in range(lowrow,highrow+1) for c in range(lowcol,highcol+1)]
    if not (0<=lowcol<=highcol<((cols+sw-1)//sw) and 1<=len(jobs)<=lock["max_echo_tiles"]):
        raise ValueError("Measured range falls outside permitted array blocks")

    def tile(rc):
        r,c=rc
        encoded,proof=source.read(base+f"echo/c/{r}/{c}",min(600_000,lock["echo_read_cap_bytes"]//len(jobs)),class_="echo")
        payload=zstandard.ZstdDecompressor().decompress(encoded,max_output_size=sh*sw*8)
        if len(payload)!=sh*sw*8:
            raise ValueError("Unexpected Zarr data block size")
        return rc,(np.frombuffer(payload,dtype="<c8").reshape(sh,sw),proof)

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        tiles=dict(pool.map(tile,jobs))
    cost=sum(x[1]["bytes"] for x in tiles.values())
    if not 0<cost<=lock["echo_read_cap_bytes"]:
        raise ValueError("Echo budget check failed")
    parts=[np.hstack([tiles[r,c][0] for c in range(lowcol,highcol+1)]) for r in range(lowrow,highrow+1)]
    iq=np.vstack(parts)[aperture-lowrow*sh:aperture-lowrow*sh+npulse].astype(np.complex128)
    chirp_time=np.arange(chirp)/FS
    model=np.exp(2j*np.pi*(first["tx_pulse_start_freq"]*chirp_time+
                          .5*first["tx_ramp_rate"]*chirp_time**2))/np.sqrt(chirp)
    rc=fftconvolve(iq,model[None,::-1].conj(),axes=1,mode="valid")
    w=np.hanning(npulse)
    rd=np.fft.fftshift(np.fft.fft(rc*w[:,None],axis=0,norm="ortho"),axes=0)
    freq=np.fft.fftshift(np.fft.fftfreq(npulse,first["pri"]))
    prf=1/first["pri"]
    dt=np.arange(npulse)*first["pri"]
    direct=max(abs(rc[i,j] - np.vdot(model,iq[i,j:j+chirp])) for i,j in [(0,4),(17,rc.shape[1]//2),(63,rc.shape[1]-4)])/np.max(abs(rc))
    parseval=abs(np.sum(abs(rc*w[:,None])**2)-np.sum(abs(rd)**2))/np.sum(abs(rd)**2)
    if not np.isfinite(rd).all() or direct>1e-11 or parseval>1e-11:
        raise ValueError("Failed native matched-filter crosscheck")
    report=[]
    for j,name in zip((1,4),("quay_proxy","dock_control")):
        rows_result=[]
        for clock in range(2):
            local=np.rint(indices[j,clock]-lowcol*sw).astype(int)
            if not np.all((local>=0)&(local<rc.shape[1])):
                raise ValueError("The fixed range falls outside measured convolution support")
            slope=float(np.polyfit(dt,path[j,clock],1)[0])
            frequency=-2*F0*slope/C
            folded=(frequency+prf/2)%prf-prf/2
            mirror=(-frequency+prf/2)%prf-prf/2
            slow=rc[np.arange(npulse),local]*w
            def power(doppler):
                return float(abs(np.sum(slow*np.exp(-2j*np.pi*doppler*dt))/np.sqrt(npulse))**2)
            exact,opposite=power(folded),power(mirror)
            rows_result.append(dict(clock=clock,raw_source_sample_index=[int(local.min()+lowcol*sw),int(local.max()+lowcol*sw)],
                                    predicted_folded_doppler_hz=folded,signed_mirror_hz=mirror,
                                    predicted_power=exact,mirror_power=opposite,
                                    predicted_to_mirror_power_db=float(10*np.log10(exact/opposite))))
        report.append(dict(which=name,zero_doppler_utc=[source.iso(v) for v in zeros[j-1:j+2]],
                           center_after_available_last_packet_s=float(zeros[j]-t[-1]),pointwise_response=rows_result))
    receipts=dict(orbit=orb_proof,headers=packet_proof,array=meta_proof,dock_polygon=map_proof)
    if sum(i["bytes"] for i in receipts.values())>lock["metadata_read_cap_bytes"]:
        raise ValueError("Metadata budget exceeded")
    result=dict(prelock_sha256=sha256(lock_bytes).hexdigest(),kind="retrospective_fixed_geometry_echo_response",
                timing={"available_group_utc":[source.iso(t[0]),source.iso(t[-1])],"selected_utc":[source.iso(selected[0]),source.iso(selected[-1])],
                        "array_rows_half_open":[aperture,aperture+npulse]},
                processing={"iq_shape":list(iq.shape),"rd_shape":list(rd.shape),"nonzero_rd":int(np.count_nonzero(rd)),
                            "frequency_bin_spacing_hz":float(freq[1]-freq[0]),"direct_normalized_error":float(direct),
                            "parseval_error":float(parseval),"selected_wet_point_distance_to_boundary_m":wet},
                independent_antenna_gain_calibrated=False, echoes_verified=cost, site_diagnostics=report,
                anonymous_echo_receipts=[tiles[rc][1] for rc in sorted(tiles)], metadata=receipts,
                independent_scored_ship_labels=0)
    cfg.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
