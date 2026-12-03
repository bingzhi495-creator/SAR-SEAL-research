"""Bind Valencia's actual ICID-5 packet addresses to the original processor auxiliary metadata."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.parse import urljoin, urlparse
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import requests
from urllib3.exceptions import HTTPError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/"valencia_port_target_window"), str(ROOT/"valencia_rd_footprint")]
import target_window as target

SOURCES = {
    "AUX_INS": ("S1C_AUX_INS_V20250224T000000_G20250324T091341",
                "1cefbdc9-46d9-4c7c-9d99-556a112ccf31", 205529, "9422bd0d42221e29a7ec4eb3e036105a"),
    "AUX_CAL": ("S1C_AUX_CAL_V20250224T000000_G20250220T124434",
                "dda17c9c-0680-4271-a7b7-d6845ed797d2", 627697, "46c196a9af3c182163d663243d1fc402"),
}


def saved(directory, name):
    return json.loads((ROOT/directory/name).read_bytes())


def children(data):
    root = ET.fromstring(data)
    for elem in root.iter():
        elem.tag = elem.tag.rsplit('}',1)[-1]
    return root


def exact_aux(kind):
    name, uuid, size, checksum = SOURCES[kind]
    source = f"https://sar-mpc.eu/download/{uuid}/"
    pathname = f"/s1ece-archive/s1website/S1C/{kind}/2025/02/24/{name}.SAFE.zip"
    headers = {"Range": f"bytes=0-{size-1}", "Accept-Encoding": "identity"}
    span = f"bytes 0-{size-1}/{size}"
    for proxy in (False, True):
        try:
            with requests.Session() as client:
                client.trust_env=proxy
                client.auth=lambda req:req
                with client.get(source, allow_redirects=False, timeout=(5,10), stream=True) as reply:
                    route = urljoin(source,reply.headers.get("Location",""))
                u=urlparse(route)
                if (u.scheme,u.hostname,u.path)!=("https","obs.eu-nl.otc.t-systems.com",pathname):
                    continue
                with client.get(route,headers=headers,allow_redirects=False,timeout=(5,15),stream=True) as reply:
                    if (reply.status_code != 206 or reply.headers.get("Content-Range") != span
                            or reply.headers.get("Content-Length") != str(size)):
                        continue
                    payload=reply.raw.read(size)
            if len(payload) != size or md5(payload).hexdigest() != checksum:
                raise ValueError("Production auxiliary archive failed MPC checksum")
            with ZipFile(BytesIO(payload)) as archive:
                member = f"{name}.SAFE/data/s1c-{kind.lower().replace('_','-')}.xml"
                if archive.getinfo(member).file_size > 6_000_000:
                    raise ValueError("Auxiliary data must fit the bounded XML parse")
                xml=children(archive.read(member))
            return xml, dict(production_name=name, anonymous_entry=source, http_status=206, byte_range=span,
                           archive_bytes=len(payload), archive_sha256=sha256(payload).hexdigest(), mpc_md5=checksum)
        except (requests.RequestException, HTTPError):
            continue
    raise OSError(f"Could not verify exact anonymous {kind}")


def manifest():
    u=saved("valencia_port_ground_readout","grd_annotation.json")["geolocation_annotation_url"]
    url=u.rsplit("/annotation/",1)[0]+"/manifest.safe"
    for proxy in (False, True):
        try:
            with requests.Session() as client:
                client.trust_env=proxy
                with client.get(url,auth=lambda req:req,stream=True,allow_redirects=False,timeout=(5,10)) as r:
                    if r.status_code != 200 or int(r.headers["Content-Length"])!=24997:
                        raise ValueError("Unexpected product SAFE manifest")
                    blob=r.raw.read(24997)
            if len(blob)!=24997:
                raise ValueError("Manifest transfer incomplete")
            root=children(blob)
            roles={}
            for item in root.findall(".//resource"):
                role=item.get("role")
                if role in {"AUX_INS","AUX_CAL","AUX_PP1","AUX_PRE","Level-0 Product"}:
                    roles[role]=Path(item.get("name").replace("/",str(Path("/")))).name.removesuffix(".SAFE")
            for k,(name,*_) in SOURCES.items():
                if roles[k]!=name:
                    raise ValueError("Auxiliary version is not the production-bound resource")
            programs=sorted({n.get("version") for n in root.findall(".//software")})
            return dict(url=url,response_bytes=len(blob),sha256=sha256(blob).hexdigest(),
                        resource_basenames=roles, processor_versions=programs,
                        slc_processing=[{k:n.get(k) for k in ("start","stop")}
                                        for n in root.findall(".//processing") if n.get("name")=="SLC Processing"])
        except (requests.RequestException, HTTPError):
            continue
    raise OSError("Cannot read matching production manifest")


def select(root,tag,pol=None):
    row,=[q for q in root.findall(".//"+tag)
         if q.findtext("swath")=="IW3" and (pol is None or q.findtext("polarisation")==pol)]
    return row


def packet_summaries(config,slope):
    reader=target.Reader()
    packets,shape,code,interval,t,_=target.get_pulses(reader,config)
    windows=((0,7),(int(interval[0]),int(interval[-1])),(284,315),(383,414))
    resolved={}
    names=("first_eight","regular_interval","y3","y4")
    field_names=("swath_number","ecc_num","ssb_flag","instrument_configuration_id","elevation_beam_address",
                 "rx_channel_id","temperature_compensation","tx_pulse_number")
    for name,(i,j) in zip(names,windows,strict=True):
        selection=packets[i:j+1]
        fields={key:sorted({p[key] for p in selection}) for key in field_names}
        if (not np.all((code[i:j+1]>=0)&(code[i:j+1]<=1023))
              or any(p["ssb_flag"] or p["signal_type_name"]!="echo" for p in selection)):
            raise ValueError("Address is not the valid imaging field for some selected PRI")
        resolved[name]=dict(pulse_bounds=[i,j], pulses=len(selection), code_first_last=[int(code[i]),int(code[j])],
                            min_max_in_range_azimuth_code=[int(min(code[i:j+1])),int(max(code[i:j+1]))],
                            exact_utc_endpoints=[target.model.time_utc(packets[k]).isoformat() for k in (i,j)],
                            observed_header_fields=fields)
    spans=code[interval]
    if np.any(np.diff(spans)<0) or np.any(np.diff(spans)>1):
        raise ValueError("Monotone address segment changed during the read")
    d=(t[interval[-1]]-t[interval[0]])/(spans[-1]-spans[0])
    scale=slope*d
    scaled=(spans-spans[0])*scale
    err=scaled-slope*(t[interval]-t[interval[0]])
    c3=np.mean(resolved["y3"]["code_first_last"])
    c4=np.mean(resolved["y4"]["code_first_last"])
    center=(spans[-1]+spans[0])/2.
    for name,c in (("y3",c3),("y4",c4)):
        resolved[name]["nominal_relative_beam_angle_deg"] = float((c-center)*scale)
    return dict(exact_l0_metadata_bytes=reader.used, raw_shape=shape, per_window=resolved,
                plausible_relative_y4_minus_y3_beam_command_deg=float((c4-c3)*scale),
                nominal_degrees_per_code_from_AUX_INS_sweep_rate=float(scale),
                max_abs_address_residual_from_uniform_sweep_deg=float(max(abs(err))),
                address_change_counts={str(k):int(np.count_nonzero(np.diff(spans)==k)) for k in (0,1)},
                absolute_zero_address_verified=False, width_is_not_address_resolution=True)


def pattern(cal,name,elevation=False):
    node=cal.find(name)
    values=node.find("values")
    a=np.fromstring(values.text,sep=" ")
    count=int(values.get("count"))
    if count%2!=1 or a.size!=count*(2 if elevation else 1):
        raise ValueError("Incorrect published antenna pattern size")
    label="elevationAngleIncrement" if elevation else "azimuthAngleIncrement"
    delta=float(node.findtext(label))
    off=(np.arange(count)-count//2)*delta
    if elevation:
        cmpl=a[::2]+1j*a[1::2]
        power=10*np.log10(abs(cmpl))
    else:
        power=a
    gain=power-max(power)
    peak=int(np.argmax(gain))
    lo=hi=peak
    while lo and gain[lo-1]>=-3.:
        lo-=1
    while hi+1<len(gain) and gain[hi+1]>=-3.:
        hi+=1
    sampled_mainlobe_extent=[float(off[lo]),float(off[hi])]
    if hi+1<len(gain) and lo>0:
        xlow=np.interp(-3.,gain[lo-1:lo+1],off[lo-1:lo+1])
        xhigh=np.interp(-3.,gain[hi:hi+2][::-1],off[hi:hi+2][::-1])
        sampled_mainlobe_extent=[float(xlow),float(xhigh)]
    out=dict(samples=count, angular_step_deg=delta, relative_angle_support_deg=[float(off[0]),float(off[-1])],
             peak_relative_angle_deg=float(off[peak]), peak_normalized_3dB_mainlobe_edges_deg=sampled_mainlobe_extent,
             peak_normalized_gain_at_pattern_origin_db=float(gain[count//2]))
    if elevation:
        out["nominal_near_far_extent_deg"]=[float(node.findtext(x)) for x in ("beamNominalNearRange","beamNominalFarRange")]
    return out,off,gain


def run():
    cfg=saved("valencia_rd_footprint","footprint.json")["groups"]["8"]
    with ThreadPoolExecutor(4) as work:
        jobs={k:work.submit(exact_aux,k) for k in SOURCES}
        man=work.submit(manifest)
        i,ri=jobs["AUX_INS"].result()
        c,rc=jobs["AUX_CAL"].result()
        rate=float(select(i,"swathParams").findtext("radarParams/azimuthSteeringRate"))
        acquisition=packet_summaries(cfg,rate)
        binding=man.result()
    internal=select(i,"internalCalibrationParams","VH")
    timing={k:float(internal.findtext(k)) for k in ("timeDelay","swstBias","azimuthTimeBias")}
    timing.update({k:float(i.findtext(k)) for k in ("deltaTXLatch","deltaTSuppr","deltaTGuard1","radarFrequency")})
    reference={q.tag:float(q.text) for q in i.find("rollSteeringParams")}
    cal=select(c,"calibrationParams","VH")
    elev,elevation,gain=pattern(cal,"elevationAntennaPattern",True)
    azimuth=pattern(cal,"azimuthAntennaPattern")[0]
    element=pattern(cal,"azimuthAntennaElementPattern")[0]
    footprints=saved("valencia_attitude_frames","frames.json")["window_projection"]
    for row,r in footprints.items():
        # Held rays are on the outer swath side of +Z; approximate the signed
        # elevation look relative to the measured mechanical axis by its magnitude.
        q=r["relative_to_candidate_mechanical_plus_Z_deg_min_p50_max"]
        if q[0]<elevation[0] or q[-1]>elevation[-1]:
            raise ValueError("Held mechanical elevation angles leave the nominal table")
        acquisition["per_window"][row].update(
            earlier_held_geometry_fixed_chart_count=r["static_chart_geometry_only_count"],
            approximate_relative_elevation_look_angle_deg_min_p50_max=q,
            approx_AUX_CAL_peak_normalized_elevation_gain_at_these_angles_db=np.interp(q,elevation,gain).tolist())
    ins_address_fields=sorted({p.tag for p in i.iter() if "address" in p.tag.lower() or "excitation" in p.tag.lower()})
    cal_address_fields=sorted({p.tag for p in c.iter() if "address" in p.tag.lower() or "excitation" in p.tag.lower()})
    result=dict(state="actual_production_adfs_and_measured_command_addresses_verified",
                production_manifest=binding, raw_packet_headers=acquisition,
                exact_production_aux_ins=ri, exact_production_aux_cal=rc, official_IW3_VH_timing=timing,
                production_reference_roll_steering=reference, production_IW3_azimuth_steering_rate_deg_s=rate,
                production_IW3_VH_elevation_pattern=elev, production_IW3_VH_azimuth_pattern=azimuth,
                production_IW3_VH_azimuth_element_pattern=element,
                address_or_excitation_named_xml_fields={"AUX_INS":ins_address_fields,"AUX_CAL":cal_address_fields},
                electronics_table_absolute_azimuth_steering_found=False,
                actual_measured_electronic_beam_or_uncertainty=False, actual_calibrated_area_km2=None,
                actual_scored_area_km2=None, native_waveform_bytes=0, ais_read=False)
    (HERE/"beams.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    print(result,flush=True)


if __name__=="__main__":
    run()
