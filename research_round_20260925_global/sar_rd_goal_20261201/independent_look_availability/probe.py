"""Bounded, anonymous product and geometry checks, without image or echo downloads."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from math import cos, radians, degrees, atan2
from pathlib import Path
import re
import struct
from xml.etree import ElementTree as ET

import numpy as np
import requests
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
ICEYE = "https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/stac-items/"
ICEYE_ITEMS = {
    "Rotterdam": "2024/09/ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP.json",
    "Durban": "2024/03/ICEYE_KDWN1B_20240305T105517Z_3521349_X23_SLEDF.json",
    "Houston": "2024/05/ICEYE_9VK1MC_20240516T080040Z_4076767_X38_SLEDP.json",
}
UMBRA = "https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/"
UMBRA_ITEMS = {
    "Umbra-07": "0d23a41d-6441-4800-b8b7-9f1997d5e7dc/2024-03-28-03-28-59_UMBRA-07/2024-03-28-03-28-59_UMBRA-07",
    "Umbra-08": "0baf46cc-2755-45f0-ac7b-1402a8b0fc4c/2024-03-28-03-29-02_UMBRA-08/2024-03-28-03-29-02_UMBRA-08",
}


def bounded(url, *, stop=65536, start=0, ranged=True):
    headers = {"Accept-Encoding": "identity"}
    if ranged:
        headers["Range"] = f"bytes={start}-{stop-1}"
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(url, headers=headers, timeout=(12,20), stream=True, allow_redirects=False) as r:
            out = dict(url=url, http_status=r.status_code, content_range=r.headers.get("Content-Range"))
            if r.status_code not in (200,206):
                return b"", dict(**out, bytes_read=0)
            raw = r.raw.read(stop - start + (not ranged))
    if not ranged and len(raw) > stop:
        raise ValueError("Metadata read exceeded limit")
    return raw, dict(**out, bytes_read=len(raw))


def read_metadata(url):
    body, proof = bounded(url,ranged=False)
    return json.loads(body), proof


def utc(t):
    stamp = re.sub(r"\.(\d{1,5})Z$", lambda m: "." + m[1].ljust(6,"0") + "Z",t)
    return datetime.fromisoformat(stamp.replace("Z","+00:00")).timestamp()


def tag_ifd(head):
    endian = "<" if head[:2] == b"II" else ">"
    version = struct.unpack_from(endian+"H",head,2)[0]
    assert version in (42,43)
    if version == 42:
        at = struct.unpack_from(endian+"I",head,4)[0]
        n = struct.unpack_from(endian+"H",head,at)[0]
        at += 2
        entry, layout = 12, "HHI"
    else:
        at = struct.unpack_from(endian+"Q",head,8)[0]
        n = struct.unpack_from(endian+"Q",head,at)[0]
        at += 8
        entry, layout = 20, "HHQ"
    tags = {"width":256, "height":257, "samples_per_pixel":277}
    found = {}
    for i in range(n):
        loc = at + i*entry
        tag, kind, size = struct.unpack_from(endian+layout,head,loc)
        if tag in tags.values() and size == 1 and kind in (3,4,16):
            val = struct.unpack_from(endian+{3:"H",4:"I",16:"Q"}[kind],head,loc+struct.calcsize(endian+layout))[0]
            found[next(k for k,v in tags.items() if v==tag)] = val
    return dict(tiff_version=version, **found)


def iceye(entry):
    region, path = entry
    stac, proof = read_metadata(ICEYE + path)
    p = stac["properties"]
    vid, vm = read_metadata(stac["assets"]["vid-json"]["href"])
    vp = vid["properties"]
    assets = {}
    for name in ("vid-cog","vid-mp4","csi-cog","slc-cog"):
        body, receipt = bounded(stac["assets"][name]["href"],stop=16384)
        assert receipt["http_status"]==206
        if name.endswith("cog"):
            receipt.update(tag_ifd(body))
        else:
            assert body[4:8]==b"ftyp"
            receipt["container_looks_like_mp4"] = True
        assets[name] = receipt
    return region, dict(stac_receipt=proof, video_metadata_receipt=vm,
        assets=assets, platform=p["platform"], collection_start_utc=p["start_datetime"],
        collection_center_utc=p["datetime"], collection_end_utc=p["end_datetime"],
        collection_span_s=utc(p["end_datetime"])-utc(p["start_datetime"]),
        incidence_angle_deg=p["view:incidence_angle"], look_direction=p["sar:observation_direction"],
        vendor_synthetic_aperture_angle_deg=vp["iceye:synthetic_aperture_angle"],
        video_azimuth_looks=vp["sar:looks_azimuth"], video_metadata_band_count=len(vp["raster:bands"]),
        video_azimuth_bandwidth_overlap_pct=vp["iceye:looks_azimuth_overlap"],
        video_resolution_m=[vp["sar:resolution_range"],vp["sar:resolution_azimuth"]],
        per_frame_epoch_keys_in_video_metadata=[k for k in vp if "frame" in k and ("time" in k or "epoch" in k)],
        commercial_listing_is_separate_from_this_open_bucket=True,
        raw_phase_history_assets=[k for k in stac["assets"] if "cphd" in k.lower() or "raw" in k.lower()])


def read_umbra(entry):
    platform, suffix = entry
    prefix = UMBRA + suffix
    stac, stac_receipt = read_metadata(prefix+".stac.v2.json")
    url = prefix+"_CPHD.cphd"
    cp_head, header_receipt = bounded(url,stop=4096)
    tag = dict(re.findall(rb"^([A-Z_]+)\s*:=\s*([^\r\n]+)",cp_head.split(b"\x0c")[0],re.M))
    addr,n = (int(tag[k]) for k in (b"XML_BLOCK_BYTE_OFFSET",b"XML_BLOCK_SIZE"))
    assert 0 < n < 300_000
    block, xml_receipt = bounded(url,start=addr,stop=addr+n)
    assert xml_receipt["http_status"] == header_receipt["http_status"] == 206
    root = ET.fromstring(block)
    for el in root.iter():
        el.tag = el.tag.rsplit("}",1)[-1]
    p = stac["properties"]
    xroot = root.find("ReferenceGeometry")
    xtype = root.findtext("CollectionID/CollectType")
    assert xtype == "MONOSTATIC"
    g = xroot.find("Monostatic")
    def vec(node):
        return np.array([float(node.findtext(c)) for c in "XYZ"])
    facts = dict(platform=p["platform"], advertised_start_utc=p["start_datetime"], advertised_center_utc=p["datetime"],
                 advertised_end_utc=p["end_datetime"], collection_type=xtype, look_direction=g.findtext("SideOfTrack"),
                 incidence_angle_deg=float(g.findtext("IncidenceAngle")), azimuth_deg=float(g.findtext("AzimuthAngle")),
                 slant_range_m=float(g.findtext("SlantRange")),
                 squint_off_broadside_deg=p["umbra:squint_angle_degrees_off_broadside"],
                 stac_receipt=stac_receipt, header_receipt=header_receipt, xml_receipt=xml_receipt)
    timeline = root.find("Global/Timeline")
    node = root.find("Data/Channel")
    clock = {k: int(root.findtext(f"PVP/{k}/Offset")) for k in ("TxTime","RcvTime","TxPos","RcvPos")}
    dtype = np.dtype(dict(names=list(clock), formats=[(">f8",3) if k.endswith("Pos") else ">f8" for k in clock],
                          offsets=[8*v for v in clock.values()],itemsize=int(root.findtext("Data/NumBytesPVP"))))
    pvp_info = dict(url=url, block_offset=int(tag[b"PVP_BLOCK_BYTE_OFFSET"])+int(node.findtext("PVPArrayByteOffset")),
                    pulse_count=int(node.findtext("NumVectors")), start=utc(timeline.findtext("CollectionStart")),
                    first=float(timeline.findtext("TxTime1")), last=float(timeline.findtext("TxTime2")),
                    dtype=dtype)
    return platform,facts,dict(footprint=shape(stac["geometry"]), ref=pvp_info["start"]+
        float(xroot.findtext("ReferenceTime")), arp=vec(g.find("ARPPos")), vel=vec(g.find("ARPVel")),
        surface=vec(xroot.find("SRP/ECF")), pvp=pvp_info)


def pvp_near(params, utc_time):
    seek = utc_time-params["start"]
    n = params["pulse_count"]
    index = round((seek-params["first"])*(n-1)/(params["last"]-params["first"]))
    dtype = params["dtype"]
    fetched = []
    for _ in range(6):
        first, final = max(0, index-20), min(n,index+21)
        offset = params["block_offset"] + first*dtype.itemsize
        end = params["block_offset"] + final*dtype.itemsize
        payload, proof = bounded(params["url"],start=offset,stop=end)
        assert proof["http_status"] == 206 and len(payload) == end-offset
        fetched.append(proof)
        rows = np.frombuffer(payload,dtype=dtype)
        pulse_time = (rows["TxTime"]+rows["RcvTime"])/2
        assert np.all(np.diff(pulse_time)>0)
        if pulse_time[0] <= seek <= pulse_time[-1]:
            before = int(np.searchsorted(pulse_time,seek,side="right"))-1
            after = min(before+1,len(rows)-1)
            pair = (rows["TxPos"]+rows["RcvPos"])/2
            dt = pulse_time[after]-pulse_time[before]
            frac = (seek-pulse_time[before])/dt if dt else 0.
            return pair[before]+frac*(pair[after]-pair[before]), dict(requests=fetched, bracket_span_s=dt)
        spacing = np.median(np.diff(pulse_time))
        index = min(n-1,max(0,int(round(index+(seek-pulse_time[index-first])/spacing))))
    raise ValueError("Did not find a PVP timing bracket within the bounded metadata reads")


def unit(x):
    return x/np.linalg.norm(x)


def angle(a,b):
    return degrees(atan2(np.linalg.norm(np.cross(a,b)),a@b))


def compare_umbra(rows):
    _,first,a = rows[0]
    _,second,b = rows[1]
    t0=max(utc(x["advertised_start_utc"]) for x in (first,second))
    t1=min(utc(x["advertised_end_utc"]) for x in (first,second))
    timing = [p["pvp"] for p in (a,b)]
    tx0 = max(p["start"]+p["first"] for p in timing)
    tx1 = min(p["start"]+p["last"] for p in timing)
    target=(a["surface"]+b["surface"])/2
    up=unit(target/np.array([6_378_137.0**2,6_378_137.0**2,6_356_752.3**2]))
    east=unit(np.cross([0,0,1.],up))
    axes=np.stack((east,np.cross(up,east)),axis=1)
    midpoint=(t0+t1)/2
    linear = [p["arp"]+(midpoint-p["ref"])*p["vel"] for p in (a,b)]
    samples = [pvp_near(p["pvp"],midpoint) for p in (a,b)]
    centers = [scene[0] for scene in samples]
    pvp_receipts = {name:sample[1] for (name,_,_), sample in zip(rows,samples)}
    u,v=[unit(p-target) for p in centers]
    h=np.stack([u,v])@axes
    sv=np.linalg.svd(h,compute_uv=False)
    geometry=a["footprint"].intersection(b["footprint"])
    area=geometry.area*(6371*radians(1.))**2*cos(radians(geometry.centroid.y))
    return dict(products={k: x for k,x,_ in rows}, aperture_overlap_s=t1-t0,
        cp_hd_xml_transmit_support_overlap_s=tx1-tx0, overlap_area_approx_km2=area,
        overlap_minimum_footprint_fraction=geometry.area/min(a["footprint"].area,b["footprint"].area),
        advertised_reference_azimuth_difference_deg=abs(first["azimuth_deg"]-second["azimuth_deg"]),
        advertised_reference_incidence_difference_deg=abs(first["incidence_angle_deg"]-second["incidence_angle_deg"]),
        midpoint_method="Interpolate neighboring CPHD per-pulse transmit/receive effective phase centers to the same overlap midpoint; common scene-reference midpoint",
        pvp_receipts=pvp_receipts, linear_reference_transport_check_error_m=max(np.linalg.norm(x-y) for x,y in zip(centers,linear)),
        nominal_same_time_phase_center_baseline_m=np.linalg.norm(centers[0]-centers[1]),
        nominal_same_time_3d_los_separation_deg=angle(u,v),
        nominal_same_time_horizontal_los_separation_deg=degrees(atan2(abs(np.linalg.det(h)),h[0]@h[1])),
        horizontal_los_inversion_condition_number=sv[0]/sv[1],
        weak_horizontal_sd_mps_per_1mps_independent_los_sd=1/sv[1])


def web_receipts():
    urls={
        "airsar_jpl_ati_formats":"https://airsar.jpl.nasa.gov/news/ati_files2.htm",
        "airsar_ASF_catalogue_preview":"https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id=C1213921626-ASF&page_size=5",
        "airsar_CMR_consolidated":"https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id=C1214608235-SCIOPS&page_size=5",
        "DLR_DBF":"https://geoservice.dlr.de/data-assets/ut65rxvgp478.html",
        "DLR_F_SAR":"https://geoservice.dlr.de/data-assets/flly3lyccu22.html",
        "DLR_Tandem":"https://tandemx-science.dlr.de/cgi-bin/wcm.pl?page=Tdm-Science-Service-System",
        "UAVSAR_santabarbara_metadata":"https://uavsar.jpl.nasa.gov/cgi-bin/product.pl?jobName=santab_29503_21062_000_211028_L090_XX_01",
        "UAVSAR_ASF_product_directory":"https://cumulus.asf.earthdatacloud.nasa.gov/PRODUCTS/UAVSAR/UAVSAR_POLSAR/santab_29503_21062_000_211028_L090_XX_01/",
        "NISAR_RRSD_CMR_metadata":"https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4403991710-ASF",
        "NISAR_RSLC_CMR_metadata":"https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4409802646-ASF",
        "NOAA_Houston_day_archive":"https://noaaocm.blob.core.windows.net/ais/csv2/csv2024/ais-2024-05-16.csv.zst",
        "NOAA_Baltimore_day_archive":"https://noaaocm.blob.core.windows.net/ais/csv2/csv2024/ais-2024-03-28.csv.zst",
    }
    def checks(pair):
        key,url=pair
        data, seen=bounded(url,stop=16 if key.startswith("NOAA_") else 4096)
        if key.startswith("NOAA_") and data:
            seen["zstandard_header_detected"] = data.startswith(bytes.fromhex("28b52ffd"))
        if "catalogue" in key or "consolidated" in key:
            if data:
                seen["selected_granule_count"]=len(json.loads(data)["feed"]["entry"])
        return key,seen
    with ThreadPoolExecutor(max_workers=7) as pool:
        return dict(pool.map(checks,urls.items()))


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=5) as pool:
        ice = [pool.submit(iceye,x) for x in ICEYE_ITEMS.items()]
        umb = [pool.submit(read_umbra,x) for x in UMBRA_ITEMS.items()]
        r = dict(open_iceye_long_dwell=dict(x.result() for x in ice),
                 baltimore_coincident_umbra=compare_umbra([x.result() for x in umb]),
                 provider_checks=web_receipts(), radar_echo_payload_scored=False,
                 ship_positions_or_labels_read=False, ground_truth_coverage_qualified=False)
    (HERE/"availability.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf-8")
