"""Bounded anonymous replay sources for Norway 06685C."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
import numpy as np
from shapely.geometry import Polygon
from zstandard import ZstdDecompressor

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
prior=runpy.run_path(str(BASE/"baltic_5996_whole_water_steering"/"sources.py"))
API,GEO,SOURCE,C=[prior[k] for k in ("API","GEO","SOURCE","C")]
SOURCE.EPOCH=datetime(2024,3,11,15,43,tzinfo=timezone.utc)
GPS=(SOURCE.EPOCH-datetime(1980,1,6,tzinfo=timezone.utc)).total_seconds()+18
SOURCE.ORBIT_FILE="S1A_OPER_AUX_POEORB_OPOD_20240331T070738_V20240310T225942_20240312T005942.EOF"
SOURCE.ORBIT="https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1A/2024/03/"+SOURCE.ORBIT_FILE+".zip"
RAW={"0C98":"S1A_IW_RAW__0SDV_20240311T154317_20240311T154350_052936_06685C_6669.SAFE",
     "7FEE":"S1A_IW_RAW__0SDV_20240311T154342_20240311T154415_052936_06685C_4E58.SAFE"}
GRD="https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/3/11/IW/DV/"
GRDS=("S1A_IW_GRDH_1SDV_20240311T154321_20240311T154346_052936_06685C_0C98",
      "S1A_IW_GRDH_1SDV_20240311T154346_20240311T154411_052936_06685C_7FEE")
ROOT="https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/s1a-iw-raw-s-vh-20240311t154317-20240311t154350-052936-06685c.zarr/"
GROUPS=(30,33)
CMR={30:"G2893285837-ASF",33:"G2893286673-ASF"}
TITLES={30:"S1_028342_IW1_20240311T154343_VH_B3CB-BURST",
        33:"S1_028343_IW1_20240311T154346_VH_36F3-BURST"}
BOUNDS=(21.23,69.88,23.77,70.48)
TARGET_ROWS=slice(720,784)
INS=("S1A_AUX_INS_V20190228T092500_G20211103T111906",
     "2828035c-792f-4ded-be74-a4caecb63169",222773,"d778165287291801e242ab0f04abd923")
CAL=("S1A_AUX_CAL_V20190228T092500_G20210104T141310",
     "55282da1-679d-4ecf-aeef-d06b024451cf",625768,"a6d9649370820c4852602fa58147e846")
FS=4*37.53472224e6*3/7
SCALE=500
prior["chart"].__globals__["BOUNDS"]=BOUNDS


def load_previous(name):
    b=(BASE/"norway_rd_search"/name).read_bytes()
    return json.loads(b),sha256(b).hexdigest()


def packets(g):
    u=ROOT+f"burst_{g}/"
    a,ra=SOURCE.read(u+"echo/zarr.json",4000)
    meta=json.loads(a)
    if meta["shape"]!=[1409,23684] or meta["chunk_grid"]["configuration"]["chunk_shape"]!=[89,1481]:
        raise ValueError("Published array differs from prior actual replay")
    b,rb=SOURCE.read(u+"zarr.json?norway_focused_whole_headers=2850000",2850000,prefix=2850000,class_="packet_metadata")
    q=SOURCE.packets(b,1409)
    p=q[0]
    fs=("swath_number","range_decimation","rank","pri","swst","tx_pulse_length","tx_pulse_start_freq","tx_ramp_rate","samples_per_line")
    if any(x["pri_count"]!=p["pri_count"]+i or not x["sync_marker_valid"] or x["error_flag"]
           or x["signal_type_name"]!="echo" or any(x[k]!=p[k] for k in fs) for i,x in enumerate(q)):
        raise ValueError("Actual full native pulse accounting differs")
    t=np.array([x["coarse_time"]-GPS+x["fine_time"] for x in q])
    addr=np.array([x["azimuth_beam_address"] for x in q])
    if not np.isfinite(t).all() or max(abs(np.diff(t)-p["pri"]))>2e-5 or np.any(np.diff(t)<=0.):
        raise ValueError("Actual receiver PRI changed")
    return p,t,addr,[ra,rb]


def witness(g,p):
    def take(j):
        u=ROOT+f"burst_{g}/echo/c/8/{j}"
        b,r=SOURCE.read(u,340000,class_="echo")
        w=ZstdDecompressor().decompress(b,max_output_size=8*89*1481)
        arr=np.frombuffer(w,dtype="<c8").reshape(89,-1)
        return arr[TARGET_ROWS.start-8*89:TARGET_ROWS.stop-8*89,:min(1481,23684-j*1481)],r
    with ThreadPoolExecutor(max_workers=6) as pool:
        chunks=list(pool.map(take,range(16)))
    iq=np.hstack([x for x,r in chunks])
    if iq.shape!=(64,23684):
        raise ValueError("Full-width Norway witness does not verify")
    dt=np.arange(round(FS*p["tx_pulse_length"]))/FS
    pulse=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*dt+.5*p["tx_ramp_rate"]*dt*dt))/np.sqrt(len(dt))
    rc,rd,num=API["SWANSEA"]["compress"](iq,pulse)
    return dict(shape=list(rc.shape),finite_nonzero_rd=int(np.count_nonzero(rd)),checks=num),[r for x,r in chunks]


def annotation(label):
    u=GRD+label+"/"
    b,r=SOURCE.read(u+"manifest.safe",30000)
    roles={x.get("role"):x.get("name").rsplit("/",1)[-1] for x in SOURCE.xml_bytes(b).findall(".//resource")}
    if (roles["Level-0 Product"]!=RAW[label[-4:]] or roles["AUX_INS"]!=INS[0]+".SAFE" or roles["AUX_CAL"]!=CAL[0]+".SAFE"):
        raise ValueError("Exact official production references changed")
    d,rr=SOURCE.read(u+"annotation/iw-vh.xml",2_150_000)
    x=SOURCE.xml_bytes(d)
    if (x.findtext(".//attitudeSource")!="Downlink" or x.findtext(".//adsHeader/absoluteOrbitNumber")!="52936"
            or x.findtext(".//adsHeader/polarisation")!="VH"):
        raise ValueError("Wrong original downlink attitude path")
    return x,{k:roles[k] for k in ("AUX_INS","AUX_CAL","Level-0 Product")},[r,rr]


def production():
    with ThreadPoolExecutor(max_workers=5) as pool:
        i=pool.submit(SOURCE.open_aux,("AUX_INS",INS))
        c=pool.submit(SOURCE.open_aux,("AUX_CAL",CAL))
        o=pool.submit(SOURCE.orbit)
        a0,a1=list(pool.map(annotation,GRDS))
        _,aux,ri=i.result()
        _,gain,rg=c.result()
        state,rr=o.result()
    rows=[q for z in (a0,a1) for q in z[0].findall(".//attitudeList/attitude")]
    dates=np.array([SOURCE.sec(q.findtext("time")) for q in rows])
    qs=np.array([[float(q.findtext("q"+str(i))) for i in range(4)] for q in rows])
    if {q.findtext("frame") for q in rows}!={"GM2000"} or np.any(np.diff(dates)<=0):
        raise ValueError("Downlink attitude chronology or frame fails")
    sw,=[q for q in aux.findall(".//swathParams") if q.findtext("swath")=="IW1"]
    cal,=[q for q in aux.findall(".//internalCalibrationParams") if q.findtext("swath")=="IW1" and q.findtext("polarisation")=="VH"]
    g,=[q.find("azimuthAntennaPattern") for q in gain.findall(".//calibrationParams")
         if q.findtext("swath")=="IW1" and q.findtext("polarisation")=="VH"]
    v=np.fromstring(g.findtext("values"),sep=" ")
    angle=(np.arange(len(v))-len(v)//2)*float(g.findtext("azimuthAngleIncrement"))
    offsets={}
    for lab,ann in zip(GRDS,(a0,a1),strict=True):
        rep,=[q.find("referenceReplica") for q in ann[0].findall(".//replicaInformation") if q.findtext("swath")=="IW1"]
        if rep.findtext("chirpSource")!="Nominal":
            raise ValueError("Wrong nominal replica source")
        offsets[lab[-4:]]=float(aux.findtext(".//deltaTSuppr"))-float(cal.findtext("swstBias"))-float(rep.findtext("timeDelay"))
    return dict(orbit=state,dates=dates,quats=qs,carrier=float(a0[0].findtext(".//radarFrequency")),
                rate=float(sw.findtext("radarParams/azimuthSteeringRate")),
                passes={d:GEO.crossings(angle,v,d) for d in (3,6)},range_delay_s=offsets,
                binding={lab[-4:]:ann[1] for lab,ann in zip(GRDS,(a0,a1),strict=True)},
                receipts=[ri,rg,rr]+a0[2]+a1[2])


def catalog():
    out={}
    rec=[]
    for g,id in CMR.items():
        q={"concept_id":id,"page_size":1}
        raw,r=SOURCE.read(SOURCE.CMR,12000,params=q)
        u,s=SOURCE.read(SOURCE.CMR.replace(".json",".umm_json"),24000,params=q)
        j,=json.loads(raw)["feed"]["entry"]
        m,=json.loads(u)["items"]
        if j["title"]!=TITLES[g] or m["meta"]["concept-id"]!=id:
            raise ValueError("Unexpected exact piece ASF identity")
        p=Polygon(np.fromstring(j["polygons"][0][0],sep=" ").reshape(-1,2)[:,::-1])
        info={x["Name"]:x["Values"][0] for x in m["umm"]["AdditionalAttributes"]}
        a=SOURCE.sec(info["AZIMUTH_TIME"])
        b=a+(int(info["LINES_PER_BURST"])-1)/2*float(info["AZIMUTH_TIME_INTERVAL"])
        t=SOURCE.sec(m["umm"]["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"])
        out[g]=(p,{"concept":id,"sensing":t,"focus_first":a,"focus_mid":b})
        rec.extend((r,s))
    return out,rec


def earth_orientation():
    u="https://maia.usno.navy.mil/ser7/finals2000A.all"
    b,r=prior["read_range"](u,3514160,3516261)
    rows={}
    for ln in b.splitlines()[1:-1]:
        d=int(float(ln[7:15]))
        if d in (60380,60381):
            rows[d]=[float(ln[a:z]) for a,z in ((134,144),(144,154),(154,165),(165,175),(175,185))]
    if sorted(rows)!=[60380,60381]:
        raise ValueError("Final USNO Earth orientation days missing")
    return rows,r


def collect():
    functions=(production,catalog,prior["chart"],prior["geoid"],earth_orientation)
    with ThreadPoolExecutor(max_workers=8) as pool:
        p={g:pool.submit(packets,g) for g in GROUPS}
        jobs={f.__name__:pool.submit(f) for f in functions}
        packs={g:h.result() for g,h in p.items()}
        w={g:pool.submit(witness,g,packs[g][0]) for g in GROUPS}
        out={"packets":packs}
        for k,f in jobs.items():
            out[k]=f.result()
            print("Verified",k,flush=True)
        out["witness"]={g:x.result() for g,x in w.items()}
    return out
