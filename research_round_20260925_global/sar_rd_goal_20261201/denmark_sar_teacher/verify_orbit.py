"""Check the geocoder's recorded orbit against independent interpolation of the named precise EOF."""
import argparse
import json
import math
from bisect import bisect_right
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


def run(dim,cache,manifest=None):
    tree=ET.parse(dim)
    if manifest is not None:
        safe=ET.parse(manifest)
        original={n.tag.split("}")[-1]:n.text for n in safe.iter() if n.tag.split("}")[-1] in ("startTime","stopTime","missionDataTakeID")}
        orbit_start=next(n.text for n in safe.iter() if n.tag.split("}")[-1]=="orbitNumber" and n.get("type")=="start")
        output={key:next(n.text for n in tree.iter() if n.get("name")==key)
                for key in ("ABS_ORBIT","data_take_id","first_line_time","last_line_time")}
        if int(output["ABS_ORBIT"])!=int(orbit_start) or int(output["data_take_id"])!=int(original["missionDataTakeID"]):
            raise ValueError("Intermediate product and SAFE orbit or data take differ")
        for k,v in (("first_line_time","startTime"),("last_line_time","stopTime")):
            diff=datetime.strptime(output[k],"%d-%b-%Y %H:%M:%S.%f")-datetime.fromisoformat(original[v].rstrip("Z"))
            if abs(diff.total_seconds())>1:raise ValueError("Intermediate product and SAFE observation times differ")
    filenames=[(n.text or "").strip() for n in tree.iter() if n.get("name")=="orbit_state_vector_file"]
    if len(filenames)!=1 or "AUX_POEORB" not in filenames[0]:
        raise ValueError("Output did not inherit a precise orbit product")
    file=filenames[0].split()[-1]
    candidates=list(cache.rglob(file)) or list(cache.rglob(file+".zip"))
    if len(candidates)!=1:raise ValueError("Expected one local copy of the recorded precise orbit")
    path=candidates[0]
    if path.suffix.lower()==".zip":
        with ZipFile(path) as z:
            member,=[n for n in z.namelist() if n.upper().endswith(".EOF")]
            eof=ET.fromstring(z.read(member))
    else:eof=ET.parse(path).getroot()
    basis=[]
    for r in eof.findall(".//OSV"):
        t=datetime.fromisoformat(r.findtext("UTC").removeprefix("UTC="))
        basis.append((t,[float(r.findtext(k)) for k in ("X","Y","Z")],[float(r.findtext(k)) for k in ("VX","VY","VZ")]))
    times=[p[0] for p in basis]
    residuals=[]
    for n in tree.iter():
        if not (n.get("name","").startswith("orbit_vector") and list(n)):continue
        fields={c.get("name"):c.text for c in n}
        if "x_pos" not in fields:continue
        utc=datetime.strptime(fields["time"],"%d-%b-%Y %H:%M:%S.%f")
        i=bisect_right(times,utc)-1
        if i<0 or i>=len(times)-1:raise ValueError("Orbit epoch outside EOF")
        t0,p0,v0=basis[i]
        t1,p1,v1=basis[i+1]
        step=(t1-t0).total_seconds()
        u=(utc-t0).total_seconds()/step
        coeff=[2*u**3-3*u**2+1,(u**3-2*u**2+u)*step,-2*u**3+3*u**2,(u**3-u**2)*step]
        position=[sum(a*b for a,b in zip(coeff,values)) for values in zip(p0,v0,p1,v1)]
        snap=[float(fields[k]) for k in ("x_pos","y_pos","z_pos")]
        residuals.append(math.sqrt(sum((a-b)**2 for a,b in zip(position,snap))))
    if not residuals or max(residuals)>1:raise ValueError("Output positions differ from the precise orbit by over 1 m")
    return dict(orbit_product=file,state_vectors_checked=len(residuals),source_manifest_identity_checked=manifest is not None,
                maximum_position_difference_to_EOF_cubic_Hermite_m=max(residuals))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dim",type=Path)
    p.add_argument("orbit_cache",type=Path)
    p.add_argument("--manifest",type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.dim,args.orbit_cache,args.manifest),indent=2))
