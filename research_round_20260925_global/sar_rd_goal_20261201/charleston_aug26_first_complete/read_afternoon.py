"""Run the authenticated adaptive admission projection on the fixed Aug26 afternoon case."""
from datetime import datetime,timedelta
import json
from pathlib import Path
import sys

import requests
from urllib3.exceptions import HTTPError

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path.insert(0,str(PUBLIC/"charleston_aug11_morning_complete"))
import read_morning as base

DAY="2024-08-26"
STEM="CAPELLA_C09_SS_CPHD_HH_20240826164052_20240826164109"
CENTER="2024-08-26T16:41:01.055618737Z"
ETAG="0x8DDB01C2FC0C939"
SIZE=309_501_724
GROUPS=(1,5,6,7,8,9)
MAX_BYTES=111_226_751


def prepare():
    values=dict(HERE=HERE,DAY=DAY,STEM=STEM,CENTER=CENTER,ETAG=ETAG,SIZE=SIZE,GROUPS=GROUPS,
                MAX_COLUMNS=MAX_BYTES,MAXIMUM_WALL_SECONDS=840,BODY_DEADLINE=780)
    for k,v in values.items():
        setattr(base,k,v)
    base.sparse.SIZE=SIZE
    base.sparse.ETAG=ETAG
    prior_verifier=base.verified_source

    def verify_all_groups():
        url,metadata,columns,failures=prior_verifier()
        center=datetime.fromisoformat(CENTER[:26])
        start,end=center-timedelta(seconds=180),center+timedelta(seconds=180)
        index=metadata.schema.names.index("base_date_time")
        kept=[]
        for i in range(metadata.num_row_groups):
            stat=metadata.row_group(i).column(index).statistics
            if stat is None or not stat.has_min_max or (stat.min<=end and start<=stat.max):
                kept.append(i)
        if tuple(kept)!=GROUPS:
            raise ValueError("Current full footer no longer justifies all exclusions")
        return url,metadata,columns,failures

    base.verified_source=verify_all_groups
    import morning_projection as scope
    scope.HERE=HERE

    def outline():
        fixed_rows=PUBLIC/"charleston_capella_august_admission"/"admission.json"
        fixed=next(x for x in json.loads(fixed_rows.read_bytes())["case_results"] if x["stem"]==STEM)
        if fixed["pvp_utc"][1]!=CENTER:
            raise ValueError("Official fixed afternoon clock differs")
        errors=[]
        for _ in range(3):
            try:
                _,outline,_,_,clock=scope.original.all_ais.get_outline(fixed)
                return fixed,outline,clock,errors
            except (requests.RequestException,HTTPError,TimeoutError) as exc:
                errors.append(type(exc).__name__)
        raise TimeoutError(f"Fixed official afternoon outline unreachable: {errors}")

    scope.acquire_outline=outline


if __name__=="__main__":
    prepare()
    out=base.run()
    out["candidate_row_groups_proved_by_complete_footer"]=list(GROUPS)
    base.stage_json("result.json",out)
    print(json.dumps(out,allow_nan=False),flush=True)
    sys.exit("terminal" in out)
