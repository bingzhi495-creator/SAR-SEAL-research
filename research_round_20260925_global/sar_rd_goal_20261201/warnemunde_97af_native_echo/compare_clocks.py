"""Relate independent camera display time to the real receive-group boundary."""
from argparse import ArgumentParser
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def audit():
    paths={"native":ROOT/"warnemunde_97af_native_echo"/"preflight.json",
           "camera":ROOT/"warnemunde_dual_shore_camera_native"/"near_97af_transport.json",
           "focus":ROOT/"warnemunde_97af_311771_focused_geometry"/"results.json"}
    data={k:p.read_bytes() for k,p in paths.items()}
    native,optic,focus=map(lambda k:json.loads(data[k]),("native","camera","focus"))
    measured=tuple(map(datetime.fromisoformat,native["physical_receive_window"]["actual_utc_bounds"]))
    selection=tuple(datetime(2000,1,1,tzinfo=measured[0].tzinfo)+timedelta(microseconds=t)
                    for t in (native["expected_times_us_since_2000_utc"][0],
                              native["expected_times_us_since_2000_utc"][-1]))
    start_stop=focus["official_polarization_bursts"]["VH"]["range_utc"]
    catalogue=tuple(datetime.fromisoformat(start_stop[k].replace("Z","+00:00"))
                    for k in ("BeginningDateTime","EndingDateTime"))
    displays=[datetime.fromisoformat(v).replace(tzinfo=measured[0].tzinfo)-timedelta(hours=1)
              for v in optic["human_transcribed_local_display_times"]]
    ans={}
    for name,(left,right) in {"focused_CMR":catalogue,"actual_receive":measured,"middle_32":selection}.items():
        before=max(t for t in displays if t<left)
        after=min(t for t in displays if t>right)
        ans[name]={"window_utc":[t.isoformat() for t in (left,right)],
                   "duration_s":(right-left).total_seconds(),
                   "closest_camera_frames_assuming_CET_no_clock_bias_utc":[t.isoformat() for t in (before,after)],
                   "before_gap_s":(left-before).total_seconds(),"after_gap_s":(after-right).total_seconds(),
                   "frames_with_display_time_inside_window":sum(left<=t<=right for t in displays)}
    return {"sources_sha256":{k:sha256(v).hexdigest() for k,v in data.items()},"windows":ans,
            "clock_scope":"Camera display time assuming CET with no camera hardware offset",
            "formal_scoreable_km2":0}


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    with args.output.open("x",encoding="utf8",newline="\n") as file:
        file.write(json.dumps(audit(),indent=2,sort_keys=True)+"\n")
