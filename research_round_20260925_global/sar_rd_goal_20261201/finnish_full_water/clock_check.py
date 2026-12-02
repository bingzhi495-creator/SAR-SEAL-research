"""Crosscheck physical clock support for every frame directly against native packet edges."""
from datetime import datetime,timezone
import numpy as np
from intake_physical import CACHE,HERE,GROUPS,EPOCH,read,write


def main():
    summary=[]
    for g in GROUPS:
        d=CACHE/str(g);p=read(d/"headers.json")["attributes"]["metadata"];ref=p[0];pri=ref["pri"]
        clock=read(d/"clock.json")
        measured=read(HERE/f"signal_{g}.json")
        gps=(EPOCH-datetime(1980,1,6,tzinfo=timezone.utc)).total_seconds()+18
        # Subtract the integral epoch before any floating-point addition.
        t=np.asarray([r["coarse_time"]-gps+r["fine_time"] for r in p])
        gap=np.abs(np.diff(t)-pri)
        counts=np.diff([r["pri_count"] for r in p])
        eligible=[];cross_clock=0;cross_count=0
        for i in range(0,len(t)-63,16):
            bad_time=np.any(gap[i:i+63]>=20e-6);bad_count=np.any(counts[i:i+63]!=1)
            cross_clock+=bad_time;cross_count+=bad_count
            if not (bad_time or bad_count):eligible.append(i)
        actual=np.asarray(clock["centres_s"]);indices=np.array(eligible)
        assert len(indices)==len(actual)==measured["power_shape"][0]
        centers=(t[indices]+t[indices+63])/2
        error=float(np.max(np.abs(centers-actual)))
        assert error<1.e-6
        if "pulse_start_indices" in clock:assert eligible==clock["pulse_start_indices"]
        mask=counts!=1
        summary.append(dict(group=g,registered_windows=(len(t)-64)//16+1,admitted_windows=len(indices),
               windows_crossing_bad_pri_offset=int(cross_clock),windows_crossing_bad_pri_count=int(cross_count),
               timing_edges_above_threshold=int(np.sum(gap>=20e-6)),pulse_count_jumps=int(mask.sum()),
               space_packet_count_jumps=int(np.sum((np.diff([r["space_packet_count"] for r in p])%2**32)!=1)),
               sequence_count_jumps=int(np.sum((np.diff([r["packet_sequence_count"] for r in p])%16384)!=1)),
               absolute_max_single_interval_error_us=float(gap.max()*1e6),max_frame_clock_replay_error_us=error*1e6))
    write(HERE/"clock_verification.json",dict(limit_us=20.,groups=summary,total_nominal=sum(v["registered_windows"] for v in summary),
                                              total_admitted=sum(v["admitted_windows"] for v in summary)))


if __name__=="__main__":
    main()
