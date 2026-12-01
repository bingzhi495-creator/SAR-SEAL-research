"""Independently replay selected ground-cell powers with a finite-difference Doppler derivative."""
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"private"
sys.path.insert(0,str(HERE.parent/"range_grid_validation"))
from acquire import save
from validate_grid import C,precise_orbit


def exact_delay(orbit,xyz,t,base):
    tx=t-base
    s=orbit(tx)
    first=np.linalg.norm(s-xyz)
    tau=2*first/C
    for _ in range(4):
        tau=(first+np.linalg.norm(orbit(tx+tau)-xyz))/C
    return tau


def main():
    orbit=precise_orbit()
    results=[]
    for group in (1,4):
        power=np.load(LOCAL/f"power_{group}.npy",mmap_mode="r",allow_pickle=False)
        assert power.dtype==np.float32 and np.isfinite(power).all() and np.min(power)>=0
        clock=json.loads((LOCAL/f"power_clock_{group}.json").read_text())
        for step in (12,32):
            coverage=json.loads((HERE/f"coverage_{group}_{step*10}.json").read_text())
            for part in coverage["parts"]:
                suffix=part["suffix"]
                grid=np.load(LOCAL/f"grid_{suffix}.npz")
                projected=np.load(LOCAL/f"projected_{suffix}.npz")["physical"][grid["mask"]]
                geo=json.loads((LOCAL/f"grid_timing_{suffix}.json").read_text())
                rel=[]
                for idx in np.linspace(0,len(projected)-1,5,dtype=int):
                    sample=[]
                    for xyz in grid["xyz"][:,idx,:]:
                        values=[]
                        for w,t in enumerate(clock["centres_s"]):
                            delta=.002
                            tau=exact_delay(orbit,xyz,t,clock["rank_swst_s"])
                            a=exact_delay(orbit,xyz,t-delta,clock["rank_swst_s"])
                            b=exact_delay(orbit,xyz,t+delta,clock["rank_swst_s"])
                            hz=-geo["carrier_hz"]*(b-a)/(2*delta)
                            col=(tau-geo["physical_range_origin_s"])*geo["fs"]
                            x=int(np.floor(col))
                            if not 0<=x<power.shape[2]-1:
                                continue
                            freq=(hz*clock["pri_s"]*64+32)%64
                            y=int(freq)
                            v=0.
                            for dx in (0,1):
                                for dy in (0,1):
                                    weight=(1-abs(col-x-dx))*(1-abs(freq-y-dy))
                                    v+=weight*power[w,(y+dy)%64,x+dx]
                            values.append(v)
                        sample.append(np.mean(values))
                    rel.append(abs(np.mean(sample)-projected[idx])/max(projected[idx],1e-15))
                assert max(rel)<.002
                results.append(dict(group=group,grid_spacing_m=step*10,reference_cells=5,
                    max_relative_difference_analytic_vs_finite_difference=max(rel)))
    save(HERE/"numerical_replay.json",dict(reference_derivative_half_step_s=.002,comparisons=results,
         windows_per_point=85,subpoints_per_cell=4,real_power_dtype="float32"))


if __name__=="__main__":
    main()
