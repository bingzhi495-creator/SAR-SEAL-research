"""Recalculate frequency-fraction and paired rankings using direct Fourier sums."""
import json
from pathlib import Path
import runpy
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
SUPPLY = runpy.run_path(str(HERE / "measure.py"))["collect_cases"]
MODES = ("near_zero", "shift_minus", "shift_plus")


def direct(tapes, count):
    left = (128-count)//2
    sample = tapes[..., left:left+count]
    ticks = np.arange(count)
    taper = (1-np.cos(2*np.pi*ticks/(count-1)))/2
    sample = sample*taper
    energy = np.sum(sample.real**2+sample.imag**2, axis=-1)
    half = count//64
    result = {}
    for mode, middle in zip(MODES, (0, -count//8, count//8)):
        k = np.arange(middle-half,middle+half+1)
        phase = (-2*np.pi/count)*k[:, None]*ticks
        kernel = np.cos(phase)+1j*np.sin(phase)
        values = sample @ kernel.T
        result[mode] = np.sum(values.real**2+values.imag**2, axis=-1)/(count*energy)
    result["total"] = 10*np.log10(energy/(taper@taper))
    return result


def check(stored, groups):
    rows = [list(map(float, row)) for row in groups]
    ship = [x[0] for x in rows]
    sea = [sum(x[1:])/(len(x)-1) for x in rows]
    delta = [p-q for p,q in zip(ship,sea)]
    pct = [sum(.5 if a==p else float(p>a) for a in row[1:])/(len(row)-1)
           for p,row in zip(ship,rows)]
    expected = [median(ship),median(sea),median(delta),sum(pct)/len(pct),
                sum(x>1e-12 for x in delta),sum(abs(x)<=1e-12 for x in delta),
                sum(x < -1e-12 for x in delta)]
    np.testing.assert_allclose(list(stored.values()), expected, rtol=0, atol=5e-12)


def run():
    output = {}
    for day in ("20240403", "20241026"):
        previous = json.loads((HERE/f"results_{day}.json").read_bytes())
        tapes, enrollment, _ = SUPPLY(day)
        assert previous["enrollment"] == dict(enrollment)
        assert sum(len(z)-1 for z, _ in tapes)==previous["total_paired_controls"]
        observed = 0
        for size in (128, 64):
            direct_tables = [direct(z, size) for z,_ in tapes]
            for col, name in enumerate(("report_ground", "motion_apparent")):
                sample = previous["results"][name]
                compare = sample["window_length"][str(size)]
                for mode in MODES:
                    blocks = [arr[mode][:, col] for arr in direct_tables]
                    for reduction, vals in {
                        "both_minimum":[a.min(axis=-1) for a in blocks],
                        "two_mean":[a.mean(axis=-1) for a in blocks],
                        "earlier":[a[:, 0] for a in blocks],
                        "later":[a[:, 1] for a in blocks],
                    }.items():
                        check(compare[mode][reduction], vals)
                        observed += 1
                check(compare["rd_total_power_db"], [v["total"][:, col].mean(axis=-1) for v in direct_tables])
                observed += 1
                if size == 128:
                    check(sample["focused_power_db"], [10*np.log10(f[:, col]) for _, f in tapes])
                    observed += 1
        output[day] = dict(vessel_count=len(tapes), paired_controls=previous["total_paired_controls"],
            verified_seven_field_summaries=observed, deterministic_registration_replayed=True)
    (HERE/"verification.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    run()
