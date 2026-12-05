"""Check held-out range delay in two spectral bands of actual West VH short windows."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("west_native_delay_probe_base", PUBLIC/"west_rd_far_range_carrier_probe"/"study.py")
base = module_from_spec(spec)
spec.loader.exec_module(base)
ARMS = ("original", "true_group_delay", "zero_shift", "reversed_shift", "wrong_doppler")
COLUMNS = np.r_[[-1,0,1], np.arange(-16,-1), np.arange(2,17)]
ORDER = np.argsort(COLUMNS)
GUARDS = (slice(3,18), slice(18,33))
HALF = 32
DOPPLER_BINS = 128
RANGE_BINS = 64
PULSE_TAPER = np.hanning(HALF)
RANGE_TAPER = np.hanning(len(COLUMNS))
FREQUENCY = np.fft.fftfreq(RANGE_BINS)
BANDS = ((abs(FREQUENCY)>=5/64) & (abs(FREQUENCY)<=12/64),
         (abs(FREQUENCY)>=16/64) & (abs(FREQUENCY)<=25/64))
SHIFTS = np.array([0., *(d for j in range(1,9) for d in (-j/4,j/4))])
REVERSED = np.argmin(abs(SHIFTS[:,None]+SHIFTS[None,:]),axis=0)
PHASE_RAMP = np.exp(2j*np.pi*FREQUENCY[:,None]*SHIFTS[None,:])
STEP = .25


def safe(num, den):
    return np.divide(num, den, out=np.zeros_like(num), where=den>0)


def relative_sums(s):
    s = s[..., ORDER]*RANGE_TAPER[None,None,:]
    z = np.fft.fft(s, n=RANGE_BINS, axis=-1)
    raw = z[:,0].conj()*z[:,1]
    return sums(raw)


def sums(raw):
    return [safe(raw[:,band]@PHASE_RAMP[band],abs(raw[:,band]).sum(axis=1,keepdims=True)) for band in BANDS]


def agreements(responses, positions):
    row = np.arange(len(responses[0]))
    scores = []
    for q in (0,1):
        a = responses[q][row,positions[q]]
        b = responses[1-q][row,positions[q]]
        scores.append((b*safe(a.conj(), abs(a))).real)
    return np.minimum(*scores)


def directional(doppler, first):
    core = (abs(doppler[...,:3])**2).sum(axis=-1)
    k = np.argmax(core[:,first],axis=1)
    row = np.arange(len(doppler))
    power = np.column_stack([safe(core[row,h,k], core[:,h].mean(axis=1)) for h in (0,1)]).min(axis=1)
    main = relative_sums(np.stack([doppler[row,h,k] for h in (0,1)],axis=1))
    wrong = relative_sums(np.stack([doppler[row,h,(k+32) % DOPPLER_BINS] for h in (0,1)],axis=1))
    ids = [abs(m).argmax(axis=1) for m in main]
    d0,d1 = (SHIFTS[ii] for ii in ids)
    separation = abs(d0-d1)
    allowed = (power>=4.) & (d0*d1>0.) & (separation<=.5)
    for displacement in (d0,d1):
        allowed &= (abs(displacement)>=.5) & (abs(displacement)<=1.75)
    zeros = np.zeros_like(ids)
    reflected = [REVERSED[i] for i in ids]
    fits = np.column_stack([agreements(main, ids), agreements(main, zeros),
                            agreements(main, reflected), agreements(wrong, ids)])
    features = np.column_stack((power, separation, fits))
    return allowed[:,None] & (fits>=.5), features, allowed


def measure(window):
    x = np.asarray(window,dtype=np.complex128).reshape(-1,2,HALF,len(COLUMNS))
    d = np.fft.fft(x*PULSE_TAPER[None,None,:,None],n=DOPPLER_BINS,axis=2)
    a, data_a, allow_a = directional(d,0)
    b, data_b, allow_b = directional(d,1)
    values = np.minimum(data_a,data_b)
    values[:,1] = np.maximum(data_a[:,1],data_b[:,1])
    observed.eligible += int(np.count_nonzero(allow_a & allow_b))
    output = np.column_stack((a & b,values))
    if not np.isfinite(output).all():
        raise ValueError("Invalid phase transfer from finite time-domain samples")
    return output


class ObservationCounter:
    eligible = 0


observed = ObservationCounter()


def check():
    d = .75
    c = np.exp(-2j*np.pi*FREQUENCY*d - .9j)[None,:]
    exact = sums(c)
    ids = [abs(m).argmax(axis=1) for m in exact]
    np.testing.assert_array_equal(SHIFTS[np.ravel(ids)], [d,d])
    np.testing.assert_allclose(agreements(exact,ids),[1.],atol=1e-12)
    assert (agreements(exact,[REVERSED[i] for i in ids]) < .5).all()
    inverse = sums(c.conj())
    np.testing.assert_array_equal(SHIFTS[np.ravel([abs(m).argmax(axis=1) for m in inverse])], [-d,-d])
    v = np.arange(-16,17)
    t = np.arange(64)
    before = np.exp(-v**2/8.)
    after = np.exp(-(v-d)**2/8.)*np.exp(.7j)
    y = np.broadcast_to(np.r_[np.ones(HALF), np.zeros(HALF)][:,None],(64,33))*before
    y = y.astype(complex)
    y[HALF:] = after
    y *= np.exp(2j*np.pi*9*t/DOPPLER_BINS)[:,None]
    ordered = y[:, COLUMNS+16][None]
    m = measure(ordered)
    assert m[0,0] == 1
    np.testing.assert_allclose(measure(ordered*(-3+4j)),m,atol=1e-12,rtol=1e-12)


def rescue(r, frames, arm, width, cut=None):
    marked = {}
    for day,(graph,calls,feat) in frames.items():
        a = calls.copy()
        if arm != "original" and width:
            active = feat[:,ARMS.index(arm)-1] == 1.
            a[active,0] += width
        if cut is not None:
            a = a[a[:,0]>=cut]
        marked[day] = graph.mark(a)
    return marked,r.engine.rank_inputs(marked)


def run(project,data,output):
    original_measure = base.measure
    readout = {}

    def capture(r,project,data,day,calls,cut,scope):
        observed.eligible = 0
        values, coverage = original_measure(r,project,data,day,calls,cut,scope)
        # The geometry reader can see more than one eligible crop for a row.
        # Only final assigned sample values enter the retained candidate measurability.
        readout[day] = dict(interim_admitted_crop_hits=observed.eligible)
        if len(coverage["triggers"]) != len(ARMS)-1:
            raise ValueError("Experimental arm count changed")
        return values,coverage

    with patch.multiple(base, HERE=HERE, ARMS=ARMS, COLUMNS=COLUMNS, BANDS=GUARDS,
                        PENALTY=STEP, check=check, physical=measure, measure=capture, rerank=rescue):
        base.run(project,data,output)
    path = output/"results.json"
    result = base.json.loads(path.read_bytes())
    result["range_phase_measurement"] = dict(
        field_order=("carrier_minimum", "delay_pair_maximum_difference", "actual_held",
                     "zero_held", "reversed_held", "wrong_doppler_held"),
        positive_bounded_rescue_logit=STEP, source_range_frequency_bands=[
            sorted(set(abs(FREQUENCY[band]).tolist())) for band in BANDS],
        readout_crop_diagnostics=readout)
    base.write(path,result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project",type=Path)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    names = ("lock.json","results.json")
    if not args.verify and any((HERE/name).exists() for name in names):
        raise FileExistsError("Original range delay results are preserved")
    with TemporaryDirectory(prefix="cross_band_",dir=HERE) as work:
        scratch = Path(work)
        run(args.project,args.data,scratch)
        if args.verify:
            hashes = {}
            for name in names:
                payload = (scratch/name).read_bytes()
                if payload != (HERE/name).read_bytes():
                    raise ValueError(f"Independent group-delay replay differs in {name}")
                hashes[name] = base.digest(HERE/name)
            base.write(HERE/"verification.json",dict(byte_exact=hashes,formal_confirmation_scored=False))
        else:
            for name in names:
                (scratch/name).replace(HERE/name)


if __name__ == "__main__":
    main()
