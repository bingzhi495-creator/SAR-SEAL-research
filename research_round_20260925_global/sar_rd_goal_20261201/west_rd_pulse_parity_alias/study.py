"""Measure whether a shared alternating pulse effect predicts held central echoes."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("west_fixed_geometry", PUBLIC/"west_rd_far_range_carrier_probe"/"study.py")
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
ARMS = ("original", "nyquist_power", "actual_parity", "quarter_plus", "quarter_minus")
CORE = np.arange(-1, 2)
GUARDS = (slice(3, 8), slice(8, 13))
COLUMNS = np.r_[CORE, np.arange(-8,-3), np.arange(4,9)]
HALF = 32
FFT = 128
HANN = np.hanning(HALF)
OFFSETS = (64, 32, -32)
CARRIER_MIN = 4.
IMAGE_FLOOR = 1./16
REDUCTION_MIN = .25


def ratio(num, denom):
    return np.divide(num, denom, out=np.zeros_like(num), where=denom > 0.)


def direction(z, fixed):
    psd = abs(z[..., :3])**2
    anchor = psd[:, fixed].sum(axis=-1).argmax(axis=1)
    rows = np.arange(len(z))
    observed = 1-fixed
    train_main = z[rows, fixed, anchor, 3:]
    test_main = z[rows, observed, anchor, :3]
    carrier = (abs(test_main)**2).sum(axis=-1)
    average = psd[:,observed].sum(axis=-1).mean(axis=-1)
    raw_carrier = ratio(carrier, average)
    model_gains, gates, powers, pilot_coefficients = [], [], [], []
    for offset in OFFSETS:
        k = (anchor+offset) % FFT
        train_image = z[rows, fixed, k, 3:]
        test_image = z[rows, observed, k, :3]
        guide = ratio((train_main.conj()*train_image).sum(axis=-1), (abs(train_main)**2).sum(axis=-1))
        energy = (abs(test_image)**2).sum(axis=-1)
        error = (abs(test_image-guide[:,None]*test_main)**2).sum(axis=-1)
        fit = np.clip(ratio(energy-error, energy), -1., 1.)
        frac = ratio(energy, carrier)
        enough = (average > 0.) & (carrier > 0.) & (raw_carrier >= CARRIER_MIN) & (frac >= IMAGE_FLOOR)
        model_gains.append(fit)
        gates.append(enough & (fit >= REDUCTION_MIN))
        powers.append(frac)
        pilot_coefficients.append(abs(guide))
    flags = np.column_stack(((raw_carrier >= CARRIER_MIN) & (powers[0] >= IMAGE_FLOOR), *gates))
    values = np.column_stack((raw_carrier, powers[0], *model_gains, pilot_coefficients[0]))
    return flags, values


def physical(window):
    x = np.asarray(window, dtype=np.complex128)
    x = x.reshape(-1, 2, HALF, len(COLUMNS))
    z = np.fft.fft(x*HANN[None,None,:,None], n=FFT, axis=2)
    first, data0 = direction(z, 0)
    second, data1 = direction(z, 1)
    table = np.column_stack((first & second, np.minimum(data0, data1)))
    if not np.isfinite(table).all():
        raise ValueError("Malformed finite waveform or image ratio")
    return table


def check():
    t = np.arange(2*HALF)
    baseline = np.exp(2j*np.pi*13*t/FFT)[None,:,None]*np.exp(.2j*np.arange(len(COLUMNS)))[None,None,:]
    pure = physical(baseline)
    np.testing.assert_array_equal(pure[0,:4], np.zeros(4))
    coeff = .38+.22j
    parity = baseline*(1+coeff*(-1.)**t)[None,:,None]
    observed = physical(parity)
    np.testing.assert_array_equal(observed[0,:4], [1,1,0,0])
    np.testing.assert_allclose(observed[0,6],1.,atol=1e-9)
    np.testing.assert_allclose(physical(parity*(-3+2j)),observed,atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(physical(np.roll(parity,HALF,axis=1)),observed,atol=1e-10,rtol=1e-10)
    for frequency, expected in ((32,[0,0,1,0]),(-32,[0,0,0,1])):
        offset = coeff*np.exp(2j*np.pi*frequency*t/FFT)
        perturbed = baseline*(1+offset)[None,:,None]
        np.testing.assert_array_equal(physical(perturbed)[0,:4],expected)

    unrelated = parity.copy()
    unrelated[...,:3] = baseline[...,:3]*(1-coeff*(-1.)**t)[None,:,None]
    np.testing.assert_array_equal(physical(unrelated)[0,:4],[1,0,0,0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    names = ("lock.json", "results.json")
    if not a.verify and any((HERE/name).exists() for name in names):
        raise FileExistsError("Preserve the original parity diagnostic")
    with TemporaryDirectory(prefix="parity_",dir=HERE) as tmp:
        out = Path(tmp)
        with patch.multiple(prior, HERE=HERE, ARMS=ARMS, BANDS=GUARDS, COLUMNS=COLUMNS,
                            physical=physical, check=check):
            prior.run(a.project, a.data, out)
        if a.verify:
            for name in names:
                if (out/name).read_bytes() != (HERE/name).read_bytes():
                    raise ValueError(f"Independent parity replay differs in {name}")
            prior.write(HERE/"verification.json",
                        dict(byte_exact={name:prior.digest(HERE/name) for name in names},
                             formal_confirmation_scored=False))
        else:
            for name in names:
                (out/name).replace(HERE/name)


if __name__ == "__main__":
    main()
