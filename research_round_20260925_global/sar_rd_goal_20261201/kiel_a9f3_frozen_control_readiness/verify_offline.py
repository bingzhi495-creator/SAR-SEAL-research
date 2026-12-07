"""Offline numeric verification of already released Horten 32-PRI controls."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def extract(namespace, source, names):
    module = ast.parse((ROOT / source).read_text(encoding="utf8"))
    functions = [
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    if {function.name for function in functions} != set(names):
        raise ValueError("A released function is missing")
    # Only the specified numerical functions are evaluated. The source
    # drivers' top-level archive, geometry and reference imports do not run.
    exec(compile(ast.Module(body=functions, type_ignores=[]), source, "exec"), namespace)


def verify():
    namespace = {"np": np}
    extract(namespace, "horten_moss_311802_native_reference_contrast/study.py",
            ("remove_geometry_phase", "interpolate_track"))
    namespace["W"] = SimpleNamespace(METHOD=namespace.copy())
    namespace["B"] = {"L": np.arange(-16, 17), "R": (-128, -96, 96, 128), "C": 299792458.0}
    namespace["F"] = np.arange(-6, 7)
    extract(namespace, "horten_dec07_194f_140336_blind_water/study.py", ("suppressed",))
    namespace["B"]["suppressed"] = namespace["suppressed"]
    extract(namespace, "horten_194f_vv_vh_synchronous/blind.py",
            ("frequency_scores", "reductions", "candidates"))

    rng = np.random.default_rng(17)
    iq = rng.normal(size=(32, 450)) + 1j * rng.normal(size=(32, 450))
    pulse = np.arange(32)
    iq[:, 194:227] += 16 * np.exp(2j * np.pi * 2 * pulse / 32)[:, None]
    track = np.full(32, 210.)
    ranges = np.full(32, 790000.)
    hard, side = namespace["frequency_scores"](iq, track, ranges, 5.405e9)
    power = []
    for shift in (0, -128, -96, 96, 128):
        local = iq[:, 194 + shift:227 + shift] * np.hanning(32)[:, None]
        spectrum = np.fft.fftshift(np.fft.fft(local, axis=0, norm="ortho"), axes=0)
        power.append(np.mean(np.abs(spectrum) ** 2, axis=1))
    bands = np.array([[np.mean(p[k - 1:k + 2]) for k in range(1, 31)] for p in power])
    ix = 15 + np.arange(-6, 7)
    ref_hard = 10 * np.log10(
        bands[0, ix] / np.maximum(bands[1:, ix].max(axis=0),
                                 np.maximum(bands[0, ix - 4], bands[0, ix + 4]))
    )
    ref_side = 10 * np.log10(bands[0, ix] / np.median(bands[1:, ix], axis=0))
    np.testing.assert_allclose(hard, ref_hard, atol=2e-12, rtol=0.)
    np.testing.assert_allclose(side, ref_side, atol=2e-12, rtol=0.)
    print("Maximum difference in 13 fixed contrasts (dB):",
          max(np.max(abs(hard - ref_hard)), np.max(abs(side - ref_side))))

    scores = {"vh": np.array([[3., 8.], [3., 10.], [2., 7.999999], [0., 12.],
                              [1., 8.], [-1., 50.]])}
    rows = [(e, 0, 0, 0) for e in (200, 0, 400, 600, 800, 1000)]
    chosen, pre_merge = namespace["candidates"](scores, rows, range(len(rows)))
    assert chosen["vh"] == {"fixed_8db": [1, 4], "six_only": [1, 2, 4],
                            "ranked": [1, 2, 4]}
    assert pre_merge == {"vh": (3, 4)}
    print("Fixed 8 dB gate, tie order, and 240 m suppression verified")

    offsets = (-16, -12, -8, -4, 4, 8, 12, 16)
    unique = {n: len({offset % n for offset in offsets}) * 12 for n in (32, 64)}
    assert unique == {32: 84, 64: 96}
    print("Distinct ordered-statistic support by FFT length:", unique)


if __name__ == "__main__":
    verify()
