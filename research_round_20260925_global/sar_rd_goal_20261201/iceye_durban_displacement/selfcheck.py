"""Offline check for the TIFF LZW wrapper and displacement sign/magnitude."""
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, shift
import tifffile

from displacement import CORE, EDGE, pair_offset, patch
from lzw_tile import decode


def check_decoder():
    expected = np.random.default_rng(365).integers(0, 511, (64, 64), dtype=np.uint16)
    im = BytesIO()
    Image.fromarray(expected).save(im, format="TIFF", compression="tiff_lzw")
    im.seek(0)
    with tifffile.TiffFile(im) as tif:
        page = tif.pages[0]
        assert len(page.dataoffsets) == 1
        im.seek(page.dataoffsets[0])
        compressed = im.read(page.databytecounts[0])
    np.testing.assert_array_equal(decode(compressed, (64, 64, 1))[..., 0], expected)


def check_offset():
    random = np.random.default_rng(2024)
    ref = (4 + gaussian_filter(random.normal(size=(101,101)), .8)).astype(np.float32)
    template = patch(ref, 50, 50, CORE)
    for delta in [(0, 0), (-5, 3), (5, -4)]:
        target = shift(ref, delta, order=0, mode="nearest")
        actual, quality = pair_offset(template, patch(target, 50, 50, EDGE))
        assert quality > .999
        np.testing.assert_allclose(actual, delta, atol=.08)


if __name__ == "__main__":
    check_decoder()
    check_offset()
    print("LZW byte-count and signed displacement controls passed.")

