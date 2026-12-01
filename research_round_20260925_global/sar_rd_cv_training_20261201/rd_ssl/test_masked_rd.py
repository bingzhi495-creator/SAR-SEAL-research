import numpy as np

import torch

from train_masked_rd import inputs, rd_tiles, stripe_masks


def test_positive_tone_stays_on_the_doppler_axis():
    samples = np.exp(2j * np.pi * np.arange(256)[:, None] * 5 / 64)
    tiles = rd_tiles(np.repeat(samples, 256, axis=1))
    assert tiles.shape == (28, 64, 64)
    np.testing.assert_array_equal(tiles.argmax(axis=1), 37)


def test_stripes_mask_exactly_eight_adjacent_frequency_bins():
    mask = stripe_masks([8, 28, 48])
    assert mask.shape == (3, 1, 64, 64)
    for index, start in enumerate([8, 28, 48]):
        assert mask[index].sum() == 8 * 64
        assert mask[index, 0, start:start + 8, :].all()


def test_hidden_targets_cannot_enter_the_network_inputs():
    tiles = torch.rand(3, 1, 64, 64, generator=torch.Generator().manual_seed(17))
    starts = [8, 28, 48]
    mask, references, observed, interpolated = inputs(tiles, starts)
    changed = tiles.masked_fill(mask, 99999.0)
    other_mask, other_references, other_observed, other_interpolated = inputs(changed, starts)
    torch.testing.assert_close(mask, other_mask)
    torch.testing.assert_close(observed, other_observed)
    torch.testing.assert_close(interpolated, other_interpolated)
    for name in references:
        torch.testing.assert_close(references[name][mask], other_references[name][mask])


if __name__ == "__main__":
    test_positive_tone_stays_on_the_doppler_axis()
    test_stripes_mask_exactly_eight_adjacent_frequency_bins()
    test_hidden_targets_cannot_enter_the_network_inputs()
    print('RD axes, contiguous masks and hidden-target isolation passed')
