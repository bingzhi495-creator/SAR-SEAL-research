"""Matched compact CNNs and deterministic power controls for registered VH views."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch
from torch import nn
from torch.nn import functional as F


class CompactCNN(nn.Module):
    """The same time-Doppler-SAR input shape, parameters and optimizer are used."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 8, (5, 3), stride=(4, 1), padding=(2, 1)),
            nn.GroupNorm(2, 8),
            nn.SiLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(8, 12, 3, padding=1),
            nn.GroupNorm(3, 12),
            nn.SiLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(12, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
        )
        self.classifier = nn.Linear(128, 1)

    def forward(self, power):
        features = self.layers(power)
        spatial_mean = F.adaptive_avg_pool2d(features, (2, 2))
        spatial_max = F.adaptive_max_pool2d(features, (2, 2))
        return self.classifier(torch.cat((spatial_mean, spatial_max), dim=1).flatten(1)).squeeze(1)


def balanced_batches(labels, seed, steps, batch_size):
    """Use the same index batches in every comparable arm of each fit."""
    if batch_size % 2 or set(np.unique(labels)) != {0, 1}:
        raise ValueError("balanced training needs the two verified roles and an even batch")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    rows_by_role = [np.flatnonzero(labels == role) for role in (0, 1)]
    sampled = [
        rng.choice(rows, size=(steps, batch_size // 2), replace=True)
        for rows in rows_by_role
    ]
    return np.concatenate(sampled, axis=1)


def fit_view(view, labels, batches, seed, teacher=None):
    torch.manual_seed(seed)
    model = CompactCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    temperature = 2.0
    if teacher is not None:
        targets = torch.sigmoid(torch.as_tensor(teacher, dtype=torch.float32) / temperature)
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        logits = model(view[batch])
        loss = F.binary_cross_entropy_with_logits(logits, labels[batch])
        if teacher is not None:
            soft_loss = F.binary_cross_entropy_with_logits(logits / temperature, targets[batch])
            loss = 0.5 * (loss + temperature**2 * soft_loss)
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def predict(model, view):
    return torch.cat([model(block) for block in view.split(64)]).numpy()


def shuffled_indices(groups, labels=None, *, seed):
    """Rotate a random order within each stratum; only singleton rows can stay."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    strata = [(group, None) for group in np.unique(groups)]
    if labels is not None:
        strata = [(group, role) for group, _ in strata for role in np.unique(labels)]
    destination = np.arange(len(groups))
    for group, role in strata:
        members = groups == group
        if role is not None:
            members &= labels == role
        ordered = rng.permutation(np.flatnonzero(members))
        destination[ordered] = np.roll(ordered, 1)
    return destination


def guard_scores(normalized_rd):
    """Central peak or 3x3 power divided by same-view guard-excluded Q75."""
    if normalized_rd.ndim != 3 or normalized_rd.shape[1:] != (128, 33):
        raise ValueError("expected one S1 Hann range-Doppler region per row, 128 by 33")
    linear_power = np.power(10.0, np.asarray(normalized_rd, dtype=np.float64) * 2.4)
    guard = np.concatenate((linear_power[:, :, :11], linear_power[:, :, 22:]), axis=2)
    background = np.quantile(guard, 0.75, axis=(1, 2))
    peak = np.max(linear_power[:, :, 14:19], axis=(1, 2))
    center_with_margin = np.pad(linear_power[:, :, 13:20], ((0, 0), (1, 1), (0, 0)), mode="wrap")
    local_windows = sliding_window_view(center_with_margin, (3, 3), axis=(1, 2))
    hottest_pool = np.max(local_windows.mean(axis=(-2, -1)), axis=(1, 2))
    return 10 * np.log10(np.stack((peak, hottest_pool)) / background)
