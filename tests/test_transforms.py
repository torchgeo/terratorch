import numpy as np
import pytest
import torch

from terratorch.datasets.transforms import MinMaxNormalize
from terratorch.models.backbones.terrafm import TerraFM_MEAN_S2_L1C, TerraFM_STD_S2_L1C


def test_minmax_normalize_numpy_channel_last():
    means = [10.0, 20.0]
    stds = [5.0, 5.0]
    transform = MinMaxNormalize(means=means, stds=stds, scale=2.0, channel_axis=-1)
    image = np.stack(
        (np.full((224, 224), means[0], dtype=np.float32), np.full((224, 224), means[1], dtype=np.float32)),
        axis=-1,
    )

    normalized = transform.apply(image)

    assert normalized.shape == image.shape
    assert np.allclose(normalized, 0.5)


def test_minmax_normalize_torch_channel_first():
    means = [1.0, 3.0, 5.0]
    stds = [1.0, 1.0, 1.0]
    transform = MinMaxNormalize(means=means, stds=stds, scale=2.0, channel_axis=0)
    tensor = torch.tensor(means, dtype=torch.float32).view(3, 1, 1).expand(3, 224, 224)

    normalized = transform.apply(tensor)

    assert normalized.shape == tensor.shape
    assert torch.allclose(normalized, torch.full_like(normalized, 0.5))


def test_minmax_normalize_maps_mean_plus_minus_two_std_to_unit_range():
    means = np.asarray(TerraFM_MEAN_S2_L1C, dtype=np.float32)
    stds = np.asarray(TerraFM_STD_S2_L1C, dtype=np.float32)
    transform = MinMaxNormalize(means=means.tolist(), stds=stds.tolist(), channel_axis=0)
    image = np.stack([means - 2 * stds, means, means + 2 * stds], axis=-1)[..., None]  # (C, 3, 1)

    normalized = transform.apply(image)

    assert np.allclose(normalized[:, 0], 0.0, atol=1e-5)
    assert np.allclose(normalized[:, 1], 0.5, atol=1e-5)
    assert np.allclose(normalized[:, 2], 1.0, atol=1e-5)


def test_minmax_normalize_rejects_bad_stats():
    with pytest.raises(ValueError, match="identical lengths"):
        MinMaxNormalize(means=[1.0, 2.0], stds=[1.0])
    with pytest.raises(ValueError, match="strictly positive"):
        MinMaxNormalize(means=[1.0], stds=[0.0])
