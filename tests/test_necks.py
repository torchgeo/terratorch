"""Tests for neck modules."""

from unittest.mock import patch

import pytest
import torch

from terratorch.models.necks import LearnedInterpolateToPyramidal


def test_learned_interpolate_to_pyramidal_compiles_fullgraph():
    with patch.object(torch.mps, "is_available", return_value=False):
        neck = LearnedInterpolateToPyramidal([8] * 4).eval()
    features = [torch.randn(1, 8, 4, 4) for _ in range(4)]

    compiled_neck = torch.compile(neck, backend="eager", fullgraph=True)
    outputs = compiled_neck(features)

    assert [tuple(output.shape) for output in outputs] == [(1, 2, 16, 16), (1, 4, 8, 8), (1, 8, 4, 4), (1, 8, 2, 2)]


def test_learned_interpolate_to_pyramidal_does_not_probe_mps_in_forward():
    features = [torch.randn(1, 8, 4, 4).transpose(-1, -2) for _ in range(4)]
    with patch.object(torch.mps, "is_available", return_value=False) as is_available:
        neck = LearnedInterpolateToPyramidal([8] * 4).eval()
        is_available.side_effect = AssertionError("MPS availability queried during forward")
        outputs = neck(features)

    assert outputs[2] is features[2]  # The identity FPN stage preserves the input layout.


def test_learned_interpolate_to_pyramidal_mps_makes_features_contiguous():
    features = [torch.randn(1, 8, 4, 4).transpose(-1, -2) for _ in range(4)]
    assert all(not feature.is_contiguous() for feature in features)
    contiguous_inputs = []

    def record_input_layout(_module, inputs):
        contiguous_inputs.append(inputs[0].is_contiguous())

    with patch.object(torch.mps, "is_available", return_value=True) as is_available:
        with pytest.warns(UserWarning, match=r"MPS backend: enforcing \.contiguous\(\)"):
            neck = LearnedInterpolateToPyramidal([8] * 4).eval()
        for layer in (neck.fpn1, neck.fpn2, neck.fpn3, neck.fpn4):
            layer.register_forward_pre_hook(record_input_layout)
        neck(features)

    is_available.assert_called_once_with()
    assert contiguous_inputs == [True] * 4
