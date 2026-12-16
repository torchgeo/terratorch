"""Tests for the TerraMind tokenizer registry functions."""

from unittest.mock import patch

import pytest

from terratorch.models.backbones.terramind.tokenizer import tokenizer_register

V1_DIVAE_TOKENIZERS = [
    "terramind_v1_tokenizer_s2l2a",
    "terramind_v1_tokenizer_s1rtc",
    "terramind_v1_tokenizer_s1grd",
    "terramind_v1_tokenizer_dem",
    "terramind_v1_tokenizer_ndvi",
]
V01_DIVAE_TOKENIZERS = [
    "terramind_v01_tokenizer_s2l2a",
    "terramind_v01_tokenizer_s1grd",
    "terramind_v01_tokenizer_dem",
]
DIVAE_TOKENIZERS = V1_DIVAE_TOKENIZERS + V01_DIVAE_TOKENIZERS


@pytest.mark.parametrize("name", V1_DIVAE_TOKENIZERS)
def test_v1_divae_tokenizer_decodes_unclipped_by_default(name):
    with patch.object(tokenizer_register, "build_vqvae") as build_vqvae:
        getattr(tokenizer_register, name)()
    assert build_vqvae.call_args.kwargs["clip_sample"] is False
    assert build_vqvae.call_args.kwargs["thresholding"] is False


@pytest.mark.parametrize("name", V01_DIVAE_TOKENIZERS)
def test_v01_divae_tokenizer_clip_sample_default(name):
    with patch.object(tokenizer_register, "build_vqvae") as build_vqvae:
        getattr(tokenizer_register, name)()
    assert build_vqvae.call_args.kwargs["clip_sample"] is True


@pytest.mark.parametrize("name", V1_DIVAE_TOKENIZERS)
def test_v1_divae_tokenizer_clipping_can_be_enabled(name):
    with patch.object(tokenizer_register, "build_vqvae") as build_vqvae:
        getattr(tokenizer_register, name)(clip_sample=True, thresholding=True)
    assert build_vqvae.call_args.kwargs["clip_sample"] is True
    assert build_vqvae.call_args.kwargs["thresholding"] is True


@pytest.mark.parametrize("name", DIVAE_TOKENIZERS)
def test_divae_tokenizer_clip_sample_override(name):
    with patch.object(tokenizer_register, "build_vqvae") as build_vqvae:
        getattr(tokenizer_register, name)(clip_sample=False, thresholding=False)
    assert build_vqvae.call_args.kwargs["clip_sample"] is False
    assert build_vqvae.call_args.kwargs["thresholding"] is False
