# Copyright contributors to the Terratorch project
import gc
import os
import warnings

import numpy as np
import pandas as pd
import pytest
import timm
import torch
import xarray as xr
from huggingface_hub import hf_hub_download

from terratorch.models.backbones import scalemae, torchgeo_vit
from terratorch.registry import BACKBONE_REGISTRY, DECODER_REGISTRY

NUM_CHANNELS = 6
NUM_FRAMES = 4

IN_GITHUB_ACTIONS = os.getenv("GITHUB_ACTIONS", "false") == "true"


def try_import_surya():
    try:
        import terratorch_surya

        success = 1
    except ImportError:
        success = 0
    return success


@pytest.fixture
def input_224():
    return torch.ones((1, NUM_CHANNELS, 224, 224))


@pytest.fixture
def input_512():
    return torch.ones((1, NUM_CHANNELS, 512, 512))


@pytest.fixture
def input_224_multitemporal():
    return torch.ones((1, NUM_CHANNELS, NUM_FRAMES, 224, 224))


@pytest.fixture
def input_non_divisible():
    return torch.ones((1, NUM_CHANNELS, NUM_FRAMES, 220, 230))


@pytest.fixture
def input_386():
    return torch.ones((1, NUM_CHANNELS, 386, 386))


def torchgeo_vit_backbones():
    return [i for i in dir(torchgeo_vit) if "_vit_small" in i]


@pytest.mark.parametrize("model_name", ["prithvi_swin_B"])
@pytest.mark.parametrize("test_input", ["input_224", "input_512"])
def test_can_create_backbones_from_timm(model_name, test_input, request):
    backbone = timm.create_model(model_name, pretrained=False)
    input_tensor = request.getfixturevalue(test_input)
    backbone(input_tensor)
    gc.collect()


@pytest.mark.parametrize("model_name", ["prithvi_swin_B"])
@pytest.mark.parametrize("test_input", ["input_224", "input_512"])
def test_can_create_backbones_from_timm_features_only(model_name, test_input, request):
    backbone = timm.create_model(model_name, pretrained=False, features_only=True)
    input_tensor = request.getfixturevalue(test_input)
    backbone(input_tensor)
    gc.collect()


@pytest.mark.parametrize("model_name", ["prithvi_swin_B"])
@pytest.mark.parametrize("prefix", ["", "timm_"])
def test_can_create_timm_backbones_from_registry(model_name, input_224, prefix):
    backbone = BACKBONE_REGISTRY.build(prefix + model_name, pretrained=False)
    backbone(input_224)
    gc.collect()


@pytest.mark.parametrize("model_name", ["prithvi_eo_v2_600_tl"])
def test_can_create_backbones_from_registry(model_name, input_224):
    backbone = BACKBONE_REGISTRY.build(model_name, pretrained=False)
    backbone(input_224)
    gc.collect()


@pytest.mark.parametrize("model_name", torchgeo_vit_backbones())
def test_can_create_backbones_from_registry_torchgeo_vit(model_name, input_224):
    backbone = BACKBONE_REGISTRY.build(model_name, model_bands=[0, 1, 2, 3, 4, 5], pretrained=False)
    backbone(input_224)
    gc.collect()


@pytest.mark.parametrize("model_name", ["prithvi_eo_v2_100_tl"])
def test_vit_models_accept_multitemporal(model_name, input_224_multitemporal):
    backbone = BACKBONE_REGISTRY.build(model_name, pretrained=False, num_frames=NUM_FRAMES)
    backbone(input_224_multitemporal)
    gc.collect()


@pytest.mark.parametrize("model_name", ["prithvi_eo_v1_100"])
@pytest.mark.parametrize("patch_size", [8, 16])
@pytest.mark.parametrize("patch_size_time", [1, 2, 4])
def test_vit_models_different_patch_tubelet_sizes(model_name, patch_size, patch_size_time, input_224_multitemporal):
    backbone = BACKBONE_REGISTRY.build(
        model_name,
        pretrained=False,
        num_frames=NUM_FRAMES,
        patch_size=[patch_size_time, patch_size, patch_size],
    )
    embedding = backbone(input_224_multitemporal)
    processed_embedding = backbone.prepare_features_for_image_model(embedding)

    expected_h_w = 224 // patch_size
    expected_t = NUM_FRAMES // patch_size_time

    for e in processed_embedding:
        assert e.shape[-2] == expected_h_w, f"Height {e.shape[-2]} did not match expected height {expected_h_w}"

        assert e.shape[-1] == expected_h_w, f"Width {e.shape[-1]} did not match expected width {expected_h_w}"

        assert e.shape[1] == expected_t * backbone.embed_dim, (
            f"Expected embedding dimension to be of size effective time {expected_t} x embedding dimension\
        {backbone.embed_dim} = {expected_t * backbone.embed_dim} but was {e.shape[1]}"
        )

    gc.collect()


@pytest.mark.parametrize("model_name", ["prithvi_eo_v2_100_tl"])
def test_out_indices(model_name, input_224):
    out_indices = (2, 4, 8, 10)
    backbone = BACKBONE_REGISTRY.build(model_name, pretrained=False, out_indices=out_indices)
    assert backbone.out_indices == out_indices

    output = backbone(input_224)
    full_output = backbone.forward_features(input_224)

    for filtered_index, full_index in enumerate(out_indices):
        assert torch.allclose(full_output[full_index], output[filtered_index])
    gc.collect()


@pytest.mark.parametrize("model_name", ["vit_base_patch16"])
def test_scale_mae(model_name):
    # out_indices = [2, 4, 8, 10]
    out_indices = (2, 4, 8, 10)
    # default should have 3 channels
    backbone = scalemae.create_model(model_name, out_indices=out_indices)
    input_tensor = torch.ones((1, 3, 224, 224))
    output = backbone(input_tensor)

    assert len(output) == len(out_indices)
    gc.collect()


@pytest.mark.parametrize("model_name", ["vit_base_patch16"])
@pytest.mark.parametrize("bands", [2, 4, 6])
def test_scale_mae_new_channels(model_name, bands):
    backbone = scalemae.create_model(model_name, bands=list(range(bands)))
    input_tensor = torch.ones((1, bands, 224, 224))
    backbone(input_tensor)
    gc.collect()


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Skip this test in GitHub Actions as deformable attn is not supported.")
@pytest.mark.parametrize("backbone", ["prithvi_eo_v2_300_tl"])
def test_prithvi_vit_adapter(backbone, input_224):
    try:
        from terratorch.models.backbones.detr_ops.modules.ms_deform_attn import MSDeformAttn
    except ImportError:
        pytest.skip("Cannot test vit_adapter due to missing deformable attn module.")

    backbone = BACKBONE_REGISTRY.build(backbone, pretrained=False, vit_adapter=True)
    backbone = backbone.to("cuda")
    input_224 = input_224.to("cuda")
    output = backbone(input_224)

    assert len(output) == 4
    embed_dim = backbone.embed_dim
    assert output[0].shape == (1, embed_dim, 56, 56)
    assert output[1].shape == (1, embed_dim, 28, 28)
    assert output[2].shape == (1, embed_dim, 14, 14)
    assert output[3].shape == (1, embed_dim, 7, 7)


@pytest.mark.parametrize("model_name", ["terramind_v1_base"])
def test_terramind(model_name):
    # default should have 3 channels
    backbone = BACKBONE_REGISTRY.build(model_name, modalities=["S2L2A", "LULC", "coords", {"new": 1}])
    output = backbone(
        {"S2L2A": torch.ones((1, 12, 224, 224))},
        LULC=torch.ones((1, 1, 224, 224)),  # Test with kwargs inputs
        coords=torch.ones((1, 2)),
        new=torch.ones((1, 1, 224, 224)),
        unknown="Test",
    )
    gc.collect()


@pytest.mark.parametrize("model_name", ["terramind_v1_base_tim"])
def test_terramind_tim(model_name):
    # default should have 3 channels
    backbone = BACKBONE_REGISTRY.build(model_name, modalities=["S2L2A", "LULC"], tim_modalities=["coords", "DEM"])
    output = backbone({"S2L2A": torch.ones((1, 12, 224, 224))}, LULC=torch.ones((1, 1, 224, 224)))

    gc.collect()


@pytest.mark.skipif(try_import_surya() == 0, reason="The package`terratorch_surya` isn't installed.")
@pytest.mark.parametrize(
    "model_name",
    [
        "heliofm_backbone_surya",
        "heliofm_backbone_surya_ar_segmentation",
        "heliofm_backbone_surya_euv_spectra_prediction",
        "heliofm_backbone_surya_solar_flare_forecasting",
        "heliofm_backbone_surya_solar_wind_forecasting",
    ],
)
def test_heliofm(model_name):
    B = 8
    C = 6
    T = 3
    H = 256
    W = 256

    backbone = BACKBONE_REGISTRY.build(
        model_name,
        img_size=256,
        in_chans=C,
        embed_dim=64,
        num_heads=8,
        time_embedding={"type": "linear", "n_queries": None, "time_dim": 3},
        depth=2,
        n_spectral_blocks=0,
        dp_rank=2,
    )

    data = {"ts": torch.rand(B, C, T, H, W), "time_delta_input": torch.rand(B, T)}

    with torch.no_grad():
        x_hat = backbone(data)

    if model_name == "heliofm_backbone_surya":
        assert x_hat.shape == (B, C, H, W)
    else:
        assert x_hat.shape == (B, 1, H, W)


@pytest.mark.parametrize(
    ("model_name", "embed_dim", "default_indices"),
    [("terrafm_base", 768, (3, 5, 7, 11)), ("terrafm_large", 1024, (5, 11, 17, 23))],
)
def test_terrafm_default_returns_feature_maps(model_name, embed_dim, default_indices):
    backbone = BACKBONE_REGISTRY.build(model_name, pretrained=False)
    assert backbone.out_indices == default_indices
    assert backbone.out_channels == [embed_dim] * len(default_indices)

    with torch.no_grad():
        features = backbone(torch.rand(2, 12, 224, 224))

    assert len(features) == len(default_indices)
    for feature in features:
        assert feature.shape == (2, embed_dim, 14, 14)
    gc.collect()


@pytest.mark.parametrize("out_indices", [(0,), (2, 4, 6)])
def test_terrafm_out_indices(out_indices):
    backbone = BACKBONE_REGISTRY.build("terrafm_base", pretrained=False, out_indices=out_indices)
    assert backbone.out_indices == out_indices

    with torch.no_grad():
        features = backbone(torch.rand(1, 12, 224, 224))

    assert [tuple(f.shape) for f in features] == [(1, 768, 14, 14)] * len(out_indices)


@pytest.mark.parametrize(("height", "width"), [(96, 224), (224, 96), (64, 64)])
def test_terrafm_non_square_and_resized_inputs(height, width):
    backbone = BACKBONE_REGISTRY.build("terrafm_base", pretrained=False, out_indices=(11,))

    with torch.no_grad():
        (feature,) = backbone(torch.rand(1, 12, height, width))

    assert feature.shape == (1, 768, height // 16, width // 16)


def test_terrafm_sentinel1_input():
    backbone = BACKBONE_REGISTRY.build("terrafm_base", pretrained=False, out_indices=(11,))

    with torch.no_grad():
        (feature,) = backbone(torch.rand(1, 2, 224, 224))

    assert feature.shape == (1, 768, 14, 14)


def test_terrafm_l1c_and_l2a_stems_differ():
    backbone = BACKBONE_REGISTRY.build("terrafm_base", pretrained=False, is_l2a=False, out_indices=(11,))
    assert backbone.default_is_l2a is False
    torch.nn.init.normal_(backbone.model.patch_embed.conv2d_s2_l2a.weight)
    x = torch.rand(1, 12, 224, 224)

    with torch.no_grad():
        (l1c,) = backbone(x)
        (l1c_explicit,) = backbone(x, is_l2a=False)
        (l2a,) = backbone(x, is_l2a=True)

    assert torch.equal(l1c, l1c_explicit)
    assert not torch.allclose(l1c, l2a)


def test_terrafm_checkpoint_roundtrip(tmp_path):
    source = BACKBONE_REGISTRY.build("terrafm_base", pretrained=False, out_indices=(11,)).eval()
    ckpt_path = tmp_path / "terrafm_base.pth"
    torch.save(source.model.state_dict(), ckpt_path)

    loaded = BACKBONE_REGISTRY.build("terrafm_base", pretrained=True, ckpt_path=str(ckpt_path), out_indices=(11,))
    loaded.eval()
    x = torch.rand(1, 12, 224, 224)

    with torch.no_grad():
        assert torch.equal(source(x)[0], loaded(x)[0])


def test_terrafm_pretrained_requires_ckpt_path():
    with pytest.raises(ValueError, match="ckpt_path"):
        BACKBONE_REGISTRY.build("terrafm_base", pretrained=True)
