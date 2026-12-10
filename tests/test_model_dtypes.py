"""Offline inference checks for models that construct floating-point intermediates."""

from functools import partial

import pytest
import torch

from terratorch.models.backbones.clay_v1.embedder import clay_v1_base
from terratorch.models.backbones.clay_v1.utils import posemb_sincos_1d as clay_v1_sincos_1d
from terratorch.models.backbones.clay_v15.model import Decoder, Encoder
from terratorch.models.backbones.clay_v15.utils import posemb_sincos_1d as clay_v15_sincos_1d
from terratorch.models.backbones.scalemae import VisionTransformer
from terratorch.models.backbones.terramind.model.terramind_register import terramind_v1_tiny_generate
from terratorch.models.backbones.terramind.tokenizer.models import vit_models
from terratorch.models.backbones.terramind.tokenizer.models.unet import unet
from terratorch.models.backbones.terramind.tokenizer.quantizers.quantize_finite_scalar import FiniteScalarQuantizer
from terratorch.models.backbones.terramind.tokenizer.tokenizer_register import terramind_v1_tokenizer_dem

INFERENCE_DTYPES = [
    pytest.param((torch.float32, torch.float32, None), id="fp32"),
    pytest.param((torch.float16, torch.float16, None), id="fp16-default-dtype"),
    pytest.param((torch.bfloat16, torch.bfloat16, None), id="bf16-default-dtype"),
    pytest.param((torch.float16, torch.float32, None), id="fp16-cast-only"),
    pytest.param((torch.bfloat16, torch.float32, None), id="bf16-cast-only"),
]
with_bf16_autocast = pytest.mark.parametrize(
    "execution_dtypes",
    [*INFERENCE_DTYPES, pytest.param((torch.float32, torch.float32, torch.bfloat16), id="bf16-autocast")],
    indirect=True,
)


@pytest.fixture(params=INFERENCE_DTYPES)
def execution_dtypes(request):
    dtype, default_dtype, autocast_dtype = request.param
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default_dtype)
        with torch.inference_mode(), torch.autocast("cpu", dtype=autocast_dtype, enabled=autocast_dtype is not None):
            yield dtype, autocast_dtype
    finally:
        torch.set_default_dtype(previous)


@pytest.fixture
def inference_dtype(execution_dtypes):
    return execution_dtypes[0]


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def small_tokenizer(monkeypatch):
    # Keep the actual tokenizer, encoder, diffusion decoder and scheduler paths.
    monkeypatch.setattr(vit_models, "vit_b_enc", partial(vit_models.ViTEncoder, dim_tokens=32, depth=1, num_heads=2))
    monkeypatch.setattr(
        unet,
        "unet_patched",
        partial(
            unet.PatchedUNetCondCat,
            patch_size=4,
            model_channels=32,
            num_res_blocks=1,
            attention_resolutions=[2],
            channel_mult=(1, 2),
        ),
    )


def eval_model(model, dtype):
    model.eval()
    if dtype != torch.get_default_dtype():
        model.to(dtype=dtype)
    return model


def assert_output(tensor, dtype, shape):
    assert tensor.dtype == dtype
    assert tensor.shape == shape
    assert torch.isfinite(tensor).all()


def test_clay_v1_dtype(inference_dtype):
    dtype = inference_dtype
    model = clay_v1_base(pretrained=False, features_only=True, img_size=16, bands=["red"], out_indices=(11,))
    model = eval_model(model, dtype)

    (features,) = model(torch.rand(1, 1, 16, 16, dtype=dtype))

    assert_output(features, dtype, (1, 5, 768))


@with_bf16_autocast
def test_clay_v15_dtype(execution_dtypes):
    dtype, autocast_dtype = execution_dtypes
    kwargs = {"mask_ratio": 0.5, "patch_size": 4, "depth": 1, "heads": 2, "dim_head": 16, "mlp_ratio": 2}
    encoder = eval_model(Encoder(dim=64, shuffle=False, **kwargs), dtype)
    decoder = eval_model(Decoder(encoder_dim=64, dim=32, **kwargs), dtype)
    datacube = {
        "pixels": torch.rand(1, 1, 8, 8, dtype=dtype),
        "time": torch.rand(1, 4),
        "latlon": torch.rand(1, 4),
        "gsd": torch.tensor(10.0),
        "waves": torch.tensor([0.665]),
    }

    encoded, unmasked, masked, mask = encoder(datacube)
    decoded, _ = decoder(
        encoded, unmasked, masked, mask, datacube["time"], datacube["latlon"], datacube["gsd"], datacube["waves"]
    )

    assert_output(encoded, dtype, (1, 3, 64))
    assert_output(decoded, autocast_dtype or dtype, (1, 4, 16))


@pytest.mark.parametrize("posemb", [clay_v1_sincos_1d, clay_v15_sincos_1d], ids=["clay-v1", "clay-v1.5"])
def test_clay_wavelength_embedding_dtype(inference_dtype, posemb):
    wavelengths = torch.tensor([0.665, 0.842], dtype=inference_dtype)
    expected = posemb(wavelengths.float(), 32, temperature=100_000, dtype=torch.float32)

    embedding = posemb(wavelengths, 32, temperature=100_000)
    explicit_fp32 = posemb(wavelengths, 32, temperature=100_000, dtype=torch.float32)

    torch.testing.assert_close(embedding, expected.to(inference_dtype), rtol=0, atol=0)
    torch.testing.assert_close(explicit_fp32, expected, rtol=0, atol=0)


@with_bf16_autocast
@pytest.mark.parametrize("input_res", [None, 10.0], ids=["default-resolution", "supplied-resolution"])
def test_scalemae_dtype(execution_dtypes, input_res):
    dtype, _ = execution_dtypes
    model = eval_model(VisionTransformer(img_size=16, patch_size=8, embed_dim=32, depth=1, num_heads=2), dtype)
    resolution = None if input_res is None else torch.tensor([input_res], dtype=dtype)

    (features,) = model(torch.rand(1, 3, 16, 16, dtype=dtype), input_res=resolution)

    assert_output(features, dtype, (1, 5, 32))


@with_bf16_autocast
@pytest.mark.usefixtures("small_tokenizer")
@pytest.mark.parametrize("scheduler", ["ddim", "ddpm"])
def test_terramind_tokenizer_dtype(execution_dtypes, scheduler):
    dtype, autocast_dtype = execution_dtypes
    model = eval_model(terramind_v1_tokenizer_dem(pretrained=False, scheduler=scheduler), dtype)
    image = torch.rand(1, 1, 32, 32, dtype=dtype)

    quant, _, tokens = model.encode(image)
    decoded = model.decode_quant(quant, image_size=32, timesteps=2)

    quant_dtype = autocast_dtype or dtype
    assert_output(quant, quant_dtype, (1, 5, 2, 2))
    assert tokens.shape == (1, 2, 2)
    assert torch.all((0 <= tokens) & (tokens < model.quantize.codebook_size))
    embedding = model.tokens_to_embedding(tokens)
    assert embedding.dtype == dtype
    torch.testing.assert_close(embedding.to(quant_dtype), quant, rtol=0, atol=0)
    assert_output(decoded, dtype, image.shape)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_fsq_max_codebook_index(dtype):
    quantizer = FiniteScalarQuantizer("8-8-8-6-5").to(dtype=dtype)
    # Each latent rounds to the highest level of its scalar codebook.
    latent = torch.full((1, 1, 5), 10.0, dtype=dtype)

    code, index = quantizer.latent_to_code_and_indice(latent)

    assert index.item() == 15359
    embedding = quantizer.indices_to_embedding(index.reshape(1, 1, 1))
    torch.testing.assert_close(embedding, code.reshape(1, 5, 1, 1), rtol=0, atol=0)


@pytest.mark.usefixtures("small_tokenizer")
def test_terramind_generation_dtype(inference_dtype):
    dtype = inference_dtype
    model = terramind_v1_tiny_generate(
        pretrained=False, img_size=32, modalities=["S2L2A"], output_modalities=["DEM"], timesteps=2, standardize=True
    )
    model = eval_model(model, dtype)

    output = model({"S2L2A": torch.rand(1, 12, 32, 32, dtype=dtype)})

    assert_output(output["DEM"], dtype, (1, 1, 32, 32))


@pytest.mark.usefixtures("small_tokenizer")
@pytest.mark.parametrize(
    ("modality", "channels", "pixel", "dtype"),
    [("S2L2A", 12, 1500, torch.int16), ("S2RGB", 3, 150, torch.uint8)],
    ids=["s2l2a-int16", "s2rgb-uint8"],
)
@torch.inference_mode()
def test_terramind_generation_standardizes_integer_inputs(modality, channels, pixel, dtype):
    model = terramind_v1_tiny_generate(
        pretrained=False, img_size=32, modalities=[modality], output_modalities=["DEM"], timesteps=2, standardize=True
    ).eval()
    raw = torch.full((1, channels, 32, 32), pixel, dtype=dtype)
    name = model.mod_name_mapping[modality]
    expected = (raw.float() - model.pretraining_mean[name]) / model.pretraining_std[name]

    def check_standardized_input(_module, args):
        torch.testing.assert_close(args[0]["tensor"], expected, rtol=0, atol=0)

    with model.encoder_embeddings[name].register_forward_pre_hook(check_standardized_input):
        output = model({modality: raw})

    assert_output(output["DEM"], torch.float32, (1, 1, 32, 32))
