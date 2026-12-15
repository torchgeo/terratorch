# Copyright contributors to the Terratorch project

import importlib
import os
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

pytest.importorskip("vllm")

from vllm.multimodal.inputs import MultiModalBatchedField, MultiModalKwargsItem
from vllm.v1.core.sched.output import NewRequestData

from terratorch.vllm.model_state import TerratorchModelState
from terratorch.vllm.plugins.general import (
    _ensure_nonzero_vocab_size,
    register_terratorch_fix,
)
from terratorch.vllm.plugins.general.terratorch import (
    _allow_plugin_pooling_task,
    _skip_flashinfer_autotune,
)


@pytest.fixture
def mock_vllm_config():
    config = MagicMock()
    config.model_config.enable_prompt_embeds = False
    config.model_config.dtype = torch.float32
    config.model_config.get_inputs_embeds_size.return_value = 768
    config.scheduler_config.max_num_seqs = 32
    config.scheduler_config.max_num_batched_tokens = 2048
    config.model_config.max_model_len = 2048
    config.model_config.uses_mrope = False
    config.model_config.uses_extended_rope = False
    config.model_config.uses_dynamic_rope = False
    config.model_config.rope_scaling = None
    config.model_config.rope_theta = None
    config.model_config.get_rope_theta.return_value = None
    config.model_config.get_rope_scaling.return_value = None
    config.model_config.get_max_model_len.return_value = 2048
    config.model_config.is_deepseek_v3_r1.return_value = False
    config.model_config.is_deepseek_v2 = False
    config.model_config.is_deepseek_v3 = False
    config.model_config.is_hybrid = False
    config.model_config.is_encoder_decoder = False
    config.model_config.get_mrope_section.return_value = None
    config.model_config.get_multimodal_config.return_value = None
    config.model_config.hf_config.to_dict.return_value = {
        "pretrained_cfg": {
            "input": {
                "data": {
                    "pixel_values": {
                        "type": "torch.Tensor",
                        "shape": [6, 1, 224, 224],
                    }
                }
            }
        }
    }
    return config


def test_terratorch_model_state_add_and_prepare_inputs(mock_vllm_config):
    """Test that TerratorchModelState captures multimodal tensors on add_request

    and combines them into batched inputs during prepare_inputs.
    """
    state = TerratorchModelState(
        vllm_config=mock_vllm_config,
        model=nn.Identity(),
        encoder_cache=None,
        device=torch.device("cpu"),
    )

    # Build a MultiModalKwargsItem matching vLLM's internal representation
    field = MultiModalBatchedField()
    elem = field.build_elems("pixel_values", "pixel_values", [torch.ones(6, 1, 224, 224)])[0]
    kwargs_item = MultiModalKwargsItem({"pixel_values": elem})

    feat = MagicMock()
    feat.modality = "pixel_values"
    feat.data = kwargs_item
    req = MagicMock(spec=NewRequestData)
    req.req_id = "req-1"
    req.mm_features = [feat]

    state.add_request(0, req)
    assert "req-1" in state._req_mm_kwargs

    batch = MagicMock()
    batch.req_ids = ["req-1"]
    batch.num_reqs = 1
    batch.num_tokens = 0

    inputs = state.prepare_inputs(batch, req_states=None)
    assert "pixel_values" in inputs
    assert inputs["pixel_values"].shape == (1, 6, 1, 224, 224)

    # Clean up request
    state.remove_request("req-1")
    assert "req-1" not in state._req_mm_kwargs


def test_terratorch_model_state_dummy_inputs_fallback(mock_vllm_config):
    """Test that prepare_inputs falls back to dummy tensors when no mm data exists

    (e.g., during warmup or zero-length placeholder processing).
    """
    state = TerratorchModelState(
        vllm_config=mock_vllm_config,
        model=nn.Identity(),
        encoder_cache=None,
        device=torch.device("cpu"),
    )

    batch_empty = MagicMock()
    batch_empty.req_ids = ["req-empty"]
    batch_empty.num_reqs = 1
    batch_empty.num_tokens = 0

    inputs = state.prepare_inputs(batch_empty, req_states=None)
    assert "pixel_values" in inputs
    assert inputs["pixel_values"].shape == (1, 6, 1, 224, 224)


def test_ensure_nonzero_vocab_size():
    """Test that _ensure_nonzero_vocab_size patches get_vocab_size to return >= 2."""
    logger = MagicMock()

    try:
        convertor_mod = importlib.import_module("vllm.transformers_utils.model_arch_config_convertor")
        convertor_cls = convertor_mod.TerratorchModelArchConfigConvertor
    except (ImportError, AttributeError):
        pytest.skip("TerratorchModelArchConfigConvertor not available in this vLLM version")

    _ensure_nonzero_vocab_size(logger)

    # When no text config exists or vocab_size is 0, patched get_vocab_size
    # returns 2: vLLM's Terratorch renderer/processor attach a hard-coded dummy
    # token id of 1 to every request, so the floor must keep that id in range.
    convertor_zero = MagicMock()
    convertor_zero.hf_text_config = None
    vocab_size = convertor_cls.get_vocab_size(convertor_zero)
    assert vocab_size == 2

    # When a positive vocab size is defined, it is preserved
    convertor_pos = MagicMock()
    convertor_pos.hf_text_config.vocab_size = 32000
    vocab_size_pos = convertor_cls.get_vocab_size(convertor_pos)
    assert vocab_size_pos == 32000

    # Calling it again should be idempotent
    _ensure_nonzero_vocab_size(logger)
    assert convertor_cls.get_vocab_size(convertor_zero) == 2


def test_allow_plugin_pooling_task():
    """Test that _allow_plugin_pooling_task adds 'plugin' to _SUPPORTED_TASKS."""
    _allow_plugin_pooling_task()

    for mod_name in (
        "vllm.v1.worker.gpu.pool.pooling_runner",
        "vllm.v1.worker.cpu.pooling_runner",
    ):
        try:
            mod = importlib.import_module(mod_name)
            supported = getattr(mod, "_SUPPORTED_TASKS", None)
            if supported is not None:
                assert "plugin" in supported
        except ImportError:
            # Not all versions of vLLM have bot h a cpu and GPU pooling runner.
            # We don't perform this check unless there is the required pooling runner.
            pass


def test_skip_flashinfer_autotune():
    """Test that _skip_flashinfer_autotune turns flashinfer_autotune into a no-op."""
    try:
        kernel_warmup = importlib.import_module(
            "vllm.model_executor.warmup.kernel_warmup"
        )
    except ImportError:
        pytest.skip("kernel_warmup not available in this vLLM version")

    _skip_flashinfer_autotune()

    # The patched function must accept a runner and do nothing with it.
    assert kernel_warmup.flashinfer_autotune(MagicMock()) is None

    # Calling it again should be idempotent
    _skip_flashinfer_autotune()
    assert kernel_warmup.flashinfer_autotune(MagicMock()) is None


def test_register_terratorch_fix_v2_runner_default():
    """Test register_terratorch_fix sets VLLM_USE_V2_MODEL_RUNNER=0 only when V1 runner exists."""
    with patch.dict(os.environ, {}, clear=True):
        # Case 1: V1 runner exists -> defaults to "0"
        with patch("importlib.util.find_spec", return_value=MagicMock()):
            register_terratorch_fix()
            assert os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "0"

    with patch.dict(os.environ, {}, clear=True):
        # Case 2: V1 runner removed (vLLM >= 0.34) -> does not set "0"
        with patch("importlib.util.find_spec", return_value=None):
            register_terratorch_fix()
            assert "VLLM_USE_V2_MODEL_RUNNER" not in os.environ

    with patch.dict(os.environ, {"VLLM_USE_V2_MODEL_RUNNER": "1"}):
        # Case 3: Explicit user override is preserved
        with patch("importlib.util.find_spec", return_value=MagicMock()):
            register_terratorch_fix()
            assert os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "1"


def test_generate_datamodule_rejects_untrusted_class_path():
    """Class paths from a model config must not be imported unless allowlisted."""
    from terratorch.vllm.plugins import generate_datamodule

    with pytest.raises(PermissionError):
        generate_datamodule({"class_path": "os.system", "init_args": {}})

    with pytest.raises(PermissionError):
        generate_datamodule(
            {
                "class_path": "terratorch.datamodules.GenericNonGeoSegmentationDataModule",
                "init_args": {"train_transform": [{"class_path": "os.system"}]},
            }
        )


def test_get_class_from_path_allowlist_and_trust_remote_code():
    from terratorch.vllm.plugins import get_class_from_path

    # Allowlisted prefix resolves
    from terratorch.datamodules import GenericNonGeoSegmentationDataModule

    assert (
        get_class_from_path("terratorch.datamodules.GenericNonGeoSegmentationDataModule")
        is GenericNonGeoSegmentationDataModule
    )

    # Non-allowlisted prefixes are refused unless trust_remote_code is set
    with pytest.raises(PermissionError):
        get_class_from_path("json.JSONDecoder")
    assert get_class_from_path("json.JSONDecoder", trust_remote_code=True).__name__ == "JSONDecoder"
