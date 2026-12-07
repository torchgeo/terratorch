import importlib.util
import os

from vllm.model_executor.models.registry import ModelRegistry
from vllm.logger import init_logger

def _skip_token_validation_for_terratorch_renderer(logger):
    """Terratorch models consume raw multimodal data and are sent a dummy token id.

    Some vLLM versions (e.g. 0.33.0) validate prompt token ids against
    `model_config.get_vocab_size()` even when no tokenizer is initialized. Terratorch
    models have no vocabulary (vocab size is 0), so the dummy token is rejected with
    "Token id 1 is out of vocabulary". Token ids are meaningless for these models,
    so the validation is disabled on the Terratorch renderer.
    """
    try:
        from vllm.renderers.terratorch import TerratorchRenderer
    except ImportError:
        # Older vLLM versions have no dedicated Terratorch renderer
        return

    TerratorchRenderer.validate_token_ids = lambda self, token_ids, *, parameter=None: None
    logger.info("Disabled token id validation for the Terratorch renderer")

def _ensure_nonzero_vocab_size(logger):
    """Report a vocab size of at least 2 for Terratorch models.

    Terratorch models have no vocabulary, so vLLM derives a vocab size of 0 from
    their config. Model Runner V2 (the only runner in vLLM >= 0.34) uses the vocab
    size as a divisor/modulus during KV cache setup and warmup, which fails with
    "ZeroDivisionError: integer division or modulo by zero". However, vLLM's own
    Terratorch renderer and multimodal processor attach a hard-coded dummy token
    id of 1 to every request (parse_dec_only_prompt([1])), and warmup fills
    input ids with random_(0, vocab_size). A floor of 1 therefore passes warmup
    (id 0 is in range) but makes every real request carry an out-of-range token
    id, which triggers a CUDA device-side assert inside the engine on the first
    request. A floor of 2 keeps the dummy id in range everywhere the vocab size
    is used as a bound.
    """
    try:
        from vllm.transformers_utils.model_arch_config_convertor import (
            TerratorchModelArchConfigConvertor,
        )
    except ImportError:
        return

    original = TerratorchModelArchConfigConvertor.get_vocab_size
    if getattr(original, "_terratorch_patched", False):
        return

    def get_vocab_size(self) -> int:
        return max(2, original(self))

    get_vocab_size._terratorch_patched = True
    TerratorchModelArchConfigConvertor.get_vocab_size = get_vocab_size
    logger.info("Terratorch: reporting a minimum vocab size of 2 for Terratorch models")


def register_terratorch_fix():
    logger = init_logger(__name__)

    # vLLM >= 0.31.0 defaults to Model Runner V2, whose pooling runner rejects
    # the "plugin" task that Terratorch models select, so every engine fails at
    # startup. vLLM has no per-model hook for choosing the runner, so default to
    # V1 here; this runs before the config is built. An explicit user setting
    # always wins. Newer vLLM versions have removed Model Runner V1 (and reject
    # VLLM_USE_V2_MODEL_RUNNER=0), so the default is only applied when V1 exists.
    has_v1_runner = importlib.util.find_spec("vllm.v1.worker.gpu_model_runner") is not None
    if has_v1_runner and "VLLM_USE_V2_MODEL_RUNNER" not in os.environ:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        logger.info(
            "Terratorch: defaulting VLLM_USE_V2_MODEL_RUNNER=0 because Model Runner V2 "
            "does not support the 'plugin' pooling task; set it explicitly to override"
        )

    try:
        ModelRegistry.register_model(
            "Terratorch",
            "terratorch.vllm.plugins.general.terratorch:TerratorchFix",
        )
        logger.info(
            "Successfully registered TerratorchFix model with vLLM, "
            "this is only required to support vLLM >0.21.0 <=0.24.0 due to a known bug"
        )
    except Exception as e:
        logger.error(f"Failed to register TerratorchFix model: {e}")
        raise

    _skip_token_validation_for_terratorch_renderer(logger)
    _ensure_nonzero_vocab_size(logger)
