import importlib

from vllm.model_executor.models.terratorch import Terratorch

# Modules holding a hard-coded `_SUPPORTED_TASKS` allow-list used by the pooling
# runner of Model Runner V2 (the only runner in vLLM >= 0.34).
_POOLING_RUNNER_MODULES = (
    "vllm.v1.worker.gpu.pool.pooling_runner",
    "vllm.v1.worker.cpu.pooling_runner",
)


def _allow_plugin_pooling_task() -> None:
    """Make the Model Runner V2 pooling runner accept the "plugin" task.

    Terratorch models expose an `IdentityPooler`, which only supports the
    "plugin" task. The V2 pooling runner restricts the tasks to a fixed set
    that does not include it, so the engine fails at startup with
    "vLLM supports pooling tasks [...], but this model selects 'plugin'".
    The runner reads the module-level set at call time, so extending it here
    (before the runner is created) is enough.
    """
    for module_name in _POOLING_RUNNER_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        supported = getattr(module, "_SUPPORTED_TASKS", None)
        if supported is not None and "plugin" not in supported:
            module._SUPPORTED_TASKS = frozenset({*supported, "plugin"})


# This class is needed for supporting vLLM >0.21.0 and <=0.24.0
# where models that do not define a language model fail loading,
# and for vLLM >= 0.34.0 (Model Runner V2 only) where the model needs
# its own ModelState and the pooling runner must accept the "plugin" task.
class TerratorchFix(Terratorch):

    # vLLM inspects this signature for `vllm_config` and `prefix`, so it must
    # stay explicit (no *args/**kwargs).
    def __init__(self, vllm_config, prefix: str = ""):
        # Runs in the worker process before the pooling runner is created.
        _allow_plugin_pooling_task()
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    @staticmethod
    def get_model_state_cls():
        # Model Runner V2 hook: Terratorch passes raw multimodal tensors
        # straight to forward() instead of going through input embeddings.
        from terratorch.vllm.model_state import TerratorchModelState

        return TerratorchModelState

    def get_language_model(self):
        return self
