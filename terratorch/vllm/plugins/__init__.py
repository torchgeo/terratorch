# Copyright contributors to the Terratorch project

import copy
import importlib
from typing import Any
from torchgeo.datamodules.geo import BaseDataModule

# Allowlist of module prefixes that the vLLM plugins may import and call.
# Model configs (config.json -> pretrained_cfg["data"]) are data, not trusted
# code: importing arbitrary modules from them would let a model author execute
# code on the serving host (GHSA-ffwc-rqm3-xh98). Third-party prefixes listed
# here ship as first-party dependencies of the vLLM extras.
_ALLOWED_CLASS_PATH_PREFIXES = (
    "terratorch.",
    "albumentations.",
    "impactmesh.impactmesh_datamodule.",
)


def _is_allowed_class_path(class_path: str) -> bool:
    return isinstance(class_path, str) and any(
        class_path.startswith(prefix) for prefix in _ALLOWED_CLASS_PATH_PREFIXES
    )


def get_class_from_path(class_path: str, *, trust_remote_code: bool = False) -> Any:
    """Resolve a class from a dotted path.

    Only allowlisted module prefixes are imported unless ``trust_remote_code``
    is enabled, mirroring vLLM's semantics for executing remote model code.
    """
    if not trust_remote_code and not _is_allowed_class_path(class_path):
        raise PermissionError(
            f"Refusing to import '{class_path}' from the model config: only class "
            f"paths under {', '.join(_ALLOWED_CLASS_PATH_PREFIXES)} are allowed. "
            "Start the server with --trust-remote-code to allow arbitrary class paths."
        )
    class_parts = class_path.split('.')
    module_name = '.'.join(class_parts[:-1])
    class_name = class_parts[-1]

    # Import the module
    module = importlib.import_module(module_name)

    # Get the class
    cls = getattr(module, class_name)

    return cls


def generate_datamodule(datamodule_args: dict[str: Any], *, trust_remote_code: bool = False) -> BaseDataModule:

    init_args = datamodule_args["init_args"]
    datamodule_class_path = datamodule_args["class_path"]

    resolved_init_args = copy.deepcopy(init_args)

    if "test_transform" in init_args and init_args["test_transform"]:
        test_transforms = []
        for tt in init_args["test_transform"]:
            tt_class = get_class_from_path(tt["class_path"], trust_remote_code=trust_remote_code)
            t_init_args = {} if "init_args" not in tt else tt["init_args"]
            test_transforms.append(tt_class(**t_init_args))

        resolved_init_args["test_transform"] = test_transforms

    if "train_transform" in init_args and init_args["train_transform"]:
        train_transforms = []
        for tt in init_args["train_transform"]:
            tt_class = get_class_from_path(tt["class_path"], trust_remote_code=trust_remote_code)
            t_init_args = {} if "init_args" not in tt else tt["init_args"]
            train_transforms.append(tt_class(**t_init_args))

        resolved_init_args["train_transform"] = train_transforms

    if "val_transform" in init_args and init_args["val_transform"]:
        val_transforms = []
        for tt in init_args["val_transform"]:
            tt_class = get_class_from_path(tt["class_path"], trust_remote_code=trust_remote_code)
            t_init_args = {} if "init_args" not in tt else tt["init_args"]
            val_transforms.append(tt_class(**t_init_args))

        resolved_init_args["val_transform"] = val_transforms

    datamodule_class = get_class_from_path(datamodule_class_path, trust_remote_code=trust_remote_code)
    datamodule = datamodule_class(**resolved_init_args)

    return datamodule
