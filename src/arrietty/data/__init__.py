"""Dataset helper facade with execution-only audio dependencies kept lazy."""

from importlib import import_module
from typing import Any


__all__ = [
    "build_acestep_dataset_json",
    "build_manifest_from_folder",
    "build_yue_jsonl_from_manifest",
    "validate_manifest",
]

_EXPORT_MODULES = {
    "build_acestep_dataset_json": "arrietty.data.acestep_dataset",
    "build_manifest_from_folder": "arrietty.data.folder_manifest",
    "build_yue_jsonl_from_manifest": "arrietty.data.yue_dataset",
    "validate_manifest": "arrietty.data.manifest",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
