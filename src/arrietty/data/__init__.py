"""Dataset helper facade with execution-only audio dependencies kept lazy."""

from importlib import import_module
from typing import Any


__all__ = [
    "GlobalCaptionSpec",
    "RenderedStructuredCaption",
    "StructuredCaption",
    "StructuredCaptionError",
    "SubtractiveBackendCapability",
    "SubtractiveBuildReport",
    "SubtractiveGuardConfig",
    "SubtractivePairError",
    "SubtractivePairRecord",
    "SubtractiveRejection",
    "SubtractiveTrackInput",
    "TimeVaryingSegment",
    "build_acestep_dataset_json",
    "build_manifest_from_folder",
    "build_subtractive_pairs",
    "build_yue_jsonl_from_manifest",
    "estimate_token_count",
    "render_delta_caption",
    "render_structured_caption",
    "resolve_subtractive_backend_capability",
    "supports_subtractive_audio_conditioning",
    "validate_manifest",
]

_EXPORT_MODULES = {
    "GlobalCaptionSpec": "arrietty.data.structured_captions",
    "RenderedStructuredCaption": "arrietty.data.structured_captions",
    "StructuredCaption": "arrietty.data.structured_captions",
    "StructuredCaptionError": "arrietty.data.structured_captions",
    "SubtractiveBackendCapability": "arrietty.data.subtractive_pairs",
    "SubtractiveBuildReport": "arrietty.data.subtractive_pairs",
    "SubtractiveGuardConfig": "arrietty.data.subtractive_pairs",
    "SubtractivePairError": "arrietty.data.subtractive_pairs",
    "SubtractivePairRecord": "arrietty.data.subtractive_pairs",
    "SubtractiveRejection": "arrietty.data.subtractive_pairs",
    "SubtractiveTrackInput": "arrietty.data.subtractive_pairs",
    "TimeVaryingSegment": "arrietty.data.structured_captions",
    "build_acestep_dataset_json": "arrietty.data.acestep_dataset",
    "build_manifest_from_folder": "arrietty.data.folder_manifest",
    "build_subtractive_pairs": "arrietty.data.subtractive_pairs",
    "build_yue_jsonl_from_manifest": "arrietty.data.yue_dataset",
    "estimate_token_count": "arrietty.data.structured_captions",
    "render_delta_caption": "arrietty.data.subtractive_pairs",
    "render_structured_caption": "arrietty.data.structured_captions",
    "resolve_subtractive_backend_capability": "arrietty.data.subtractive_pairs",
    "supports_subtractive_audio_conditioning": "arrietty.data.subtractive_pairs",
    "validate_manifest": "arrietty.data.manifest",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
