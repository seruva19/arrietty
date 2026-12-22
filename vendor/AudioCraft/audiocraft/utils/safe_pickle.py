"""Restricted loaders for upstream plain-data pickle assets."""

from pathlib import Path
import pickle
import typing as tp


def _validate_plain_data(value: tp.Any) -> None:
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate_plain_data(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _validate_plain_data(key)
            _validate_plain_data(item)
        return
    raise ValueError(f"Unsupported object in AudioCraft data file: {type(value).__name__}")


class _PlainDataUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> tp.NoReturn:
        raise pickle.UnpicklingError(f"global {module}.{name} is not allowed")

    def persistent_load(self, pid: tp.Any) -> tp.NoReturn:
        raise pickle.UnpicklingError("persistent pickle references are not allowed")


def load_plain_pickle(path: tp.Union[str, Path]) -> tp.Any:
    """Load nested primitive containers without resolving pickle globals."""
    with open(path, "rb") as handle:
        value = _PlainDataUnpickler(handle).load()
        if handle.read(1):
            raise pickle.UnpicklingError("trailing data is not allowed")
    _validate_plain_data(value)
    return value


def load_chord_mapping(path: tp.Union[str, Path]) -> tp.Dict[str, int]:
    """Load the JASCO chord vocabulary and enforce its runtime schema."""
    value = load_plain_pickle(path)
    if not isinstance(value, dict) or not value:
        raise ValueError("JASCO chord mapping must be a nonempty dictionary")
    if any(
        not isinstance(key, str)
        or isinstance(index, bool)
        or not isinstance(index, int)
        or index < 0
        for key, index in value.items()
    ):
        raise ValueError("JASCO chord mapping must contain string keys and nonnegative integer values")
    return value
