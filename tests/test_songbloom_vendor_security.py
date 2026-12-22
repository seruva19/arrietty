"""Security contracts for SongBloom's vendored pronunciation cache loader."""

from __future__ import annotations

import ast
import pickle
import re
from pathlib import Path

import pytest
import arrietty


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = Path(arrietty.__file__).resolve().parent
PACKAGED_VENDOR_ENGLISH = (
    PACKAGE_ROOT / "_vendor/SongBloom/SongBloom/g2p/cn_zh_g2p/english.py"
)
if not PACKAGED_VENDOR_ENGLISH.is_file():
    PACKAGED_VENDOR_ENGLISH = ROOT / "vendor/SongBloom/SongBloom/g2p/cn_zh_g2p/english.py"
ENGLISH_COPIES = (
    PACKAGE_ROOT / "vendors/songbloom/g2p/cn_zh_g2p/english.py",
    PACKAGED_VENDOR_ENGLISH,
)


def _write_marker(path: str) -> None:
    Path(path).write_text("pickle reducer executed", encoding="utf-8")


class _MaliciousCache:
    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return _write_marker, (str(self.marker),)


def _cache_loader(english: Path):
    """Load the actual helper without importing SongBloom's optional NLP stack."""
    tree = ast.parse(english.read_text(encoding="utf-8"), filename=str(english))
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.name in {"_PlainDataUnpickler", "_load_pronunciation_dict"}
    ]
    namespace = {"pickle": pickle}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(english), "exec"), namespace)
    return namespace["_load_pronunciation_dict"]


def _dictionary_loader_and_g2p_class(english: Path, cmu: Path, cmu_fast: Path):
    """Load the dictionary parser and possessive logic without optional NLP imports."""
    tree = ast.parse(english.read_text(encoding="utf-8"), filename=str(english))
    selected = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "read_dict_new"
        )
        or (isinstance(node, ast.ClassDef) and node.name == "en_G2p")
    ]
    namespace = {
        "CMU_DICT_PATH": str(cmu),
        "CMU_DICT_FAST_PATH": str(cmu_fast),
        "G2p": object,
        "re": re,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(english), "exec"), namespace)
    return namespace["read_dict_new"], namespace["en_G2p"]


@pytest.mark.parametrize("english", ENGLISH_COPIES, ids=("installed-runtime", "packaged-vendor"))
def test_shipped_pronunciation_cache_has_the_supported_plain_schema(english: Path) -> None:
    dictionary = _cache_loader(english)(english.with_name("engdict_cache.pickle"))

    assert dictionary
    assert all(isinstance(word, str) for word in dictionary)
    assert all(
        isinstance(phone, str)
        for pronunciations in dictionary.values()
        for pronunciation in pronunciations
        for phone in pronunciation
    )


@pytest.mark.parametrize("english", ENGLISH_COPIES, ids=("installed-runtime", "packaged-vendor"))
def test_pronunciation_cache_rejects_pickle_globals_without_execution(
    tmp_path: Path, english: Path
) -> None:
    marker = tmp_path / "executed.txt"
    hostile = tmp_path / "engdict_cache.pickle"
    hostile.write_bytes(pickle.dumps(_MaliciousCache(marker)))

    with pytest.raises(pickle.UnpicklingError, match="is not allowed"):
        _cache_loader(english)(hostile)

    assert not marker.exists()


@pytest.mark.parametrize("english", ENGLISH_COPIES, ids=("installed-runtime", "packaged-vendor"))
def test_fast_dictionary_annotations_do_not_change_possessive_pronunciation(
    tmp_path: Path, english: Path
) -> None:
    cmu = tmp_path / "cmudict.rep"
    cmu.write_text("; header\n" * 56 + "OTHER  AH1 DH ER0\n", encoding="utf-8")
    cmu_fast = tmp_path / "cmudict-fast.rep"
    cmu_fast.write_text("PORTHOS P AO0 R T AO1 S # FOREIGN FRENCH\n", encoding="utf-8")
    read_dict, g2p_class = _dictionary_loader_and_g2p_class(english, cmu, cmu_fast)

    dictionary = read_dict()
    assert dictionary["porthos"] == [["P", "AO0", "R", "T", "AO1", "S"]]

    g2p = g2p_class.__new__(g2p_class)
    g2p.cmu = dictionary
    g2p.namedict = {}
    assert g2p.qryword("porthos's") == ["P", "AO0", "R", "T", "AO1", "S", "AH0", "Z"]
