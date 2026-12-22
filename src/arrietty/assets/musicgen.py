"""Immutable official Hugging Face assets used by native MusicGen loaders."""
from __future__ import annotations
import hashlib
from pathlib import Path
from huggingface_hub import snapshot_download
from arrietty.checkpoint_catalog import MUSICGEN_REVISIONS
_TEXT_MONO = {
    "generation_config.json": (224, "3126e10627aad71cce75772137b1043bae6a066751f0aaebf7a1ba440a5fc3c4"),
    "preprocessor_config.json": (275, "3f820c9214aed413cde1d72fe2bed2f5ce5e5929d4ac2cc12bfddaf0ba0b8465"),
    "special_tokens_map.json": (2201, "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f"),
    "spiece.model": (791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    "tokenizer.json": (2422095, "5f0ed8ab5b8cfa9812bb73752f1d80c292e52bcf5a87a144dc9ab2d251056cbb"),
    "tokenizer_config.json": (2366, "88922cb67999604f60f3176db748b20975efc9ea7f72d5c80211be02d93c3b92"),
}
_TEXT_MELODY = {
    "preprocessor_config.json": (369, "36784325e934e383bafadc6a3eb677a2c8bab251b2f27cfc212a9d89c170fb3a"),
    "special_tokens_map.json": (2201, "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f"),
    "spiece.model": (791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    "tokenizer_config.json": (20794, "cf78390648a76b34c0b3b24f2625521963360f6b386eb159129917243b6ecd41"),
}
MUSICGEN_FILE_PINS = {
    "musicgen-small": {**_TEXT_MONO,
        "config.json": (7866, "36bba569a817511fa54ddd1c42b157c24c8f6a178b7b85484d7475e71ce30f6d"),
        "model.safetensors": (2364427288, "1bdc99d43eb6c775967df24b65b0a9f847c0907e95664698d93b5a1c35f5090d")},
    "musicgen-medium": {**_TEXT_MONO,
        "config.json": (7866, "5484e9b7f2789a77bcece6ed3b0d7c8a736e4ff4103e68724ae32e0e825eedfa"),
        "pytorch_model.bin": (8042351585, "b51b0ec25096748bb9a86bf37e41b487024ab2b7077d26cc9e007525f47cd189")},
    "musicgen-large": {**_TEXT_MONO,
        "config.json": (7866, "c3a17ac53995ad4911862c756dcd067869bc2b1bf05c54383b11d9434c06bb4d"),
        "pytorch_model.bin.index.json": (98104, "3119e53023fda91c46ad313372a258c71459ffb104fae0a09383b8a079c43572"),
        "pytorch_model-00001-of-00002.bin": (9987827539, "a7ed8a0d95eff206263d1ae62955a7b8a7dab11a6b55e953887aea6ed54f85bd"),
        "pytorch_model-00002-of-00002.bin": (3731608779, "f9923d2947297a9883404abfd4041a32cf486c763d36e00eb4f178823bf6bdac")},
    "musicgen-melody": {**_TEXT_MELODY,
        "config.json": (7781, "16018e4e7906feea208af7ad0b30b175301ca8708b37f3743adf9a1fc565e8a6"),
        "generation_config.json": (224, "0c496442cb17f12f111b0baaf340a3a015baf80083deb806fab90229eb8d6d14"),
        "tokenizer.json": (2422346, "ca7dc3c343c9fb095db86dca7fe7945fff7608c25e170daf6c477bdca99b93ff"),
        "model.safetensors.index.json": (68461, "fbf97fdcda4fbcb6dc50404ce4b73e94e352aa091f91eff7174de00bc3a5598f"),
        "model-00001-of-00002.safetensors": (4966269512, "3deb583fd977128b24f59c86d6706f01b35b4ab8553e8355cca6969a9b7440b4"),
        "model-00002-of-00002.safetensors": (1263380400, "01268b3a5f9819026a9ee6b76df35574e7dd521de3e6431c7fad16b44ce5a9c0")},
    "musicgen-melody-large": {**_TEXT_MELODY,
        "config.json": (7781, "e17f0b50cb22b1e3f6db5117953918d3c2524716532c1886a12dec3997cb8a42"),
        "generation_config.json": (224, "d7b18a12d2aaf81de615e5a333324107470ee92b6d93b84d09a345e68d9b8766"),
        "tokenizer.json": (2422191, "a45ba2af379e1d559dbbdf176bb6a338945019534a20e15e07d22bbd0a7544b3"),
        "model.safetensors.index.json": (68462, "87f872dcdd7c598e1d61b9a081328aefa51e83b22e5d139b9abe641c95568d67"),
        "model-00001-of-00003.safetensors": (4986994376, "a38e3ed0a1a1e9927278e20a2cb5e56bfce019b98f78295c99b9a747d9bda699"),
        "model-00002-of-00003.safetensors": (4966890568, "ff7f57ef40b093d1f69851ecde50f57eb89904aa2abd02912868447b73b212b8"),
        "model-00003-of-00003.safetensors": (543379288, "b5aace972db765f0d5c9c7ba88119b1c1e7aae9fed43d226522f596af65c1ccf")},
    "musicgen-stereo-small": {
        "config.json": (7747, "3da474a14e5a002816462ff8e75b6c71392ce6acf36bdca0983f85d63fcd366d"),
        "generation_config.json": (224, "0899bfea42953ac868181ba908bad55a3d7eedee96d686b6258269beb26b524c"),
        "model.safetensors": (1215815916, "0130758fdb8e4fda25f813b5f2301da70b197fef8ce7d92b6e8b97489ec745de"),
        "preprocessor_config.json": (275, "247807c6fc8025b6c2bce9c45b414d33fee91092e6ebce21ef18c4ef439c12b2"),
        "special_tokens_map.json": (2201, "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f"),
        "spiece.model": (791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
        "tokenizer.json": (2422123, "1bbfe115157a6a057b4ed4f0a5fadc3515e92f69e8e8395d9bdbda9bbd258ced"),
        "tokenizer_config.json": (20788, "724108b918b10bab1fa57857cec9e45efaa04e734a85c7a9056371ab1d30081d")},
}

def _valid_file(path: Path, pin: tuple[int, str]) -> bool:
    size, expected = pin
    if not path.is_file() or path.stat().st_size != size: return False
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""): digest.update(block)
    return digest.hexdigest()==expected

def missing_musicgen_snapshot(root: Path, variant: str) -> list[str]:
    if variant == "musicgen-stereo-small":
        from arrietty.assets.musicgen_stereo import missing_musicgen_stereo_assets
        return missing_musicgen_stereo_assets(root)
    return [name for name,pin in MUSICGEN_FILE_PINS[variant].items() if not _valid_file(root/name,pin)]

def verify_musicgen_snapshot(root: Path, variant: str) -> None:
    if variant == "musicgen-stereo-small":
        from arrietty.assets.musicgen_stereo import verify_musicgen_stereo_assets
        verify_musicgen_stereo_assets(root)
        return
    missing=missing_musicgen_snapshot(root,variant)
    if missing: raise RuntimeError(f"MusicGen {variant} snapshot is incomplete or invalid: {', '.join(missing)}")

def download_musicgen_snapshot(root: Path, variant: str, repo_id: str) -> dict[str,str]:
    if variant == "musicgen-stereo-small":
        from arrietty.assets.musicgen_stereo import download_musicgen_stereo_assets
        if repo_id != "facebook/musicgen-stereo-small":
            raise RuntimeError("MusicGen Stereo repository identity mismatch")
        return download_musicgen_stereo_assets(root)
    missing=missing_musicgen_snapshot(root,variant)
    if not missing: return {}
    corrupt=[name for name in missing if (root/name).exists()]
    if corrupt: raise RuntimeError(f"Refusing to replace invalid MusicGen {variant} assets: {', '.join(corrupt)}")
    root.mkdir(parents=True,exist_ok=True)
    snapshot_download(repo_id=repo_id,revision=MUSICGEN_REVISIONS[variant],repo_type="model",local_dir=str(root),allow_patterns=list(MUSICGEN_FILE_PINS[variant]))
    verify_musicgen_snapshot(root,variant)
    return {"variant":str(root)}
