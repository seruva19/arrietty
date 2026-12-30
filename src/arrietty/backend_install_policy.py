from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sysconfig
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from arrietty.backend_extras import extra_for_backend as _extra
from arrietty.backend_manifest import BACKEND_MANIFESTS


def _manifest_group(group: str) -> frozenset[str]:
    return frozenset(
        backend for backend, manifest in BACKEND_MANIFESTS.items()
        if manifest.install_policy.group == group
    )


PYTHON_REQUIREMENT = ">=3.10,<3.12"

ALL_BACKENDS = tuple(BACKEND_MANIFESTS.keys())

TORCH_CU128_BACKENDS = _manifest_group("torch_cu128")
TORCH_CU126_BACKENDS = _manifest_group("torch_cu126")
FUNMUSIC_CU126_BACKENDS = _manifest_group("funmusic_cu126")
HEARTLIB_CU126_BACKENDS = _manifest_group("heartlib_cu126")
RULE_GUIDED_CU126_BACKENDS = _manifest_group("rule_guided_cu126")
MOONBEAM_CU124_BACKENDS = _manifest_group("moonbeam_cu124")
VISION_CU126_BACKENDS = _manifest_group("vision_cu126")
DAC_LEGACY_BACKENDS = _manifest_group("dac_legacy")

# Profiles for backend extras with compatible Torch constraints.
EXPERIMENTAL_TORCH_CU128_BACKENDS = _manifest_group("experimental_torch_cu128")
EXPERIMENTAL_TORCH_CU126_BACKENDS = _manifest_group("experimental_torch_cu126")
EXPERIMENTAL_VISION_CU126_BACKENDS = _manifest_group("experimental_vision_cu126")

DEDICATED_BACKEND_PROFILES = MappingProxyType({
    backend: manifest.install_policy.profile
    for backend, manifest in BACKEND_MANIFESTS.items()
    if manifest.install_policy.group == "dedicated" and manifest.install_policy.profile
})

PROFILE_FILES = MappingProxyType({
    "acemusic_flash": ("acemusic_flash-uv.toml", "a3ecf1063abbf207ff320d70f0147516769bb8f94c8f44912bd38a1339739a5b"),
    "diffsinger-torch27-cu126": (
        "diffsinger-torch27-cu126-uv.toml",
        "6a38e45aefe68f051fa95487e23527062cf5d064d6288eec429741e077ad763c",
    ),
    "mlp-singer-torch26-cu126": (
        "mlp-singer-torch26-cu126-uv.toml",
        "a7ea5e8b11f1093956bbf3fdb57d1dbb9dbeb38f590d9916077b28a3b6537e73",
    ),
    "mulacover-torch27-cu126": (
        "mulacover-torch27-cu126-uv.toml",
        "b3e92ed1cc985689c136758d734af976217daf0f7e169c21dcd5fdc90efc9eda",
    ),
    "yue2-torch210-cu126": (
        "yue2-torch210-cu126-uv.toml",
        "2cd54d37225a1161e6b8ff740becbe9f483903b1705e072060d6845bf2691e41",
    ),
    "yourmt3-plus-torch27-cu126": (
        "yourmt3-plus-torch27-cu126-uv.toml",
        "91da6b1d2906d941f7d9ba2a4de8a9bd04e446e2224eab41f3245671fb6aa0fc",
    ),
    "acestep-torch27-cu126": (
        "acestep-torch27-cu126-uv.toml",
        "601aa7243dedaae66e4e424243a49bb9707b421090489a854cbc91cca4628e7e",
    ),
    "torch-cu128": (
        "torch-cu128-uv.toml",
        "875b73449899eecfa3f0e62e2f22b511e0b7789e157f8dad395deca7a39435b4",
    ),
    "torch27-cu126": (
        "torch27-cu126-uv.toml",
        "066a70ca535b54299f7c9f9c72c1cbe71592abc92b7ee30c95203f9bb19d2b8b",
    ),
    "torch27-cu126-vision": (
        "torch27-cu126-vision-uv.toml",
        "979c0c4ea10c28a0d571311b5d54fd7815b52e85e47e7a22f036d67c0e339c00",
    ),
    "funmusic-torch27-cu126": (
        "funmusic-torch27-cu126-uv.toml",
        "c51398e73c79e6d0621b45b646c83e4635e59beda5693ee4354dbeaae3bc1162",
    ),
    "heartlib-torch27-cu126": (
        "heartlib-torch27-cu126-uv.toml",
        "dead958f2f8ad4d0901354fe67ba98378d0a120feb517c68e0ef11fa628fcb4f",
    ),
    "rule-guided-torch27-cu126": (
        "rule-guided-torch27-cu126-uv.toml",
        "e85c2726ce2fd22562593c3f396897662e68f9394e1583a4396c0bbc62927fda",
    ),
    "moonbeam-torch26-cu124": (
        "moonbeam-torch26-cu124-uv.toml",
        "b32d303d119a19a4e37dd21e7772da63605ddfdd98f7df80dcb9fd14943cc6a0",
    ),
    "folkrnn-cpu": (
        "folkrnn-cpu-uv.toml",
        "95f1bb00fbbe3a75d80bc4c8b4229124326bf5181f655a7572dd17e9226a4332",
    ),
    "dac-legacy": (
        "dac-legacy-uv.toml",
        "665069bffdec63870971567bcba57ebc7aa9fed650945df156faf1b80ecbffe8",
    ),
    "dac-torch27-cu126": (
        "dac-torch27-cu126-uv.toml",
        "e14e8ee279be192e772db48ad4de4ec344db74dda0acc8b140b5d237ac388d31",
    ),
    "vampnet-torch27-cu126": (
        "vampnet-torch27-cu126-uv.toml",
        "75f9f98916f714fcfbbf451a94a0e9339241d2f750457cc05806187df1897fe6",
    ),
    "acestep-torch27-cu128": (
        "acestep-torch27-cu128-uv.toml",
        "a6c30111a6bc0cbd66b032de267505c21d4a2c9fc9b963010b44292a01216e20",
    ),
    "torch27-cu128": (
        "torch27-cu128-uv.toml",
        "0676b4cd2fe7740910428cfd753f324b51a3fb1a86df1abeccf1090612e2e6c6",
    ),
    "torch27-cu128-vision": (
        "torch27-cu128-vision-uv.toml",
        "b63a92f2255668828e4b5038773251475a8d9c2106ca241dcf5526f83d20afc2",
    ),
    "funmusic-torch27-cu128": (
        "funmusic-torch27-cu128-uv.toml",
        "1d24d98d7c5eff13f1951d59cabf4789751b3fda8bfbae45d9b208e007d1fe29",
    ),
    "heartlib-torch27-cu128": (
        "heartlib-torch27-cu128-uv.toml",
        "20b964efaf1ac2670e30f8030d4da5549318106e30e91c6af15bb4e58e28ef74",
    ),
    "rule-guided-torch27-cu128": (
        "rule-guided-torch27-cu128-uv.toml",
        "de7e5582e8765a7113cd922adae5fb051942ce1383aa524e6facc3f36f34e8ea",
    ),
    "dac-torch27-cu128": (
        "dac-torch27-cu128-uv.toml",
        "70db04650ca2556c5311d109deb910ef5e7f2ed2f1d2df0afc31671b7e3a2c8a",
    ),
    "vampnet-torch27-cu128": (
        "vampnet-torch27-cu128-uv.toml",
        "475d1f1af07348329bc56268a3278780d83bfcc9afa0a859ff2d85f50872b4e9",
    ),
    "diffsinger-torch27-cu128": (
        "diffsinger-torch27-cu128-uv.toml",
        "ddab65162b70053b71f8ab8c5791b1e3ed70d6a1e0b1f4418644f118d0bf12b0",
    ),
    "mulacover-torch27-cu128": (
        "mulacover-torch27-cu128-uv.toml",
        "5f9f736d1e1c07acec440b944b9cb599fecbbbef2ec19adbf1d5327a34bf17de",
    ),
    "yue2-torch210-cu128": (
        "yue2-torch210-cu128-uv.toml",
        "00eb3b6cc649cdc36712f44e0ee81998e7478f9a1e87b4ba676f4d7222e06104",
    ),
    "yourmt3-plus-torch27-cu128": (
        "yourmt3-plus-torch27-cu128-uv.toml",
        "890b3c3ad566edf3fe93b6a426e402d59a38c9c7c7872f6b8400c05b12b9b649",
    ),
    "audio-omni-uv": (
        "audio_omni-uv.toml",
        "e4c80ed4f76eff98b8f068392ae5365131485d61067374a1d8f657d0aa908287",
    ),
    "musicgen-stem-uv": (
        "musicgen_stem-uv.toml",
        "cd088f146bf2a6992f95500e1b1866afe25fb5b47299f919af2bf5dd42679915",
    ),
    "open-qwen-music-uv": (
        "open_qwen_music-uv.toml",
        "6817d294ef98f2e29998b6214017d60937a2797f569d97ad79d261ff0ae95ac7",
    ),
    "stage-uv": (
        "stage-uv.toml",
        "fd9b0b85cb3e8d818fb32f2360cc9ec203f0a5b0849e238471a24319582c440d",
    ),
    "openbeats1-uv": (
        "openbeats1-uv.toml",
        "657e44caf663d8fced0dd76141ccb71a3c6c59d550533b05f91fb0da77a29879",
    ),
    "groovamusic-uv": (
        "groovamusic-uv.toml",
        "70fe40831f239a5d81962bb773cdcc7491753b3547bc791f78ff24ef79b96a9a",
    ),
    "qwen3-tts-uv": (
        "qwen3_tts-uv.toml",
        "7871d9c030ac7432800209c21ad72e19132b8e1ed6986a2b5505a0461fbd574d",
    ),
    "voxcpm2-uv": (
        "voxcpm2-uv.toml",
        "9032eee12f5cdd55c2c1fc10f82a07b6cb8eacb5b3cb14c882b6dcd36d7b1943",
    ),
})


@dataclass(frozen=True)
class BackendInstallPolicy:
    backend: str
    extra: str
    installer: str | None
    profile: str | None
    profile_sha256: str | None
    python_requirement: str
    policy_kind: str
    python_version: str | None = None

    @property
    def resolved(self) -> bool:
        return self.installer is not None


class UnresolvedBackendInstallPolicy(ValueError):
    pass


def _policy(backend: str) -> BackendInstallPolicy:
    manifest = BACKEND_MANIFESTS.get(backend)
    if manifest is not None:
        spec = manifest.install_policy
        if spec.installer == "pip":
            return BackendInstallPolicy(
                backend, _extra(backend), "pip", None, None, PYTHON_REQUIREMENT, "pip",
            )
        if spec.installer == "uv" and spec.profile is not None:
            return BackendInstallPolicy(
                backend, _extra(backend), "uv", spec.profile, PROFILE_FILES[spec.profile][1],
                f"=={spec.python_version}.*" if spec.python_version else PYTHON_REQUIREMENT,
                "profile", spec.python_version,
            )
    return BackendInstallPolicy(
        backend, _extra(backend), None, None, None, PYTHON_REQUIREMENT, "unresolved",
    )


BACKEND_INSTALL_POLICIES = MappingProxyType({backend: _policy(backend) for backend in ALL_BACKENDS})

# Most variants change only the CUDA wheel ABI. Moonbeam and MLP Singer
# select Torch 2.8 on Blackwell; older hosts retain their original 2.6 policies.
CUDA128_PROFILE_VARIANTS = MappingProxyType({
    "acestep-torch27-cu126": "acestep-torch27-cu128",
    "torch27-cu126": "torch27-cu128",
    "torch27-cu126-vision": "torch27-cu128-vision",
    "funmusic-torch27-cu126": "funmusic-torch27-cu128",
    "heartlib-torch27-cu126": "heartlib-torch27-cu128",
    "rule-guided-torch27-cu126": "rule-guided-torch27-cu128",
    "dac-torch27-cu126": "dac-torch27-cu128",
    "vampnet-torch27-cu126": "vampnet-torch27-cu128",
    "diffsinger-torch27-cu126": "diffsinger-torch27-cu128",
    "mulacover-torch27-cu126": "mulacover-torch27-cu128",
    "yourmt3-plus-torch27-cu126": "yourmt3-plus-torch27-cu128",
    "yue2-torch210-cu126": "yue2-torch210-cu128",
    "moonbeam-torch26-cu124": "torch-cu128",
    "mlp-singer-torch26-cu126": "torch-cu128",
})
BLACKWELL_INSTALL_POLICIES = MappingProxyType({
    backend: replace(
        policy, profile=CUDA128_PROFILE_VARIANTS[policy.profile],
        profile_sha256=PROFILE_FILES[CUDA128_PROFILE_VARIANTS[policy.profile]][1],
    )
    for backend, policy in BACKEND_INSTALL_POLICIES.items()
    if policy.profile in CUDA128_PROFILE_VARIANTS
})
# Retain the fail-closed guard for any profiles without a Blackwell variant.
BLACKWELL_UNSUPPORTED_PROFILES = frozenset()


@lru_cache(maxsize=1)
def _host_requires_cuda128() -> bool:
    """Inspect the host once, without importing Torch into the base application.

    Probe all GPUs reported by nvidia-smi, including CUDA-masked GPUs: a managed
    environment is shared by backend runs that can choose different devices.
    Missing/old drivers retain the default policy; this is not a readiness probe.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="ascii", errors="replace",
            timeout=5, check=False,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if result.returncode != 0:
        return False
    for line in result.stdout.splitlines():
        try:
            major, minor = (int(part) for part in line.strip().split("."))
        except ValueError:
            continue
        if major >= 10 and minor >= 0:
            return True
    return False


def backend_install_policy(backend: str) -> BackendInstallPolicy:
    try:
        return BACKEND_INSTALL_POLICIES[backend]
    except KeyError as exc:
        raise ValueError(f"Unknown backend {backend!r}") from exc


def select_backend_install_policy(backend: str) -> BackendInstallPolicy:
    policy = backend_install_policy(backend)
    if not policy.resolved:
        raise UnresolvedBackendInstallPolicy(
            f"Backend {backend!r} has no resolved automatic dependency policy"
        )
    if (policy.profile in CUDA128_PROFILE_VARIANTS
            or policy.profile in BLACKWELL_UNSUPPORTED_PROFILES) and _host_requires_cuda128():
        if policy.profile in BLACKWELL_UNSUPPORTED_PROFILES:
            raise UnresolvedBackendInstallPolicy(
                f"Backend {backend!r} requires PyTorch 2.6, whose managed CUDA wheels "
                "do not support this Blackwell GPU. Use a supported host or an explicit "
                "expert installer/configuration; automatic preparation cannot upgrade "
                "the backend's PyTorch constraint."
            )
        return BLACKWELL_INSTALL_POLICIES[backend]
    return policy


def resolve_profile_path(policy: BackendInstallPolicy) -> Path | None:
    authoritative = BACKEND_INSTALL_POLICIES.get(policy.backend)
    blackwell = BLACKWELL_INSTALL_POLICIES.get(policy.backend)
    if authoritative is None or (policy != authoritative and policy != blackwell):
        raise ValueError(f"Backend install policy does not match the registry: {policy.backend!r}")
    if policy.profile is None:
        return None
    filename, expected_sha256 = PROFILE_FILES[policy.profile]
    source = Path(__file__).resolve().parents[2] / "environments" / filename
    installed = Path(sysconfig.get_path("data")) / "share" / "arrietty" / "environments" / filename
    for candidate in (source, installed):
        if candidate.is_file():
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            if digest != expected_sha256 or digest != policy.profile_sha256:
                raise RuntimeError(f"Backend policy profile SHA-256 mismatch: {candidate}")
            return candidate.resolve()
    raise RuntimeError(f"Backend policy profile is not installed: {filename}")


def policy_identity(policy: BackendInstallPolicy) -> dict[str, object]:
    payload = asdict(policy)
    if policy.python_version is None:
        payload.pop("python_version")  # Preserve existing environment identities.
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {**payload, "policy_sha256": hashlib.sha256(encoded).hexdigest()}
