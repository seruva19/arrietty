import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from arrietty.backend_extras import extra_for_backend
from arrietty.model_backends.registry import all_backend_ids
from arrietty.backend_install_policy import (
    ALL_BACKENDS,
    BACKEND_INSTALL_POLICIES,
    BLACKWELL_INSTALL_POLICIES,
    DAC_LEGACY_BACKENDS,
    DEDICATED_BACKEND_PROFILES,
    EXPERIMENTAL_TORCH_CU126_BACKENDS,
    EXPERIMENTAL_TORCH_CU128_BACKENDS,
    EXPERIMENTAL_VISION_CU126_BACKENDS,
    FUNMUSIC_CU126_BACKENDS,
    HEARTLIB_CU126_BACKENDS,
    MOONBEAM_CU124_BACKENDS,
    RULE_GUIDED_CU126_BACKENDS,
    PROFILE_FILES,
    TORCH_CU126_BACKENDS,
    TORCH_CU128_BACKENDS,
    VISION_CU126_BACKENDS,
    UnresolvedBackendInstallPolicy,
    backend_install_policy,
    policy_identity,
    resolve_profile_path,
    select_backend_install_policy,
)


@pytest.fixture(autouse=True)
def _legacy_host(monkeypatch):
    monkeypatch.setattr("arrietty.backend_install_policy._host_requires_cuda128", lambda: False)


def test_policy_registry_covers_every_backend_and_exact_extra():
    assert len(ALL_BACKENDS) == len(set(ALL_BACKENDS)) == 173
    assert set(ALL_BACKENDS) == set(all_backend_ids())
    assert set(BACKEND_INSTALL_POLICIES) == set(ALL_BACKENDS)
    assert all(policy.backend == backend for backend, policy in BACKEND_INSTALL_POLICIES.items())
    assert all(policy.extra == extra_for_backend(backend)
               for backend, policy in BACKEND_INSTALL_POLICIES.items())


def test_resolved_policy_families_are_explicit_and_do_not_create_a_global_torch_default():
    assert {backend for backend, policy in BACKEND_INSTALL_POLICIES.items()
            if policy.profile == "acestep-torch27-cu126"} == {"acestep"}
    assert {backend for backend, policy in BACKEND_INSTALL_POLICIES.items()
            if policy.profile == "torch-cu128"} == set(
                TORCH_CU128_BACKENDS | EXPERIMENTAL_TORCH_CU128_BACKENDS
            )
    assert {backend for backend, policy in BACKEND_INSTALL_POLICIES.items()
            if policy.profile == "torch27-cu126"} == set(
                TORCH_CU126_BACKENDS | EXPERIMENTAL_TORCH_CU126_BACKENDS
            )
    assert set(TORCH_CU126_BACKENDS) == {
        "audiogen", "audioldm", "audioldm2", "audiox", "dance_diffusion", "jasco", "lada_band", "magnet", "musicgen", "musicgen_style", "musicldm", "text2score",
    }
    assert {backend for backend, policy in BACKEND_INSTALL_POLICIES.items()
            if policy.profile == "torch27-cu126-vision"} == set(
                VISION_CU126_BACKENDS | EXPERIMENTAL_VISION_CU126_BACKENDS
            )
    assert set(VISION_CU126_BACKENDS) == {"diffrhythm2", "stable_audio3", "vidmuse"}
    assert {backend for backend, policy in BACKEND_INSTALL_POLICIES.items()
            if policy.profile == "funmusic-torch27-cu126"} == set(FUNMUSIC_CU126_BACKENDS)
    assert set(FUNMUSIC_CU126_BACKENDS) == {"funmusic"}
    assert backend_install_policy("folkrnn").profile == "folkrnn-cpu"
    assert {backend for backend, policy in BACKEND_INSTALL_POLICIES.items()
            if policy.profile == "dac-torch27-cu126"} == set(DAC_LEGACY_BACKENDS)
    assert set(DAC_LEGACY_BACKENDS) == {"ezaudio", "songbloom"}
    assert not any(policy.profile == "dac-legacy" for policy in BACKEND_INSTALL_POLICIES.values())
    assert {backend for backend, policy in BACKEND_INSTALL_POLICIES.items()
            if policy.profile == "vampnet-torch27-cu126"} == {"vampnet"}
    textune = backend_install_policy("textune")
    assert (textune.installer, textune.profile, textune.policy_kind) == ("pip", None, "pip")
    assert {backend for backend, policy in BACKEND_INSTALL_POLICIES.items()
            if policy.profile == "heartlib-torch27-cu126"} == set(HEARTLIB_CU126_BACKENDS)
    assert set(HEARTLIB_CU126_BACKENDS) == {"heartlib"}
    assert {backend for backend, policy in BACKEND_INSTALL_POLICIES.items()
            if policy.profile == "rule-guided-torch27-cu126"} == set(RULE_GUIDED_CU126_BACKENDS)
    assert set(RULE_GUIDED_CU126_BACKENDS) == {"rule_guided_music"}
    assert {backend for backend, policy in BACKEND_INSTALL_POLICIES.items()
            if policy.profile == "moonbeam-torch26-cu124"} == set(MOONBEAM_CU124_BACKENDS)
    assert set(MOONBEAM_CU124_BACKENDS) == {"moonbeam"}
    assert sum(policy.resolved for policy in BACKEND_INSTALL_POLICIES.values()) == 173
    assert all(policy.resolved for policy in BACKEND_INSTALL_POLICIES.values())


def test_experimental_compatibility_groups_are_exact_and_digest_bound():
    expected_cu128 = {
        "music_flamingo", "audio_flamingo_3", "qwen3_omni_30b", "laion_music_whisper", "tempo_rl_music",
        "sonicverse", "futga", "blap", "lp_music_caps",
        "musilingo", "songprep", "songformer",
        "acestep_captioner", "ddsp_svc", "diffrhythm", "espnet_svs", "fluxmusic", "hq_svc",
        "llambada", "lumina_t2music", "m2ugen", "ming_omni_tts",
        "minimax_music3", "moss_music", "mufun", "mupt", "muse", "musecontrollite", "musegran",
        "mustango", "nnsvs", "openmusic", "prompt_singer", "rift_svc", "rvc",
        "samoye_svc", "seedvc", "shao", "songecho", "songgen", "sonicmaster",
        "stylesinger", "tango", "tango2", "tangoflux", "tcsinger", "versband",
        "yingmusic_singer", "yingmusic_singer_v1", "yue",
    }
    expected_cu126 = {"fish_diffusion", "freesvc", "musicon_gen", "phraseldm"}
    expected_vision = {"songgeneration", "stable_audio_open"}
    assert set(EXPERIMENTAL_TORCH_CU128_BACKENDS) == expected_cu128
    assert set(EXPERIMENTAL_TORCH_CU126_BACKENDS) == expected_cu126
    assert set(EXPERIMENTAL_VISION_CU126_BACKENDS) == expected_vision
    experimental = expected_cu128 | expected_cu126 | expected_vision
    established = set(TORCH_CU128_BACKENDS | TORCH_CU126_BACKENDS | VISION_CU126_BACKENDS)
    assert len(experimental) == 56
    assert experimental.isdisjoint(established)
    for backends, profile in (
        (expected_cu128, "torch-cu128"),
        (expected_cu126, "torch27-cu126"),
        (expected_vision, "torch27-cu126-vision"),
    ):
        assert all(backend_install_policy(name).profile == profile for name in backends)
        assert all(
            backend_install_policy(name).profile_sha256 == PROFILE_FILES[profile][1]
            for name in backends
        )


def test_every_registered_backend_has_an_automatic_policy():
    unresolved = {
        backend for backend, policy in BACKEND_INSTALL_POLICIES.items()
        if not policy.resolved
    }
    assert unresolved == set()


def test_foley_and_voice_conversion_backends_share_the_cpu_training_extra():
    for backend in ("mmaudio", "thinksound", "hunyuanvideo_foley", "so_vits_svc"):
        policy = select_backend_install_policy(backend)
        assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
            "foley_svc", "pip", None, "pip",
        )


def test_dependency_profile_families_do_not_shadow_each_other():
    assert dict(DEDICATED_BACKEND_PROFILES) == {
        "acemusic_flash": "acemusic_flash",
        "audio_omni": "audio-omni-uv",
        "diffsinger": "diffsinger-torch27-cu126",
        "mlp_singer": "mlp-singer-torch26-cu126",
        "mulacover": "mulacover-torch27-cu126",
        "musicgen_stem": "musicgen-stem-uv",
        "open_qwen_music": "open-qwen-music-uv",
        "openbeats1": "openbeats1-uv",
        "groovamusic": "groovamusic-uv",
        "qwen3_tts": "qwen3-tts-uv",
        "stage": "stage-uv",
        "voxcpm2": "voxcpm2-uv",
        "yourmt3_plus": "yourmt3-plus-torch27-cu126",
        "yue2": "yue2-torch210-cu126",
    }
    families = [
        TORCH_CU128_BACKENDS, TORCH_CU126_BACKENDS, VISION_CU126_BACKENDS,
        EXPERIMENTAL_TORCH_CU128_BACKENDS, EXPERIMENTAL_TORCH_CU126_BACKENDS,
        EXPERIMENTAL_VISION_CU126_BACKENDS, FUNMUSIC_CU126_BACKENDS,
        HEARTLIB_CU126_BACKENDS, RULE_GUIDED_CU126_BACKENDS,
        MOONBEAM_CU124_BACKENDS, DAC_LEGACY_BACKENDS,
        set(DEDICATED_BACKEND_PROFILES), {"acestep", "folkrnn", "vampnet"},
        {backend for backend, policy in BACKEND_INSTALL_POLICIES.items() if policy.installer == "pip"},
    ]
    for position, family in enumerate(families):
        assert all(family.isdisjoint(other) for other in families[position + 1:])
    assert set().union(*families) == set(ALL_BACKENDS)


@pytest.mark.parametrize("backend,profile_name,constraints", [
    ("diffsinger", "diffsinger-torch27-cu126", [
        "torch==2.7.1+cu126", "torchaudio==2.7.1+cu126", "numpy==1.26.4",
    ]),
    ("mlp_singer", "mlp-singer-torch26-cu126", [
        "torch==2.6.0+cu126", "torchaudio==2.6.0+cu126",
    ]),
    ("mulacover", "mulacover-torch27-cu126", [
        "torch==2.7.1+cu126", "torchaudio==2.7.1+cu126", "torchtune==0.4.0",
        "torchao==0.9.0", "numpy==1.26.4", "pyarrow>=15,<21",
    ]),
    ("yue2", "yue2-torch210-cu126", [
        "torch==2.10.0+cu126", "torchaudio==2.10.0+cu126",
    ]),
])
def test_dedicated_profiles_keep_paired_torch_and_backend_bounds(
    backend, profile_name, constraints,
):
    try:
        import tomllib
    except ImportError:  # pragma: no cover - Python 3.10
        import tomli as tomllib

    policy = select_backend_install_policy(backend)
    assert (policy.extra, policy.profile, policy.installer) == (backend, profile_name, "uv")
    profile = tomllib.loads(resolve_profile_path(policy).read_text(encoding="utf-8"))
    assert profile["constraint-dependencies"] == constraints
    assert profile["index-strategy"] == "unsafe-first-match"
    assert profile["index"] == [
        {"name": "pytorch-cu126", "url": "https://download.pytorch.org/whl/cu126"},
        {"name": "pypi", "url": "https://pypi.org/simple", "default": True},
    ]


def test_vidmuse_uses_the_vision_profile_and_dedicated_video_extra():
    policy = select_backend_install_policy("vidmuse")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "vidmuse", "uv", "torch27-cu126-vision", "profile",
    )
    assert policy.profile_sha256 == PROFILE_FILES["torch27-cu126-vision"][1]


def test_jasco_uses_the_audio_craft_compatible_profile_and_dedicated_extra():
    policy = select_backend_install_policy("jasco")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "jasco", "uv", "torch27-cu126", "profile",
    )
    assert policy.profile_sha256 == PROFILE_FILES["torch27-cu126"][1]


def test_vampnet_profile_pins_cuda_126_torch_and_keeps_dac_legacy_overrides():
    try:
        import tomllib
    except ImportError:  # pragma: no cover - Python 3.10
        import tomli as tomllib

    policy = select_backend_install_policy("vampnet")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "vampnet", "uv", "vampnet-torch27-cu126", "profile",
    )
    assert policy.profile_sha256 == PROFILE_FILES["vampnet-torch27-cu126"][1]
    profile = tomllib.loads(resolve_profile_path(policy).read_text(encoding="utf-8"))
    assert profile["index-strategy"] == "unsafe-first-match"
    assert profile["constraint-dependencies"] == [
        "torch==2.7.1+cu126",
        "torchaudio==2.7.1+cu126",
        "torchvision==0.22.1+cu126",
    ]
    assert profile["override-dependencies"] == [
        "protobuf>=3.9.2,<3.20",
        "tensorboard>=2.10,<2.12",
    ]
    assert profile["index"] == [
        {"name": "pytorch-cu126", "url": "https://download.pytorch.org/whl/cu126"},
        {"name": "pypi", "url": "https://pypi.org/simple", "default": True},
    ]


def test_dac_backends_share_cuda_126_torch_and_legacy_dependency_overrides():
    try:
        import tomllib
    except ImportError:  # pragma: no cover - Python 3.10
        import tomli as tomllib

    policies = [select_backend_install_policy(name) for name in ("ezaudio", "songbloom")]
    assert all(policy.profile == "dac-torch27-cu126" for policy in policies)
    assert all(policy.profile_sha256 == PROFILE_FILES["dac-torch27-cu126"][1] for policy in policies)
    profile = tomllib.loads(resolve_profile_path(policies[0]).read_text(encoding="utf-8"))
    assert profile["index-strategy"] == "unsafe-first-match"
    assert profile["constraint-dependencies"] == [
        "torch==2.7.1+cu126",
        "torchaudio==2.7.1+cu126",
        "torchvision==0.22.1+cu126",
    ]
    assert profile["override-dependencies"] == [
        "protobuf>=3.9.2,<3.20",
        "tensorboard>=2.10,<2.12",
    ]
    assert profile["index"] == [
        {"name": "pytorch-cu126", "url": "https://download.pytorch.org/whl/cu126"},
        {"name": "pypi", "url": "https://pypi.org/simple", "default": True},
    ]
    assert backend_install_policy("vampnet").profile == "vampnet-torch27-cu126"


def test_tria_uses_the_explicit_cuda_128_profile():
    policy = select_backend_install_policy("tria")
    assert (policy.installer, policy.profile, policy.policy_kind) == (
        "uv", "torch-cu128", "profile",
    )


def test_midigpt_uses_the_explicit_cuda_128_profile():
    policy = select_backend_install_policy("midigpt")
    assert (policy.installer, policy.profile, policy.policy_kind) == (
        "uv", "torch-cu128", "profile",
    )


def test_magenta_rnn_uses_the_explicit_cuda_128_profile():
    policy = select_backend_install_policy("magenta_rnn")
    assert (policy.installer, policy.profile, policy.policy_kind) == (
        "uv", "torch-cu128", "profile",
    )


def test_tunesformer_uses_the_explicit_cuda_128_profile():
    policy = select_backend_install_policy("tunesformer")
    assert (policy.installer, policy.profile, policy.policy_kind) == (
        "uv", "torch-cu128", "profile",
    )


def test_orpheus_uses_the_explicit_cuda_128_profile_and_exact_extra():
    policy = select_backend_install_policy("orpheus")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "orpheus", "uv", "torch-cu128", "profile",
    )
    assert policy.profile_sha256 == PROFILE_FILES["torch-cu128"][1]


def test_songcomposer_uses_the_explicit_cuda_128_profile():
    policy = select_backend_install_policy("songcomposer")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "songcomposer", "uv", "torch-cu128", "profile",
    )
    assert policy.profile_sha256 == PROFILE_FILES["torch-cu128"][1]


def test_chatmusician_uses_the_explicit_cuda_128_profile():
    policy = select_backend_install_policy("chatmusician")
    assert (policy.installer, policy.profile, policy.policy_kind) == (
        "uv", "torch-cu128", "profile",
    )


def test_midi_llm_uses_the_explicit_cuda_128_profile():
    policy = select_backend_install_policy("midi_llm")
    assert (policy.installer, policy.profile, policy.policy_kind) == (
        "uv", "torch-cu128", "profile",
    )


def test_pop2piano_uses_the_explicit_cuda_128_profile():
    policy = select_backend_install_policy("pop2piano")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "pop2piano", "uv", "torch-cu128", "profile",
    )


def test_riffusion_uses_the_explicit_cuda_128_profile():
    policy = select_backend_install_policy("riffusion")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "riffusion", "uv", "torch-cu128", "profile",
    )


def test_diffrhythm2_uses_the_vision_cuda_126_profile_and_exact_extra():
    policy = select_backend_install_policy("diffrhythm2")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "diffrhythm2", "uv", "torch27-cu126-vision", "profile",
    )


def test_text2score_uses_the_generic_cuda_126_profile_and_exact_extra():
    policy = select_backend_install_policy("text2score")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "text2score", "uv", "torch27-cu126", "profile",
    )


def test_musicgen_style_uses_the_generic_cuda_126_profile_and_exact_extra():
    policy = select_backend_install_policy("musicgen_style")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "musicgen_style", "uv", "torch27-cu126", "profile",
    )


def test_magnet_uses_the_generic_cuda_126_profile_and_exact_extra():
    policy = select_backend_install_policy("magnet")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "magnet", "uv", "torch27-cu126", "profile",
    )


def test_dance_diffusion_uses_the_generic_cuda_126_profile_and_exact_extra():
    policy = select_backend_install_policy("dance_diffusion")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "dance_diffusion", "uv", "torch27-cu126", "profile",
    )
    assert policy.profile_sha256 == PROFILE_FILES["torch27-cu126"][1]


def test_musicldm_uses_the_generic_cuda_126_profile_and_exact_extra():
    policy = select_backend_install_policy("musicldm")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "musicldm", "uv", "torch27-cu126", "profile",
    )
    assert policy.profile_sha256 == PROFILE_FILES["torch27-cu126"][1]


def test_audioldm_family_uses_the_generic_cuda_126_profile_and_shared_extra():
    for backend in ("audioldm", "audioldm2"):
        policy = select_backend_install_policy(backend)
        assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
            "audio_diffusion", "uv", "torch27-cu126", "profile",
        )
        assert policy.profile_sha256 == PROFILE_FILES["torch27-cu126"][1]
    for backend in ("tango", "tango2"):
        policy = select_backend_install_policy(backend)
        assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
            "audio_diffusion", "uv", "torch-cu128", "profile",
        )


def test_moonbeam_uses_its_torch_26_cuda_124_profile_and_exact_extra():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    policy = select_backend_install_policy("moonbeam")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "moonbeam", "uv", "moonbeam-torch26-cu124", "profile",
    )
    profile = tomllib.loads(resolve_profile_path(policy).read_text(encoding="utf-8"))
    assert profile["constraint-dependencies"] == [
        "torch==2.6.0+cu124",
        "torchaudio==2.6.0+cu124",
    ]
    assert profile["index"] == [
        {"name": "pytorch-cu124", "url": "https://download.pytorch.org/whl/cu124"},
    ]


def test_giantmusic_uses_the_explicit_cuda_128_profile_and_exact_extra():
    policy = select_backend_install_policy("giantmusic")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "giantmusic", "uv", "torch-cu128", "profile",
    )


def test_coconet_uses_the_explicit_cuda_128_profile_and_exact_extra():
    policy = select_backend_install_policy("coconet")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "coconet", "uv", "torch-cu128", "profile",
    )


def test_heartlib_profile_matches_native_dependency_contract():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    policy = select_backend_install_policy("heartlib")
    assert (policy.installer, policy.profile, policy.policy_kind) == (
        "uv", "heartlib-torch27-cu126", "profile",
    )
    profile = tomllib.loads(resolve_profile_path(policy).read_text(encoding="utf-8"))
    assert "vector-quantize-pytorch==1.27.15" in profile["constraint-dependencies"]
    assert "pyarrow>=15,<21" in profile["constraint-dependencies"]


def test_funmusic_profile_matches_native_dependency_contract():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    policy = select_backend_install_policy("funmusic")
    assert (policy.installer, policy.profile, policy.policy_kind) == (
        "uv", "funmusic-torch27-cu126", "profile",
    )
    profile = tomllib.loads(resolve_profile_path(policy).read_text(encoding="utf-8"))
    assert profile["constraint-dependencies"] == [
        "torch==2.7.1+cu126", "torchaudio==2.7.1+cu126", "torchvision==0.22.1+cu126",
        "transformers==4.47.1", "huggingface-hub==0.25.2", "numpy==1.26.0",
        "peft==0.19.1", "deepspeed==0.19.2", "rich==13.7.1",
    ]


def test_rule_guided_profile_matches_native_torch_and_mpi_contract():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    policy = select_backend_install_policy("rule_guided_music")
    assert (policy.extra, policy.installer, policy.profile, policy.policy_kind) == (
        "rule_guided_music", "uv", "rule-guided-torch27-cu126", "profile",
    )
    profile = tomllib.loads(resolve_profile_path(policy).read_text(encoding="utf-8"))
    assert profile["constraint-dependencies"] == [
        "torch==2.7.1+cu126",
        "torchaudio==2.7.1+cu126",
        "torchvision==0.22.1+cu126",
        "numpy==1.26.0",
        "mpi4py==4.1.2",
        "mpich==5.0.2; sys_platform == 'linux'",
    ]


def test_stable_audio3_profile_matches_validated_dependency_contract():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    policy = select_backend_install_policy("stable_audio3")
    assert (policy.installer, policy.profile, policy.policy_kind) == (
        "uv", "torch27-cu126-vision", "profile",
    )
    profile = tomllib.loads(resolve_profile_path(policy).read_text(encoding="utf-8"))
    assert profile["index-strategy"] == "unsafe-first-match"
    assert profile["constraint-dependencies"] == [
        "torch==2.7.1+cu126",
        "torchaudio==2.7.1+cu126",
        "torchvision==0.22.1+cu126",
    ]
    assert profile["index"] == [
        {"name": "pytorch-cu126", "url": "https://download.pytorch.org/whl/cu126"},
        {"name": "pypi", "url": "https://pypi.org/simple", "default": True},
    ]


def test_acestep_profile_matches_validated_dependency_contract():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    policy = select_backend_install_policy("acestep")
    assert (policy.installer, policy.profile, policy.policy_kind) == (
        "uv", "acestep-torch27-cu126", "profile",
    )
    profile = tomllib.loads(resolve_profile_path(policy).read_text(encoding="utf-8"))
    assert profile["index-strategy"] == "unsafe-first-match"
    assert profile["constraint-dependencies"] == [
        "torch==2.7.1+cu126",
        "torchaudio==2.7.1+cu126",
        "torchtune==0.6.1",
    ]
    assert profile["index"] == [
        {"name": "pytorch-cu126", "url": "https://download.pytorch.org/whl/cu126"},
        {"name": "pypi", "url": "https://pypi.org/simple", "default": True},
    ]


def test_unresolved_backend_cannot_be_selected_implicitly(monkeypatch):
    import arrietty.backend_install_policy as policies

    policy = replace(
        backend_install_policy("diffsinger"), installer=None, profile=None,
        profile_sha256=None, policy_kind="unresolved",
    )
    monkeypatch.setattr(policies, "BACKEND_INSTALL_POLICIES", {"diffsinger": policy})
    assert not policy.resolved and policy.policy_kind == "unresolved"
    with pytest.raises(UnresolvedBackendInstallPolicy, match="no resolved automatic dependency policy"):
        select_backend_install_policy("diffsinger")
    with pytest.raises(ValueError, match="Unknown backend"):
        backend_install_policy("not-a-backend")


@pytest.mark.parametrize("profile", sorted(PROFILE_FILES))
def test_packaged_profile_digest_and_policy_identity(profile):
    policy = next((
        policy for policy in (
            *BACKEND_INSTALL_POLICIES.values(), *BLACKWELL_INSTALL_POLICIES.values(),
        ) if policy.profile == profile
    ), None)
    if policy is None:
        assert profile == "dac-legacy"
        filename, expected_sha256 = PROFILE_FILES[profile]
        path = Path(__file__).resolve().parents[1] / "environments" / filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha256
        return
    path = resolve_profile_path(policy)
    assert path is not None
    assert hashlib.sha256(path.read_bytes()).hexdigest() == policy.profile_sha256
    identity = policy_identity(policy)
    encoded = json.dumps(
        {key: value for key, value in identity.items() if key != "policy_sha256"},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    assert identity["policy_sha256"] == hashlib.sha256(encoded).hexdigest()
    assert policy_identity(replace(policy, policy_kind="unresolved")) != identity


def test_pip_policy_has_no_profile_path_and_still_has_stable_identity():
    policy = select_backend_install_policy("textune")
    assert resolve_profile_path(policy) is None
    assert len(policy_identity(policy)["policy_sha256"]) == 64


def test_installed_profile_fallback_binds_exact_resource_bytes(tmp_path, monkeypatch):
    import arrietty.backend_install_policy as policies

    policy = select_backend_install_policy("lada_band")
    source_bytes = resolve_profile_path(policy).read_bytes()
    fake_module = tmp_path / "absent-source" / "arrietty" / "backend_install_policy.py"
    data_root = tmp_path / "installed-data"
    installed = data_root / "share" / "arrietty" / "environments" / PROFILE_FILES[policy.profile][0]
    installed.parent.mkdir(parents=True)
    installed.write_bytes(source_bytes)
    monkeypatch.setattr(policies, "__file__", str(fake_module))
    monkeypatch.setattr(policies.sysconfig, "get_path", lambda name: str(data_root))
    assert resolve_profile_path(policy) == installed.resolve()
    installed.write_bytes(source_bytes + b"\n")
    with pytest.raises(RuntimeError, match="profile SHA-256 mismatch"):
        resolve_profile_path(policy)


def test_profile_resolution_rejects_caller_constructed_policy():
    policy = select_backend_install_policy("folkrnn")
    with pytest.raises(ValueError, match="does not match the registry"):
        resolve_profile_path(replace(policy, extra="unrelated"))
