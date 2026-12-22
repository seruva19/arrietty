"""Verified publisher for the pinned official DiffSinger source tree."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import threading
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from arrietty.assets.diffsinger import _assert_unlinked, _rename_noreplace

REVISION = "4662c53a27a5ac662821eae23a7d71cfcff7356d"
ARCHIVE_URL = f"https://codeload.github.com/MoonInTheRiver/DiffSinger/tar.gz/{REVISION}"
ARCHIVE_BYTES = 2_837_544
ARCHIVE_SHA256 = "ebf3284e4bed4f25ac76ed9662878b1bbf16c28bdac6c51cc1f6367d8547b412"
ARCHIVE_MEMBERS = 175
PREFIX = f"DiffSinger-{REVISION}"
MANIFEST = "DIFFSINGER_SOURCE.json"
FORMAT = "arrietty-diffsinger-source-v1"
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
SOURCE_FILES = (('.github/FUNDING.yml', 811, 'b899c43b54e389a749cca5e95ad176aacc70d60395809be52d2737bbd4c1cd6e'),
 ('LICENSE', 1067, 'e6a03425e2e17c52d7ed74f789e9b6a076d73106ad93aa3a02ed821b671d0d4d'),
 ('configs/config_base.yaml', 712, '05a6bb344c6e27b11c19ed59641641a25ebb4a0c166e4124c58a2b3607b84b5c'),
 ('configs/singing/base.yaml', 917, '5b4800f20c3c3f1a3f99f250fdd75f6ca18099254845a0837137a5df75cbfe73'),
 ('configs/singing/fs2.yaml', 68, '343c44ff2092efdde60f654c60171c40348d6df06c09a2645a7089f6831c240d'),
 ('configs/tts/base.yaml', 1997, 'a8c5ae473b14cb4361c5f269fd6f15bd4e2ad3035578c32b7b8c6241cd857386'),
 ('configs/tts/base_zh.yaml', 93, '270eb765f36bddd90dbc19559c0646a66ffdd5c79777862b49b0d927a97e4ba9'),
 ('configs/tts/fs2.yaml', 1644, '92be4dce7d9c18bdbed1ee0bc0bce036f97404138462302d0e8c7406e5cd4bf6'),
 ('configs/tts/hifigan.yaml', 593, '34c7fbc88ee9bcdeb3a467c79603719eaac768fdf26eaffcee492b52b24b4035'),
 ('configs/tts/lj/base_mel2wav.yaml', 128, 'b71899f8d8794bd9874126a2674507e70d616eedf70de2ca785a1200e60d248a'),
 ('configs/tts/lj/base_text2mel.yaml', 400, 'e678c1639e6654b17df4d90f07f95b7b6c2f30bc12bfed62f6c0400dd1dbe648'),
 ('configs/tts/lj/fs2.yaml', 75, 'f18a8d64fae46689bf55a61fc3c86a9238b71418c35ee3b0e7d6fe9f3539987b'),
 ('configs/tts/lj/hifigan.yaml', 78, 'eb3028e5e85719da21d718b68369986f4395a51cd78d195a0eaae9cb039b34b3'),
 ('configs/tts/lj/pwg.yaml', 74, '8334b5a3356077937a4dc7e2b1c0464b05e249a55c58b1fdbcb2d784bd5f0e73'),
 ('configs/tts/pwg.yaml', 5186, 'bc2ff6adac2e69e8efcdae600ee270a4e5eedf3c9afcb566841b3fdd263d8f0e'),
 ('data/processed/ljspeech/phone_set.json', 491, 'b3df8d465da874f7aea0463cd79fcbc745c49d11a4df1a1e9f5dc411c7893e0e'),
 ('data_gen/singing/binarize.py', 17411, '0167ea466f528455bad61e31d7f1ea19291e6a1c6de36ef2be13de749149c547'),
 ('data_gen/tts/base_binarizer.py', 9284, '5eb4f29a47c186b34b3be4ebf547afd60639639688917abb741b3cd94fe368b5'),
 ('data_gen/tts/bin/binarize.py', 520, 'b3c4f0240bc98277c4f61c3f4c7eef483e02c49f1fb2ba94b29d07b77d8f8c79'),
 ('data_gen/tts/binarizer_zh.py', 2238, 'bcc8c614a56d09f5273a6c997d2b003c83d93759a69bc900f4af83864cec38a4'),
 ('data_gen/tts/data_gen_utils.py', 13023, 'a5f06e5f2de6084026fac7cd76866cad746b6d8264100a7cc43937dac2ce070a'),
 ('data_gen/tts/txt_processors/base_text_processor.py',
  181,
  'd7305828b6f5596544c95090b889014c24fd87bf21940ef606072536e1be0eb7'),
 ('data_gen/tts/txt_processors/en.py', 2497, 'b681e438e4493d309612f484f3dacee2c0190beefa3a97fc912342aa83208724'),
 ('data_gen/tts/txt_processors/zh.py', 1664, '4c4adc7d79c9bdac82c69baf601891e60c707ceeb2b63ee5e1cd66a08c2a4873'),
 ('data_gen/tts/txt_processors/zh_g2pM.py', 2696, 'cf3139456abac8d287c9d30f341d7b313604dd96cf6f0ec48c83d937e869b22c'),
 ('inference/svs/base_svs_infer.py', 11983, 'c99f24d7288bcafdbb049f785396de5e8b07248d7f499d052e5cdcd31cf771df'),
 ('inference/svs/ds_cascade.py', 3001, '9bce5232cf9621e54090d4210d9404e200472acf5f2e886377e576683fae5a6f'),
 ('inference/svs/ds_e2e.py', 3607, '290fa65f139411b623a09de2f228ff58bbcc099aa2d42e35d858cb477b97c5a6'),
 ('inference/svs/gradio/gradio_settings.yaml',
  2410,
  '63c5df84c75a049abe880a49bef140fab3ed24df6988999be955885828918d1c'),
 ('inference/svs/gradio/infer.py', 3999, '54ccfee9af3a36ee96d71ffcd65c95f7607f03372776414a1e71dba7af79d46d'),
 ('inference/svs/opencpop/map.py', 416, '91c05615701ee4be07c2a5c8ceadcb872249e5ef7cd3294aa7d5d16a958742e2'),
 ('modules/__init__.py', 0, 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
 ('modules/commons/common_layers.py', 26404, '8a8a245cc9e3fd84d676a6d2ba1cdba703f547a9ae2269f3f38e7ab510ab0f4e'),
 ('modules/commons/espnet_positional_embedding.py',
  3973,
  '0eb94fed4e0818ba11da63b24990743bd33505a38c60a20541e55389ed462a6f'),
 ('modules/commons/ssim.py', 14141, '18aeb374fab2685518779972a0bcf7ed0feb3c12e796dcd26aed7bc1b16b8bbe'),
 ('modules/diffsinger_midi/fs2.py', 5274, '436e7df351c805e64aec58a34ef0709036ba54c39cced14b0121c1b13c85792f'),
 ('modules/fastspeech/fs2.py', 11660, '67c556a721638c727da7b9de37ee411363889be36f46b619c42453796360eb85'),
 ('modules/fastspeech/pe.py', 5538, 'ac66c458e93f71bfff1041b89437a14d1d63ff60c4dace4cbc121c6487e236b5'),
 ('modules/fastspeech/tts_modules.py', 14933, '8412f14fdff4b176c96979b124899ea9bdcfbcf376d68ee7d754acdbb06776de'),
 ('modules/hifigan/hifigan.py', 13635, '085fdb0d28baa1f879a09f94566c0c82c479bfb82351cede2702948d98176c76'),
 ('modules/hifigan/mel_utils.py', 2855, '60897d7091975b2afcc51992c5b2fec781dc4945ad262b3798488ff6c15c1038'),
 ('modules/parallel_wavegan/__init__.py', 0, 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
 ('modules/parallel_wavegan/layers/__init__.py',
  202,
  '3c1aef728641ac4bea49b9e03633c5f98728017455a5ab69d171f3e90d8aa6a4'),
 ('modules/parallel_wavegan/layers/causal_conv.py',
  1771,
  'f33ae3f379f31f8c795ee68caa1eb3788e8e1812282a9e3de35d31c8b65d04f5'),
 ('modules/parallel_wavegan/layers/pqmf.py', 4252, '8b712ad9494c6bc7875af4471b27cdd844d93b39862d34d257d3c10074737f40'),
 ('modules/parallel_wavegan/layers/residual_block.py',
  4425,
  '127f31e9bbd8e4772d4d04d276319d67a8441fe2de2463508d24d5872728bb89'),
 ('modules/parallel_wavegan/layers/residual_stack.py',
  2968,
  '8c7863bf9c5e8286dfe4e93032c2cda07b03e0960f4e5b79a89d2e200ae102a0'),
 ('modules/parallel_wavegan/layers/tf_layers.py',
  3853,
  'db49e654e6de00bd4d929a860c414b312252630e03da3d9b1a9b0be80916635a'),
 ('modules/parallel_wavegan/layers/upsample.py',
  6474,
  'cdb2c1e4fe9584c164d69931da4a50f681f060234b12b9a739e6ba2b36404a4f'),
 ('modules/parallel_wavegan/losses/__init__.py',
  33,
  'd62cd86a5ac87faaa367d7b2b6a1b247376d9833a3d0d66f23502fad3dc271d0'),
 ('modules/parallel_wavegan/losses/stft_loss.py',
  4928,
  'fdb7e65ee2e01e44c0e51d67f24b3133788723ad395c3b3f8561154b3684b174'),
 ('modules/parallel_wavegan/models/__init__.py',
  70,
  'e89ecf0f3c18bbaf31b83fac321a4ac4c5eddabb14af8a9296a688fc06f1ae62'),
 ('modules/parallel_wavegan/models/melgan.py',
  16573,
  '2d536d04416cb68a4bd0317b649808d7fa9221b8204942ef97cd5b27cb217090'),
 ('modules/parallel_wavegan/models/parallel_wavegan.py',
  16475,
  '87e9ca0758215c63806d210d21d6f910ce9355f7a92ca3917f8bef6440a22a59'),
 ('modules/parallel_wavegan/models/source.py',
  21259,
  'cf4b019ab6647c53eae6b0f3e85062d91620a71d390ac43c6cc2f87a031642d4'),
 ('modules/parallel_wavegan/optimizers/__init__.py',
  63,
  '1f7b9143401f9b5c6fc2d1cd2184becf9ddcebaae930e1951d717da83d5a056e'),
 ('modules/parallel_wavegan/optimizers/radam.py',
  3386,
  '88eac52b803c56c3527aa0cc48cc89340152e2f1bcdfbb587a3384a0e5a59c33'),
 ('modules/parallel_wavegan/stft_loss.py', 3404, '2c85d913337d0a2270290b4b8d38319e1efee63636a267a36bf2a8f1d92478e4'),
 ('modules/parallel_wavegan/utils/__init__.py', 29, 'acdf2f9a668a873753ccd5b67667415f695c36c79d63e12cece72c012f1b7c2b'),
 ('modules/parallel_wavegan/utils/utils.py', 4750, '08c8026127425f6d99081c484b2c90f30117d887ce9dc936bb8fd3d4ed05eafd'),
 ('resources/apply_form.md', 1084, 'a745e7ed51e6957a17171511a095458a295c6bb9a50689df7abebd92748a8c45'),
 ('resources/diffspeech-fs2-1.png', 202692, 'ecda8ae08a04074e0c820eceb4de9097854db821b94f6efc437ca28226334c87'),
 ('resources/diffspeech-fs2-2.png', 145505, '2686b414c87a7ff5f9f556ebcdbbf68cc52addcf688059a352110777328fdb9d'),
 ('resources/diffspeech-fs2.png', 218998, '9d149c707b2d08b3e5c9fe207a90483ad73ab849718b3843768d0c3868045e4c'),
 ('resources/model_a.png', 55023, '1bac87a7f8aebf4ed87490a7945bc18ee97a5416d324a0fa497eb2675d34e387'),
 ('resources/model_b.png', 178518, '9b416b795c1327eadf4348e5fd94b05ad1263262b24fd9e19a0f56b7b9b29c37'),
 ('resources/tfb.png', 218539, 'f5929db7ae3256eadd1aebd7a4ef1c446acf07c5c961f5c0b083326822013cd5'),
 ('tasks/base_task.py', 11952, '21170a608094957e0668b15f0bdfbca2a9319e423d974ccda3208b7e94885ee4'),
 ('tasks/run.py', 371, '799aeb55396d00e8ced182ff4a1be8ffd662f88ec89b3119609ee44a48f05c10'),
 ('tasks/tts/fs2.py', 24116, '87c0ee76e9c60e7e24c438c65020dfbe1570c4f5f50f76aa0dd520c50c2ef73f'),
 ('tasks/tts/fs2_utils.py', 7251, '6cfbd768d48d3170e383b07176606903e73a53c8e88b618c25d22fb6bf28befd'),
 ('tasks/tts/pe.py', 6153, 'e4774d78f77dc90303c99fbd4535aba7027ef29262d1247c0054fdc56cabda19'),
 ('tasks/tts/tts.py', 4709, '518899bc2c77f74730d19404b2153d9f285d8098b42cf1ae2c00d7b3cf6cdcf4'),
 ('usr/__init__.py', 0, 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
 ('usr/configs/base.yaml', 462, 'a2d5b9cad8eeafe2e7b5287ac4e8d2dde0d5a1d721fd11996de12177a2a1728d'),
 ('usr/configs/lj_ds_beta6.yaml', 2231, 'c6bc857ba04ac2cd0baee807b3534bf4268a3128b96ad6a41edcfab2fb57ecc6'),
 ('usr/configs/lj_ds_pndm.yaml', 280, '951338cbf28619dfc269ccbcff8b3ce7d664d1e5c9bed43a8fb444c06879d8b3'),
 ('usr/configs/midi/cascade/opencs/aux_rel.yaml',
  1353,
  '3972edf96bed756fbe2c4a05784ec906a6f94becaa69421f1c78fdc388058392'),
 ('usr/configs/midi/cascade/opencs/ds60_rel.yaml',
  825,
  '0274450be9ab5bc6b548be5499cd0a7697db17617fc3059345c1ceab461a491c'),
 ('usr/configs/midi/cascade/opencs/opencpop_statis.yaml',
  1970,
  'd404cf02d3c79aca58339893257faa5d61e93aa195cc1ad2f59e1521bd51ffce'),
 ('usr/configs/midi/e2e/opencpop/ds1000.yaml', 868, 'ba8ea69d5dce73dc0037514983b78fecdb695a7f88be381825fd6feeb645083f'),
 ('usr/configs/midi/e2e/opencpop/ds100_adj_rel.yaml',
  792,
  '3e66b1faef1662064e27883a26b1a350b82bd4e1a17a7d1c6534489c8f73e49f'),
 ('usr/configs/midi/e2e/popcs/ds100_adj_rel.yaml',
  788,
  'cf7ff10e3537474a5d1a8fbe1bebc3720cd3d41ae1f505da9d72ffcb7a179aed'),
 ('usr/configs/midi/pe.yaml', 454, 'e956885e30ad09f10091a9f7d1c316d9304d3d9a536793acbe7f9b66ed4d339d'),
 ('usr/configs/popcs_ds_beta6.yaml', 2739, 'f63ccdf2b074a2871b35cec08b4a16eb78f1fbfcc4b167d416c92e2d7b4241fe'),
 ('usr/configs/popcs_ds_beta6_offline.yaml', 323, '799ec5731b03a0fb91cadb24adb9752cc3916f5ead5b42224d72092105a7cfaf'),
 ('usr/configs/popcs_fs2.yaml', 928, '589ea7dc59019eb2e95e99069574140ce69bfcac7c90f6b56771f52a0cf947c9'),
 ('usr/diff/candidate_decoder.py', 3789, '4d5ab7b00195289420989e963cf11660b3bb1b99b7c7b596b9a9cdfa2a12fa08'),
 ('usr/diff/diffusion.py', 12137, '05bbe4179a56948991c56ebd67955091307c7eb4d3cc7c17e519d9cfcc244004'),
 ('usr/diff/net.py', 4361, 'cfb382db9781890f1cad2c6c626cc0d6f2bfae111d926cf65bf6d97379672942'),
 ('usr/diff/shallow_diffusion_tts.py', 13856, '46aca1318b3c0afd5869aa773d86fcb65887adda9145a45776844911d72eab84'),
 ('usr/diffsinger_task.py', 22732, 'c642f318b96b0da99d20462c07d2d514279182d4b2611ad5969694a298fbe124'),
 ('usr/diffspeech_task.py', 5388, 'a644f1a47e6d4aa68a04e6ac1335bed69c7c5fb8024a00ea9a818bcb2f455962'),
 ('usr/task.py', 3484, 'e9cdc4005068d5409fc39e11cf15c1ee0d17b221858c90eb5dee0a5d0cf44026'),
 ('utils/__init__.py', 8094, '73444fa988e3e55dbf17ca4f0e94749379cfad63b77cee9815a75e2f72390086'),
 ('utils/audio.py', 1559, '8eb1019906bdd3ef99e9c1408fe9c8022b4bb9b44d600f7f9cd51a8c1e5d9a4e'),
 ('utils/cwt.py', 4340, 'c3c4e9bae96944d97d9163dd0b4bf19ee7c41d4f9715aa8f73813840b5a2625f'),
 ('utils/hparams.py', 4504, '2cca4be553b473bba4f2333f746892b0443f57dcbec67b70c810716a6e6ea435'),
 ('utils/indexed_datasets.py', 2198, '8432b269819cc52ec9db147e25868d480277a103bdd7dec9698176941c7fa630'),
 ('utils/multiprocess_utils.py', 1710, 'f47939cba859525cc26c2a71b540c9fef7f09fa44cccb0ef255a9802d5efa802'),
 ('utils/pitch_utils.py', 2178, '10379372c1398fc40d064dd4f0d9424cd5a7d6c9e7e1d38eac7131458853fff4'),
 ('utils/pl_utils.py', 63736, 'a240b43622d81bd5ff22fbaa7bdd680d4891ef6e0f30e11b20ca793c0ceeb64f'),
 ('utils/plot.py', 1830, 'd3e39e62a032c076355646ab4fa5f398dae8d417ef70b4cf2fe2b265bc23a986'),
 ('utils/text_encoder.py', 10196, '0ea82380e2dfc19335a9bc05914c64181b97443b1a7f51050483d9314636fdab'),
 ('utils/text_norm.py', 28679, '4632c20d4117e6a2970607427c02c8b607b1fb56d9648321a8b378fe08a17272'),
 ('utils/training_utils.py', 976, 'a16665fe37f9369bb9aa01ea94be796369fb5f807770949a28a4f0c5f5581e91'),
 ('utils/tts_utils.py', 760, '23fe16cfb4ffbd19fd66b8b2315311811820fedc25aaec2f0641c851e4c4a99e'),
 ('vocoders/__init__.py', 29, '2b48917626b83f86ca20eca8bb3a65c414872d84aee8ad4dc42f887bc65aa9a7'),
 ('vocoders/base_vocoder.py', 841, '78629abe9adac2b18ac95e3487532dc182c944f35dd107ae9d9bd141c721eda7'),
 ('vocoders/hifigan.py', 2871, 'b63cab30f4d84d8b0f5760d157a3589b6e945c904819f70e97a84e99f85bc87a'),
 ('vocoders/pwg.py', 5604, '0a6577d422823fdf7de76f431130c7d5174ef069129e42325804ec6627a102e8'),
 ('vocoders/vocoder_utils.py', 516, '8d7e5ffbb4c21b02bc9dbb0ff081084055bf3f118f15ec56e447c0c1f47c77be'))


class SourcePublicationTerminated(RuntimeError):
    pass


@contextmanager
def _cooperative_sigterm():
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGTERM)

    def terminate(_signum, _frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SourcePublicationTerminated("DiffSinger source publication terminated by SIGTERM")

    signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def managed_source_dir(checkpoints_dir: Path) -> Path:
    return Path(checkpoints_dir) / ".diffsinger-managed" / "source"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_diffsinger_source(root: Path) -> dict[str, str]:
    root = Path(root)
    manifest_path = root / MANIFEST
    manifest_meta = os.stat(manifest_path, follow_symlinks=False)
    if not stat.S_ISREG(manifest_meta.st_mode):
        raise RuntimeError("DiffSinger source manifest must be a regular file")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Invalid DiffSinger source manifest: {exc}") from exc
    if payload.get("format") != FORMAT or payload.get("revision") != REVISION or payload.get("archive_sha256") != ARCHIVE_SHA256:
        raise RuntimeError("DiffSinger source manifest identity mismatch")
    expected = {name: (size, digest) for name, size, digest in SOURCE_FILES}
    if payload.get("files") != [{"path": n, "bytes": s, "sha256": h} for n, s, h in SOURCE_FILES]:
        raise RuntimeError("DiffSinger source manifest inventory mismatch")
    actual = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise RuntimeError(f"DiffSinger source contains a link: {path}")
        if path.is_file():
            actual.append(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise RuntimeError(f"DiffSinger source contains a non-regular entry: {path}")
    if sorted(actual) != sorted([*expected, MANIFEST]):
        raise RuntimeError("DiffSinger source contains missing or unreviewed files")
    for name, (size, digest) in expected.items():
        path = root / name
        if path.stat().st_size != size or _sha256(path) != digest:
            raise RuntimeError(f"DiffSinger source file identity mismatch: {name}")
    return {"root": str(root), "revision": REVISION}


def _safe_member(member: tarfile.TarInfo) -> str | None:
    name = member.name.rstrip("/")
    parts = PurePosixPath(name).parts
    if not parts or parts[0] != PREFIX or any(p in {"", ".", ".."} for p in parts):
        raise RuntimeError(f"Unsafe DiffSinger source archive member: {member.name}")
    if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
        raise RuntimeError(f"Unsupported DiffSinger source archive member: {member.name}")
    return "/".join(parts[1:]) if len(parts) > 1 else None


def _publish_here(root: Path, opener: Callable[..., Any]) -> dict[str, str]:
    root = Path(root).absolute()
    _assert_unlinked(root.parent)
    if root.is_symlink():
        raise RuntimeError(f"DiffSinger source root must not be a link: {root}")
    if root.exists():
        return verify_diffsinger_source(root)
    parent = root.parent
    parent.mkdir(parents=True, exist_ok=True)
    meta = parent.stat()
    if not stat.S_ISDIR(meta.st_mode) or meta.st_uid != os.geteuid() or meta.st_mode & 0o077:
        raise RuntimeError(f"DiffSinger source publication parent must be owned mode-0700: {parent}")
    nonce = uuid.uuid4().hex
    stage = parent / f".{root.name}.source-{nonce}"
    identity: tuple[int, int] | None = None
    archive_path = stage / ".source.tar.gz"
    terminal_state = "failed"
    terminal_detail: str | None = None
    try:
        stage.mkdir(mode=0o700)
        identity = (stage.stat().st_dev, stage.stat().st_ino)
        request = urllib.request.Request(ARCHIVE_URL, headers={"User-Agent": "Arrietty-DiffSinger-source/1"})
        digest = hashlib.sha256(); total = 0
        with opener(request, timeout=120) as response, archive_path.open("xb") as output:
            while True:
                block = response.read(4 * 1024 * 1024)
                if not block: break
                total += len(block)
                if total > min(MAX_ARCHIVE_BYTES, ARCHIVE_BYTES): raise RuntimeError("DiffSinger source archive exceeds pinned size")
                digest.update(block); output.write(block)
            output.flush(); os.fsync(output.fileno())
        if total != ARCHIVE_BYTES or digest.hexdigest() != ARCHIVE_SHA256:
            raise RuntimeError("DiffSinger source archive identity mismatch")
        pins = {name: (size, sha) for name, size, sha in SOURCE_FILES}
        found = set()
        with tarfile.open(archive_path, "r:gz") as bundle:
            members = bundle.getmembers()
            if len(members) != ARCHIVE_MEMBERS: raise RuntimeError("DiffSinger source archive member count mismatch")
            for member in members:
                relative = _safe_member(member)
                if relative not in pins: continue
                if relative in found: raise RuntimeError(f"Duplicate DiffSinger source member: {relative}")
                found.add(relative); target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                source = bundle.extractfile(member)
                if source is None: raise RuntimeError(f"Unreadable DiffSinger source member: {relative}")
                data = source.read(pins[relative][0] + 1)
                if len(data) != pins[relative][0] or hashlib.sha256(data).hexdigest() != pins[relative][1]:
                    raise RuntimeError(f"DiffSinger source member identity mismatch: {relative}")
                with target.open("xb") as output: output.write(data); output.flush(); os.fsync(output.fileno())
        if found != set(pins): raise RuntimeError("DiffSinger source archive lacks required inventory")
        archive_path.unlink()
        payload = {"format": FORMAT, "revision": REVISION, "archive_sha256": ARCHIVE_SHA256,
                   "source_license": "MIT", "files": [{"path": n, "bytes": s, "sha256": h} for n,s,h in SOURCE_FILES]}
        manifest = stage / MANIFEST
        with manifest.open("x", encoding="utf-8") as output: json.dump(payload, output, sort_keys=True, separators=(",", ":")); output.flush(); os.fsync(output.fileno())
        if (stage.stat().st_dev, stage.stat().st_ino) != identity: raise RuntimeError("DiffSinger source staging identity changed")
        parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            _rename_noreplace(parent_fd, stage, root)
        except FileExistsError:
            terminal_state = "concurrent_valid_winner"
            return verify_diffsinger_source(root)
        finally:
            os.close(parent_fd)
        terminal_state = "published"
        return verify_diffsinger_source(root)
    except BaseException as exc:
        terminal_detail = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        removed = False
        if identity is not None and stage.exists() and (stage.stat().st_dev, stage.stat().st_ino) == identity:
            shutil.rmtree(stage)
            removed = True
        receipt = parent / f".diffsinger-source-receipt-{nonce}.json"
        receipt_body = json.dumps({
            "format": FORMAT, "revision": REVISION, "state": terminal_state,
            "detail": terminal_detail, "owned_stage_removed": removed or not stage.exists(),
        }, sort_keys=True, separators=(",", ":"))
        with receipt.open("x", encoding="utf-8") as output:
            output.write(receipt_body)
            output.flush()
            os.fsync(output.fileno())


def publish_diffsinger_source(root: Path, *, opener: Callable[..., Any] = urllib.request.urlopen) -> dict[str, str]:
    root = Path(root).absolute()
    if threading.current_thread() is not threading.main_thread() and opener is urllib.request.urlopen:
        completed = subprocess.run([sys.executable, "-m", "arrietty.diffsinger_source", "--publish", str(root)], capture_output=True, text=True)
        if completed.returncode: raise RuntimeError("DiffSinger source subprocess failed: " + (completed.stderr.strip() or completed.stdout.strip()))
        return json.loads(completed.stdout)
    with _cooperative_sigterm():
        return _publish_here(root, opener)


def _main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] != "--publish": return 2
    if sys.platform.startswith("linux"):
        import ctypes
        libc=ctypes.CDLL(None,use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0,0,0) != 0: raise OSError(ctypes.get_errno(), "prctl")
        if os.getppid()==1: raise RuntimeError("DiffSinger source parent exited")
    print(json.dumps(publish_diffsinger_source(Path(sys.argv[2])), sort_keys=True, separators=(",", ":")))
    return 0

if __name__ == "__main__": raise SystemExit(_main())
