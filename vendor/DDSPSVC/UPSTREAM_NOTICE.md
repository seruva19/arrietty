# DDSP-SVC 5.0 — vendored source

Upstream: https://github.com/yxlllc/DDSP-SVC, tag `5.0` at `ad13f4d4725736683a7ee849aa53ffd626631a0c` (MIT, `LICENSE`).
Current upstream HEAD is a later rectified-flow model; the published pre-trained checkpoint (release 5.0 `model_0.pt`,
67,878,441 bytes, sha256 `ebe70c92c09d7d1c1fbfe631b21766ecca6afb21536fa195b0e932dd2fe12912`) fits only this tag's
`DiffusionFast` cascade (`configs/diffusion-fast.yaml`), so this tag is what is vendored.

## Terms

The code is MIT. The weights used with it carry their own terms, recorded in `src/arrietty/assets/ddsp_svc.py`: the
pre-trained cascade (author's release, training data not stated), ContentVec (MIT, through the
`lengyue233/content-vec-best` Transformers port) and OpenVPI's NSF-HiFiGAN (CC BY-NC-SA 4.0). The vocoder licence makes
every DDSP-SVC run non-commercial. `nsf_hifigan/` here is DDSP-SVC's own MIT copy of the vocoder code; nothing from the
AGPL-3.0 `openvpi/vocoders` repository is included.

## What is here

Only the modules the fast cascade's training and inference import are retained. Two
checkpoint loads in `ddsp/vocoder.py` use `weights_only=True` so caller-provided model
files cannot execute pickle globals. The table records the immutable upstream hashes;
the bounded local patch is identified separately below.

| File | sha256 |
| --- | --- |
| `LICENSE` | `b8a8375fc1a4488b679a0cdfa8d98c57a1680798ed410a5654dcc34f2298eb40` |
| `configs/diffusion-fast.yaml` | `e44902cf1cca412282cb10077266e9ad19a67c3dfc594caa42dda13855865d34` |
| `ddsp/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `ddsp/core.py` | `4e0f1281890de87b3058cceb357f65a754090d3ecd6478d227b88019f8c212e6` |
| `ddsp/vocoder.py` | `52e8628a306c72880ab15177945f425ae5e421cb7dbeb3a996e201c90f5020c4` |
| `ddsp/unit2control.py` | `27bee1e7f184a604e8fcb26c9578bab438148eacc272cf287e4e0724123429f2` |
| `ddsp/pcmer.py` | `1341668e2e17ef210891e1e14a90de6ecbfd177bae2367091f480f143cc530b7` |
| `diffusion/vocoder.py` | `f5d7b27f876384a88e4a6dab16fc32fb62c95c05f8aeaa90404b85781332b1fc` |
| `diffusion/diffusion.py` | `86c5c2fa79a7d07de73a18a7924e311373f52cc5bdadb7937a0b354173a74dcb` |
| `diffusion/naive_v2_diff.py` | `ca164675947e50ef10ba467123985ef21ef4462fbf6f0cb4f24c25e5f87a0f09` |
| `diffusion/model_conformer_naive.py` | `266a5bf580ca1e2e8fde227267ee59f63dcff6ab9844dac84478334f9273a92b` |
| `diffusion/wavenet.py` | `b163cde95a22bb69cc067242e4457484a1e49863da8969b4dea85ec32d3b1a8b` |
| `diffusion/dpm_solver_pytorch.py` | `54c5990b6c5f51604e2d74365750317e5d79a7a6ee97f863cad603d67aa18ec6` |
| `diffusion/uni_pc.py` | `3a10e9d1063452285ef7a779cf222781ee5deaff7e6066ac0520f0c9e71aaedf` |
| `encoder/hubert/model.py` | `23ea0c45a0817b5d79e5c19b94c1cf9849696b4781fc2d64a1221d4c19bc1534` |
| `nsf_hifigan/env.py` | `2afc77370655cdde057adf856b0f47f467196658a49bf762c876b071c76e824d` |
| `nsf_hifigan/models.py` | `05e6956a16716b26f9caa1c80e57f52b96cd6cb4aec5faa479e7567731bdd756` |
| `nsf_hifigan/nvSTFT.py` | `325f4dd349f486b7ba01142f9972d4fc534388a71e31320b2b9bc4170f410898` |
| `nsf_hifigan/utils.py` | `1316a7e508473651a982cf3e8b3b8eef9e06b64c268ae26901855b368a863d05` |

## Integration requirements

The released checkpoint belongs to the `DiffusionFast` cascade selected by
`configs/diffusion-fast.yaml`. `fairseq` is not required because ContentVec comes from the
MIT Transformers port; a stand-in satisfies the vendored module-level import. The optional
GPL `parselmouth` pitch path and unlicensed RMVPE weights are not offered; harvest and CREPE
use upstream's supported `F0_Extractor` interface. The runtime also registers upstream's
namespace directories explicitly so unrelated top-level packages cannot shadow them.

## Not vendored

Everything else in the tag: the pure-DDSP and `DiffusionNew` trainers and configs, the GUIs, flask APIs, ONNX export,
RMVPE, the enhancer, and the rectified-flow code of later versions. Arrietty restates preprocessing, training and
inference around these modules.

## Arrietty modifications

The checkpoint loaders differ from the immutable upstream hashes above by using
restricted tensor deserialization and validating the mapping consumed by each
model. Current local SHA-256 values are:

| File | Current local sha256 |
| --- | --- |
| `ddsp/vocoder.py` | `62e3535865ff977e770677f7a148bffcfdf274af0c7d5d80ef2d0fbfe5363a97` |
| `diffusion/vocoder.py` | `1ca170c698f301ccc9c5fc9d452242daf4f484287e1ab973951fdc08eec116c5` |
| `nsf_hifigan/models.py` | `90185de59652ef91ac2bfa3ca40a1abb2b3671ef3c6e2db1c57367192bdd8c8d` |
| `nsf_hifigan/utils.py` | `02927ccdb51b5c53c3f0065d728a8548ff20c98830a026469f5241a54e16ad03` |
