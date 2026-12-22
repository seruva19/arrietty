# VampNet — upstream notice

- Upstream: <https://github.com/hugofloresgarcia/vampnet>
- Revision: `72e2675790091fe28ecfd8391303a46b25a703db`
- Code license: MIT, Copyright © 2023 Hugo Flores García and Prem Seetharaman (`LICENSE`)
- Weights: `hugggof/vampnet` on Hugging Face, CC BY-SA 4.0

The retained runtime also includes the Lyrebird Audio Codec source needed by
the released codec checkpoint:

- Upstream: <https://github.com/hugofloresgarcia/lac>
- Revision: `7761206878d1fba79aad314a38f975e9589af0a4`
- Code license: MIT, Copyright © 2023 Descript (`lac/LICENSE`)

Share-alike applies to adapted weights. Arrietty records these terms in adapter metadata so they remain associated with the artifact.

The retained source contains the model, masking helpers and scheduler. The upstream
package initializers, interface, default-model markers and optional application modules
are retained for provenance but are not executed by the supported runtime. The Gradio
application, experiments and upstream training scripts are omitted.

The released checkpoint uses the pinned Lyrebird Audio Codec architecture with
44.1 kHz audio, 14 codebooks and hop size 768. Arrietty applies PEFT adapters to
the released VampNet transformer; the upstream `loralib` matrices remain outside
the saved PEFT adapter.

`SOURCE_MANIFEST.json` binds both redistributed source revisions and their MIT
license files to exact bytes. Arrietty loads the Python entries directly from
those verified source bytes and does not use adjacent bytecode caches. The LAC
package initializers reference optional training modules outside this runtime
subset, so the loader creates verified package namespaces and imports only the
retained codec modules.

`lac/nn/layers.py`, `vampnet/control.py` and `vampnet/modules/layers.py` contain
comment or whitespace changes; their executable syntax trees match the pinned source
versions. The manifest records separate upstream and redistributed sizes and SHA-256
digests for all three files. The upstream revisions and license terms are unchanged.

Model files are fetched from their pinned Hugging Face revisions and verified against the pinned sizes and SHA-256 values in `src/arrietty/assets/vampnet.py` before conversion or loading.
