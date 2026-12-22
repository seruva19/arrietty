# DDSP (magenta/ddsp) — upstream notice

Source: https://github.com/magenta/ddsp at commit
`cf5e62dfe5d5c80aa14761832233a2e68e840e53` (version 3.7.0), Apache-2.0;
source archive SHA-256
`3f3fd3a0c3417e14b6b552304e26db027b356545d341895970afb4dc71684fca`.
The CREPE decoding reference is `crepe==0.0.12`, MIT.

The solo-instrument checkpoints are published in Magenta's public timbre
transfer bucket under
`https://storage.googleapis.com/ddsp/models/timbre_transfer_colab/2021-07-08/`.
Their exact files and SHA-256 digests are pinned by the Arrietty asset manifest.
The bucket and archives contain no separate license statement. Arrietty treats
them as project pretrained models under the repository's Apache-2.0 terms, but
that classification is an inference from distribution. The paper identifies
the solo-violin recordings as MusOpen material; provenance for the other
checkpoint training data is not documented upstream.

This directory contains reference code and configuration from the pinned upstream source, with the documented local prose changes below. It is not
imported at runtime because upstream uses TensorFlow. Arrietty's PyTorch
implementation is in `src/arrietty/training/ddsp_timbre_runtime.py`. The optional
upstream `dataset_statistics.pkl` is not provisioned because it contains a
pickled scikit-learn object.

This project is distinct from DDSP-SVC in `vendor/DDSPSVC`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `ddsp/training/decoders.py`.

## Current redistributed identity

| File | sha256 |
| --- | --- |
| `ddsp/training/decoders.py` | `53870a198420bf893c40a614e4d093b95a1a48f2767257781a40013932a8856b` |

## Original upstream identities of locally modified files

These immutable upstream SHA-256 identities are distinct from the current redistributed-byte pins above.

- `ddsp/training/decoders.py`: `985380f933fc961f62ebb947d888b05b070ae9bf469da9bef2a693efae4b6245`
