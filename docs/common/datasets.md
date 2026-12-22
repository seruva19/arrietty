# Datasets and included fixtures

Backend pages and graph nodes define the required dataset fields. By default,
relative paths in CSV manifests resolve from the manifest directory. When
**Dataset Source > Audio Dir Override** is set, relative audio paths resolve
from that directory instead; if a nested relative path is absent there, the
resolver can use a matching basename in the override directory. Paths in YAML
configurations resolve relative to the YAML file. Backend pages may document
additional path rules. Included manifests and media are format examples unless
a page explicitly identifies them as a usable training dataset.

See [Preference datasets and audio rewards](preferences.md) for paired reviews, binary feedback and automatic candidate ranking. For CLI manifest helpers, use `arrietty build-manifest`, `arrietty validate-manifest`, `arrietty validate-dataset`, and `arrietty build-dataset-json`; in Studio, the **Music Dataset Preparation** (`music_preparation`) node handles host stereo normalization and chunking.

## folk-rnn fixture

`datasets/folkrnn/cc0-example-v1.txt` contains two short original token sequences
for exercising the folk-rnn data path. It is not a quality training corpus.
The file is UTF-8, uses whitespace-separated folk-rnn v2 tokens, separates tunes
with a blank line, and contains only tokens from the pinned checkpoint vocabulary.

The authors dedicate the sequences to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

SHA-256: `55d8f0b223b921037334882b357f7640d91ec3c0d356944906452e350162a7a2`

## Reusable dataset snapshots

With a CSV manifest and `dataset.preprocess_steps`, add to the run YAML:

```yaml
dataset:
  snapshot_cache_dir: cache/dataset-snapshots  # null/unset disables snapshots
  snapshot_reuse: true                        # default
  snapshot_rebuild: false                     # default
trainer:
  precompute_cache_dir: cache/precompute
```

Keep snapshot and model precompute caches disjoint, even when precompute is off;
precompute flags are independent, and run directories must be outside the store.

With reuse enabled and rebuild off, a matching intact generation can be reused.
Bound input bytes or preprocessing policy changes create a new identity; code
and dependency tokens also contribute. Corrupt/incomplete generations are skipped.
For eligible plans, `snapshot_reuse: false` or `snapshot_rebuild: true`
forces a new generation; old generations remain and later hits may select an older match.

Snapshot CSVs reference frozen audio and supported assets; do not move or modify
generations. Plans with path-sensitive filters after audio transforms run uncached
to preserve ordinary filtering results.

Tensor/external formats, unhandled references and uncovered validators can run
uncached (and may still fail). The report includes nested `snapshot.status` and
`snapshot.reason` fields plus a top-level `prior_report_ref` pointing to the
original execution report.
