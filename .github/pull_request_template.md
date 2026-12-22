<!--
Keep each pull request focused.
Delete sections that genuinely do not apply, but do not delete a section merely
because the answer is inconvenient.
-->

## User-visible change

<!-- What changes for someone using Arrietty? One or two sentences. If nothing
     is user-visible (refactor, test-only, docs), say so explicitly. -->

## Verification performed

<!-- What you actually ran, and what it reported. Paste the relevant summary
     lines. Check only the boxes you ran. -->

- [ ] `python -m pytest tests -q`
- [ ] `python -m ruff check .`
- [ ] `python scripts/validate_workflows.py`
- [ ] `python scripts/generate_backend_docs.py --check`
- [ ] `python scripts/generate_third_party_notices.py --check`
- [ ] `python -m compileall src/arrietty`
- [ ] `npm run check`
- [ ] `npm run licenses:frontend -- --check`
- [ ] `npm run test:ui`
- [ ] `npm run build`

```
paste the relevant output here
```

### GPU verification

<!-- Required for GPU-backed changes. A graph compile or a mocked unit test is
     NOT GPU verification - do not describe one as such. If this PR touches no
     GPU path, write "not applicable" and why. -->

- Backend and model variant:
- GPU, driver, and precision:
- Training run (config + result):
- Adapter reload:
- Decoded sample:

## Compatibility impact

<!-- Saved workflows, config keys, public imports, CLI flags, server API,
     on-disk run layout. Say "none" if nothing changes, and say how existing
     saved workflows keep loading if anything does. -->

## Remaining limitations

<!-- Known gaps, unhandled cases, follow-up work. "None known" is an acceptable
     answer; silence is not. -->

## Conventions checklist

- [ ] New Python modules ≤ 400 lines, TSX ≤ 450, TS utility modules ≤ 300, CSS ≤ 400
      (or the file is a declarative registry table with no runtime logic); avoid growing already-large modules unnecessarily.
- [ ] Public imports stayed stable, through a thin facade if a module was split.
- [ ] Pure validation/configuration logic sits before I/O and subprocess control.
- [ ] Tests were added or updated for the changed behavior.
- [ ] No checkpoints, datasets, generated runs, secrets, or dependency trees are
      committed.

## Provenance

<!-- Only if this PR adds or updates an upstream snapshot, copied code, a model
     mirror, or a model asset. Otherwise write "no new upstream material". -->

- [ ] Origin, immutable revision, and redistribution terms are documented in the
      relevant `vendor/*/UPSTREAM_NOTICE.md`.
- [ ] Upstream copyright, `LICENSE`, and `NOTICE` files are retained.
- [ ] Source without an explicit redistribution license remains a local checkout
      (git-ignored), not a committed snapshot.
- [ ] `src/arrietty/manifests/*.py`, generated backend docs (`docs/backends/`), and
      `THIRD_PARTY_NOTICES.md` are updated if backend readiness, access, or
      license constraints changed.
