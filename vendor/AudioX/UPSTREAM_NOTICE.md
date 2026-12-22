# AudioX — vendored upstream snapshot

- **Upstream project:** AudioX
- **Upstream URL:** https://github.com/ZeyueT/AudioX
- **Pinned revision:** `3bdfb7081636b9e62224039e37dadaa264dc781f`
  (recorded in `src/arrietty/assets/vendor.py`)
- **License:** Creative Commons Attribution-NonCommercial 4.0 International,
  retained at `LICENSE`.

Arrietty uses the importable `audiox/` package with separately provisioned,
digest-verified model assets. The bundled source does not download model
weights implicitly.

`UPSTREAM_MANIFEST.json` records both the pinned upstream byte identity and
the redistributed byte identity for every bundled source file, and identifies
each compatibility modification.

The video reader imports its optional `decord` dependency only when callers
request video decoding. Arrietty's supported AudioX Base path is text-only and
supplies explicit zero video tensors.

The MotionFormer architecture configuration remains available for inference.
Its upstream training checkpoint and dataset paths are blank because callers
must supply their own paths when using the standalone training workflow.

The source revision, source license, and model-asset trust boundary are
independent. The license terms apply to use and redistribution of this source;
model assets may carry additional terms from their publishers.

`audiox/data/utils.py` omits three inactive debug print comments; active crop behavior is unchanged.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `audiox/models/mmdit.py`, `audiox/models/synchformer/motionformer.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `audiox/models/factory.py`, `audiox/inference/sampling.py`.
