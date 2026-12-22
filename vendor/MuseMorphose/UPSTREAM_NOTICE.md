# MuseMorphose — upstream notice

- Upstream: <https://github.com/YatingMusic/MuseMorphose>
- Revision: `069570279db65ffb3914ca9aacab8061badfacb3`
- Code license: MIT (`LICENSE`)
- Released checkpoint: [Zenodo record 5119525](https://zenodo.org/record/5119525), CC-BY-4.0
- Checkpoint integrity: 359,717,524 bytes; SHA-256 `180b37f72f144f2dfafd2ece12bd092947861f1e75bc148facf3c282c65c10a0`

Attribution is required for derivatives of the released checkpoint.

The retained source includes the model, configuration, REMI vocabulary and split metadata, attribute computation, MIDI conversion and upstream training references. The upstream package uses flat imports and has no installable distribution, so Arrietty loads the pinned tree with its directory temporarily on `sys.path`.

Arrietty imports `MuseMorphose`, the bar-level rhythmic-intensity and polyphony attributes, and the REMI-to-MIDI conversion. The decoder uses fused `nn.MultiheadAttention.in_proj_weight`; adapters therefore target compatible output and feed-forward projections. Model input is bar-structured REMI data with explicit rhythmic-frequency and polyphony classes.

Arrietty removes inactive device alternatives from `utils.py` and debug comments from `dataloader.py`; active device selection, dataset behavior and the executable example are unchanged.
