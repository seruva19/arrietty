# Theme Transformer — vendored source

Upstream: https://github.com/atosystem/ThemeTransformer
Pinned revision: `5713d73bb665995f5508a8222f760b118248c9ae`

## Terms

**MIT**, for the code and for the checkpoint — the released `model_ep2311.pt` is a file
committed inside this repository, so it carries the repository's licence with no
separate weights terms to reconcile. `LICENSE` is shipped alongside this notice,
unmodified.

Nothing here constrains a trained adapter.

## What is here, and why it is vendored rather than reimplemented

* `myTransformer.py` — a **revision of `torch.nn.Transformer`**, not a wrapper around
  it. The decoder layer runs self-attention and cross-attention *in parallel* and
  combines them through a gate driven by the theme label, and the cross-attention
  receives a theme-aligned positional encoding computed from that same label. This is
  the contribution of the paper. Theme conditioning requires the gate to act on the
  intended attention branch.
* `mymodel.py` — the embedding, the positional encoding, the output layer, and the
  `temperature` / `nucleus` samplers whose exact form the released weights were tuned
  with.
* `vocab.py` — the REMI-like vocabulary, `midi2REMI`, and `REMIID2midi`. The token set
  is *constructed*, not stored: the ids depend on the order the loops in `build()` run
  in, so a reimplementation that produces the same token names in a different order
  would load the checkpoint fine and mean something else by every id.
* `randomness.py` — the seeding helper, kept so a reproduced run matches upstream's.

Arrietty's local `midi2REMI` compatibility change accepts a one-track inference
theme by treating that track as `MELODY` and iterating over the tracks that are
present. Four-track annotated training files retain their original
MELODY/BRIDGE/PIANO plus theme-info behavior.

Not vendored: `train.py`, `inference.py`, `parse_arg.py`, `logger.py`, the committed
`data_pkl/` (POP909-derived training tensors), `theme_files/` and `tempo_dict.json`.
Arrietty implements the training loop and the constrained sampler itself, in
`src/arrietty/training/themetransformer.py`, so that they can be logged, validated and
configured like every other backend. `tempo_dict.json` is downloaded at provisioning
time from the same pinned revision rather than copied here, because it is data about
POP909 rather than code.

## The architecture is a positional argument, and nothing else records it

The released checkpoint's shape appears exactly twice upstream, both times as a literal
in a script:

    myLM(vocab.n_tokens, d_model=256, num_encoder_layers=6, xorpattern=[0,0,0,1,1,1])

`mymodel.myLM`'s own defaults are `d_model=512` and `xorpattern=[0,1]*3`, neither of
which is the released model. `d_model` is caught by a shape error on load. **The xor
pattern is not**: `TransformerDecoder_Hybrid` builds every layer from the same class
(`decoder_patten = [1] * len(xor_pattern)`) and uses `xor_pattern` only to decide, at
forward time, which layers pass `mutual_exclusive=True`. So a wrong pattern loads
perfectly, trains, generates, and gates the wrong three layers. `config_themetransformer`
pins the pattern as a constant with this note attached.

(`decoder_layer_0` and `decoder_layer_2` are constructed in `myTransformer.Transformer`
and never used, because `decoder_patten` selects index 1 for every layer. That is
upstream's dead code, left in place so the vendored file stays a verbatim copy.)

`vocab.py` omits two inactive assertions and an alternative commented condition; active conditions, token ordering and upstream attribution are unchanged.
