# Giant Music Transformer — vendored source

Upstream package: https://github.com/asigalov61/giantmusictransformer
Pinned revision: `b0175dae1e5fc4ad1d96ccda510252983276211e`
Weights: https://huggingface.co/asigalov61/Giant-Music-Transformer at `2920a4b593b955186ed17f05238b0876604aa5c7`

## Terms

* `TMIDIX.py` — Apache-2.0 (Project Los Angeles / Tegridy Code); `LICENSE` is the package's
  licence text.
* `x_transformer_1_23_2.py` — a trimmed copy of lucidrains' x-transformers, MIT;
  `LICENSE-x-transformers` is that licence text.

## Why these copies and not Orpheus's

Both files exist in `vendor/Orpheus` in newer versions. They are not shared, because the
tokeniser has to be the code this model's weights were trained against: this `TMIDIX` is a
2021-era snapshot whose `advanced_score_processor` has no `apply_sustain` at all, and this
x-transformers is 1.23.2 rather than 2.3.1. Both files are verbatim.

Not vendored: `midi_processors.py`, whose two short functions are restated in
`src/arrietty/training/giantmusic_tokens.py` (it uses a relative package import that cannot be
loaded from a flat tree), the model loader, the Gradio apps and the notebooks.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `x_transformer_1_23_2.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `TMIDIX.py`.
