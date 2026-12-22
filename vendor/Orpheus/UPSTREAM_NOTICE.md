# Orpheus Music Transformer — vendored source

Upstream: https://huggingface.co/asigalov61/Orpheus-Music-Transformer (`codebase/`)
Pinned revision: `568421b1d9064f0abe9b0b95467a30e585644714`

## Terms

* `TMIDIX.py` — **Apache-2.0**, Project Los Angeles / Tegridy Code; `LICENSE` is the
  tegridy-tools licence text. It embeds a partial `MIDI.py` by Peter Billam, which is
  itself published under Apache-2.0.
* `x_transformer_2_3_1.py` — a trimmed and modified copy of lucidrains' x-transformers
  2.3.1 (commit `458bc12`), **MIT**; `LICENSE-x-transformers` is that licence text.
* The weights on the hub carry `license: apache-2.0` in their card metadata.

## What is here, and why

Both files are verbatim copies. `TMIDIX` is vendored rather than replaced with
`pretty_midi` because the tokenisation depends on its specific score processing -
`augment_enhanced_score_notes` truncating onsets to a 16 ms grid, `delta_score_notes`
clipping at 255 units, `chordify_score` grouping by onset, drums sorted last - and a
re-implementation that differed in any of those would produce valid-looking tokens the
model never saw. `x_transformer_2_3_1` is vendored because the checkpoint's parameter names
are that module's, and the pip `x-transformers` has moved on since 2.3.1.

Not vendored: the Gradio app, the notebooks, `midi_to_colab_audio.py`, and seventeen of
the eighteen checkpoints.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `x_transformer_2_3_1.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `TMIDIX.py`, `x_transformer_2_3_1.py`.
