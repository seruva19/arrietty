# SongComposer — upstream notice

Code source: https://github.com/pjlab-songcomposer/songcomposer at commit
`86c1deec706aaa9195dde8bf4fbc107c6a6b21c2`, Apache-2.0.

Model sources:

- https://huggingface.co/Mar2Ding/songcomposer_sft at revision
  `75d57fddaa46ed9a54546fb612c96bc0b1b79572`.
- https://huggingface.co/Mar2Ding/songcomposer_pretrain at revision
  `495ac2e0b414f918aee3a81d64598d1d84b40895`.

Both model cards identify the release as Apache-2.0. The upstream code license
is retained as `LICENSE`.

The checkpoints use custom Transformers model code. This directory contains the
Python files copied from the pinned revisions. Before loading,
Arrietty checks every allowed custom-code file against its expected SHA-256
digest and rejects additional or changed Python files. The integration rebuilds
derived rotary buffers, applies the checkpoint's tokenizer compatibility fix,
sets the required maximum length explicitly, and uses cache-free generation for
the legacy cache interface.

The Gradio demo, notebooks, fine-tuning scripts, and unused image-generation
components are not vendored. The reviewed model copies also omit their unused
Pillow, torchvision, and CLIP vision imports and helpers; the symbolic model and
its PLoRA layer are retained. The PLoRA reset initializes the inherited linear
parameters and its low-rank matrices using the layer's declared parameter names.
Arrietty also removes inactive commented projection and image-encoder alternatives from `pretrain/modeling_internlm2.py` and `sft/modeling_internlm2.py`; active PLoRA behavior is unchanged.

Inactive debugger, special-token and image-mask assignment comments are omitted
from both model copies. The expected hashes in `songcomposer_runtime.py` pin
the redistributed bytes. They do not establish executable equivalence with the
original model source. Comment removals preserve executable code relative to the
redistributed copies.
