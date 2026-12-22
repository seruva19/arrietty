# TCSinger — upstream notice

Source: https://github.com/AaronZ345/TCSinger at commit
`aa49e529bc2c0bd4f40d9a1093817aec0a0df332`, MIT; see `LICENSE.txt`.
Weights come from https://huggingface.co/AaronZ345/TCSinger at revision
`e432855039251db5707901a3f89cd33506c1e1ac`, whose model card also identifies
them as MIT. Asset names, sizes, and SHA-256 digests are pinned in
`src/arrietty/assets/tcsinger.py`.

The authors' README prohibits synthesizing anyone's singing without that
person's consent.

This directory contains the unmodified acoustic model, style modules,
style-and-duration language model, NSF-HiFiGAN, configuration chain, and feature
code needed by the backend. Arrietty supplies the surrounding data preparation,
safe checkpoint loading, training, and generation integration. The released
checkpoint supports Chinese and English input.
