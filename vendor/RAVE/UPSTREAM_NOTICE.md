# RAVE — upstream notice

- Integrated fork: <https://github.com/victor-shepardson/RAVE>, branch `vs-ups`, revision `ab7d40d6740130f0268debbc4b6633318357ea7d`
- Original upstream: <https://github.com/acids-ircam/RAVE>, revision `f048ec4569afba7c6ba38d590be8a07b8ab24840`
- `cached_conv`: <https://github.com/victor-shepardson/cached_conv>, revision `d2da85992d030dcf1dd8ebf318c3d69753729295`
- Code license for the fork, original and bundled `cached_conv`: CC BY-NC 4.0 (`LICENSE` files)
- Weights: `Intelligent-Instruments-Lab/rave-models` at `c25a03d625840c40cd3a48779ed72f2a1947d7b4`, model-card license CC BY-NC 4.0

All integrated code and checkpoints are restricted to noncommercial use and require attribution. The collection’s organ checkpoints were trained on archive.org organ recordings. The voice checkpoint card names VCTK, VocalSet, Children’s Song Dataset, NUS-48E and attHACK. Users should review the underlying dataset terms for their intended use.

Arrietty imports the fork’s `rave/` and `cached_conv/` modules. The fork is required because the released checkpoints bind fork-specific configuration, including `freeze_encoder` and random-crop behavior. Reference copies from ACIDS-IRCAM are retained for attribution and comparison.

Supported checkpoints are `organ_archive_b512_r48000`, `organ_archive_b2048_r48000` and `voice_multi_b2048_r48000`. Each checkpoint and `config.gin` is pinned by revision, byte size and SHA-256 in `src/arrietty/assets/rave.py` and verified before a weights-only load. TorchScript exports from the collection are not provisioned because they omit the discriminator; models from the separate ACIDS page are not provisioned because that page states no license.

The organ checkpoints predate the fork’s `latent_valid_crop` buffer, so the backend retains the constructor’s no-crop value for that missing key. Compatibility handling for current SciPy includes renamed signal APIs. Arrietty also converts the one-element cutoff array supplied by `scipy.optimize.fmin` to its scalar value at the `kaiser_filter` boundary; this preserves the filter calculation while supporting NumPy versions that reject implicit conversion of non-0D arrays. The upstream `rave/pqmf.py` SHA-256 is `b7886cc8a06a50f3ffcad83ebdcd2b1abeb06635b112450939fe12e2ac72035f`; the modified bundled file is `0e4057add74337ce0aacab59c0fe9892b39f199c736cef89ef23236a0cab5ac8`.
