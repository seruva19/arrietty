# Musika — upstream notice

- Upstream: <https://github.com/marcoppasini/musika>
- Revision: `b1e6e79dd99b041935a142c19f2c785efff6f461`
- Code license: MIT, Copyright (c) 2022 Marco Pasini (`LICENSE`)
- Paper: Marco Pasini and Jan Schlüter, “Musika! Fast Infinite Waveform Music Generation,” ISMIR 2022, arXiv:2208.08706.

The vendored files are unmodified copies of the 44.1 kHz implementation. Arrietty uses a PyTorch restatement and keeps this tree as the attributed TensorFlow reference.

## External model repositories

| Component | Revision | Terms |
| --- | --- | --- |
| `marcop/musika_ae` | `4572cc3d89d024e14db630b1796c93afdf1186ff` | MIT model-card tag |
| `marcop/musika_misc` | `93a17d8e9065af30379d27fcd7e3f26b12a17d48` | MIT model-card tag |
| `marcop/musika_techno` | `e071bf014519a495004b2d56ee5dfd3700c3fe20` | MIT model-card tag |
| `marcop/musika_misc_small` | `958e0b01c6174100ccbb5cc4df55cbdf9f7354a5` | MIT model-card tag |

The cards identify SXSW music and VCTK speech as training sources but do not restate those datasets’ terms. Users should review source-data rights for their intended use.

Every HDF5 and NumPy asset is pinned by revision, byte size and SHA-256 in `src/arrietty/assets/musika.py` and verified before parsing. Representative model integrity pins are:

| Asset | SHA-256 |
| --- | --- |
| `musika_ae/enc.h5` | `e56882c9e62aa4703a6d088efc374bfc534a4a8b4f3cdc0418fab1f0da1795a7` |
| `musika_ae/enc2.h5` | `b2f2f2b2b2879ad14690b2e64eb59f3b5dc3fbffaa88b37fdf5e8735b9dad305` |
| `musika_ae/dec.h5` | `9aebbb210da611415c8e15b4bd7cc62c20d6a702169c709c3e6cc3912fb0aa84` |
| `musika_ae/dec2.h5` | `ffc4c0d6821e23247889a2252da86f9ba22ad6425d004790457e0c2e57e18c65` |
| `musika_misc/gen_ema.h5` | `2f0cb86f0bf22a568f1ef1ad5782d11543f9779069de996b81907328eeb24c8e` |
| `musika_techno/gen_ema.h5` | `582149f06f50197022758a7ca981a13164364871321ab2cf0662fc6ed7d634b0` |
| `musika_misc_small/gen_ema.h5` | `1c7591381d70fd30fdb7516bd376524e7c702d96f6d38237d40c12936f8f0f86` |

The backend supports the released `misc`, `techno` and `misc-small` variants. It duplicates mono input to stereo for encoding and computes generation windows from the selected model’s actual window length.
