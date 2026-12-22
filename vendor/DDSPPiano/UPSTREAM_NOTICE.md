# DDSP-Piano — upstream notice

- Upstream: <https://github.com/lrenault/ddsp-piano>
- Revision: `e868b7ccd3fe31b39132048a72561d7fcf1b465f`
- Source archive SHA-256: `f3f06c1e84b901955adc6edf427b342ea28850bde0ba1d93253108f7cf4490a9`
- Code license: Apache-2.0, L. Renault / IRCAM (`LICENSE`)
- MIDI-reading reference: `note_seq==0.0.5`, Apache-2.0; wheel SHA-256 `6f47066641c277effd4cc88b93154b3eb45fd4d647760a2338b58ce82af87eb9`
- DDSP dependency reference: magenta/ddsp revision `cf5e62dfe5d5c80aa14761832233a2e68e840e53`; see `vendor/DDSP/UPSTREAM_NOTICE.md`.

Arrietty restates the TensorFlow model in PyTorch. The vendored source is retained as the attributed implementation reference and is not imported by this backend.

## Checkpoint

The `v2` checkpoint is committed in the Apache-2.0 repository with no separate weight license. It was trained on MAESTRO v3.0.0, whose recordings and MIDI are CC BY-NC-SA 4.0. Upstream does not state whether those dataset terms constrain the checkpoint; Arrietty therefore treats commercial use as conditional.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `ddsp_piano/model_weights/v2/ckpt-225000.index` | 21,577 | `9628c42a43aacb68d8eccf1ebf19e496b86a25d30fc575f7d97033674cf51982` |
| `ddsp_piano/model_weights/v2/ckpt-225000.data-00000-of-00001` | 4,198,370 | `f5e3f10c26cb66aeee35d21b3b2744223ab98938741d1734cb79034d715a28f3` |
| `ddsp_piano/configs/maestro-v2.gin` | 5,408 | `5e7451ce02ef7f03f3c504a4ed50a5bbe04432381a46021f97b34d044a39e1ce` |

The backend uses the v2 architecture and the checkpoint’s legacy Adam state. MIDI conditioning includes note timing, velocity, instrument identity and controller-change inputs. Sustain is reflected in note duration; controller channels represent change events rather than a held pedal level.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `synthesize_midi_file.py`.
