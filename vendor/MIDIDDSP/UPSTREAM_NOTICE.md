# MIDI-DDSP — upstream notice

- Upstream: <https://github.com/magenta/midi-ddsp> (archived)
- Revision: `d7af42704a63b47267ae6a1bc0fee1ed7dc5c855` (`midi-ddsp` 0.2.6)
- Source archive SHA-256: `d237ee0ec6ac4df9db318941b36ee0099df5a3a6beae372d85e5114a3d31c640`
- Code license: Apache-2.0, Copyright 2022 The MIDI-DDSP Authors (`LICENSE`)
- DDSP dependency: `ddsp==3.2.0`, Apache-2.0; sdist SHA-256 `206ced0df41f381cffdb4a4423045501ed7ad8950bd617acce770f8d769e82ff`

Arrietty restates the TensorFlow implementation in PyTorch. Vendored files are attributed reference copies; the backend uses the Synthesis Generator and Expression Generator and shares DDSP signal processing with the `ddsp_timbre` backend.

## Weights and terms

The weight archive is stored on the upstream repository’s `models` branch at revision `d466030e5a7dce7e71917775ae3e7d5088e840e5`. It is 48,429,473 bytes with SHA-256 `46bae44c16c3399c24f8f0ba2557fc0432bc12aa23088606d465b22fec2cd05e` and git blob `976ee765cde0884c55170ac51844d75e891f38b0`. Provisioning verifies the archive and each extracted checkpoint member before conversion, then removes the archive and extracted TensorFlow files.

Upstream provides no separate license for the weights. Treating them as distributed with the Apache-2.0 project is an inference, not an express statement from Magenta; Arrietty therefore classifies their use as conditional. The release was trained on URMP, whose project documentation requests citation but states no license.

The backend renders one MIDI track using an explicitly configured instrument. It retains upstream note-expression controls, synthesis architecture and release hyperparameters. MIDI input must provide note timing, pitch and program information compatible with the selected instrument.
