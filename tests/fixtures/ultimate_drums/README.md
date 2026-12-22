# Ultimate Drums builder parity fixture

`tmidix_midi_processor.py.txt` is the exact, unedited `TMIDIX_MIDI_Processor`
function (lines 120–252) from [the pinned upstream builder](https://github.com/asigalov61/Ultimate-Drums-Transformer/blob/2827233a3c92657c1b7b12f693c4b88ae2445ce4/Training-Data/ultimate_drums_transformer_version_4_rests_training_dataset_maker.py).
The source identifies Project Los Angeles / Tegridy Code 2024.
The repository's [Apache-2.0 license at that revision](https://github.com/asigalov61/Ultimate-Drums-Transformer/blob/2827233a3c92657c1b7b12f693c4b88ae2445ce4/LICENSE)
is reproduced verbatim in `LICENSE`. The pinned root tree contains no `NOTICE` file.

Only this function is reproduced; notebook setup, corpus downloads, pickle I/O,
and parallel dispatch are omitted. The `.txt` suffix keeps the upstream excerpt
as test data. Tests parse and execute this function with a synthetic TMIDIX stub;
they require no corpus, model, network, GPU, or external source checkout.

`provenance.json` records the full upstream file hash and size, excerpt hash and
size, source line range, function AST hash, and license hash. The test also pins
the excerpt bytes independently and checks the runtime source revision and
license pins. To refresh, retrieve the file and license at the intended full
revision, verify their hashes, extract without rewriting the function, and
review changes to both the fixture and parity assertions.
