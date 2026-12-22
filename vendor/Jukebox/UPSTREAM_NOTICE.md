# OpenAI Jukebox — upstream notice

- Upstream: <https://github.com/openai/jukebox>
- Revision: `08efbbc1d4ed1a3cef96e08a931944c8b4d63bb3`
- License: OpenAI Noncommercial Use License (`LICENSE`)

The license applies to the software and content created with it. Arrietty therefore classifies this backend and its output as restricted to noncommercial use.

This directory contains the runtime subset used by the Jukebox Wave-1 adapter: released hyperparameters, model factory, label processors and ID tables, prior, transformer, VQ-VAE and direct utilities. Bundled Apex and tensorboardX copies, notebooks, dataset loader, original trainer, HTML tooling and sample CLI are omitted.

Wave-1 uses the released `1b_lyrics` level-2 prior with context 6144, width 2048, depth 72, two heads, attention order 12, 384 lyric tokens and 2048 VQ entries. Arrietty disables upstream network fetching and accepts release files only from verified local paths through a weights-only load boundary.

| External asset | Bytes | Integrity |
| --- | ---: | --- |
| `prior_level_2.pth.tar` | 1,958,829,975 | Content-MD5 `BobK0SHlnecyNTwzSCz5iA==` (hex `0686cad121e59de732353c33482cf988`); SHA-256 is recorded at provisioning |
| VQ-VAE checkpoint | 7,726,329 | Content-MD5 `Ivi2+bUbHzvuaZDR/Mno+A==`; SHA-256 `69745413a48e887f8a3fe91b972a6f7f434021a1ce911a99187b331eb48c059a` |

These assets remain external and are not bundled with Arrietty.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `jukebox/transformer/ops.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `jukebox/prior/prior.py`.
