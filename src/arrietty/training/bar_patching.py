"""Bar patching: the tokeniser TunesFormer, MelodyT5 and their siblings share.

There is no vocabulary file and no BPE. A tune is split into **bars**, each bar becomes
a fixed-width **patch** of raw character codes, and the model reads a sequence of
patches. That is the whole representation, and it has four properties that are easy to
get wrong because none of them errors when you do.

**The character vocabulary is `ord(c)`, truncated at 128.** The patch embedding is a
`Linear` over a 128-way one-hot, so a character above 127 indexes out of range. On a
corpus with a single smart quote or an accented title the failure is an `IndexError`
from inside `one_hot`, thousands of steps into an epoch. `normalise_abc` transliterates
and then checks.

**A patch includes its own bos and eos.** So a bar longer than `patch_size - 2`
characters is silently truncated - the eos is cut off with the tail - and the model
learns to continue a bar that has no end. Long bars are common in lead-sheet ABC with
chord symbols. `oversized_bars` counts them so a corpus can be checked rather than
assumed.

**Header lines are patches too.** `L:1/8`, `M:3/4`, `K:D` each occupy a whole patch,
with their newline, and so do the models' non-ABC control codes. That is why a control
block conditions these models at all: it is simply the first few patches of the
sequence.

**`split_bars` drops a trailing unpaired fragment, and that is load-bearing.** Bars are
reassembled as `text + delimiter` pairs, so a body ending in text with no closing bar
line - `' de |"D"'` ends with the chord symbol `"D"` - yields only `' de |'`. The
leftover `'"D"'` is what generation feeds to the character decoder as a half-finished
patch, which is how a tune can be continued mid-bar. Removing the asymmetry would break
prompting.

The shared tokenizer takes each backend's patch width and field-prefix contract.
TunesFormer uses 32-slot patches and treats `%%score` as a field line; MelodyT5 uses
64-slot patches and treats any `%%` line as one.
"""

from __future__ import annotations

import re
from typing import Any

from arrietty.config import ConfigError

# Longest first: the alternation is tried in order, so `|` before `|:` would split
# `|:` into a bar line followed by a stray colon.
DELIMITERS = ("|:", "::", ":|", "[|", "||", "|]", "|")

PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2

# The width of the one-hot the patch embedding reads. Not a setting: it is baked into
# the released `Linear(patch_size * 128, n_embd)` of every model in this family.
CHAR_VOCAB_SIZE = 128


def assert_ascii(text: str) -> str:
    """Refuse anything the character one-hot cannot represent, naming the character."""
    for character in text:
        if ord(character) >= CHAR_VOCAB_SIZE:
            raise ConfigError(
                f"this model's character vocabulary is {CHAR_VOCAB_SIZE} wide (a raw "
                f"one-hot over ord(c)), and {character!r} (ord {ord(character)}) "
                f"survived transliteration. Remove it from the corpus."
            )
    return text


def normalise_abc(abc: str) -> str:
    """Transliterate to ASCII using stdlib unicodedata, then check the result.

    Keeping `ord(c)` inside the 128-way one-hot avoids an `IndexError` inside
    `one_hot` thousands of steps into an epoch without pulling in GPL-licensed
    transliterators.
    """
    from arrietty.training.textune_data import to_ascii

    return assert_ascii(to_ascii(abc))


class Patchilizer:
    """Bars to patches and back. Upstream's class, restated with its reasons.

    `patch_size` and `patch_length` are the model's; `field_prefixes` are the non-header
    line starts that still deserve a patch of their own (`%%score` for TunesFormer, `%%`
    for MelodyT5's task markers).
    """

    pad_token_id = PAD_TOKEN_ID
    bos_token_id = BOS_TOKEN_ID
    eos_token_id = EOS_TOKEN_ID

    def __init__(
        self,
        *,
        patch_size: int,
        patch_length: int,
        field_prefixes: tuple[str, ...] = ("%%score",),
    ) -> None:
        self.patch_size = patch_size
        self.patch_length = patch_length
        self.field_prefixes = field_prefixes
        self.delimiters = list(DELIMITERS)
        self.regex = "(" + "|".join(map(re.escape, self.delimiters)) + ")"

    def split_bars(self, body: str) -> list[str]:
        """Split a body into `text + delimiter` bars.

        A leading delimiter is attached to the bar that follows it, and an unpaired
        trailing fragment is dropped - see the module docstring, that drop is what makes
        mid-bar prompting possible.
        """
        bars = [part for part in re.split(self.regex, "".join(body)) if part]
        if not bars:
            return []
        if bars[0] in self.delimiters:
            if len(bars) == 1:
                return bars
            bars[1] = bars[0] + bars[1]
            bars = bars[1:]
        return [bars[index * 2] + bars[index * 2 + 1] for index in range(len(bars) // 2)]

    def bar2patch(self, bar: str, patch_size: int | None = None) -> list[int]:
        size = patch_size or self.patch_size
        patch = [self.bos_token_id] + [ord(c) for c in bar] + [self.eos_token_id]
        patch = patch[:size]
        patch += [self.pad_token_id] * (size - len(patch))
        return patch

    def patch2bar(self, patch: list[int]) -> str:
        return "".join(
            chr(index) if index > self.eos_token_id else ""
            for index in patch
            if index != self.eos_token_id
        )

    def is_field(self, line: str) -> bool:
        """A line that gets a patch of its own rather than joining the body."""
        if len(line) > 1 and line[0].isalpha() and line[1] == ":":
            return True
        return line.startswith(self.field_prefixes)

    def encode(
        self,
        abc: str,
        *,
        patch_length: int | None = None,
        patch_size: int | None = None,
        add_special_patches: bool = False,
    ) -> list[list[int]]:
        size = patch_size or self.patch_size
        length = patch_length or self.patch_length
        lines = [line for line in normalise_abc(abc).split("\n") if line]

        body = ""
        patches: list[list[int]] = []
        for line in lines:
            if self.is_field(line):
                if body:
                    bars = self.split_bars(body)
                    # Only the final bar of a flushed body carries its newline; the
                    # ones in the middle are separated by their bar lines already.
                    patches.extend(
                        self.bar2patch(
                            bar + "\n" if index == len(bars) - 1 else bar, size
                        )
                        for index, bar in enumerate(bars)
                    )
                    body = ""
                patches.append(self.bar2patch(line + "\n", size))
            else:
                body += line + "\n"

        if body:
            patches.extend(self.bar2patch(bar, size) for bar in self.split_bars(body))

        if add_special_patches:
            bos_patch = [self.bos_token_id] * (size - 1) + [self.eos_token_id]
            eos_patch = [self.bos_token_id] + [self.eos_token_id] * (size - 1)
            patches = [bos_patch] + patches + [eos_patch]

        return patches[:length]

    def decode(self, patches: Any) -> str:
        return "".join(self.patch2bar(list(patch)) for patch in patches)

    def oversized_bars(self, abc: str, *, patch_size: int | None = None) -> list[str]:
        """Bars that will not fit in a patch, and so lose their tail and their eos."""
        size = patch_size or self.patch_size
        oversized = []
        for patch in self.encode(abc, patch_size=size):
            if patch[-1] not in (self.pad_token_id, self.eos_token_id):
                oversized.append(self.patch2bar(patch))
        return oversized
