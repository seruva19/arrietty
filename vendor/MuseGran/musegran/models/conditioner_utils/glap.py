"""GLAP (Generalized Language-Audio Pretraining) encoder wrapper.

Uses the public HuggingFace model: mispeech/GLAP (Apache 2.0)
Weights are cached locally by transformers on first download.
"""

from typing import List, Sequence
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel


def _validate_local_auto_map(model_dir: str) -> None:
    config_path = Path(model_dir) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    allowed_modules = {"configuration_glap", "modeling_glap"}
    values = config.get("auto_map", {}).values()
    targets = [
        target
        for value in values
        for target in (value if isinstance(value, list) else [value])
        if target
    ]
    if any(str(target).split(".", 1)[0] not in allowed_modules for target in targets):
        raise RuntimeError("GLAP config references code outside the reviewed module allowlist")


class GlapBaseBert(torch.nn.Module):
    """GLAP encoder for text and audio embedding extraction."""

    def __init__(self) -> None:
        super().__init__()
        local_dir = os.environ.get("ARRIETTY_MUSEGRAN_GLAP_DIR")
        if local_dir:
            _validate_local_auto_map(local_dir)
        self.glap = AutoModel.from_pretrained(
            local_dir or "mispeech/GLAP", trust_remote_code=True,
            local_files_only=bool(local_dir),
        )

    def forward(self, text_input: Sequence[str], device: torch.device) -> torch.Tensor:
        # Upstream encode_text hardcodes padded_ids on CPU — reimplement with
        # proper device placement.
        glap = self.glap
        tokenizer = glap._get_tokenizer()
        encoder_fn = tokenizer.create_encoder(lang="eng_Latn")

        all_token_ids: List[List[int]] = []
        max_seq_len = glap.config.text_max_seq_len
        for t in text_input:
            all_token_ids.append(encoder_fn(t)[:max_seq_len])

        max_len = max(len(ids) for ids in all_token_ids) if all_token_ids else 0
        batch_size = len(all_token_ids)

        padded_ids = torch.full((batch_size, max_len), tokenizer.pad_idx, dtype=torch.long, device=device)
        padding_mask = torch.zeros(batch_size, max_len, dtype=torch.bool, device=device)
        for i, ids in enumerate(all_token_ids):
            padded_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            padding_mask[i, len(ids):] = True

        with torch.no_grad():
            sentence_embeddings = glap.text_encoder(padded_ids, padding_mask)
        text_embeds = F.normalize(glap.text_proj(sentence_embeddings), dim=-1)
        return text_embeds.unsqueeze(1)
