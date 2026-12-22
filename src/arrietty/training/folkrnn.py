"""Native LoRA for folk-rnn v2's fixed-vocabulary, one-hot Lasagne LSTM.

Source: official folk-rnn commit bc45ed73, ``train_rnn.py`` and ``folk_rnn.py``.
The checkpoint reader checks the published pickle digest without executing pickle.
"""

from __future__ import annotations

import json
import hashlib
import random
from pathlib import Path
from typing import Any, Callable

from arrietty.config import ConfigError, RunConfig
from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _torch():
    import torch

    return torch


def _clip_preactivation(tensor: Any, limit: float) -> Any:
    # Lasagne's grad_clipping acts on the *backpropagated preactivation*, not
    # parameter gradients. Clipping the optimizer norm would change the model.
    if tensor.requires_grad:
        tensor.register_hook(lambda gradient: gradient.clamp(-limit, limit))
    return tensor


class FolkRNN:
    """A thin module factory to defer importing torch until this backend runs."""

    def __new__(cls, arrays: list[Any] | tuple[Any, ...], *, rank: int = 0,
                alpha: float = 1.0, dropout: float = 0.0):
        import torch
        from torch import nn

        class Projection(nn.Module):
            def __init__(self, weights: Any, *, adapt: bool = True):
                super().__init__()
                base = torch.as_tensor(weights).float().clone()
                self.register_buffer("base", base)
                if rank and adapt:
                    self.a = nn.Parameter(torch.empty(base.shape[0], rank))
                    self.b = nn.Parameter(torch.zeros(rank, base.shape[1]))
                    nn.init.kaiming_uniform_(self.a, a=5**0.5)
                else:
                    self.a = None
                    self.b = None
                self.drop = nn.Dropout(dropout)

            def forward(self, x: Any) -> Any:
                output = x @ self.base
                if self.a is not None:
                    output = output + ((self.drop(x) @ self.a) @ self.b) * (alpha / rank)
                return output

        class Gate(nn.Module):
            def __init__(self, weights: list[Any]):
                super().__init__()
                self.input = Projection(weights[0])
                self.hidden = Projection(weights[1])
                self.register_buffer("bias", torch.as_tensor(weights[2]).float().clone())

            def forward(self, x: Any, h: Any) -> Any:
                return self.input(x) + self.hidden(h) + self.bias

        class Layer(nn.Module):
            def __init__(self, values: list[Any]):
                super().__init__()
                self.gates = nn.ModuleList([Gate(values[i:i + 3]) for i in (0, 3, 6, 9)])
                self.register_buffer("cell_init", torch.as_tensor(values[12]).float().clone())
                self.register_buffer("hid_init", torch.as_tensor(values[13]).float().clone())
                self.size = int(self.gates[0].bias.numel())

            def forward(self, x: Any, mask: Any | None, clipping: float) -> Any:
                batch, steps, _ = x.shape
                h = self.hid_init.expand(batch, self.size)
                c = self.cell_init.expand(batch, self.size)
                outputs = []
                for t in range(steps):
                    # Lasagne clips the gradient of the *stacked* gate
                    # preactivation, after the input/recurrent sums.
                    gates = _clip_preactivation(
                        torch.cat([gate(x[:, t], h) for gate in self.gates], dim=-1),
                        clipping,
                    ).chunk(4, dim=-1)
                    i, f, g, o = gates
                    next_c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
                    next_h = torch.sigmoid(o) * torch.tanh(next_c)
                    if mask is not None:
                        live = mask[:, t, None].bool()
                        c = torch.where(live, next_c, c)
                        h = torch.where(live, next_h, h)
                    else:
                        c, h = next_c, next_h
                    outputs.append(h)
                return torch.stack(outputs, dim=1)

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                values = list(arrays)
                if len(values) != 45:
                    raise ConfigError(f"folk-rnn v2 expects 45 checkpoint arrays, got {len(values)}")
                embedding = torch.as_tensor(values[0])
                vocab = int(embedding.shape[0])
                if tuple(embedding.shape) != (vocab, vocab) or not torch.allclose(
                    embedding.float(), torch.eye(vocab)
                ):
                    raise ConfigError("folk-rnn v2 expects the fixed one-hot identity embedding")
                self.vocab_size = vocab
                self._lora_alpha = alpha
                self._lora_dropout = dropout
                self.layers = nn.ModuleList([
                    Layer(values[1 + 14 * i:15 + 14 * i]) for i in range(3)
                ])
                self.output = Projection(values[43])
                self.register_buffer("output_bias", torch.as_tensor(values[44]).float().clone())
                self.dropout = nn.Dropout(0.5)

            def forward(self, ids: Any, mask: Any | None = None) -> Any:
                if ids.ndim != 2 or ids.shape[1] < 1:
                    raise ValueError("folk-rnn input needs at least one token")
                # An index lookup is exactly the multiplication of one-hot by
                # W_in, but LoRA's input dropout must still act on the one-hot.
                x = torch.nn.functional.one_hot(ids.long(), self.vocab_size).float()
                for layer in self.layers:
                    x = self.dropout(layer(x, mask, 5.0))
                return self.output(x) + self.output_bias

        return Network()


def _load_base(path: Path, *, rank: int, alpha: float, dropout: float) -> tuple[Any, dict[str, int], str]:
    from arrietty.training.folkrnn_checkpoint import load_folkrnn_checkpoint

    record = load_folkrnn_checkpoint(path)
    vocab = record["token2idx"]
    if set(vocab.values()) != set(range(137)) or len(vocab) != 137:
        raise ConfigError("folk-rnn v2 checkpoint must contain exactly 137 indexed tokens")
    if "<s>" not in vocab or "</s>" not in vocab:
        raise ConfigError("folk-rnn checkpoint lacks start/end tokens")
    model = FolkRNN(record["param_values"], rank=rank, alpha=alpha, dropout=dropout)
    return model, vocab, record["sha256"]


def _encode_tunes(path: Path, vocab: dict[str, int]) -> list[list[int]]:
    text = path.read_text(encoding="utf-8")
    tunes = []
    for block in text.split("\n\n"):
        tokens = block.split()
        if not tokens:
            continue
        unknown = sorted(set(tokens) - vocab.keys())
        if unknown:
            raise ConfigError(f"folk-rnn corpus contains tokens outside the base vocabulary: {unknown[:8]}")
        tunes.append([vocab["<s>"]] + [vocab[t] for t in tokens] + [vocab["</s>"]])
    if not tunes:
        raise ConfigError(f"folk-rnn corpus has no tunes: {path}")
    return tunes


def _batch(tunes: list[list[int]], indices: list[int], device: Any) -> tuple[Any, Any]:
    torch = _torch()
    selected = [tunes[i] for i in indices]
    ids = torch.zeros((len(selected), max(map(len, selected))), dtype=torch.long, device=device)
    mask = torch.zeros((len(selected), ids.shape[1] - 1), dtype=torch.float32, device=device)
    for row, tune in enumerate(selected):
        ids[row, :len(tune)] = torch.tensor(tune, device=device)
        mask[row, :len(tune) - 1] = 1
    return ids, mask


def masked_tune_loss(logits: Any, ids: Any, mask: Any) -> Any:
    import torch.nn.functional as F

    ce = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
    return (ce * mask).sum(dim=1).mean()


def _adapter_file(path: Path) -> Path:
    return path / "adapter.pt" if path.is_dir() else path


def _load_adapter(model: Any, path: Path, identity: str) -> None:
    torch = _torch()
    file = _adapter_file(path)
    metadata = json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata.get("base_sha256") != identity or metadata.get("backend") != "folk-rnn-v2":
        raise ConfigError("folk-rnn adapter does not match the base checkpoint")
    if metadata["rank"] != model.layers[0].gates[0].input.a.shape[1]:
        raise ConfigError("folk-rnn adapter rank does not match lora.rank")
    if metadata["alpha"] != model._lora_alpha or metadata["dropout"] != model._lora_dropout:
        raise ConfigError("folk-rnn adapter alpha/dropout differs from the saved training setup")
    weights = torch.load(file, map_location="cpu", weights_only=True)
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if set(weights) != expected:
        raise ConfigError("folk-rnn adapter parameters do not match the v2 architecture")
    for name, parameter in model.named_parameters():
        if name in expected:
            if weights[name].shape != parameter.shape:
                raise ConfigError(f"folk-rnn adapter tensor shape mismatch: {name}")
            parameter.data.copy_(weights[name])


def train_folkrnn(config: RunConfig, *, run_dir: Path, log_event: LogFn,
                  update_metrics: MetricFn) -> None:
    torch = _torch()
    section = config.folkrnn
    if section.checkpoint_path is None or section.abc_corpus_path is None:
        raise ConfigError("folk-rnn training needs checkpoint_path and abc_corpus_path")
    random.seed(config.eval.seed)
    torch.manual_seed(config.eval.seed)
    model, vocab, digest = _load_base(
        section.checkpoint_path, rank=config.lora.rank,
        alpha=config.lora.alpha, dropout=config.lora.dropout,
    )
    if config.lora.rank < 1:
        raise ConfigError("folk-rnn training requires lora.rank >= 1")
    tunes = _encode_tunes(section.abc_corpus_path, vocab)
    corpus_digest = _sha256(section.abc_corpus_path)
    device = torch.device(config.trainer.device)
    model.to(device).train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.RMSprop(trainable, lr=config.trainer.learning_rate)
    steps = section.max_steps
    if not steps or steps < 1:
        raise ConfigError("folk-rnn training requires folkrnn.max_steps >= 1")
    rng = random.Random(config.eval.seed)
    order: list[int] = []
    log_event("info", "launch", "Training folk-rnn v2 LoRA.",
              {"checkpoint_sha256": digest, "corpus_sha256": corpus_digest,
               "tunes": len(tunes), "trainable_parameters": sum(p.numel() for p in trainable)})
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: tuple(model.layers)):
        for step in range(1, steps + 1):
            if not order:
                order = list(range(len(tunes)))
                rng.shuffle(order)
            indices = [order.pop() for _ in range(min(config.trainer.batch_size, len(order)))]
            ids, mask = _batch(tunes, indices, device)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_tune_loss(model(ids[:, :-1], mask), ids, mask)
            loss.backward()
            optimizer.step()
            update_metrics(step, steps, {"loss": float(loss.detach())})
    destination = run_dir / "final_adapter"
    destination.mkdir(parents=True, exist_ok=True)
    adapter = destination / "adapter.pt"
    torch.save({name: p.detach().cpu() for name, p in model.named_parameters()}, adapter)
    adapter.with_suffix(".json").write_text(json.dumps({
        "backend": "folk-rnn-v2", "base_sha256": digest,
        "corpus_sha256": corpus_digest, "seed": config.eval.seed,
        "steps": steps, "batch_size": config.trainer.batch_size,
        "learning_rate": config.trainer.learning_rate,
        "rank": config.lora.rank, "alpha": config.lora.alpha,
        "dropout": config.lora.dropout, "source": "folk-rnn bc45ed73",
    }, indent=2), encoding="utf-8")
    log_event("info", "complete", "folk-rnn LoRA adapter saved.",
              {"adapter": str(destination), "adapter_sha256": _sha256(adapter)})


def generate_folkrnn(config: RunConfig, *, run_dir: Path, log_event: LogFn,
                     update_metrics: MetricFn) -> None:
    torch = _torch()
    section = config.folkrnn
    if section.checkpoint_path is None:
        raise ConfigError("folk-rnn generation needs checkpoint_path")
    adapter_path = section.adapter_path or config.eval.adapter_path
    model, vocab, digest = _load_base(
        section.checkpoint_path, rank=config.lora.rank if adapter_path else 0,
        alpha=config.lora.alpha, dropout=config.lora.dropout,
    )
    if adapter_path:
        _load_adapter(model, adapter_path, digest)
    device = torch.device(config.trainer.device)
    freeze_loaded_model(model.to(device).eval())
    prompt = section.prompt_abc.strip().split()
    unknown = sorted(set(prompt) - vocab.keys())
    if unknown:
        raise ConfigError(f"folk-rnn prompt has out-of-vocabulary tokens: {unknown[:8]}")
    ids = [vocab["<s>"]] + [vocab[token] for token in prompt]
    end = vocab["</s>"]
    index = {value: token for token, value in vocab.items()}
    generator = torch.Generator(device=device).manual_seed(config.eval.seed)
    with optimize_loaded_model(model, config, device=device, log_event=log_event, blocks=lambda: tuple(model.layers), mode="generate"), torch.no_grad():
        for _ in range(section.max_tokens):
            logits = model(torch.tensor([ids], device=device))[0, -1] / section.temperature
            if section.top_k > 0:
                values, choices = torch.topk(logits, min(section.top_k, len(vocab)))
                next_id = int(choices[torch.multinomial(values.softmax(-1), 1, generator=generator)].item())
            else:
                next_id = int(torch.multinomial(logits.softmax(-1), 1, generator=generator).item())
            ids.append(next_id)
            if next_id == end:
                break
    tokens = [index[i] for i in ids[1:] if i != end]
    # Official compose_tune emits the first two tokens as ABC header lines.
    abc = "\n".join(tokens[:2]) + "\n" + " ".join(tokens[2:]) + "\n"
    output = section.output_path or (run_dir / "folk-rnn.abc")
    if output.suffix.lower() != ".abc":
        output = output / "folk-rnn.abc"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(abc, encoding="utf-8")
    log_event("info", "sample", "folk-rnn ABC tune written.",
              {"output": str(output), "output_sha256": _sha256(output),
               "checkpoint_sha256": digest, "tokens": len(ids) - 1,
               "terminated": ids[-1] == end})
    update_metrics(1, 1, {"tokens": float(len(ids) - 1), "output": str(output)})
