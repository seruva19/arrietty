"""Sample-weighted gradient accumulation for variable-size final batches."""


def accumulation_sample_weight(index: int, rows: int, batch_size: int, accumulation: int,
                               chunk_size: int) -> float:
    """Return a minibatch's share of examples in its current optimizer step.

    ``index`` is one-based; all other counts refer to the current epoch.
    """
    first = ((index - 1) // accumulation) * accumulation * batch_size
    last = min(rows, first + accumulation * batch_size)
    return chunk_size / (last - first)
