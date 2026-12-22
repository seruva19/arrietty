from __future__ import annotations

import numpy as np


def build_blending_indices(
    dataset_index: np.ndarray,
    dataset_sample_index: np.ndarray,
    weights: list[float] | np.ndarray,
    num_datasets: int,
    size: int,
    verbose: bool,
) -> None:
    weights_array = np.asarray(weights, dtype=np.float64)
    current_samples = np.zeros(num_datasets, dtype=np.int64)
    if verbose:
        print("> building indices for blended datasets ...")

    for sample_idx in range(size):
        sample_idx_double = max(float(sample_idx), 1.0)
        errors = weights_array * sample_idx_double - current_samples.astype(np.float64)
        max_error_index = int(np.argmax(errors))
        dataset_index[sample_idx] = max_error_index
        dataset_sample_index[sample_idx] = current_samples[max_error_index]
        current_samples[max_error_index] += 1

    if verbose and size > 0:
        print(" > sample ratios:")
        for dataset_idx in range(num_datasets):
            ratio = float(current_samples[dataset_idx]) / float(size)
            print(
                f"   dataset {dataset_idx}, input: {weights_array[dataset_idx]}, achieved: {ratio}"
            )


def build_sample_idx(
    sizes_: np.ndarray,
    doc_idx_: np.ndarray,
    seq_length: int,
    num_epochs: int,
    tokens_per_epoch: int,
) -> np.ndarray:
    if seq_length <= 1:
        raise ValueError("seq_length must be greater than 1")
    if num_epochs <= 0:
        raise ValueError("num_epochs must be positive")
    if tokens_per_epoch <= 1:
        raise ValueError("tokens_per_epoch must be greater than 1")

    sizes = np.asarray(sizes_, dtype=np.int32)
    doc_idx = np.asarray(doc_idx_, dtype=np.int32)
    num_samples = (num_epochs * tokens_per_epoch - 1) // seq_length
    sample_idx = np.zeros((num_samples + 1, 2), dtype=np.int32)

    sample_index = 1
    doc_idx_index = 0
    doc_offset = 0
    sample_idx[0] = (doc_idx_index, doc_offset)

    while sample_index <= num_samples:
        remaining_seq_length = seq_length + 1
        while remaining_seq_length != 0:
            doc_id = int(doc_idx[doc_idx_index])
            doc_length = int(sizes[doc_id]) - doc_offset
            remaining_seq_length -= doc_length
            if remaining_seq_length <= 0:
                doc_offset += remaining_seq_length + doc_length - 1
                remaining_seq_length = 0
            else:
                doc_idx_index += 1
                doc_offset = 0
        sample_idx[sample_index] = (doc_idx_index, doc_offset)
        sample_index += 1

    return sample_idx
