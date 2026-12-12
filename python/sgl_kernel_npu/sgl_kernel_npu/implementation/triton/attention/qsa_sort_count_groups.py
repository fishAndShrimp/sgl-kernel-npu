# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GBSA block ordering adapted from the vLLM NPU plugin, prepare_indexer_indices.py."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cann import extension as ext


@triton.jit(do_not_specialize=["rows"])
def _qsa_sort_count_groups(selected, output, counts, rows, block_rows: tl.constexpr):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    col = tl.arange(0, 512)
    offsets = row[:, None] * 512 + col[None, :]
    ids = tl.load(selected + offsets, row[:, None] < rows, other=-1)
    valid = ids >= 0
    # All group IDs and the existing SG padding value are exact in FP32.
    keys = tl.where(valid, ids, 16777215).to(tl.float32)
    sorted_ids = ext.sort(keys, dim=1, descending=False).to(tl.int32)
    tl.store(output + offsets, sorted_ids, row[:, None] < rows)
    tl.store(counts + row, tl.sum(valid.to(tl.int32), axis=1), row < rows)


def qsa_sort_count_groups(indices, *, arch35=False):
    if (
        indices.ndim != 2
        or indices.shape[1] != 512
        or indices.dtype != torch.int32
        or not indices.is_contiguous()
    ):
        raise ValueError("indices must be a contiguous int32 [rows, 512] tensor")
    rows = indices.shape[0]
    packed = torch.empty_like(indices)
    counts = indices.new_empty((rows,))
    if not rows:
        return packed.unsqueeze(0), counts.unsqueeze(0)
    # One sort per program cuts latency for the measured 1-16 row queries.
    # Group longer batches to amortize launches and align count stores.
    block = 1 if arch35 and rows <= 16 else 8
    _qsa_sort_count_groups[(triton.cdiv(rows, block),)](
        indices, packed, counts, rows, block, multibuffer=False, unit_flag=False
    )
    return packed.unsqueeze(0), counts.unsqueeze(0)
