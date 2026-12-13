"""Unpack a short speculative GDN projection and compute the log decay."""

import torch

from ...utils.generation import Generation
from ...utils.registry import get_impl_by_name, register_impl, register_operator


@register_impl(
    "attention.gdn.fused_qkvzba_split_gate",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "attention.gdn.fused_qkvzba_split_gate",
    "triton",
    supported_generations={Generation.ARCH35},
)
def _triton_impl(qkvz, ba, A_log, dt_bias):
    from ....implementation.triton.attention.gdn.fused_qkvzba_split_reshape_cat import (
        fused_qkvzba_split_gate,
    )

    return fused_qkvzba_split_gate(qkvz, ba, A_log, dt_bias)


@register_impl(
    "attention.gdn.fused_qkvzba_split_gate",
    "torch_native",
    supported_generations={Generation.ARCH35},
)
def _torch_native_impl(qkvz, ba, A_log, dt_bias):
    from ....implementation.torch_native.attention.gdn.fused_qkvzba_split_gate import (
        fused_qkvzba_split_gate,
    )

    return fused_qkvzba_split_gate(qkvz, ba, A_log, dt_bias)


@register_operator("attention.gdn.fused_qkvzba_split_gate")
def fused_qkvzba_split_gate(qkvz, ba, A_log, dt_bias, *, impl="auto"):
    """Return contiguous QKV, Z, B and FP32 log decay for a short verify block.

    Each row has two Q/K heads and six V heads with head size 128. Pass
    contiguous BF16 [R,2048] and [R,12] projections and two vectors of length
    six on one NPU. The log decay replaces A. B is returned before sigmoid.
    """
    values = (qkvz, ba, A_log, dt_bias)
    if not all(isinstance(t, torch.Tensor) for t in values):
        raise TypeError("Expected four tensors")
    if qkvz.device.type != "npu" or any(
        t.device != qkvz.device or not t.is_contiguous() for t in values
    ):
        raise ValueError("Use contiguous inputs on one NPU")
    if qkvz.ndim != 2 or not 1 <= qkvz.size(0) <= 16:
        raise ValueError("Expected a matrix with 1 to 16 token rows")
    if qkvz.shape[1] != 2048 or ba.shape != (qkvz.shape[0], 12):
        raise ValueError("Expected projection rows of width 2048 and 12")
    if qkvz.dtype != torch.bfloat16 or ba.dtype != qkvz.dtype:
        raise ValueError("Expected two BF16 projections")
    if any(
        t.shape != (6,) or t.dtype not in (torch.float32, torch.bfloat16)
        for t in (A_log, dt_bias)
    ):
        raise ValueError("Expected six FP32 or BF16 elements per gate vector")
    return get_impl_by_name("attention.gdn.fused_qkvzba_split_gate", impl)(
        qkvz, ba, A_log, dt_bias
    )
