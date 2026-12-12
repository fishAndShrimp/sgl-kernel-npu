"""Return the combined BF16 HC residual rows and their grouped Gemma RMSNorm."""

import torch

from ..utils.generation import Generation, get_hardware
from ..utils.registry import get_impl_by_name, register_impl, register_operator

OP = "hyper_conn.hc_prefill_combine_norm"
_triton_fn = None
_torch_native_fn = None


def can_use_hc_prefill_combine_norm(
    residual, block_output, injection_logits, norm_weight, hc_count
) -> bool:
    """Check the four-stream layout used by the fused HC combine and norm."""
    # The Triton tile covers four streams, each with five 512-column slices.
    if hc_count != 4 or residual.ndim != 2 or residual.shape[1] != 10240:
        return False
    rows = residual.shape[0]
    if block_output.shape != (rows, 2560) or injection_logits.shape != (rows, 4):
        return False
    # The scale is either shared across all streams or stored per stream.
    if norm_weight.numel() not in (2560, 10240) or not norm_weight.is_contiguous():
        return False
    # The projection accumulates logits in FP32. The residual and the next
    # norm both consume BF16 values, with unit stride on the channel axis.
    if injection_logits.dtype != torch.float32 or any(
        t.dtype != torch.bfloat16 for t in (residual, block_output, norm_weight)
    ):
        return False
    if any(t.stride(1) != 1 for t in (residual, block_output, injection_logits)):
        return False
    return (
        residual.device.type == "npu"
        and all(
            t.device == residual.device
            for t in (block_output, injection_logits, norm_weight)
        )
        and get_hardware().generation == Generation.ARCH35
    )


@register_impl(OP, "auto", supported_generations={Generation.ARCH35})
@register_impl(OP, "triton", supported_generations={Generation.ARCH35})
def _triton_impl(residual, block_output, injection_logits, norm_weight, eps, hc_count):
    global _triton_fn
    if not can_use_hc_prefill_combine_norm(
        residual, block_output, injection_logits, norm_weight, hc_count
    ):
        raise ValueError(
            "Expected four BF16 residual streams of width 2560 and FP32 gates on one device"
        )
    if _triton_fn is None:
        from ...implementation.triton.hyper_conn.hc_prefill_combine_norm import (
            hc_prefill_combine_norm,
        )

        _triton_fn = hc_prefill_combine_norm
    return _triton_fn(
        residual, block_output, injection_logits, norm_weight, eps, hc_count
    )


@register_impl(OP, "torch_native")
def _torch_native_impl(
    residual, block_output, injection_logits, norm_weight, eps, hc_count
):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.hyper_conn.hc_prefill_combine_norm import (
            hc_prefill_combine_norm,
        )

        _torch_native_fn = hc_prefill_combine_norm
    return _torch_native_fn(
        residual, block_output, injection_logits, norm_weight, eps, hc_count
    )


@register_operator(OP)
def hc_prefill_combine_norm(
    residual, block_output, injection_logits, norm_weight, eps, hc_count, *, impl="auto"
):
    """Combine HC streams, then apply Gemma RMSNorm to the BF16 result.

    residual [R, 10240], block_output [R, 2560] and contiguous norm_weight
    [2560] or [4, 2560] are BF16. injection_logits [R, 4] is FP32. All
    inputs share an NPU and have unit channel stride. eps is a float added
    to the mean square. hc_count is the integer 4. Both outputs have the
    residual's shape and dtype. The default auto implementation uses Triton.
    """
    return get_impl_by_name(OP, impl)(
        residual, block_output, injection_logits, norm_weight, eps, hc_count
    )
