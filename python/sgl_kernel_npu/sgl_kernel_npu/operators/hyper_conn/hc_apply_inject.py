"""Apply precomputed HC injection logits to four BF16 residual streams."""

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator


@register_impl(
    "hyper_conn.hc_apply_inject",
    "auto",
    supported_generations={Generation.ARCH35},
)
@register_impl(
    "hyper_conn.hc_apply_inject",
    "triton",
    supported_generations={Generation.ARCH35},
)
def _triton_impl(block, residual, logits):
    from ...implementation.triton.hyper_conn.hc import apply_inject

    return apply_inject(block, residual, logits)


@register_impl(
    "hyper_conn.hc_apply_inject",
    "torch_native",
    supported_generations={Generation.ARCH35},
)
def _native_impl(block, residual, logits):
    from ...implementation.torch_native.hyper_conn.hc import apply_inject

    return apply_inject(block, residual, logits)


@register_operator("hyper_conn.hc_apply_inject")
def hc_apply_inject(block, residual, logits, *, impl="auto"):
    """Add a block row to four residual streams with precomputed gates.

    Pass contiguous BF16 block [R,2560] and residual [R,10240] tensors and
    contiguous FP32 logits [R,4] on one NPU. The logits are the raw output
    of the gate projection before division by four and sigmoid. Each stream
    receives block * (2 * sigmoid(logit / 4)). Return a new BF16 residual
    of shape [R,10240]. Inputs are unchanged. Auto selects Triton.
    """
    return get_impl_by_name("hyper_conn.hc_apply_inject", impl)(block, residual, logits)
