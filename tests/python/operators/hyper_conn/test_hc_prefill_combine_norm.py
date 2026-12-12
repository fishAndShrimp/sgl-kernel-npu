"""Check both sides of the residual rounding boundary through the public API."""

import pytest
import torch
from sgl_kernel_npu.operators.hyper_conn import hc_prefill_combine_norm

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

# Compare the differently ordered reductions to within BF16 rounding noise.
STANDARD = {"torch.bfloat16": AccuracyStandard(atol=0.005, rtol=0.01)}
perf_shape = [(504, False), (2784, False)]


def generate_data(rows, shared):
    torch.manual_seed(31)

    def bf16(*shape):
        return (0.2 * torch.randn(shape, dtype=torch.float32)).bfloat16()

    residual = bf16(rows, 10240)
    block = bf16(rows, 2560)
    logits = torch.randn(rows, 4, dtype=torch.float32)
    scale = bf16(2560) if shared else bf16(4, 2560)
    return residual, block, logits, scale, 1e-6, 4


@pytest.mark.parametrize(
    "rows,shared",
    [
        pytest.param(504, False, id="qwen4-exp-prefill-t504-h2560"),
        pytest.param(2784, False, id="qwen4-exp-prefill-t2784-h2560"),
        pytest.param(1, False, id="edge-single-row"),
        pytest.param(512, True, id="edge-shared-scale"),
        pytest.param(513, False, id="edge-four-row-tile-tail"),
    ],
)
def test_hc_prefill_combine_norm(rows, shared):
    executor = check_accuracy(
        hc_prefill_combine_norm,
        args=generate_data(rows, shared),
        standard=STANDARD,
    )
    check_performance(executor, enable_perf=(rows, shared) in perf_shape)
