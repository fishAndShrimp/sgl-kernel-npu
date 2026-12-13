"""Compare fused verify gating with the two public operators and a CPU reference."""

import pytest
import torch
from sgl_kernel_npu.operators.attention.gdn import (
    fused_gdn_gating_without_sigmoid,
    fused_qkvzba_split_gate,
    fused_qkvzba_split_reshape_cat_contiguous,
)
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

perf_shape = [1, 8, 16]
STANDARD = {
    "torch.bfloat16": AccuracyStandard(atol=0.0, rtol=0.0),
    "torch.float32": AccuracyStandard(atol=2e-6, rtol=2e-5),
}


@pytest.fixture(autouse=True)
def require_arch35():
    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("Short verify gating requires arch35")


def inputs(rows, dtype):
    torch.manual_seed(2036)
    return (
        torch.randn(rows + 1, 2048, dtype=torch.bfloat16).npu()[1:],
        torch.randn(rows, 12, dtype=torch.bfloat16).npu(),
        torch.randn(6, dtype=torch.float32).npu(),
        torch.randn(6, dtype=dtype).npu(),
    )


def check_separate(args, actual):
    qkvz, ba, coeff, bias = args
    qkv, z, b, a = fused_qkvzba_split_reshape_cat_contiguous(qkvz, ba, 2, 6, 128, 128)
    decay, _ = fused_gdn_gating_without_sigmoid(coeff, a, b, bias)
    expected = (qkv, z, b, decay[0])
    for x, y in zip(actual, expected, strict=True):
        assert x.is_contiguous()
        torch.testing.assert_close(x, y, atol=0, rtol=0)


@pytest.mark.parametrize("rows", [1, 4, 6, 8, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_qkvzba_split_gate(rows, dtype):
    args = inputs(rows, dtype)
    saved = [x.clone() for x in args]
    executor = check_accuracy(fused_qkvzba_split_gate, args=args, standard=STANDARD)
    check_separate(args, executor())
    for x, original in zip(args, saved):
        torch.testing.assert_close(x, original, atol=0, rtol=0)
    check_performance(
        executor, enable_perf=rows in perf_shape and dtype == torch.bfloat16
    )


def test_graph_gating_threshold():
    args = inputs(8, torch.bfloat16)
    for _ in range(3):
        fused_qkvzba_split_gate(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = fused_qkvzba_split_gate(*args)
    for threshold in (20.0, 24.0, -24.0):
        args[0].neg_()
        args[1][:, 6:].fill_(threshold)
        args[2].mul_(-0.5)
        args[3].zero_()
        graph.replay()
        torch.npu.synchronize()
        check_separate(args, actual)


@pytest.mark.extra_checks
def test_invalid_gate_layouts():
    x, y, c, b = inputs(8, torch.bfloat16)
    for invalid in (
        (x[:0], y[:0], c, b),
        (x, y[:1], c, b),
        (x.float(), y, c, b),
        (x, y, c[:5], b),
        (x, y, c, b.cpu()),
        (x, y, c, b.repeat(2)[::2]),
        inputs(17, torch.float32),
    ):
        with pytest.raises(ValueError):
            fused_qkvzba_split_gate(*invalid)
