"""Check precomputed gates independently and against the full HC combine."""

import pytest
import torch
from sgl_kernel_npu.operators.hyper_conn import hc_apply_inject, hc_combine
from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware
from tests.python.operators.hyper_conn.test_hc import _check_graph_updates
from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance
from tests.python.utils.standards import AccuracyStandard

STANDARD = {"torch.bfloat16": AccuracyStandard(atol=0.005, rtol=0.01)}
perf_shape = [1, 8]


def generate_data(rows):
    torch.manual_seed(175)

    def bf16(*shape):
        return (0.2 * torch.randn(*shape)).bfloat16().npu()

    block = bf16(rows, 2560)
    residual = bf16(rows + 1, 10240)[1:]
    normed = bf16(rows, 10240)
    weight = bf16(4, 10240)
    logits = (
        torch.mm(normed, weight.T, out_dtype=torch.float32)
        if rows
        else block.new_empty((0, 4), dtype=torch.float32)
    )
    return block, residual, normed, weight, logits


@pytest.fixture(autouse=True)
def require_arch35():
    if get_hardware().generation != Generation.ARCH35:
        pytest.skip("Validated on arch35")


@pytest.mark.parametrize("rows", [0, 1, 2, 8, 17])
def test_precomputed_injection(rows):
    block, residual, normed, weight, logits = generate_data(rows)
    args = (block, residual, logits)
    saved = [v.clone() for v in args]
    ref = hc_combine(block, residual, normed, weight, 4, 2560)
    executor = check_accuracy(hc_apply_inject, args=args, standard=STANDARD)
    torch.testing.assert_close(executor(), ref, atol=0, rtol=0)
    for item, expected in zip(args, saved):
        torch.testing.assert_close(item, expected, rtol=0, atol=0)
    check_performance(executor, enable_perf=rows in perf_shape)


@pytest.mark.parametrize("rows", [1, 8])
def test_graph_input_and_logit_updates(rows):
    block, residual, _, _, logits = generate_data(rows)
    args = (block, residual, logits)
    updates = [lambda x=x: x.mul_(-0.5).add_(0.03125) for x in args]
    _check_graph_updates(hc_apply_inject, args, updates, standard=STANDARD)


@pytest.mark.extra_checks
def test_reject_invalid_logits():
    block, residual, _, _, logits = generate_data(2)
    for bad in (logits.bfloat16(), logits[:1], logits.T.contiguous().T):
        with pytest.raises(ValueError):
            hc_apply_inject(block, residual, bad)
