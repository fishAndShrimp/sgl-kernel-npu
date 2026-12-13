# hc_apply_inject

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `auto` / `triton` | — | ✓ |
| `torch_native` | — | ✓ |

## Signature

```python
from sgl_kernel_npu.operators.hyper_conn import hc_apply_inject

def hc_apply_inject(block, residual, logits, *, impl="auto"):
    ...
```

```text
gate[r,h] = 2 * sigmoid(logits[r,h] / 4)
output[r, h*2560+d] = residual[r, h*2560+d] + gate[r,h] * block[r,d]
```

## Description

Use the unscaled FP32 result of the injection projection to add a block to four residual streams. The caller can run the projection before the block is ready. When using a separate stream, wait for the projection before calling this operator.

## Parameters and return value

| Parameter | Shape | Type | Meaning |
| --- | --- | --- | --- |
| block | [R, 2560] | BF16 | Output of the current block |
| residual | [R, 10240] | BF16 | Four input streams |
| logits | [R, 4] | FP32 | Raw gate projection before scaling and sigmoid |
| impl | — | str | Keyword-only, defaults to `"auto"` |

All tensors must be contiguous and on the same NPU. Returns a new contiguous BF16 tensor of shape [R, 10240] on the same device. Empty rows are supported. Inputs are unchanged.

## triton

The default implementation computes the gates and accumulation in FP32 and stores BF16 output. Supports graph capture and replay with updated inputs.

## torch_native

Independent CPU FP64 reference. Use outside graph capture.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import hc_apply_inject

residual = torch.randn(1, 10240, device="npu", dtype=torch.bfloat16)
block = torch.randn(1, 2560, device="npu", dtype=residual.dtype)
logits = torch.zeros(1, 4, device="npu", dtype=torch.float32)
y = hc_apply_inject(block, residual, logits)
```
