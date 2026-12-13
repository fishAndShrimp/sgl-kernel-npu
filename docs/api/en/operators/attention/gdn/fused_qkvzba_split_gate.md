# fused_qkvzba_split_gate

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `auto` / `triton` | — | ✓ |
| `torch_native` | — | ✓ |

## Signature

```python
from sgl_kernel_npu.operators.attention.gdn import fused_qkvzba_split_gate

def fused_qkvzba_split_gate(qkvz, ba, A_log, dt_bias, *, impl="auto"):
    ...
```

```text
x = A + dt_bias
G = -exp(A_log) * softplus(x, beta=1, threshold=20)
```

## Description

Unpack projections for short GDN verification windows and compute the log decay in the same pass. Each row contains two Q heads, two K heads and six V heads with dimension 128. B is returned before sigmoid.

## Parameters and return value

| Parameter | Shape | Type | Meaning |
| --- | --- | --- | --- |
| qkvz | [R, 2048] | BF16 | Contiguous Q, K, V and Z segments |
| ba | [R, 12] | BF16 | Six B lanes followed by six A lanes |
| A_log | [6] | FP32 or BF16 | Log coefficient per value head |
| dt_bias | [6] | FP32 or BF16 | Softplus bias per value head |
| impl | — | str | Keyword-only, defaults to `"auto"` |

Pass contiguous tensors on one NPU with 1 to 16 rows. Returns four new contiguous tensors on the same device. QKV [R, 1280], Z [R, 6, 128] and B [R, 6] are BF16. G [R, 6] is FP32. Inputs are unchanged.

## triton

The default kernel writes one row per program, using FP32 for the log decay.

## torch_native

Independent FP64 CPU reference for accuracy checks outside graph capture.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.attention.gdn import fused_qkvzba_split_gate

qkvz = torch.randn(8, 2048, dtype=torch.bfloat16, device="npu")
ba = torch.randn(8, 12, dtype=torch.bfloat16, device="npu")
coeff = torch.randn(6, device="npu")
bias = torch.zeros(6, device="npu")
qkv, z, b, g = fused_qkvzba_split_gate(qkvz, ba, coeff, bias)
```
