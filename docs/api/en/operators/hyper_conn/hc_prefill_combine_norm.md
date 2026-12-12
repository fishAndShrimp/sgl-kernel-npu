# hc_prefill_combine_norm

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| triton | Unsupported | Supported |
| torch_native | Unverified | Supported |

## Signature

```python
from sgl_kernel_npu.operators.hyper_conn import hc_prefill_combine_norm

hc_prefill_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count, *, impl="auto")
```

## Description

For each of four streams, add a gated block output and round to BF16 before computing Gemma RMSNorm. The mean is over the 2560 channels of one stream.

```text
y = bf16(residual + 2 * sigmoid(injection_logits / hc_count) * block_output)
z = bf16(y * rsqrt(mean(y ** 2) + eps) * (1 + norm_weight))
```

## Parameters and returns

All tensors are on one NPU with unit channel stride. R denotes the row count.

| Name | Type | Description |
| --- | --- | --- |
| `residual` | Tensor | BF16 [R, 10240], four flattened streams |
| `block_output` | Tensor | BF16 [R, 2560], shared update |
| `injection_logits` | Tensor | FP32 [R, 4], gate logits |
| `norm_weight` | Tensor | Contiguous BF16 [2560] shared or [4, 2560] per stream |
| `eps` | float | Added to the mean square |
| `hc_count` | int | Must equal 4 |
| `impl` | str | Defaults to `auto`, which selects `triton`. Use `torch_native` for the reference. |

| Output | Type and shape |
| --- | --- |
| Combined residual y | BF16 tensor [R, 10240] |
| Normalized streams z | BF16 tensor [R, 10240] |

## Triton backend

Combines and normalizes rows in one launch with FP32 accumulation.

## torch_native backend

Evaluates the two formulas separately using tensor operations.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import hc_prefill_combine_norm

with torch.device("npu"):
    residual = torch.randn(8, 10240, dtype=torch.bfloat16)
    block = torch.randn(8, 2560, dtype=torch.bfloat16)
    gates = torch.randn(8, 4, dtype=torch.float32)
    scale = torch.zeros(4, 2560, dtype=torch.bfloat16)
    y, z = hc_prefill_combine_norm(residual, block, gates, scale, 1e-6, 4, impl="auto")
```
