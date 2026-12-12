# hc_mix

## Hardware support

| impl | arch22 | arch35 |
| --- | --- | --- |
| `triton` / `auto` | Supported | Supported |
| `torch_native` | Supported | Supported |

## Signature

`auto` → `triton`.

```python
from sgl_kernel_npu.operators.hyper_conn import hc_mix

def hc_mix(x, down, up, hc, hs, *, impl="auto"):
    ...
```

## Description

Mix four streams with sigmoid gates. Inputs x and down use BF16. The up projection accepts BF16 or FP32 weights. The output is BF16 with shape [R,2560].

All tensors are on the same NPU. Inputs are not modified; zero rows return empty output.

Let `h = SiLU(x @ down.T / 4)` and `g = sigmoid(h @ up.T)`. Reshape x and g to `[R,4,2560]`; output `sum(g*x, dim=1)/4`.

## Parameters and return value

| Parameter | Type | Shape / dtype | Default | Constraints |
| --- | --- | --- | --- | --- |
| `x` | Tensor | [R,10240], BF16 | required | Contiguous NPU input. |
| `down` | Tensor | [320,10240], BF16 | required | Contiguous on x.device. |
| `up` | Tensor | [10240,320], BF16 or FP32 | required | Contiguous on x.device. |
| `hc / hs` | int | — | required | 4 / 2560. |
| `impl` | str | — | "auto" | Keyword-only: auto, triton, torch_native. |

| Return | Type | Shape | Dtype | Device / layout |
| --- | --- | --- | --- | --- |
| `output` | Tensor | [R,2560] | BF16 | Input device; contiguous, newly allocated. |

## triton

The down projection multiplies BF16 `x` and `down.T` and returns FP32. The up projection uses FP32 for both operands. Providing the up weight in FP32 avoids a cast on each call and doubles the storage for that weight. The mixed output is stored in BF16.

Default implementation. Checks input metadata before launch. Supports graph capture and replay after in-place input updates.

## torch_native

Independent CPU FP64 reference; returns results to the input device. Use outside graph capture. Select explicitly with `impl="torch_native"`.

## Example

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import hc_mix

x = torch.randn(1, 10240, device="npu", dtype=torch.bfloat16)
down = torch.zeros(320, 10240, device="npu", dtype=x.dtype)
up = torch.zeros(10240, 320, device="npu", dtype=x.dtype)
y = hc_mix(x, down, up, 4, 2560, impl="auto")
```
