# hc_apply_inject

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `auto` / `triton` | — | ✓ |
| `torch_native` | — | ✓ |

## 接口定义

```python
from sgl_kernel_npu.operators.hyper_conn import hc_apply_inject

def hc_apply_inject(block, residual, logits, *, impl="auto"):
    ...
```

```text
gate[r,h] = 2 * sigmoid(logits[r,h] / 4)
output[r, h*2560+d] = residual[r, h*2560+d] + gate[r,h] * block[r,d]
```

## 功能说明

根据预先计算的 FP32 门控投影值，把同一行的块输出分别加到四路残差上。块输出就绪前即可发起门控投影。若投影在另一条流执行，调用方须先等待投影完成。

## 参数与返回值

| 参数 | 形状 | 类型 | 含义 |
| --- | --- | --- | --- |
| block | [R, 2560] | BF16 | 当前块的输出 |
| residual | [R, 10240] | BF16 | 四路输入残差 |
| logits | [R, 4] | FP32 | 缩放和 sigmoid 之前的门控投影值 |
| impl | — | str | 仅限关键字传参，默认值为 `"auto"` |

所有张量均须连续且位于同一 NPU。返回同设备上的新连续 BF16 张量，形状为 [R, 10240]。支持零行输入，保留各输入张量原值。

## triton

默认实现。门控与累加使用 FP32，结果写回 BF16。支持捕获计算图及更新输入后的重放。

## torch_native

使用 CPU FP64 独立计算参考值，须在图捕获范围外调用。

## 示例

```python
import torch
import torch_npu
from sgl_kernel_npu.operators.hyper_conn import hc_apply_inject

residual = torch.randn(1, 10240, device="npu", dtype=torch.bfloat16)
block = torch.randn(1, 2560, device="npu", dtype=residual.dtype)
logits = torch.zeros(1, 4, device="npu", dtype=torch.float32)
y = hc_apply_inject(block, residual, logits)
```
