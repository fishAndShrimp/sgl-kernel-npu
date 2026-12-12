# hc_prefill_combine_norm

## 硬件支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| triton | 不支持 | 支持 |
| torch_native | 未验证 | 支持 |

## 函数原型

```python
from sgl_kernel_npu.operators.hyper_conn import hc_prefill_combine_norm

hc_prefill_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count, *, impl="auto")
```

## 功能说明

将门控后的块输出加到四路残差上，先舍入为 BF16，再对每路的 2560 个通道分别计算 Gemma RMSNorm。

```text
y = bf16(residual + 2 * sigmoid(injection_logits / hc_count) * block_output)
z = bf16(y * rsqrt(mean(y ** 2) + eps) * (1 + norm_weight))
```

## 参数与返回值

所有张量在同一 NPU 上，通道维步长为 1。R 表示行数。

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `residual` | Tensor | BF16 [R, 10240]，四路展平的残差 |
| `block_output` | Tensor | BF16 [R, 2560]，共享的更新量 |
| `injection_logits` | Tensor | FP32 [R, 4]，门控投影 |
| `norm_weight` | Tensor | 连续 BF16，形状为 [2560] 时共享，形状为 [4, 2560] 时逐路使用 |
| `eps` | float | 加在均方值上的常量 |
| `hc_count` | int | 必须为 4 |
| `impl` | str | 默认 `auto` 使用 `triton`，参考实现为 `torch_native`。 |

| 返回值 | 类型和形状 |
| --- | --- |
| 残差 y | BF16 张量 [R, 10240] |
| 归一化结果 z | BF16 张量 [R, 10240] |

## Triton 后端

一次调用完成残差合并与归一化，使用 FP32 累加。

## torch_native 后端

使用张量运算分别计算两个公式。

## 示例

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
