# fused_qkvzba_split_gate

## 硬件支持

| impl | arch22 | arch35 |
| --- | --- | --- |
| `auto` / `triton` | — | ✓ |
| `torch_native` | — | ✓ |

## 函数签名

```python
from sgl_kernel_npu.operators.attention.gdn import fused_qkvzba_split_gate

def fused_qkvzba_split_gate(qkvz, ba, A_log, dt_bias, *, impl="auto"):
    ...
```

```text
x = A + dt_bias
G = -exp(A_log) * softplus(x, beta=1, threshold=20)
```

## 功能

在 GDN 短序列验证中，将投影拆分和对数衰减计算合为一次读写。每行含 2 个 Q 头、2 个 K 头和 6 个 V 头，头维均为 128。B 保留 sigmoid 前的值。

## 参数与返回值

| 参数 | 形状 | 类型 | 含义 |
| --- | --- | --- | --- |
| qkvz | [R, 2048] | BF16 | Q、K、V 和 Z 顺序拼接 |
| ba | [R, 12] | BF16 | 6 个 B 值后接 6 个 A 值 |
| A_log | [6] | FP32 或 BF16 | 每个值头的对数系数 |
| dt_bias | [6] | FP32 或 BF16 | 每个值头的 softplus 偏置 |
| impl | — | str | 仅限关键字传参，默认值为 `"auto"` |

所有输入必须连续且位于同一 NPU，行数 R 为 1 至 16。返回同设备上的四个新连续张量。QKV [R, 1280]、Z [R, 6, 128] 和 B [R, 6] 使用 BF16。G [R, 6] 使用 FP32。输入保持不变。

## triton

默认实现由每个程序处理一行，用 FP32 计算对数衰减。

## torch_native

在图捕获之外以 CPU 双精度独立计算参考值，供精度检查使用。

## 示例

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
