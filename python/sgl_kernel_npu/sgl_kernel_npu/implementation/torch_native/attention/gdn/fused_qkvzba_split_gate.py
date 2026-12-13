"""Independent split and softplus reference for GDN verification."""

import torch


def fused_qkvzba_split_gate(qkvz, ba, A_log, dt_bias):
    q, k, v, z = torch.split(qkvz.cpu(), [256, 256, 768, 768], dim=-1)
    b, a = ba.cpu().chunk(2, dim=-1)
    decay = -A_log.cpu().double().exp() * torch.nn.functional.softplus(
        a.double() + dt_bias.cpu().double(), beta=1.0, threshold=20.0
    )
    out = (torch.cat((q, k, v), dim=1), z.reshape(-1, 6, 128), b, decay.float())
    return tuple(x.contiguous().to(qkvz.device) for x in out)
