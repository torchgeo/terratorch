"""
Code from https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/simple_vit.py

"""

import torch


def posemb_sincos_2d(h, w, dim, temperature: int = 10000, dtype=None):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    assert (dim % 4) == 0, "feature dimension must be multiple of 4 for sincos emb"
    omega = torch.arange(dim // 4, dtype=torch.float32) / (dim // 4 - 1)
    omega = 1.0 / (temperature**omega)

    y = y.flatten()[:, None] * omega[None, :]
    x = x.flatten()[:, None] * omega[None, :]
    pe = torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=1)
    return pe.to(dtype=dtype or torch.get_default_dtype())


def posemb_sincos_2d_with_gsd(h, w, dim, gsd=1.0, temperature: int = 10000, dtype=None):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    assert (dim % 4) == 0, "feature dimension must be multiple of 4 for sincos emb"

    if torch.is_tensor(gsd):
        if dtype is None and gsd.is_floating_point():
            dtype = gsd.dtype
        gsd = gsd.to(device=x.device, dtype=torch.float32)
    omega = torch.arange(dim // 4, dtype=torch.float32) / (dim // 4 - 1)
    omega = 1.0 / (temperature ** (2 * omega / dim)) * (gsd / 1.0)  # Adjusted for g

    y = y.flatten()[:, None] * omega[None, :]
    x = x.flatten()[:, None] * omega[None, :]
    pe = torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=1)
    return pe.to(dtype=dtype or torch.get_default_dtype())


def posemb_sincos_1d(waves, dim, temperature: int = 10000, dtype=None):
    assert dim % 2 == 0, "Feature dimension must be a multiple of 2 for sincos embedding"
    waves = torch.arange(waves) if isinstance(waves, int) else waves

    if dtype is None and waves.is_floating_point():
        dtype = waves.dtype
    omega = torch.arange(dim // 2, device=waves.device, dtype=torch.float32) / (dim // 2 - 1)
    omega = 1.0 / (temperature**omega)

    scaled_waves = waves[:, None] * omega[None, :]
    pe = torch.cat((scaled_waves.sin(), scaled_waves.cos()), dim=1)

    return pe.to(dtype=dtype or torch.get_default_dtype())
