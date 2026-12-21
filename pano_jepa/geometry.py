import math

import torch
from torch.nn import functional as F


def directions(height, width, device="cpu"):
    colat, lon = torch.meshgrid(
        (torch.arange(height) + 0.5) * math.pi / height,
        (torch.arange(width) + 0.5) * 2 * math.pi / width - math.pi,
        indexing="ij",
    )
    return torch.stack(
        (colat.sin() * lon.cos(), colat.sin() * lon.sin(), colat.cos()), -1
    ).to(device)


def warp(source, rays, rotation):
    v = torch.einsum("bij,hwj->bhwi", rotation, rays)
    width = source.shape[-1]
    x = torch.atan2(v[..., 1], v[..., 0]) / math.pi * width / (width + 2)
    y = 2 * v[..., 2].clamp(-1, 1).acos() / math.pi - 1
    padded = F.pad(source, (1, 1, 0, 0), mode="circular")
    # Clamp to the outermost pixel centers instead of asking grid_sample for
    # border padding: the result is identical, and MPS does not implement
    # grid_sample border padding.
    height, width = padded.shape[-2:]
    grid = torch.stack(
        (
            x.clamp(-1 + 1 / width, 1 - 1 / width),
            y.clamp(-1 + 1 / height, 1 - 1 / height),
        ),
        -1,
    )
    return F.grid_sample(padded, grid, padding_mode="zeros", align_corners=False)


def masks(batch, generator, device="cpu"):
    hidden = torch.zeros(batch, 16, 32, dtype=torch.bool)
    offsets = torch.randint(9, (batch, 2, 2), generator=generator)
    for b in range(batch):
        for row in range(2):
            for col in range(2):
                x = 16 * col + int(offsets[b, row, col])
                hidden[b, 8 * row : 8 * row + 8, x : x + 8] = True
    hidden = hidden.flatten(1)
    ids = torch.arange(512).expand(batch, -1)
    return tuple(
        ids[region].reshape(batch, 256).to(device) for region in (~hidden, hidden)
    )


def area(indices):
    return ((indices // 32 + 0.5) * math.pi / 16).sin()
