import csv
import json
import math
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from pano_jepa.memory import require_host_bytes


def conv(block, x):
    return block(F.pad(F.pad(x, (1, 1, 0, 0), "circular"), (0, 0, 1, 1), "reflect"))


def weights(x):
    h = x.shape[-2]
    return (
        ((torch.arange(h, device=x.device) + 0.5) / h * math.pi).sin().view(1, 1, h, 1)
    )


def metrics(x, y):
    x = x.clamp(0, 1)
    w = weights(x)

    def avg(a):
        return (a * w).mean((1, 2, 3)) / w.mean()

    diff = (x - y).square()
    psnr = lambda mse: -10 * torch.log10(mse.clamp_min(1e-12))
    lum = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    a = (x * lum).sum(1, keepdim=True)
    b = (y * lum).sum(1, keepdim=True)
    k = torch.arange(-5, 6, device=x.device).float()
    k = torch.softmax(-k.square() / (2 * 1.5**2), 0)

    def blur(t):
        h = F.conv2d(F.pad(t, (5, 5, 0, 0), "circular"), k.view(1, 1, 1, 11))
        return F.conv2d(F.pad(h, (0, 0, 5, 5), "reflect"), k.view(1, 1, 11, 1))

    m, n = blur(a), blur(b)
    ssim = (
        (2 * m * n + 0.01**2)
        * (2 * (blur(a * b) - m * n) + 0.03**2)
        / (
            (m * m + n * n + 0.01**2)
            * (blur(a * a) + blur(b * b) - m * m - n * n + 0.03**2)
        )
    )
    return torch.stack(
        [psnr(avg(diff)), avg(ssim), psnr(diff.mean((1, 2, 3)))], 1
    ).tolist()


def extra(x, y):
    x = x.float().clamp(0, 1)
    y = y.float()
    d = x - y
    lum = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    a = (x * lum).sum(1, keepdim=True)
    b = (y * lum).sum(1, keepdim=True)
    k = torch.arange(-5, 6, device=x.device).float()
    k = torch.softmax(-k.square() / 4.5, 0)

    def blur(t):
        t = F.conv2d(F.pad(t, (5, 5, 0, 0), "circular"), k.view(1, 1, 1, 11))
        return F.conv2d(F.pad(t, (0, 0, 5, 5), "reflect"), k.view(1, 1, 11, 1))

    u, v = blur(a), blur(b)
    s = (
        (2 * u * v + 0.0001)
        * (2 * (blur(a * b) - u * v) + 0.0009)
        / (
            (u * u + v * v + 0.0001)
            * (blur(a * a) + blur(b * b) - u * u - v * v + 0.0009)
        )
    )
    rmse = d.square().mean((1, 2, 3)).sqrt()
    return torch.stack(
        (
            -20 * rmse.clamp_min(1e-6).log10(),
            s.mean((1, 2, 3)),
            d.abs().mean((1, 2, 3)),
            rmse,
        ),
        1,
    ).tolist()


class Dataset:
    def __init__(self, task, data):
        self.rows = [
            json.loads(l)
            for s in ("train", "test")
            for l in (data / (s + ".jsonl")).read_text().splitlines()
        ]
        self.task = task
        self.data = data

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p = self.rows[i]["paths"]
        return tuple(
            torch.from_numpy(
                cv2.cvtColor(cv2.imread(str(self.data / p[k])), cv2.COLOR_BGR2RGB)
            ).permute(2, 0, 1)
            for k in (self.task, "clean")
        )


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(1024, 16, 1)
        self.fuse = nn.Conv2d(16, 24, 3)
        self.body = nn.Conv2d(24, 24, 3)
        self.extra = nn.ModuleList(
            [
                nn.ModuleList([nn.Conv2d(24, 24, 3), nn.Conv2d(24, 24, 3)])
                for _ in range(3)
            ]
        )
        self.out = nn.Conv2d(24, 3, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, 0.5)

    def forward(self, z, ys, xs, height, width):
        p = torch.cat(
            [
                F.conv2d(t, w, b)
                for t, w, b in zip(
                    z.unbind(1), self.patch.weight.chunk(4), self.patch.bias.chunk(4)
                )
            ],
            1,
        )
        p = F.pad(p, (1, 1, 0, 0), "circular")
        gx = (
            2
            * ((xs[:, None] + torch.arange(width, device=z.device) + 0.5) / 32 + 1)
            / 34
            - 1
        )
        gy = 2 * (ys[:, None] + torch.arange(height, device=z.device) + 0.5) / 512 - 1
        grid = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, :, None]), -1)
        p = F.grid_sample(
            p.float(), grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        h = F.gelu(conv(self.fuse, p))
        h = h + F.gelu(conv(self.body, h))
        for a, b in self.extra:
            h = h + conv(b, F.gelu(conv(a, h)))
        return conv(self.out, h).float()


def cache_features(model, x):
    body = model.body
    layers = body.layer
    prefix = 1 + body.config.num_register_tokens
    hs = {}
    handles = []
    for k in (6, 12, 18):

        def capture(m, i, a, k=k):
            hs[k] = a[0] if isinstance(a, tuple) else a

        handles.append(layers[k - 1].register_forward_hook(capture))
    if torch.cuda.mem_get_info()[0] > 55 * 1024**3:
        device = "cuda"
    else:
        device = "cpu"
        require_host_bytes(
            len(x) * 4 * 1024 * 16 * 32 * 2, "The feature cache for tracks 5-7"
        )
    feats = torch.empty(
        (len(x), 4, 1024, 16, 32),
        dtype=torch.bfloat16,
        device=device,
    )
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(x), 8):
                rgb = F.avg_pool2d(x[i : i + 8].cuda().float() / 255, 2)
                rgb = (
                    rgb - rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
                ) / rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
                last = body(pixel_values=rgb).last_hidden_state
                toks = [body.norm(hs[k]) for k in (6, 12, 18)] + [last]
                for j, t in enumerate(toks):
                    feats[i : i + len(t), j] = (
                        t[:, prefix:].transpose(1, 2).reshape(-1, 1024, 16, 32)
                    )
    finally:
        for handle in handles:
            handle.remove()
    return feats


def restore(model, task, data, d):
    cv2.setNumThreads(1)
    d.mkdir(parents=True, exist_ok=True)
    arm = "features"
    ds = Dataset(task, data)
    assert (
        len(ds) == 9000
        and ds.rows[7999]["split"] == "train"
        and ds.rows[8000]["split"] == "test"
    )
    require_host_bytes(2 * 9000 * 3 * 512 * 1024, "The RGB cache for tracks 5-7")
    x = torch.empty((9000, 3, 512, 1024), dtype=torch.uint8)
    y = torch.empty_like(x)
    for i, (a, b) in enumerate(
        DataLoader(ds, batch_size=4, num_workers=6, prefetch_factor=1)
    ):
        x[i * 4 : i * 4 + len(a)] = a
        y[i * 4 : i * 4 + len(b)] = b

    ts = time.monotonic()
    feats = cache_features(model, x)
    torch.manual_seed(42)
    head = Decoder().cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=0.0001)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 8, eta_min=0.00003)
    losses = []
    latitude = weights(y)[0, 0, :, 0].cuda()
    for epoch in range(8):
        rng = np.random.default_rng(42 + epoch)
        order = rng.permutation(8000)
        total = 0.0
        for off in range(0, 8000, 16):
            ids = order[off : off + 16]
            ys = rng.integers(0, 385, size=len(ids))
            xs = rng.integers(0, 897, size=len(ids))

            def crops(buf):
                return (
                    torch.stack(
                        [
                            buf[i, :, v : v + 128, u : u + 128]
                            for i, v, u in zip(ids, ys, xs)
                        ]
                    )
                    .cuda()
                    .float()
                    / 255
                )

            b = crops(y)
            v = torch.tensor(ys, device="cuda")
            u = torch.tensor(xs, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = head(feats[ids].cuda(), v, u, 128, 128)
            w = latitude[v[:, None] + torch.arange(128, device="cuda")][
                :, None, 10:-10, None
            ]
            loss = ((pred - b)[:, :, 10:-10, 10:-10].abs() * w).mean() / w.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
        losses.append(total / 500)
        sch.step()
        print(task, arm, epoch + 1, losses[-1], flush=True)
    torch.save(head.state_dict(), d / "head_final.pt")
    head.eval()
    rows = []
    with torch.no_grad():
        for i in range(8000, 9000, 2):
            a = x[i : i + 2].cuda().float() / 255
            b = y[i : i + 2].cuda().float() / 255
            zero = torch.zeros(len(a), device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = head(feats[i : i + 2].cuda(), zero, zero, 512, 1024)
            for name, z in [("input", a), ("restored", pred)]:
                metric = metrics(z, b)
                ext = extra(z, b)
                for j, (m, e) in enumerate(zip(metric, ext)):
                    rows.append(
                        dict(
                            id=ds.rows[i + j]["id"],
                            source=name,
                            ws_psnr=m[0],
                            ws_ssim_y=m[1],
                            psnr=e[0],
                            ssim_y=e[1],
                        )
                    )
    with (d / "test.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    rpt = dict(
        task=task,
        arm=arm,
        epoch=8,
        updates=4000,
        seed=42,
        loss=losses,
        seconds=time.monotonic() - ts,
    )
    for name in ("input", "restored"):
        sub = [r for r in rows if r["source"] == name]
        assert len({r["id"] for r in sub}) == 1000
        rpt[name] = {
            k: float(np.mean([r[k] for r in sub]))
            for k in ["psnr", "ssim_y", "ws_psnr", "ws_ssim_y"]
        }
        assert all(np.isfinite(list(rpt[name].values())))
    tmp = d / "metrics.tmp"
    tmp.write_text(json.dumps(rpt, indent=2))
    tmp.replace(d / "metrics.json")
    del feats

    return rpt
