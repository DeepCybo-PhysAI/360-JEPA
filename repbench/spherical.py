import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader

gh, gw = 16, 32


def rays(h, w):
    lat = torch.pi * (0.5 - (torch.arange(h, device="cuda") + 0.5) / h)
    lon = 2 * torch.pi * ((torch.arange(w, device="cuda") + 0.5) / w - 0.5)
    p, t = torch.meshgrid(lat, lon, indexing="ij")
    return torch.stack([p.cos() * t.cos(), p.cos() * t.sin(), p.sin()], -1)


def sample_grid(d, w):
    return torch.stack(
        [
            torch.atan2(d[..., 1], d[..., 0]) / torch.pi * w / (w + 2),
            -2 / torch.pi * d[..., 2].clamp(-1, 1).asin(),
        ],
        -1,
    )


ANGLES = [0, 90]
VIEWS = [
    (a, axis, sign)
    for a in ANGLES
    for axis in ("x", "y")
    for sign in (-1, 1)
    if a == 90 or (axis == "x" and sign == -1)
]


def tokens(m, tag, x):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = m(x[:, :, None])
    assert z.shape[:2] == (len(x), 512)
    return z.float()


def normalize(im):
    x = im.cuda().float() / 255
    return (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


def matrix(axis, angle):
    m = torch.as_tensor(
        Rotation.from_euler(axis, angle, degrees=True).as_matrix(),
        dtype=torch.float32,
        device="cuda",
    )
    return m.round() if angle % 90 == 0 else m


def semantic(m, tag, dest, files, labels_ds):
    h = torch.load(dest / f"{tag}_head.pt", weights_only=True, map_location="cuda")
    base = h["grid"]
    lat = -base[..., 1] * torch.pi / 2
    lon = base[..., 0] * torch.pi
    d = torch.stack([lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()], -1)
    xy = rays(256, 512)
    geom = []
    for a, axis, s in VIEWS:
        mat = matrix(axis, a * s)
        target = d @ mat.T
        dst = sample_grid(target, 32)
        dst[..., 0] *= 34 / 32
        pole = (d @ matrix(axis, 90 * s).T)[..., 2].abs()
        fixed = [
            (lat.abs() < torch.pi / 6) & (pole > np.sin(np.pi / 3)),
            (lat.abs() < torch.pi / 6) & (pole < 0.5),
        ]
        zz = target[..., 2].abs()
        bins = [
            zz < 0.5,
            (zz >= 0.5) & (zz < np.sin(np.pi / 3)),
            zz >= np.sin(np.pi / 3),
        ]
        assert (sum(v.int() for v in bins) == 1).all()
        geom.append(
            (
                sample_grid(xy @ mat, 512),
                dst if a else base,
                [v.flatten() for v in fixed + bins],
            )
        )
    area = (1 - rays(16, 32)[..., 2].square()).sqrt().reshape(1, 512, 1)

    def pred(z, g):
        logits = F.conv2d(
            z.transpose(1, 2).reshape(len(z), -1, 16, 32),
            h["conv.weight"],
            h["conv.bias"],
        )
        return (
            F.grid_sample(
                logits,
                g.expand(len(z), -1, -1, -1),
                padding_mode="border",
                align_corners=False,
            )
            .squeeze(2)
            .argmax(1)
        )

    hist = []
    descriptors = []
    for batch, (im, labels) in enumerate(
        DataLoader(labels_ds, batch_size=8, num_workers=4)
    ):
        x = normalize(im)
        y = labels.cuda().long()
        key = tokens(m, tag, x)
        p0 = pred(key, base)
        padded = F.pad(x, (1, 1, 0, 0), mode="circular")
        offset = torch.arange(len(x), device="cuda")[:, None] * 196 + 14 * y
        H = []
        D = []
        for j, (a, axis, s) in enumerate(VIEWS):
            warp, dst, masks = geom[j]
            z = (
                tokens(
                    m,
                    tag,
                    F.grid_sample(
                        padded,
                        warp.expand(len(x), -1, -1, -1),
                        padding_mode="border",
                        align_corners=False,
                    ),
                )
                if a
                else key
            )
            p = pred(z, dst) if a else p0
            D.append(
                F.normalize((F.normalize(z, dim=-1) * area).sum(1), dim=-1)
                .cpu()
                .numpy()
            )
            counts = []
            for mask in masks:
                valid = (y > 0) & mask[None, :]
                for prediction in (p0, p):
                    ids = (offset + prediction)[valid]
                    counts.append(
                        torch.bincount(ids, minlength=len(x) * 196).reshape(
                            len(x), 14, 14
                        )
                    )
            H.append(torch.stack(counts, 1).cpu().numpy().astype(np.int32))
        hist.append(np.stack(H, 1))
        descriptors.append(np.stack(D, 1))
        if batch % 10 == 0:
            print(tag, "sem", batch, flush=True)
    np.savez_compressed(
        dest / f"{tag}_semantic.npz", hist=np.concatenate(hist), images=files
    )
    np.save(dest / f"{tag}_room.npy", np.concatenate(descriptors))


def corr(m, tag, dest, files, labels_ds):
    rays0 = rays(gh, gw).reshape(gh * gw, 3)
    rot = torch.tensor(
        Rotation.random(16, random_state=731).as_matrix(),
        dtype=torch.float32,
        device="cuda",
    )
    dist = ((rays0 @ rot) @ rays0.T).clamp(-1, 1).acos().rad2deg()
    grids = sample_grid(rays(256, 512) @ rot[:, None], 512)
    arr = []
    for im, _ in DataLoader(labels_ds, batch_size=8, num_workers=4):
        x = normalize(im)
        base = F.normalize(tokens(m, tag, x), dim=-1)
        padded = F.pad(x, (1, 1, 0, 0), mode="circular")
        out = []
        for g in grids:
            v = F.grid_sample(
                padded,
                g.expand(len(x), -1, -1, -1),
                padding_mode="border",
                align_corners=False,
            )
            ids = (
                F.normalize(tokens(m, tag, v), dim=-1) @ base.transpose(1, 2)
            ).argmax(-1)
            out.append(ids.cpu().numpy().astype(np.uint16))
        arr.append(np.stack(out, 1))
    np.savez_compressed(
        dest / f"{tag}_matches.npz",
        ids=np.concatenate(arr),
        angles=dist.cpu().numpy(),
        images=files,
    )


def heading(m, tag, dest, files, labels_ds):
    rng = np.random.default_rng(191)
    truth = rng.uniform(0, 360, (len(files), 8)).astype(np.float32)
    grid = rays(256, 512)
    t = torch.arange(gw, device="cuda")
    shifts = torch.arange(0, 360, 5, device="cuda") * gw / 360
    src = t[None, :] + shifts[:, None]
    lo = src.floor().long() % gw
    frac = (src % 1)[None, :, None, :, None]
    lat = rays(gh, gw)[:, 0, 2].asin().cos()
    longitude = (torch.arange(512, device="cuda") + 0.5 - 256) * 360 / 512
    patchlon = (t + 0.5 - gw / 2) * 360 / gw
    bins = [90]
    predictions = []
    for batch, (im, _) in enumerate(DataLoader(labels_ds, batch_size=4, num_workers=4)):
        x = normalize(im)
        n = len(x)
        base = F.normalize(tokens(m, tag, x), dim=-1).reshape(n, gh, gw, -1)
        a = base[:, :, lo].transpose(1, 2)
        b = base[:, :, (lo + 1) % gw].transpose(1, 2)
        bank = F.normalize(a * (1 - frac) + b * frac, dim=-1)
        padded = F.pad(x, (1, 1, 0, 0), mode="circular")
        arr = []
        for k in range(8):
            angles = (
                torch.tensor(truth[batch * 4 : batch * 4 + n, k], device="cuda")
                * torch.pi
                / 180
            )
            lon = grid[..., 1].atan2(grid[..., 0])[None] + angles[:, None, None]
            gx = ((lon / torch.pi + 1) % 2 - 1) * 512 / 514
            gy = (-grid[..., 2].asin() * 2 / torch.pi).expand_as(gx)
            view = F.grid_sample(
                padded,
                torch.stack([gx, gy], -1),
                align_corners=False,
                padding_mode="border",
            )
            masked = torch.cat(
                [view * (longitude.abs() < w / 2)[None, None, None, :] for w in bins]
            )
            zz = F.normalize(tokens(m, tag, masked), dim=-1).reshape(
                len(bins), n, gh, gw, -1
            )
            estimates = []
            for ix, w in enumerate(bins):
                weight = lat[:, None] * (patchlon.abs() < w / 2)[None, :]
                scores = torch.einsum("bkhwd,bhwd,hw->bk", bank, zz[ix], weight)
                estimates.append(scores.argmax(1).cpu().numpy() * 5)
            arr.append(np.stack(estimates, 1))
        predictions.append(np.stack(arr, 1))
        if batch % 20 == 0:
            print(tag, "heading", batch, flush=True)
    np.savez_compressed(
        dest / f"{tag}_heading.npz",
        truth=truth,
        estimate=np.concatenate(predictions),
        width=bins,
        images=files,
    )


def score(tag, d, names):
    n = len(names)
    assert n > 0 and n == len(set(names))

    def load(group):
        return np.load(d / f"{tag}_{group}.npz")

    ms = load("matches")
    hd = load("heading")
    sm = load("semantic")
    for z in (ms, hd, sm):
        assert list(z["images"]) == names
    ids = ms["ids"]
    assert ids.shape == (n, 16, 512)
    errs = ms["angles"][np.arange(16)[:, None], np.arange(512), ids].ravel()
    w = np.broadcast_to(
        np.sin((np.arange(16) + 0.5) / 16 * np.pi).repeat(32), ids.shape
    ).ravel()
    order = errs.argsort()
    cs = w[order].cumsum()
    median = errs[order[np.searchsorted(cs, cs[-1] / 2)]]
    err = abs((hd["estimate"][:, :, 0] - hd["truth"] + 180) % 360 - 180)
    assert err.size == hd["truth"].size and hd["width"].tolist() == [90]
    H = sm["hist"].reshape(n, len(VIEWS), 5, 2, 14, 14)[:, 1:, 0, 1].sum((0, 1))
    diag = H.diagonal()[1:]
    union = (H.sum(0) + H.sum(1))[1:] - diag
    ds = np.load(d / f"{tag}_room.npy")
    assert ds.shape == (n, len(VIEWS), ds.shape[-1])
    room = np.array(
        [
            re.fullmatch(
                r"(area_5[ab])_camera_[0-9a-f]+_(.+)_frame_equirectangular_domain_rgb.npz",
                s,
            ).groups()
            for s in names
        ]
    )
    same = (room[:, None, :] == room[None, :, :]).all(-1)
    exc = np.eye(n, dtype=bool)
    pos = same & ~exc
    valid = pos.any(1)
    assert valid.any()
    sim = ds[:, 1:] @ ds[:, 0].T
    sim = np.where(exc[:, None, :], -np.inf, sim)
    top = sim.argmax(-1)
    rec = 100 * pos[np.arange(n)[:, None], top][valid].mean()
    result = dict(
        polar_miou=100 * (diag[union > 0] / union[union > 0]).mean(),
        median_deg=float(median),
        heading_deg=float(err.mean()),
        retrieval_R1=rec,
    )
    assert np.isfinite(list(result.values())).all()
    return result


@torch.inference_mode()
def spherical(model, dest, source, images, labels):
    from torch.utils.data import TensorDataset

    tag = "segmentation"
    files = [
        Path(f).parents[2].name + "_" + Path(f).stem + ".npz" for f, _ in source.samples
    ]
    ds = TensorDataset(images, labels)
    torch.backends.cuda.matmul.allow_tf32 = False
    for fn in (corr, heading, semantic):
        fn(model, tag, dest, files, ds)
    return score(tag, dest, files)
