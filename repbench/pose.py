import json
import random

import numpy as np
import torch
from PIL import Image
from torchvision.ops import roi_align

JOINTS = [0, 1, 2, 4, 5, 7, 8, 10, 11, 12, 15, 16, 17, 18, 19, 20, 21]
NAMES = "pelvis left_hip right_hip left_knee right_knee left_ankle right_ankle left_foot right_foot neck head left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist".split()


def frame_data(seq, pose, frame, basis):
    tag = f"{frame:06d}"
    lens = np.asarray(Image.open(seq / "source_lens" / f"{tag}.png"))
    person = np.asarray(Image.open(seq / "segmentation" / f"{tag}.png")) == 1
    h, w = lens.shape
    ys, xs = person.nonzero()
    if not len(xs):
        return
    cols = np.unique(xs)
    gaps = np.diff(cols, append=cols[0] + w)
    cut = int((cols[gaps.argmax()] + gaps.max() // 2) % w) if gaps.max() > 1 else 0
    xs = (xs - cut) % w
    box = np.array([xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h])
    joints = np.zeros((len(JOINTS), 2))
    matches = np.zeros(len(JOINTS), int)
    for camera in (0, 1):
        rotation = pose["world_to_camera"][frame, camera, :3, :3]
        ray = pose["joints_camera"][frame, camera, JOINTS] @ rotation @ basis
        x = (np.arctan2(ray[:, 0], ray[:, 2]) / (2 * np.pi) + 0.5) % 1
        y = 0.5 - np.arctan2(ray[:, 1], np.hypot(ray[:, 0], ray[:, 2])) / np.pi
        iy = np.clip((y * h).astype(int), 0, h - 1)
        ix = (x * w).astype(int) % w
        ok = (
            pose["visibility"][frame, camera, JOINTS]
            & (lens[iy, ix] == camera)
            & person[iy, ix]
        )
        joints[ok] = np.stack(((x - cut / w) % 1, y), axis=-1)[ok]
        matches += ok
    valid = matches == 1
    if valid.sum() >= 4:
        return dict(
            rgb=str(seq / "rgb" / f"{tag}.jpg"),
            cut=cut,
            box=box.tolist(),
            joints=joints.tolist(),
            valid=valid.tolist(),
        )


def manifest(data_root, source_root):
    ids = sorted(json.loads((data_root / "dataset.json").read_text())["groups"]["all"])
    random.Random(42).shuffle(ids)
    used = set()
    rows = []
    splits = ["train"] * 16 + ["val"] * 4 + ["test"] * 6
    for sid in ids:
        scene = json.loads(
            (source_root / "sequences" / sid / "scene.json").read_text()
        )["scene_id"]
        if scene in used:
            continue
        seq = data_root / "sequences" / sid
        basis = np.array(
            json.loads((seq / "conversion.json").read_text())["erp_to_world"]
        )
        with np.load(seq / "source_smplx.npz") as archive:
            pose = {
                k: archive[k]
                for k in ["world_to_camera", "joints_camera", "visibility"]
            }
        frames = np.linspace(0, len(pose["visibility"]) - 1, 4, dtype=int)
        group = [frame_data(seq, pose, i, basis) for i in frames]
        if not all(group):
            continue
        split = splits[len(used)]
        rows.extend(dict(split=split, scene=scene, seq=sid, **r) for r in group)
        used.add(scene)
        if len(used) == len(splits):
            break
    if len(rows) != 104:
        raise ValueError(
            "Expected 26 eligible scenes with four frames each, "
            f"found {len(used)} eligible scenes"
        )
    return rows


def rgb(row):
    im = np.asarray(Image.open(row["rgb"]).convert("RGB"))
    return Image.fromarray(np.roll(im, -row["cut"], axis=1)).resize(
        (1024, 512), Image.Resampling.BICUBIC
    )


@torch.no_grad()
def extract(rows, model):
    features = []
    for row in rows:
        x = (
            torch.tensor(np.array(rgb(row)), device="cuda").permute(2, 0, 1).float()
            / 255
        )
        x = (x - x.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )[:, None, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            patches = model(x[None, :, None])
        assert patches.shape[:2] == (1, 2048)
        grid = patches.transpose(1, 2).reshape(1, -1, 32, 64).float()
        box = x.new_tensor(row["box"]) * x.new_tensor([64, 32, 64, 32])
        features.append(
            roi_align(grid, [box[None]], (4, 4), aligned=True).flatten().cpu()
        )
    return torch.stack(features)


def pose(model, data_root, source_root):
    rows = manifest(data_root, source_root)
    counts = {
        s: sum(row["split"] == s for row in rows) for s in ("train", "val", "test")
    }
    rows = [r for r in rows if r["split"] != "val"]
    x = extract(rows, model).double()
    boxes = torch.tensor([r["box"] for r in rows])
    wh = boxes[:, 2:] - boxes[:, :2]
    y = (torch.tensor([r["joints"] for r in rows]) - boxes[:, None, :2]) / wh[:, None]
    visible = torch.tensor([r["valid"] for r in rows])
    masks = {
        s: torch.tensor([r["split"] == s for r in rows])
        for s in ["train", "val", "test"]
    }
    x -= x[masks["train"]].mean(0)
    kernel = x @ x.T
    kernel /= kernel.diagonal()[masks["train"]].mean()

    def fit(alpha):
        pred = torch.zeros_like(y)
        for j in range(len(JOINTS)):
            ok = masks["train"] & visible[:, j]
            if not ok.any():
                continue
            mean = y[ok, j].mean(0)
            pred[:, j] = mean
            if alpha:
                weights = torch.linalg.solve(
                    kernel[ok][:, ok] + alpha * torch.eye(int(ok.sum())),
                    (y[ok, j] - mean).double(),
                )
                pred[:, j] += (kernel[:, ok] @ weights).float()
        return pred

    def score(pred, split):
        diff = (pred - y) * wh[:, None] * torch.tensor([1024, 512])
        valid = visible & masks[split][:, None]
        dist = diff.norm(dim=-1) / (wh * torch.tensor([1024, 512])).amax(1)[:, None]
        return dict(
            PCK10=float((dist[valid] <= 0.10).float().mean()),
            PCK05=float((dist[valid] <= 0.05).float().mean()),
            joints=int(valid.sum()),
        )

    alpha = 1.0
    pred = fit(alpha)
    result = dict(
        seed=42,
        counts=counts,
        alpha=alpha,
        test=score(pred, "test"),
        mean_pose=score(fit(None), "test"),
        train_counts=visible[masks["train"]].sum(0).tolist(),
    )
    return result
