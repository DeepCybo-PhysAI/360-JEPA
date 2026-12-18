import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

from pano_jepa import precision
from pano_jepa.data import normalize, read_erp
from pano_jepa.geometry import directions, warp
from pano_jepa.models import encoder


class Stanford(Dataset):
    def __init__(self, root, split, task):
        from third_party.equissl.data.stanford2d3d_depth import Stanford2D3DDepth
        from third_party.equissl.data.stanford2d3d_seg import Stanford2D3DSeg

        cls = Stanford2D3DDepth if task == "depth" else Stanford2D3DSeg
        self.source = cls(str(root), split=split, augment=False)
        self.key = "sphere_gt_depth" if task == "depth" else "sphere_gt_sem"
        if len(self.source) != {"train": 1000, "test": 373}[split]:
            raise ValueError(f"Incomplete {split} split: {len(self.source)} images")

    def __len__(self):
        return len(self.source)

    def __getitem__(self, i):
        rgb = read_erp(self.source.samples[i][0])
        return rgb, self.source[i][self.key]


@torch.no_grad()
def features(model, rgb):
    with precision.autocast():
        tokens = model(rgb)
    return precision.store(tokens.transpose(1, 2).reshape(len(rgb), -1, 16, 32)).contiguous()


def cache(model, dataset):
    xs, ys, images = [], [], []
    for rgb, labels in DataLoader(dataset, batch_size=8, num_workers=2):
        xs.append(features(model, normalize(rgb.cuda())).cpu())
        ys.append(labels)
        images.append(rgb)
    return TensorDataset(torch.cat(xs), torch.cat(ys)), torch.cat(images)


class Head(nn.Module):
    def __init__(self, channels, grid, depth):
        super().__init__()
        if depth:
            self.conv = nn.Conv2d(768, 14, 1)
        self.conv = nn.Conv2d(channels, 1 if depth else 14, 1)
        self.register_buffer("grid", grid)

    def forward(self, x):
        logits = self.conv(x.float())
        return (
            F.grid_sample(
                logits,
                self.grid.expand(len(x), -1, -1, -1),
                padding_mode="border",
                align_corners=False,
            )
            .squeeze(2)
            .transpose(1, 2)
        )


def fit(data, grid, depth):
    torch.manual_seed(42)
    head = Head(data.tensors[0].shape[1], grid, depth).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    loader = DataLoader(
        data, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(42)
    )
    for _ in range(8):
        for x, y in loader:
            pred = head(x.cuda())
            y = y.cuda()
            if depth:
                valid = y > 0.01
                loss = (pred.squeeze(-1) - y).abs()[valid].mean()
            else:
                loss = F.cross_entropy(pred.transpose(1, 2), y.long(), ignore_index=0)
            if not torch.isfinite(loss):
                raise ValueError("Invalid probe loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return head.eval()


def depth_metrics(head, data):
    from third_party.equissl.depth import evaluate

    batches = (
        {"sphere_rgb": x, "sphere_gt_depth": y, "sphere_valid_mask": y > 0.01}
        for x, y in DataLoader(data, batch_size=8)
    )
    return evaluate(head, batches)


@torch.no_grad()
def segmentation(model, head, data, images, rotate):
    from third_party.equissl.utils.sphere import sample_so3_rotation_bounded
    from trimesh_utils import IcoSphereRef

    hist = torch.zeros((4, 14, 14), dtype=torch.long, device="cuda")
    rays = directions(256, 512, "cuda")
    normals = IcoSphereRef("vertex").get_normals(6)
    tree = cKDTree(normals)
    np.random.seed(42)
    for _ in range(150):
        sample_so3_rotation_bounded(90)
    for rgb, x, y in DataLoader(TensorDataset(images, *data.tensors), batch_size=8):
        image = normalize(rgb.cuda()).squeeze(2)
        for i in range(31 if rotate else 1):
            if i:
                matrix = sample_so3_rotation_bounded(90)
                rotation = torch.tensor(
                    matrix, dtype=torch.float32, device="cuda"
                ).expand(len(y), -1, -1)
                view = warp(image, rays, rotation)
                z = features(model, view.unsqueeze(2))
                labels = y[:, tree.query(normals @ matrix.T)[1]]
            else:
                z, labels = x.cuda(), y
            pred = head(z).argmax(-1)
            index = labels.cuda().long() * 14 + pred
            hist[(i + 9) // 10] += torch.bincount(
                index.flatten(), minlength=196
            ).reshape(14, 14)

    def miou(h):
        tp = h.diag()[1:]
        union = (h.sum(0) + h.sum(1))[1:] - tp
        return (tp[union > 0] / union[union > 0]).mean().item()

    result = {"miou": miou(hist[0])}
    if rotate:
        result["rotated_miou"] = float(np.mean([miou(h) for h in hist[1:]]))
        if result["miou"] > 0:
            result["relative_drop"] = 1 - result["rotated_miou"] / result["miou"]
    return result


def dense(args, model, task):
    depth = task == "depth"
    train = Stanford(args.data, "train", task)
    test = Stanford(args.data, "test", task)
    training, _ = cache(model, train)
    testing, images = cache(model, test)
    head = fit(training, train.source.label_grid, depth)
    metrics = (
        depth_metrics(head, testing)
        if depth
        else segmentation(
            model, head, testing, images, args.rotate or args.task == "all"
        )
    )
    torch.save(head.cpu().state_dict(), args.output / f"{task}_head.pt")
    if not depth and args.task in ("all", "spherical"):
        from repbench.spherical import spherical

        metrics.update(
            spherical(model, args.output, test.source, images, testing.tensors[1])
        )
    return dict(
        task=task, seed=42, epoch=8, train=len(train), test=len(test), metrics=metrics
    )


def run(args, model, task):
    if task in ("depth", "segmentation", "spherical"):
        return dense(args, model, "segmentation" if task == "spherical" else task)
    if task == "normal":
        from repbench.normal import normal

        return normal(model, args.prepared / "normal", args.output)
    if task == "scene":
        from repbench.scene import scene

        return scene(model, args.data, args.output)
    if task == "pose":
        from repbench.pose import pose

        return pose(model, args.pose_data, args.pose_source)
    if task == "instances":
        from repbench.detection import detection

        return detection(args, model)
    from repbench.restoration import restore

    return restore(model, task, args.weather, args.output / task)


TASKS = (
    "segmentation",
    "depth",
    "normal",
    "scene",
    "rain",
    "fog",
    "mixed_noise",
    "instances",
)


def main():
    import os

    os.environ.setdefault(
        "SPHERE_UFORMER_SRC", str(Path("external/sphere_uformer/src").resolve())
    )
    parser = argparse.ArgumentParser(description="360RepBench frozen probes")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/stanford"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--weather", type=Path, default=Path("data/panoenhance"))
    parser.add_argument(
        "--coco", type=Path, default=Path("weights/model_final_6146ed.pkl")
    )
    parser.add_argument(
        "--pose-data", type=Path, help="Local OmniEgoPose V5 indoor ERP root"
    )
    parser.add_argument(
        "--pose-source", type=Path, help="Local source scene metadata root"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--task", choices=[*TASKS, "pose", "spherical", "all"], required=True
    )
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument(
        "--dtype",
        choices=precision.CHOICES,
        default="auto",
        help="Encoder precision; auto uses bf16 on Ampere or newer and fp16 otherwise",
    )
    args = parser.parse_args()
    tasks = TASKS if args.task == "all" else [args.task]
    if args.task == "pose" or args.pose_data or args.pose_source:
        if args.task not in ("all", "pose") or not (
            args.pose_data and args.pose_source
        ):
            parser.error(
                "Use --pose-data and --pose-source together with --task pose or all"
            )
        for path in (
            args.pose_data / "dataset.json",
            args.pose_data / "sequences",
            args.pose_source / "sequences",
        ):
            if not path.exists():
                parser.error(f"Missing pose input: {path}")
        if args.task == "all":
            tasks = ("pose", *TASKS)
    if args.rotate and args.task not in ("segmentation", "spherical", "all"):
        parser.error("--rotate applies to segmentation")
    config = yaml.safe_load(args.config.read_text())
    if set(tasks) & {"rain", "fog", "mixed_noise"} and config["backbone"] != "dinov3":
        parser.error("The four-layer restoration probe requires a DINOv3-L encoder.")
    if "instances" in tasks:
        from importlib import import_module

        import_module("repbench.detection")

        if not args.coco.is_file():
            parser.error(f"Missing COCO checkpoint {args.coco}")
    torch.set_num_threads(3)
    print(f"Encoder precision {precision.set_dtype(args.dtype)}", flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    model = encoder(config, args.checkpoint).eval().requires_grad_(False).cuda()
    results = {}
    for task in tasks:
        print(f"Running {task}", flush=True)
        results[task] = run(args, model, task)
        text = json.dumps(results[task], indent=2, allow_nan=False)
        (args.output / f"{task}.json").write_text(text)
        print(text, flush=True)
        torch.cuda.empty_cache()
    if args.task == "all":
        (args.output / "all.json").write_text(
            json.dumps(results, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
