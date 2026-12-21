import os
import re
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pano_jepa.data import normalize, read_erp


class Rooms:
    def __init__(self, root, split):

        src = Path(os.environ["SPHERE_UFORMER_SRC"])
        lines = (
            (src / f"data/splits_2d3d/stanford2d3d_{split}.txt")
            .read_text()
            .splitlines()
        )
        self.files = [l.split()[0] for l in lines if l.strip()]
        self.root = root
        self.labels = []
        for f in self.files:
            match = re.search(r"camera_[^_]+_(.+?)_\d+_frame", f)
            if match is None:
                raise ValueError(f"Unexpected Stanford2D3D split entry: {f}")
            self.labels.append(match[1])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        return read_erp(self.root / self.files[index])


@torch.no_grad()
def extract(model, ds):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.cat(
            [
                model(normalize(x.cuda())).float().mean(1).cpu()
                for x in DataLoader(ds, batch_size=16, num_workers=4)
            ]
        )


def scene(model, root, dest):
    CFG = dict(seed=42, batch=16, lr=1e-3, weight_decay=0.01, epochs=8)
    train, test = Rooms(root, "train"), Rooms(root, "test")
    assert (len(train), len(test)) == (1000, 373)
    assert all(p.startswith("area_5") for p in test.files) and all(
        not p.startswith("area_5") for p in train.files
    )
    classes = sorted(set(train.labels))
    unseen = sorted(set(test.labels) - set(classes))
    if unseen:
        raise ValueError(f"Test rooms missing from training labels: {unseen}")
    y, target = [
        torch.tensor([classes.index(c) for c in dataset.labels])
        for dataset in (train, test)
    ]
    x, xt = [extract(model, ds).float() for ds in (train, test)]
    torch.manual_seed(CFG["seed"])
    head = nn.Linear(x.shape[-1], len(classes)).cuda()
    batches = DataLoader(
        TensorDataset(x, y),
        batch_size=CFG["batch"],
        shuffle=True,
        generator=torch.Generator().manual_seed(CFG["seed"]),
    )
    opt = torch.optim.AdamW(
        head.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"]
    )
    for _ in range(CFG["epochs"]):
        for features, label in batches:
            loss = nn.functional.cross_entropy(head(features.cuda()), label.cuda())
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = head(xt.cuda()).argmax(1).cpu()
    correct = (target == pred).sum().item()
    result = dict(
        classes=classes,
        correct=correct,
        total=len(test),
        top1=correct / len(test),
        majority_baseline=float((target == y.bincount().argmax()).double().mean()),
    )

    torch.save(head.cpu().state_dict(), dest / "scene_head.pt")
    return result
