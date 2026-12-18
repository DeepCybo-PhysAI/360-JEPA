import functools
import gc
import json
import random

import numpy as np
import torch
from detectron2.layers.mask_ops import paste_masks_in_image
from detectron2.structures import BitMasks, Boxes, Instances
from detectron2.utils.events import EventStorage
from PIL import Image
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from pano_jepa import precision

from .detector import SIZE, Probe, coco_head
from .periodic import W, canonical, circular_nms, install, overlap


class Data:
    def __init__(self, split, source, labels):
        self.coco = COCO(str(labels / f"{split}_gt.json"))
        self.ids = sorted(self.coco.imgs)
        self.source = source
        self.valid = json.loads((labels / f"{split}_valid.json").read_text())


def save_result(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


@torch.inference_mode()
def cache(split, body, args):
    ds = Data(split, args.data, args.prepared / "instances")
    keys = ds.ids[:]
    values = {}
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
    for key in keys:
        with Image.open(ds.source / ds.coco.imgs[key]["file_name"]) as image:
            pixels = np.array(
                image.convert("RGB").resize(SIZE[::-1], Image.Resampling.BICUBIC)
            )
        rgb = torch.from_numpy(pixels).cuda().permute(2, 0, 1).float().div_(255)
        with precision.autocast():
            tokens = body(((rgb - mean) / std)[None, :, None])
        assert tokens.shape == (1, 4608, 1024)
        values[key] = (
            tokens.transpose(1, 2)
            .reshape(1, 1024, 48, 96)
            .to(precision.dtype())
            .contiguous()
            .cpu()
        )
    return ds, values


def target_for(ds, key):
    anns = ds.coco.imgToAnns[key]
    target = Instances(SIZE)
    xywh = torch.tensor([a["bbox"] for a in anns], dtype=torch.float32).reshape(-1, 4)
    xywh[:, 2:] += xywh[:, :2]
    target.gt_boxes = Boxes(xywh.cuda() * 3)
    target.gt_classes = torch.tensor(
        [a["category_id"] - 1 for a in anns], device="cuda", dtype=torch.long
    )
    arrays = [mask_util.decode(a["segmentation"]) for a in anns]
    binary = np.stack(arrays) if arrays else np.empty((0, 256, 512), dtype=np.uint8)
    target.gt_masks = BitMasks(
        torch.from_numpy(binary).cuda().repeat_interleave(3, 1).repeat_interleave(3, 2)
    )
    return target


@functools.lru_cache(None)
def gtbox(ds, key):
    rows = []
    for ann in ds.coco.imgToAnns[key]:
        x, y, w, h = mask_util.toBbox(ann["segmentation"])
        cols = np.flatnonzero(mask_util.decode(ann["segmentation"]).any(axis=0))
        gaps = np.diff(np.r_[cols, 512 + cols[0]]) - 1
        j = len(cols) - 1 if gaps[-1] == max(gaps) else gaps.argmax()
        rows.append(
            [int(cols[(j + 1) % len(cols)]), int(y), 512 - int(gaps[j]), int(h)]
        )
    return rows


def targets(ds, key):
    target = target_for(ds, key)
    coords = torch.tensor(gtbox(ds, key), device="cuda", dtype=torch.float32).reshape(
        -1, 4
    )
    coords[:, 2:] += coords[:, :2]
    target.gt_boxes = Boxes(coords * 3)
    return target


class WrapEval(COCOeval):
    def computeIoU(self, imgId, catId):
        dt = self._dts[imgId, catId]
        gt = self._gts[imgId, catId]
        if not dt or not gt:
            return []
        inds = np.argsort([-d["score"] for d in dt], kind="mergesort")[
            : self.params.maxDets[-1]
        ]

        def xyxy(objs):
            a = torch.tensor([d["bbox"] for d in objs], dtype=torch.float64)
            a[:, 2:] += a[:, :2]
            return a

        return overlap(
            xyxy([dt[i] for i in inds]),
            xyxy(gt),
            512,
            torch.tensor([bool(g.get("iscrowd")) for g in gt]),
        ).numpy()


def score(ds, folder, report):
    parts = [json.loads((folder / f"rank{i}.json").read_text()) for i in range(8)]
    assert sorted(k for ids, _, _ in parts for k in ids) == sorted(ds.ids)
    result = {}
    for idx, kind in ((1, "bbox"), (2, "segm")):
        truth = ds.coco
        if kind == "bbox":
            truth = COCO()
            truth.dataset = dict(
                ds.coco.dataset,
                annotations=[
                    dict(a, bbox=b)
                    for key in ds.ids
                    for a, b in zip(ds.coco.imgToAnns[key], gtbox(ds, key))
                ],
            )
            truth.createIndex()
        truth.dataset.setdefault("info", {})
        rows = [r for p in parts for r in p[idx]]
        if not rows:
            result[kind] = dict(AP=0.0, AP50=0.0, AP75=0.0)
            continue
        ev = (WrapEval if idx == 1 else COCOeval)(truth, truth.loadRes(rows), kind)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        result[kind] = dict(zip(("AP", "AP50", "AP75"), (100 * ev.stats[:3]).tolist()))
        if idx == 1:
            hit = np.zeros(2, dtype=int)
            total = hit.copy()
            for e in ev.evalImgs:
                if e is None or e["aRng"] != ev.params.areaRng[0]:
                    continue
                for gid, match, ignore in zip(
                    e["gtIds"], e["gtMatches"][0], e["gtIgnore"]
                ):
                    if not ignore:
                        x, _, w, _ = truth.anns[gid]["bbox"]
                        group = int(x + w > 512)
                        hit[group] += int(match > 0)
                        total[group] += 1
            result[kind]["recall50_counts_nonseam_seam"] = [
                hit.tolist(),
                total.tolist(),
            ]
    save_result(report, result)


@torch.inference_mode()
def evaluate(model, data, folder):
    ds, features = data
    folder.mkdir(exist_ok=True)
    model.eval()
    for rank in range(8):
        ids = ds.ids[rank::8]
        boxes = []
        masks = []
        for key in ids:
            det = model(features[key].cuda())
            coords = det.pred_boxes.tensor / 3
            valid = mask_util.decode(ds.valid[key - 1]).astype(bool)
            for indices in torch.arange(len(det), device=coords.device).split(16):
                if not len(indices):
                    continue
                shifted = coords[indices] + coords.new_tensor([512, 0, 512, 0])
                pasted = paste_masks_in_image(
                    det.pred_masks[indices, 0], Boxes(shifted), (256, 1536)
                )
                pasted = pasted.reshape(-1, 256, 3, 512).any(2).cpu().numpy()
                for i, m in zip(indices.tolist(), pasted):
                    x, y, r, b = coords[i].tolist()
                    base = dict(
                        image_id=key,
                        category_id=1 + int(det.pred_classes[i]),
                        score=float(det.scores[i]),
                    )
                    boxes.append(dict(base, bbox=[x, y, r - x, b - y]))
                    binary = m & valid
                    if binary.any():
                        rle = mask_util.encode(
                            np.asfortranarray(binary.astype("uint8"))
                        )
                        rle["counts"] = rle["counts"].decode()
                        masks.append(dict(base, segmentation=rle))
        save_result(folder / f"rank{rank}.json", [ids, boxes, masks])
    score(ds, folder, folder / "metrics.json")


def tested_probe(*args):
    model = Probe(*args)
    install(model)
    a = torch.tensor([[1519.0, 0, 1552, 8]])
    b = a - torch.tensor([W, 0, W, 0])
    assert overlap(a, b, W).item() == 1.0
    assert overlap(a, torch.tensor([[0.0, 0, 16, 8]]), W).item() > 0.48
    pred = model.model.roi_heads.box_predictor.box2box_transform
    assert pred.get_deltas(a, b).abs().max() == 0
    assert circular_nms(
        canonical(torch.cat([a, b]), W),
        torch.tensor([1.0, 0.5]),
        torch.tensor([0, 0]),
        0.5,
        10,
    ).tolist() == [0]
    from detectron2.structures import BitMasks

    bitmap = torch.zeros(1, 8, W, dtype=torch.bool)
    bitmap[:, :, :16] = bitmap[:, :, 1519:] = True
    assert BitMasks(bitmap).crop_and_resize(a, 4).all()
    print("circular geometry tests passed", flush=True)
    return model


def detection(args, body):
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    tag = "instances"
    dest = args.output / tag
    dest.mkdir(exist_ok=True)
    data = {s: cache(s, body, args) for s in ("train", "val", "test")}
    body.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(42)
    ds, features = data["train"]
    assert len(features) == 1000
    head = tested_probe(coco_head(args.coco)).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.0001, weight_decay=0.05)
    cpu_rng = [torch.get_rng_state() for _ in range(8)]
    cuda_rng = [torch.cuda.get_rng_state() for _ in range(8)]
    best = -1.0
    with EventStorage() as storage:
        for ep in range(1, 41):
            head.train()
            shards = [ds.ids[r::8] for r in range(8)]
            for r, keys in enumerate(shards):
                random.Random(42 + r + ep * 8).shuffle(keys)
            for i, batch in enumerate(zip(*shards)):
                step = (ep - 1) * 125 + i + 1
                factor = min(1.0, step / 250.0) * (
                    0.01 if step > 4500 else 0.1 if step > 3750 else 1.0
                )
                for group in opt.param_groups:
                    group["lr"] = 0.0001 * factor
                opt.zero_grad(set_to_none=True)
                losses = []
                for r, key in enumerate(batch):
                    torch.set_rng_state(cpu_rng[r])
                    torch.cuda.set_rng_state(cuda_rng[r])
                    loss = head(features[key].cuda(), targets(ds, key))
                    (loss / 8).backward()
                    losses.append(loss.detach())
                    cpu_rng[r] = torch.get_rng_state()
                    cuda_rng[r] = torch.cuda.get_rng_state()
                average = torch.stack(losses).mean().item()
                if not 0 <= average < float("inf"):
                    raise ValueError((tag, step, average))
                opt.step()
                storage.step()
                if step == 1 or step % 125 == 0:
                    print(tag, step, average, flush=True)
            if ep % 5 == 0:
                folder = dest / f"val_ep{ep:02d}"
                evaluate(head, data["val"], folder)
                score = json.loads((folder / "metrics.json").read_text())["segm"]["AP"]
                if score > best:
                    best = score
                    torch.save(head.state_dict(), dest / "best.pt")
                    save_result(dest / "selected.json", dict(epoch=ep, mask_ap=score))
    head.load_state_dict(
        torch.load(dest / "best.pt", map_location="cpu", weights_only=True)
    )
    evaluate(head, data["test"], dest / "test")

    return json.loads((dest / "test/metrics.json").read_text())
