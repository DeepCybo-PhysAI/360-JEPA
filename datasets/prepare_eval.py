import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SPLITS = {
    "train": "c521f5d029d96961d65418eb919b6f86d2639b2a5634cff98a1f36e169674df0",
    "val": "9b1f756fe3d07d80fdac5081f4dc849ec001feb611c6da06fc3102a3c00fcdf9",
    "test": "1d3a6dd0dde71d70dfb898d4ddb8caca91659fd7f0a1b0e6474eeba7e29f3838",
}


def split_names(splits):
    names = {}
    for split, digest in SPLITS.items():
        file = splits / f"stanford2d3d_{split}.txt"
        if (
            hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != digest
        ):
            raise ValueError(f"Check SphereUFormer split: {file}")
        files = [l.split()[0] for l in file.read_text().splitlines() if l.strip()]
        names[split] = [f.split("/")[0] + "_" + Path(f).stem + ".npz" for f in files]
    return names


def normals(src, tmp, names):
    tmp.mkdir(parents=True, exist_ok=True)
    manifests = {k: names[k] for k in ("train", "test")}
    rows = np.arange(512) * 4 + 2
    cols = np.arange(1024) * 4 + 2

    def process(area):
        raw = src / area / "pano"
        rgbfiles = sorted((raw / "rgb").glob("*.png"))
        assert rgbfiles
        acc = np.zeros((512, 4096, 3), np.uint32)
        for f in rgbfiles:
            with Image.open(f) as im:
                assert im.size == (4096, 2048)
                acc += np.asarray(im.convert("RGB"))[rows]
        area_valid = acc.max(-1) >= len(rgbfiles)
        for subset in manifests.values():
            for name in subset:
                a, suffix = name.split("_camera_", 1)
                if a != area:
                    continue
                stem = "camera_" + suffix.removesuffix("_domain_rgb.npz")

                def path(t, end, stem=stem):
                    return raw / t / (stem + "_domain_" + end)

                rt = np.array(
                    json.loads(path("pose", "pose.json").read_text())[
                        "camera_rt_matrix"
                    ]
                )
                yaw = math.atan2(rt[2, 1], rt[2, 0])
                shift = round(-yaw / (2 * math.pi) * 4096)
                x = (cols - shift) % 4096
                with Image.open(path("rgb", "rgb.png")) as im:
                    rgb = np.asarray(im.convert("RGB"))[rows[:, None], x]
                with Image.open(path("normal", "normals.png")) as im:
                    n = np.asarray(im.convert("RGB"))[rows[:, None], x].copy()
                n[:, :, 1] = 255 - n[:, :, 1]
                n[~area_valid[:, x]] = 128
                Image.fromarray(n).save(tmp / (name + ".normal.png"), compress_level=2)
                Image.fromarray(rgb).resize((512, 256), Image.Resampling.BICUBIC).save(
                    tmp / (name + ".rgb.png"), compress_level=2
                )
        print(area, "complete", flush=True)

    areas = sorted(
        {n.split("_camera_")[0] for names in manifests.values() for n in names}
    )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(process, areas))
    (tmp / "manifest.json").write_text(json.dumps(manifests))


def rle(mask):
    from pycocotools import mask as coco_mask

    seg = coco_mask.encode(np.asfortranarray(mask, dtype=np.uint8))
    seg["counts"] = seg["counts"].decode("ascii")
    return seg


def instances(data, OUT, splits, metadata):
    from pycocotools import mask as coco_mask

    OUT.mkdir(parents=True, exist_ok=True)
    cats = ["chair", "table", "sofa", "bookcase", "board", "door", "window"]
    labels = json.loads(metadata.read_text())
    all_names = split_names(splits)
    assert len(labels) == len(set(labels))

    lookup = np.array(
        [
            cats.index(x.split("_")[0]) + 1 if x.split("_")[0] in cats else 0
            for x in labels
        ]
    )
    camera = cv2.imread(str(splits.parent / "stanford2d3d_mask_pretty.png"), 0)
    camera = cv2.resize(camera, (512, 256), interpolation=cv2.INTER_NEAREST) > 0
    counts = {}
    for split in ("train", "val", "test"):
        listing = splits / f"stanford2d3d_{split}.txt"
        names = all_names[split]
        files = [
            line.split()[0] for line in listing.read_text().splitlines() if line.strip()
        ]

        def one(pair, names=names, split=split):
            i, file = pair
            assert names[i] == file.split("/")[0] + "_" + Path(file).stem + ".npz"
            assert file.startswith("area_5") == (split == "test")
            raw = cv2.imread(
                str(
                    data
                    / file.replace("/rgb/", "/semantic/").replace(
                        "_rgb.png", "_semantic.png"
                    )
                ),
                cv2.IMREAD_COLOR,
            )
            if raw is None:
                raise FileNotFoundError(file)
            b, g, r = cv2.split(
                cv2.resize(
                    raw, (512, 256), interpolation=cv2.INTER_NEAREST_EXACT
                ).astype(np.int32)
            )
            ids = r * 65536 + g * 256 + b
            valid = (ids > 0) & (ids < len(labels)) & camera
            ids[~valid] = 0
            ann = []
            for k in np.unique(ids):
                cat = int(lookup[k])
                if cat:
                    mask = ids == k
                    seg = rle(mask)
                    ann.append(
                        dict(
                            image_id=i + 1,
                            category_id=cat,
                            instance_id=int(k),
                            segmentation=seg,
                            area=int(mask.sum()),
                            bbox=coco_mask.toBbox(seg).tolist(),
                            iscrowd=0,
                        )
                    )
            im = dict(id=i + 1, file_name=file, height=256, width=512)
            return im, ann, rle(valid)

        images, annotations, valid = [], [], []
        with ThreadPoolExecutor(6) as ex:
            for im, anns, v in ex.map(one, enumerate(files)):
                images.append(im)
                valid.append(v)
                for a in anns:
                    a["id"] = len(annotations) + 1
                    annotations.append(a)
        obj = dict(
            images=images,
            annotations=annotations,
            categories=[dict(id=i + 1, name=c) for i, c in enumerate(cats)],
        )
        (OUT / f"{split}_gt.json").write_text(json.dumps(obj))
        (OUT / f"{split}_valid.json").write_text(json.dumps(valid))
        hist = np.bincount(
            [a["image_id"] for a in annotations], minlength=len(images) + 1
        )[1:]
        counts[split] = dict(
            images=len(images),
            instances=len(annotations),
            max_instances=int(hist.max()),
            empty_images=int((hist == 0).sum()),
            per_class={
                c: sum(a["category_id"] == i + 1 for a in annotations)
                for i, c in enumerate(cats)
            },
            manifest_sha256=hashlib.sha256(listing.read_bytes()).hexdigest(),
        )
        print(split, counts[split], flush=True)
    (OUT / "audit.json").write_text(json.dumps(counts, indent=2))

    if [counts[k]["instances"] for k in SPLITS] != [46706, 1840, 10733]:
        raise ValueError(
            "Unexpected instance counts. Check semantic_labels.json and source images."
        )


def check_weather(root):
    ids = set()
    for split, expected in (("train", 8000), ("val", 1000), ("test", 1000)):
        rows = (root / f"{split}.jsonl").read_text().splitlines()
        if len(rows) != expected:
            raise ValueError(f"{split} must contain {expected} panoramas")
        for line in rows:
            record = json.loads(line)
            if record["id"] in ids or record["split"] != split:
                raise ValueError(f"Duplicate or misplaced image {record['id']}")
            ids.add(record["id"])
            for key in ("clean", "rain", "fog", "mixed_noise"):
                file = root / record["paths"][key]
                if not file.is_file():
                    raise FileNotFoundError(file)
        print(split, len(rows))


def main():
    p = argparse.ArgumentParser(description='Build the Stanford normal cache and seven-class COCO targets locally.')
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("data/prepared"))
    p.add_argument("--labels", type=Path)
    p.add_argument(
        "--task", choices=["normal", "instances", "weather", "all"], default="all"
    )
    args = p.parse_args()
    if args.task == "weather":
        return check_weather(args.data)
    splits = (
        Path(os.getenv("SPHERE_UFORMER_SRC", "external/sphere_uformer/src"))
        / "data/splits_2d3d"
    )
    names = split_names(splits)
    if args.task != "normal":
        if not args.labels:
            p.error("Provide --labels pointing to Stanford semantic_labels.json")
        instances(args.data, args.output / "instances", splits, args.labels)
    if args.task != "instances":
        normals(args.data, args.output / "normal", names)


if __name__ == "__main__":
    main()
