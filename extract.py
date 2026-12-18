import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from pano_jepa import precision
from pano_jepa.data import normalize, read_erp
from pano_jepa.models import encoder

SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return read_erp(self.paths[index]), index


def collect(source):
    if source.is_dir():
        return sorted(p for p in source.rglob("*") if p.suffix.lower() in SUFFIXES)
    lines = source.read_text(encoding="utf-8").splitlines()
    return [source.parent / s.strip() for s in lines if s.strip()]


def capture(model, layers):
    """Record the normalized patch tokens after the given 1-based DINOv3 blocks."""
    if not hasattr(model, "body"):
        raise ValueError("--layers requires a DINOv3 encoder")
    body, saved = model.body, {}
    blocks = body.model.layer if hasattr(body, "model") else body.layer

    def hook(index):
        def save(module, inputs, output):
            saved[index] = output[0] if isinstance(output, tuple) else output

        return save

    handles = [blocks[k - 1].register_forward_hook(hook(k)) for k in layers]

    def read():
        return torch.stack([body.norm(saved[k])[:, model.prefix :] for k in layers], 1)

    return read, handles


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Extract dense grids from 2:1 RGB panoramas.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="One panorama; writes one tensor file")
    source.add_argument(
        "--images", type=Path, help="A folder of panoramas or a UTF-8 list of paths"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Tensor file for --image, folder for --images"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--layers",
        type=lambda s: [int(k) for k in s.split(",")],
        help="Comma-separated 1-based DINOv3 blocks, e.g. 6,12,18,24 (default: final output)",
    )
    parser.add_argument(
        "--dtype",
        choices=precision.CHOICES,
        default="fp32",
        help="Encoder precision; auto uses bf16 on Ampere or newer and fp16 otherwise",
    )
    parser.add_argument(
        "--save-dtype", choices=("fp32", "fp16", "bf16"), default="fp32", help="Stored tensor type"
    )
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and args.dtype != "fp32":
        parser.error("Reduced precision needs a CUDA device; use --dtype fp32 on CPU")
    precision.set_dtype(args.dtype)
    model = (
        encoder(yaml.safe_load(args.config.read_text()), args.checkpoint)
        .eval()
        .to(device)
    )
    read, handles = capture(model, args.layers) if args.layers else (None, [])
    save_dtype = precision.DTYPES[args.save_dtype]
    paths = [args.image] if args.image else collect(args.images)
    root = None if args.image else args.images if args.images.is_dir() else args.images.parent
    loader = DataLoader(
        Images(paths),
        batch_size=args.batch_size,
        num_workers=args.workers if len(paths) > 1 else 0,
    )
    try:
        for rgb, index in loader:
            with precision.autocast(device):
                tokens = model(normalize(rgb.to(device)))
                if read:
                    tokens = read()
            grid = tokens.float().reshape(*tokens.shape[:-2], 16, 32, -1)
            if not torch.isfinite(grid).all():
                raise ValueError("Non-finite features")
            for i, g in zip(index.tolist(), grid.to(save_dtype).cpu()):
                if args.image:
                    out = args.output
                else:
                    try:
                        name = paths[i].relative_to(root)
                    except ValueError:
                        name = Path(paths[i].name)
                    out = (args.output / name).with_suffix(".pt")
                out.parent.mkdir(exist_ok=True, parents=True)
                torch.save(g.clone(), out)
                if args.image:
                    print(out, tuple(g.shape))
    finally:
        for handle in handles:
            handle.remove()
    if args.images:
        print(f"Wrote {len(paths)} grids to {args.output}")


if __name__ == "__main__":
    main()
