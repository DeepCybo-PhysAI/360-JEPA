from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_erp(path, paired=False, jpeg_student=False):
    with Image.open(path) as im:
        if im.width != 2 * im.height:
            raise ValueError(f"Expected 2:1 ERP image at {path}")
        rgb = im.convert("RGB")

        def resize(width):
            image = rgb.resize((width, width // 2), Image.Resampling.BICUBIC)
            if width == 512 and jpeg_student:
                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=95)
                buffer.seek(0)
                image = Image.open(buffer).convert("RGB")
            return torch.from_numpy(np.array(image)).permute(2, 0, 1)

        return (resize(512), resize(768)) if paired else resize(512)


def normalize(rgb):
    x = rgb.float() / 255
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((x - mean) / std).unsqueeze(2)


class Panoramas(Dataset):
    def __init__(self, manifest):
        path = Path(manifest)
        self.paths = [
            path.parent / s.strip()
            for s in path.read_text(encoding="utf-8").splitlines()
            if s.strip()
        ]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        return read_erp(path, paired=True, jpeg_student="Holo360D" in path.parts)
