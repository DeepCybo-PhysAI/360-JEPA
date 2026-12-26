import hashlib
import runpy
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from pano_jepa.data import Panoramas

prepare = runpy.run_path(str(Path(__file__).parent / "datasets/prepare_85k.py"))


class PublicData(unittest.TestCase):
    def test_order(self):
        rows = prepare["inventory"]()
        self.assertEqual(len(rows), 85000)
        self.assertEqual(len({digest for _, digest in rows}), 85000)
        for key, _ in rows:
            self.assertFalse(Path(key).is_absolute())
            self.assertNotIn("..", Path(key).parts)
        ids = torch.randperm(len(rows), generator=torch.Generator().manual_seed(42))[
            :84992
        ]
        self.assertEqual(
            hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
            "0f145c6d7ee7d338121da87ddf8ccd96f23bb9212b3607c418da7aee2c1c7a01",
        )

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "SUN360/train/018008.jpg"
            original.parent.mkdir(parents=True)
            Image.new("RGB", (1024, 512)).save(original)
            manifest = root / "train.txt"
            digest = hashlib.sha256(original.read_bytes()).hexdigest()
            key = "sun360/018/018008.jpg"
            name = prepare["resolve"]((key, digest), root, manifest, True)
            manifest.write_text(name + "\n")
            lo, hi = Panoramas(manifest)[0]
            self.assertEqual(lo.shape, (3, 256, 512))
            self.assertEqual(hi.shape, (3, 384, 768))
            with self.assertRaises(ValueError):
                prepare["resolve"]((key, "0" * 64), root, manifest, True)

    def test_utf8_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "train.txt"
            name = "全景/客厅.jpg"
            manifest.write_text(name + "\n", encoding="utf-8")
            self.assertEqual(Panoramas(manifest).paths, [manifest.parent / name])


if __name__ == "__main__":
    unittest.main()
