import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from extract import Images, capture, collect
from pano_jepa import precision
from pano_jepa.models import Dino


def tiny_dino():
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    model = Dino.__new__(Dino)
    torch.nn.Module.__init__(model)
    model.body = DINOv3ViTModel(
        DINOv3ViTConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=2, patch_size=16, num_register_tokens=4,
        )
    ).eval()
    model.prefix = 5
    return model


class Precision(unittest.TestCase):
    def test_resolve(self):
        self.assertEqual(precision.resolve("fp16"), "fp16")
        self.assertIn(precision.resolve("auto"), ("bf16", "fp16"))
        with self.assertRaises(ValueError):
            precision.resolve("int8")

    def test_fp32_autocast_is_noop(self):
        precision.set_dtype("fp32")
        with precision.autocast("cpu"):
            y = torch.ones(2, 2) @ torch.ones(2, 2)
        self.assertEqual(y.dtype, torch.float32)
        self.assertEqual(precision.store(torch.ones(1, dtype=torch.float64)).dtype, torch.float32)
        self.assertFalse(precision.scaler().is_enabled())

    def test_layers_match_final_output(self):
        model = tiny_dino()
        x = torch.randn(2, 3, 1, 256, 512)
        with torch.no_grad():
            final = model(x)
            read, handles = capture(model, [2, 4])
            model(x)
            stacked = read()
        for h in handles:
            h.remove()
        self.assertEqual(stacked.shape, (2, 2, 512, 32))
        torch.testing.assert_close(stacked[:, 1], final)

    def test_folder_listing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a").mkdir()
            for name in ("a/x.png", "y.jpg"):
                Image.fromarray(np.zeros((64, 128, 3), np.uint8)).save(root / name)
            paths = collect(root)
            self.assertEqual([p.name for p in paths], ["x.png", "y.jpg"])
            rgb, index = Images(paths)[1]
            self.assertEqual((tuple(rgb.shape), index), ((3, 256, 512), 1))


if __name__ == "__main__":
    unittest.main()
