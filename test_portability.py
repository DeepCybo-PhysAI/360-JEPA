import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import yaml
from PIL import Image

from export_hf import export_hf
from pano_jepa import models
from pano_jepa.predictor import VitPredictor


class PredictorTests(unittest.TestCase):
    def test_vit_predictor_forward_backward_and_mask_tokens(self):
        net = VitPredictor(
            img_size=(256, 512),
            patch_size=16,
            embed_dim=1024,
            teacher_embed_dim=1024,
            predictor_embed_dim=384,
            depth=12,
            num_heads=12,
            num_mask_tokens=8,
            return_all_tokens=True,
        )
        sd = net.state_dict()
        self.assertEqual(len(sd), 162)
        self.assertIn("predictor_embed.weight", sd)
        self.assertIn("predictor_proj.weight", sd)
        self.assertIn("predictor_proj_context.weight", sd)
        self.assertIn("img_mod_embed", sd)
        self.assertIn("video_mod_embed", sd)
        self.assertIn("mask_tokens.7", sd)
        self.assertEqual(sd["predictor_blocks.11.attn.qkv.weight"].shape, (1152, 384))

        with torch.no_grad():
            for i, mt in enumerate(net.mask_tokens):
                mt.fill_(0.05 * (i + 1))

        x = torch.randn(2, 256, 1024, requires_grad=True)
        mx = torch.arange(0, 512, 2).unsqueeze(0).expand(2, -1)
        my = torch.arange(1, 512, 2).unsqueeze(0).expand(2, -1)

        pred_a, ctx_a = net(x, mx, my, mod="image", mask_index=0)
        pred_b, _ = net(x, mx, my, mod="image", mask_index=3)
        self.assertEqual(pred_a.shape, (2, 256, 1024))
        self.assertEqual(ctx_a.shape, (2, 256, 1024))
        self.assertGreater((pred_a - pred_b).abs().max().item(), 1e-4)

        (pred_a.sum() + ctx_a.sum()).backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(x.grad.norm().item(), 0.0)


class SafetensorsAndHFTests(unittest.TestCase):
    def test_safetensors_masked_forward_and_hf_export_roundtrip(self):
        cfg = {
            "backbone": "dinov3",
            "student_size": "vit_small",
            "student_vit_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
        }
        model = models.encoder(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_st = root / "student.safetensors"
            models.save_weights(ckpt_st, model.state_dict())
            loaded_sd = models.weights(ckpt_st)
            self.assertIn("body.embeddings.patch_embeddings.weight", loaded_sd)

            cfg_path = root / "cfg.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg))
            hf_dir = root / "hf_out"
            export_hf(cfg_path, ckpt_st, hf_dir)

            self.assertTrue((hf_dir / "config.json").is_file())
            self.assertTrue((hf_dir / "model.safetensors").is_file())

            reloaded = models.encoder(cfg, checkpoint=hf_dir).eval()
            inp = torch.randn(1, 3, 1, 256, 512)
            vis = torch.arange(256).unsqueeze(0)
            with torch.no_grad():
                y1 = model(inp)
                y2 = reloaded(inp)
                ym1 = model(inp, masks=[vis])
                ym2 = reloaded(inp, masks=[vis])
            torch.testing.assert_close(y1, y2)
            torch.testing.assert_close(ym1, ym2)


class SingleProcessCrossCapacityTrainTests(unittest.TestCase):
    def test_single_process_cross_capacity_cpu_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "imgs"
            img_dir.mkdir()
            paths = []
            for idx in range(4):
                p = img_dir / f"pano_{idx}.png"
                Image.new("RGB", (512, 256), color=(20 * idx, 80, 140)).save(p)
                paths.append(f"imgs/{p.name}")
            manifest = root / "manifest.txt"
            manifest.write_text("\n".join(paths) + "\n", encoding="utf8")

            cfg = {
                "backbone": "dinov3",
                "student_backbone": "dinov3",
                "student_embed_dim": 32,
                "student_vit_config": {
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                },
                "teacher_backbone": "dinov3",
                "teacher_width": 64,
                "teacher_embed_dim": 64,
                "teacher_vit_config": {
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                },
                "predictor_embed_dim": 32,
                "predictor_depth": 2,
                "predictor_heads": 4,
                "objective": "continuous_l1",
                "target_frame": "cross",
                "seed": 42,
                "mask_seed": 420,
                "rotation_seed": 1234,
                "encoder_lr": 1e-4,
                "predictor_lr": 1e-4,
                "weight_decay": 0.01,
                "ema": 1.0,
                "context_weight": 0.5,
            }
            cfg_path = root / "distill_tiny.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg))
            out_dir = root / "out"

            repo_root = Path(__file__).parent
            subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "train.py"),
                    "--config",
                    str(cfg_path),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_dir),
                    "--microbatch",
                    "2",
                    "--grad-accum",
                    "2",
                    "--device",
                    "cpu",
                    "--num-workers",
                    "0",
                    "--no-amp",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue((out_dir / "encoder.pt").is_file())
            self.assertTrue((out_dir / "encoder.safetensors").is_file())
            progress = json.loads((out_dir / "progress.json").read_text())
            self.assertEqual(progress["step"], 1)
            self.assertTrue(math.isfinite(progress["loss"]))


if __name__ == "__main__":
    unittest.main()
