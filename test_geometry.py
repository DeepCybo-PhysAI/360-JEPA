import unittest

import torch

from pano_jepa.geometry import area, directions, masks, warp


class GeometryTest(unittest.TestCase):
    def test_yaw_wraps_both_grids(self):
        rotation = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
        for h, w in [(16, 32), (256, 512)]:
            field = torch.linspace(0, 1, w).expand(1, 1, h, w)
            sampled = warp(field, directions(h, w), rotation)
            torch.testing.assert_close(
                sampled, field.roll(-w // 4, -1), atol=5e-5, rtol=0
            )

    def test_quadrants(self):
        visible, hidden = masks(32, torch.Generator().manual_seed(420))
        ids = torch.cat((visible, hidden), 1).sort().values
        torch.testing.assert_close(ids, torch.arange(512).expand(32, -1))
        self.assertEqual(visible.shape, (32, 256))
        mask = torch.zeros(32, 512).scatter_(1, hidden, 1).view(32, 2, 8, 2, 16)
        self.assertTrue((mask.sum((2, 4)) == 64).all())
        torch.testing.assert_close(area(visible), area(511 - visible))
