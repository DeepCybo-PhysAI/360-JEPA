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

    def test_identity_warp_preserves_field(self):
        identity = torch.eye(3).unsqueeze(0)
        for h, w, atol in [(16, 32, 5e-5), (256, 512, 5e-4)]:
            field = torch.rand(1, 1, h, w, generator=torch.Generator().manual_seed(0))
            torch.testing.assert_close(
                warp(field, directions(h, w), identity), field, atol=atol, rtol=0
            )

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is not available")
    def test_mps_warp_matches_cpu(self):
        h, w = 32, 64
        field = torch.linspace(0, 1, w).expand(1, 1, h, w)
        rotation = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
        expected = warp(field, directions(h, w), rotation)
        actual = warp(
            field.to("mps"), directions(h, w, "mps"), rotation.to("mps")
        ).cpu()
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=0)

    def test_quadrants(self):
        visible, hidden = masks(32, torch.Generator().manual_seed(420))
        ids = torch.cat((visible, hidden), 1).sort().values
        torch.testing.assert_close(ids, torch.arange(512).expand(32, -1))
        self.assertEqual(visible.shape, (32, 256))
        mask = torch.zeros(32, 512).scatter_(1, hidden, 1).view(32, 2, 8, 2, 16)
        self.assertTrue((mask.sum((2, 4)) == 64).all())
        torch.testing.assert_close(area(visible), area(511 - visible))
