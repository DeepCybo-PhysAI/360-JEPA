import math
import unittest

import torch

from pano_jepa.geometry import (
    area,
    area_fisheye,
    directions,
    fisheye_directions,
    masks,
    warp,
    warp_fisheye,
    warp_se3,
)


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

    def test_fisheye_roundtrip_and_dual_hemisphere_swap(self):
        k = (-0.08, 0.02, 0.0, 0.0)
        rays, valid = fisheye_directions(128, 128, fov=math.pi, k=k, return_mask=True)
        torch.testing.assert_close(
            rays.norm(dim=-1), torch.ones(128, 128), atol=1e-5, rtol=0
        )
        src = rays.permute(2, 0, 1).unsqueeze(0)
        eye = torch.eye(3).unsqueeze(0)
        sampled, sample_valid = warp_fisheye(
            src, rays, eye, fov=math.pi, k=k, return_mask=True
        )
        inner = valid & sample_valid[0, 0]
        inner_safe = torch.zeros_like(inner)
        inner_safe[3:-3, 3:-3] = inner[3:-3, 3:-3]
        err = (sampled[0, :, inner_safe] - src[0, :, inner_safe]).abs().max().item()
        self.assertLess(err, 5e-3)

        rays_dual = fisheye_directions(64, 128, fov=math.pi, dual=True)
        src_dual = torch.cat(
            (torch.ones(1, 1, 64, 64), torch.full((1, 1, 64, 64), -1.0)), dim=-1
        )
        rot_y180 = torch.tensor(
            [[[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]]
        )
        warped_dual = warp_fisheye(src_dual, rays_dual, rot_y180, fov=math.pi, dual=True)
        self.assertLess(warped_dual[0, 0, 32, 32].item(), -0.99)
        self.assertGreater(warped_dual[0, 0, 32, 96].item(), 0.99)

    def test_fisheye_solid_angle_conservation(self):
        w_single = area_fisheye(256, 256, fov=math.pi, k=(-0.05, 0.01, 0.0, 0.0))
        self.assertAlmostEqual(w_single.sum().item(), 2.0 * math.pi, delta=0.05)
        w_cap = area_fisheye(256, 256, fov=2.0 * math.pi / 3.0)
        expected_cap = 2.0 * math.pi * (1.0 - math.cos(math.pi / 3.0))
        self.assertAlmostEqual(w_cap.sum().item(), expected_cap, delta=0.05)
        w_dual = area_fisheye(256, 512, fov=math.pi, dual=True)
        self.assertAlmostEqual(w_dual.sum().item(), 4.0 * math.pi, delta=0.1)

    def test_warp_se3_zero_translation_parity(self):
        gen = torch.Generator().manual_seed(42)
        src = torch.randn(2, 4, 32, 64, generator=gen)
        rays = directions(16, 32)
        rot = torch.tensor(
            [[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]
        ).expand(2, -1, -1)
        depth = torch.full((2, 16, 32), 4.25)
        t_zero = torch.zeros(2, 3)

        expected = warp(src, rays, rot)
        actual, vis = warp_se3(src, rays, depth, rot, t_zero)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=0)
        self.assertTrue(vis.all().item())

    def test_warp_se3_parallax_occlusion_and_depth_validity(self):
        h, w = 32, 64
        rays = directions(h, w)
        rot = torch.eye(3).unsqueeze(0)
        src = torch.ones(1, 1, h, w)

        source_depth_occ = torch.full((1, 1, h, w), 5.0)
        source_depth_occ[0, 0, 14:19, 32:38] = 1.0
        depth_bg = torch.full((1, h, w), 5.0)
        depth_bg[0, 0, 0] = 0.0
        _, vis_occ = warp_se3(
            src,
            rays,
            depth_bg,
            rot,
            torch.tensor([[0.0, 0.8, 0.0]]),
            source_depth=source_depth_occ,
        )
        self.assertFalse(vis_occ[0, 0, 0, 0].item())
        self.assertFalse(vis_occ[0, 0, 16, 32].item())
        self.assertTrue(vis_occ[0, 0, 16, 0].item())

        custom_rays = rays.clone()
        t_vec = torch.tensor([0.0, 0.8, 0.0])
        p_a = 1.2 * custom_rays[16, 32] + t_vec
        u_a = p_a / p_a.norm()
        vec_b = 4.0 * u_a - t_vec
        depth_zbuf = torch.full((1, h, w), 5.0)
        depth_zbuf[0, 16, 32] = 1.2
        depth_zbuf[0, 16, 35] = vec_b.norm()
        custom_rays[16, 35] = vec_b / vec_b.norm()
        _, vis_zbuf = warp_se3(src, custom_rays, depth_zbuf, rot, t_vec.unsqueeze(0))
        self.assertTrue(vis_zbuf[0, 0, 16, 32].item())
        self.assertFalse(vis_zbuf[0, 0, 16, 35].item())
