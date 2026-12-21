import tempfile
import unittest
from pathlib import Path

import numpy as np

from repbench.spherical import VIEWS, score


class SphericalScoreTest(unittest.TestCase):
    def test_score_scales_with_image_count(self):
        names = [
            "area_5a_camera_00ab_roomA_frame_equirectangular_domain_rgb.npz",
            "area_5a_camera_01ab_roomA_frame_equirectangular_domain_rgb.npz",
            "area_5b_camera_00cd_roomB_frame_equirectangular_domain_rgb.npz",
        ]
        n = len(names)
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            np.savez_compressed(
                d / "segmentation_matches.npz",
                ids=np.zeros((n, 16, 512), dtype=np.uint16),
                angles=np.zeros((16, 512, 512), dtype=np.float32),
                images=np.array(names),
            )
            np.savez_compressed(
                d / "segmentation_heading.npz",
                truth=np.zeros((n, 8), dtype=np.float32),
                estimate=np.zeros((n, 8, 1), dtype=np.float32),
                width=np.array([90]),
                images=np.array(names),
            )
            hist = np.zeros((n, len(VIEWS), 5, 2, 14, 14), dtype=np.int32)
            for c in range(1, 14):
                hist[:, 1:, 0, 1, c, c] = 10
            np.savez_compressed(
                d / "segmentation_semantic.npz",
                hist=hist,
                images=np.array(names),
            )
            ds = np.zeros((n, len(VIEWS), 6), dtype=np.float32)
            ds[0, :, 0] = ds[1, :, 0] = 1
            ds[2, :, 1] = 1
            np.save(d / "segmentation_room.npy", ds)
            result = score("segmentation", d, names)
        self.assertEqual(result["polar_miou"], 100.0)
        self.assertEqual(result["median_deg"], 0.0)
        self.assertEqual(result["heading_deg"], 0.0)
        self.assertEqual(result["retrieval_R1"], 100.0)


if __name__ == "__main__":
    unittest.main()
