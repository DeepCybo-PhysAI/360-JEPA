import os
import sys
import unittest
from unittest import mock

import train


class OptionsTest(unittest.TestCase):
    def test_nproc_default_and_override(self):
        argv = ["train.py", "--config", "c", "--manifest", "m", "--output", "o"]
        with mock.patch.object(sys, "argv", argv):
            self.assertEqual(train.options().nproc_per_node, 1)
        with mock.patch.object(sys, "argv", [*argv, "--nproc-per-node", "2"]):
            self.assertEqual(train.options().nproc_per_node, 2)


class BackendTest(unittest.TestCase):
    def test_prefers_nccl(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("PANO_JEPA_BACKEND", None)
            with mock.patch.object(train.dist, "is_nccl_available", return_value=True):
                self.assertEqual(train.backend(), "nccl")

    def test_falls_back_to_gloo_without_nccl(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("PANO_JEPA_BACKEND", None)
            with mock.patch.object(train.dist, "is_nccl_available", return_value=False):
                self.assertEqual(train.backend(), "gloo")

    def test_environment_override(self):
        with mock.patch.dict(os.environ, {"PANO_JEPA_BACKEND": "gloo"}):
            with mock.patch.object(train.dist, "is_nccl_available", return_value=True):
                self.assertEqual(train.backend(), "gloo")


class DeviceTest(unittest.TestCase):
    def test_prefers_cuda(self):
        with (
            mock.patch.object(train.torch.cuda, "is_available", return_value=True),
            mock.patch.object(
                train.torch.backends.mps, "is_available", return_value=True
            ),
        ):
            self.assertEqual(train.device(), "cuda")

    def test_uses_mps_without_cuda(self):
        with (
            mock.patch.object(train.torch.cuda, "is_available", return_value=False),
            mock.patch.object(
                train.torch.backends.mps, "is_available", return_value=True
            ),
        ):
            self.assertEqual(train.device(), "mps")

    def test_falls_back_to_cpu(self):
        with (
            mock.patch.object(train.torch.cuda, "is_available", return_value=False),
            mock.patch.object(
                train.torch.backends.mps, "is_available", return_value=False
            ),
        ):
            self.assertEqual(train.device(), "cpu")


if __name__ == "__main__":
    unittest.main()
