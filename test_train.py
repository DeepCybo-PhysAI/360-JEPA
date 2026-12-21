import os
import unittest
from unittest import mock

import train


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


if __name__ == "__main__":
    unittest.main()
